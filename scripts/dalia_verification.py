"""Day 3: do PPG foundation models encode a stable identity on wrist PPG? (PPG-DaLiA)

Embeds 10-s wrist-PPG windows with
  * PaPaGei-S        (Pillai et al., ICLR 2025)           frozen, 125 Hz input
  * Pulse-PPG        (Saha, Xu, ..., Rehg, Kumar, IMWUT 2025) frozen, 50 Hz input
  * Pulse-PPG arch, random init   (control: does pretraining matter?)
  * spectral baseline (FFT magnitude 0.5-8 Hz; no learning)
and runs user VERIFICATION under two protocols that avoid random-split inflation:

  A "temporal": enrol on the first 30% of each subject's recording, test on the last 50%
                (20% gap). NB: DaLiA activities follow a fixed script, so this split is also
                an activity shift. Report it as such.
  B "rest-enrol": enrol on the 'sitting' segment only (activity 1), test on all other
                activities, broken down per activity. This is the realistic smartwatch case.

Scorers
  cosine : template = mean enrolment embedding; score = cosine after subtracting the mean of
           ALL users' enrolment embeddings (cohort centring). No identity training at all,
           so every user is "unseen" for the model.
  logreg : per-user logistic regression, genuine enrolment vs. enrolment of a BACKGROUND half
           of the other users; impostor probes come only from the OTHER half (unseen
           impostors).

Also: a "state" probe (9-class activity, leave-one-subject-out logistic regression) for the
identity-vs-state comparison.

Outputs (in --out): windows_meta.csv, emb_<model>.npy, results_long.csv, summary.md

Usage:
  python scripts/dalia_verification.py --dalia_root /content/PPG_FieldStudy \
      --papagei_repo /content/papagei-foundation-model --papagei_weights /content/weights/papagei_s.pt \
      --pulseppg_repo /content/pulseppg --pulseppg_ckpt /content/pulseppg/<...>/checkpoint_best.pkl \
      --out results/dalia
Any model whose weights you don't pass is skipped (the script says so in summary.md).
"""
import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import signal as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler

FS_BVP, FS_ACC, FS_ACT = 64, 32, 4
WIN_S, STRIDE_S = 10, 5
ACTIVITY = {0: "transient", 1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling",
            5: "driving", 6: "lunch", 7: "walking", 8: "working"}


# ----------------------------------------------------------------------------- data
def bandpass(x, fs):
    """Cheby-II 0.5-12 Hz zero-phase, the same filter family PaPaGei/Pulse-PPG use (pyPPG)."""
    sos = sps.cheby2(4, 20, [0.5, 12], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def resample(x, fs_in, fs_out):
    fr = Fraction(fs_out, fs_in).limit_denominator(1000)
    return sps.resample_poly(x, fr.numerator, fr.denominator)


def load_subject(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    bvp = np.asarray(d["signal"]["wrist"]["BVP"], dtype=float).reshape(-1)
    acc = np.asarray(d["signal"]["wrist"]["ACC"], dtype=float).reshape(-1, 3)
    act = np.asarray(d["activity"]).reshape(-1)
    return bvp, acc, act


def windows_for_subject(sid, bvp, acc, act):
    x = (bvp - bvp.mean()) / (bvp.std() + 1e-8)
    x = bandpass(x, FS_BVP)
    x50, x125 = resample(x, FS_BVP, 50), resample(x, FS_BVP, 125)
    accmag = np.linalg.norm(acc, axis=1)
    n = int((len(x) / FS_BVP - WIN_S) // STRIDE_S) + 1
    rows, w50, w125, w64 = [], [], [], []
    for i in range(n):
        t0 = i * STRIDE_S
        a = act[int(t0 * FS_ACT): int((t0 + WIN_S) * FS_ACT)]
        lab = int(np.bincount(a.astype(int)).argmax()) if len(a) else 0
        acc_w = accmag[int(t0 * FS_ACC): int((t0 + WIN_S) * FS_ACC)]
        s50 = x50[int(t0 * 50): int(t0 * 50) + WIN_S * 50]
        s125 = x125[int(t0 * 125): int(t0 * 125) + WIN_S * 125]
        s64 = x[int(t0 * 64): int(t0 * 64) + WIN_S * 64]
        if len(s50) < WIN_S * 50 or len(s125) < WIN_S * 125 or len(s64) < WIN_S * 64:
            break
        rows.append(dict(subject=sid, idx=i, t0=t0, activity=lab,
                         acc_std=float(acc_w.std()) if len(acc_w) else np.nan))
        w50.append(s50); w125.append(s125); w64.append(s64)
    return rows, np.array(w50), np.array(w125), np.array(w64)


def zscore_rows(w):
    return (w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-8)


# ----------------------------------------------------------------------------- models
def import_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def papagei_model(repo, weights, device):
    import torch
    mod = import_from(os.path.join(repo, "models", "resnet.py"), "papagei_resnet")
    m = mod.ResNet1DMoE(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1,
                        n_block=18, n_classes=512, n_experts=3)
    sd = torch.load(weights, map_location="cpu")
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.to(device).eval(), (lambda out: out[0])   # README: embeddings = outputs[0]


def pulseppg_net(repo, device):
    mod = import_from(os.path.join(repo, "pulseppg", "nets", "ResNet1D", "ResNet1D_Net.py"), "pulse_net")
    # config from pulseppg/experiments/configs/PulsePPG_expconfigs.py
    m = mod.Net(in_channels=1, base_filters=128, kernel_size=11, stride=2, groups=1,
                n_block=12, finalpool="max")
    return m.to(device).eval()


def pulseppg_model(repo, ckpt, device):
    import torch
    m = pulseppg_net(repo, device)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("net", sd)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    print("Pulse-PPG load:", m.load_state_dict(sd, strict=True))
    return m.to(device).eval(), (lambda out: out)


def embed(model, post, X, device, bs=256):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).float().unsqueeze(1).to(device)
            out.append(post(model(xb)).float().cpu().numpy())
    return np.concatenate(out)


def spectral(w64):
    f, P = sps.periodogram(w64, fs=64, axis=1)
    keep = (f >= 0.5) & (f <= 8)
    P = np.log(P[:, keep] + 1e-8)
    return P - P.mean(1, keepdims=True)


# ----------------------------------------------------------------------------- metrics
def eer(gen, imp):
    if len(gen) == 0 or len(imp) == 0:
        return np.nan, np.nan
    y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
    s = np.r_[gen, imp]
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    e = float((fpr[i] + fnr[i]) / 2)
    ok = fpr <= 0.01
    frr1 = float(fnr[ok].min()) if ok.any() else 1.0
    return e, frr1


def aggregate(scores, meta_idx, k, weights=None):
    """Mean score over k consecutive windows (same subject, sorted by time); non-overlapping."""
    if k == 1:
        return scores
    out = []
    for s in range(0, len(scores) - k + 1, k):
        if weights is None:
            out.append(scores[s:s + k].mean())
        else:
            w = weights[s:s + k]
            out.append((scores[s:s + k] * w).sum() / (w.sum() + 1e-12))
    return np.array(out)


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def run_protocol(E, meta, enrol_mask, test_mask, scorer, ks, rng_seed=0, by_activity=False):
    subjects = sorted(meta.subject.unique())
    rows = []
    mu = E[enrol_mask].mean(0)
    En = l2n(E - mu)
    w_quality = 1.0 / (1.0 + meta.acc_std.values / np.nanmedian(meta.acc_std.values))
    rng = np.random.default_rng(rng_seed)
    for u in subjects:
        enr = enrol_mask & (meta.subject.values == u).astype(bool)
        if enr.sum() < 5:
            continue
        others = [s for s in subjects if s != u]
        rng.shuffle(others)
        bg, unseen = others[: len(others) // 2], others[len(others) // 2:]
        if scorer == "cosine":
            tmpl = l2n(En[enr].mean(0, keepdims=True))[0]
            score_fn = lambda idx: En[idx] @ tmpl
            imp_subjects = others
        else:
            neg = enrol_mask & meta.subject.isin(bg).values
            X = np.r_[E[enr], E[neg]]
            y = np.r_[np.ones(enr.sum()), np.zeros(neg.sum())]
            sc = StandardScaler().fit(X)
            clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc.transform(X), y)
            score_fn = lambda idx: clf.decision_function(sc.transform(E[idx]))
            imp_subjects = unseen
        acts = sorted(meta.activity[test_mask].unique()) if by_activity else [None]
        for a in acts:
            amask = np.ones(len(meta), bool) if a is None else (meta.activity.values == a)
            g_idx = np.where(test_mask & amask & (meta.subject.values == u))[0]
            for k in ks:
                for wmode in ("mean", "quality") if k > 1 else ("mean",):
                    ww = (lambda idx: w_quality[idx]) if wmode == "quality" else (lambda idx: None)
                    g = aggregate(score_fn(g_idx), None, k, ww(g_idx)) if len(g_idx) >= k else np.array([])
                    imp = []
                    for o in imp_subjects:
                        o_idx = np.where(test_mask & amask & (meta.subject.values == o))[0]
                        if len(o_idx) >= k:
                            imp.append(aggregate(score_fn(o_idx), None, k, ww(o_idx)))
                    imp = np.concatenate(imp) if imp else np.array([])
                    e, frr = eer(g, imp)
                    rows.append(dict(user=u, activity=("all" if a is None else ACTIVITY.get(int(a), a)),
                                     k=k, aggregation=wmode, eer=e, frr_at_far1=frr, n_gen=len(g), n_imp=len(imp)))
    return rows


def state_probe(E, meta):
    """Leave-one-subject-out 9-class activity probe (balanced accuracy)."""
    ok = meta.activity.values > 0
    preds, trues = [], []
    for s in sorted(meta.subject.unique()):
        tr = ok & (meta.subject.values != s)
        te = ok & (meta.subject.values == s)
        if te.sum() == 0 or len(np.unique(meta.activity.values[tr])) < 2:
            continue
        sc = StandardScaler().fit(E[tr])
        clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(
            sc.transform(E[tr]), meta.activity.values[tr])
        preds.append(clf.predict(sc.transform(E[te]))); trues.append(meta.activity.values[te])
    return float(balanced_accuracy_score(np.concatenate(trues), np.concatenate(preds))) if preds else np.nan


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dalia_root", required=True, help="folder containing S1/S1.pkl ... S15/S15.pkl")
    ap.add_argument("--papagei_repo"); ap.add_argument("--papagei_weights")
    ap.add_argument("--pulseppg_repo"); ap.add_argument("--pulseppg_ckpt")
    ap.add_argument("--out", default="results/dalia")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 6, 12])
    ap.add_argument("--max_subjects", type=int, default=None, help="for quick tests")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pkl = sorted(glob.glob(os.path.join(a.dalia_root, "S*", "S*.pkl")),
                 key=lambda p: int(os.path.basename(p)[1:-4]))[: a.max_subjects]
    if not pkl:
        raise SystemExit(f"no S*/S*.pkl under {a.dalia_root}")
    meta, W50, W125, W64 = [], [], [], []
    for p in pkl:
        sid = os.path.basename(p)[:-4]
        r, w50, w125, w64 = windows_for_subject(sid, *load_subject(p))
        meta += r; W50.append(w50); W125.append(w125); W64.append(w64)
        print(f"{sid}: {len(r)} windows")
    meta = pd.DataFrame(meta)
    W50, W125, W64 = map(np.concatenate, (W50, W125, W64))
    meta.to_csv(os.path.join(a.out, "windows_meta.csv"), index=False)

    embs, notes = {}, []
    embs["spectral_baseline"] = spectral(W64)
    if a.pulseppg_repo:
        torch.manual_seed(0)
        rnd = pulseppg_net(a.pulseppg_repo, device)
        embs["pulseppg_random_init"] = embed(rnd, lambda o: o, zscore_rows(W50), device)
        if a.pulseppg_ckpt:
            m, post = pulseppg_model(a.pulseppg_repo, a.pulseppg_ckpt, device)
            embs["pulseppg"] = embed(m, post, zscore_rows(W50), device)
        else:
            notes.append("Pulse-PPG weights not given: skipped.")
    else:
        notes.append("Pulse-PPG repo not given: Pulse-PPG and the random-init control skipped.")
    if a.papagei_repo and a.papagei_weights:
        m, post = papagei_model(a.papagei_repo, a.papagei_weights, device)
        embs["papagei_s"] = embed(m, post, zscore_rows(W125), device)
    else:
        notes.append("PaPaGei repo/weights not given: skipped.")
    for k, v in embs.items():
        np.save(os.path.join(a.out, f"emb_{k}.npy"), v.astype(np.float32))

    # protocol masks
    frac = meta.groupby("subject").idx.transform(lambda s: s / s.max())
    temporal_enrol, temporal_test = (frac <= 0.30).values, (frac >= 0.50).values
    rest_enrol = (meta.activity.values == 1)
    rest_test = (meta.activity.values > 1)

    rows = []
    for name, E in embs.items():
        for proto, em, tm, by_act in (("A_temporal", temporal_enrol, temporal_test, False),
                                      ("B_rest_enrol", rest_enrol, rest_test, True)):
            for scorer in ("cosine", "logreg"):
                for r in run_protocol(E, meta, em, tm, scorer, a.ks, by_activity=by_act):
                    rows.append(dict(model=name, protocol=proto, scorer=scorer, **r))
        rows.append(dict(model=name, protocol="state_probe", scorer="logreg_LOSO",
                         user="all", activity="all", k=1, aggregation="-", eer=np.nan, frr_at_far1=np.nan,
                         n_gen=0, n_imp=0, state_bal_acc=state_probe(E, meta)))
        print(f"done {name}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "results_long.csv"), index=False)

    # summary
    lines = ["# PPG-DaLiA verification results", "",
             f"{len(pkl)} subjects, {len(meta)} windows of {WIN_S} s (stride {STRIDE_S} s). "
             "EER in %, mean over users (median in brackets). k = windows averaged per decision.", ""]
    lines += [f"- {n}" for n in notes] + [""]
    main_rows = df[(df.activity == "all") & (df["aggregation"] == "mean") & df.protocol.isin(["A_temporal", "B_rest_enrol"])]
    t = main_rows.groupby(["protocol", "scorer", "model", "k"]).eer.agg(["mean", "median"]).reset_index()
    for (proto, scorer), g in t.groupby(["protocol", "scorer"]):
        lines += [f"## {proto} / {scorer}", "", "| model | " + " | ".join(f"k={k}" for k in a.ks) + " |",
                  "|---|" + "---|" * len(a.ks)]
        for m, gm in g.groupby("model"):
            cells = [f"{100*r['mean']:.1f} [{100*r['median']:.1f}]" for _, r in gm.sort_values("k").iterrows()]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    act = df[(df.protocol == "B_rest_enrol") & (df.activity != "all") & (df.k == 1) & (df.scorer == "cosine")]
    if len(act):
        p = act.groupby(["model", "activity"]).eer.mean().unstack() * 100
        lines += ["## Protocol B, cosine, k=1: EER (%) by test activity (enrolled while sitting)", "",
                  p.round(1).to_markdown(), ""]
    q = df[(df.k == max(a.ks)) & (df.activity == "all") & (df.scorer == "cosine")
           & df.protocol.isin(["A_temporal", "B_rest_enrol"])]
    if len(q):
        p = q.groupby(["protocol", "model", "aggregation"]).eer.mean().unstack() * 100
        lines += [f"## Exploratory: motion-weighted vs plain score averaging (cosine, k={max(a.ks)})", "",
                  p.round(1).to_markdown(), ""]
    st = df[df.protocol == "state_probe"][["model", "state_bal_acc"]]
    lines += ["## Identity vs. state", "",
              "State = 9-class activity, leave-one-subject-out balanced accuracy (chance = 1/8 over activities 1-8).", "",
              st.round(3).to_markdown(index=False), ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
