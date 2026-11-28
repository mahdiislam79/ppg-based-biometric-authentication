"""Frozen PPG foundation models on the Seeing Red dataset (smartphone fingertip-camera PPG).

Question: do frozen PaPaGei / Pulse-PPG embeddings identify users across sessions better than
Seeing Red's hand-crafted beat features, on the same users and sessions?

Input: your extracted/ folder (<user>/<session>.csv with a `luma_mean` column at 240 fps).

Signal path per session (decided before seeing any results):
  luma_mean @240 Hz -> drop first 3 s (as the Seeing Red pipeline does) -> polarity
  (`invert` = -luma, so systolic peaks point up like standard PPG; `raw` kept as an ablation)
  -> z-score -> Cheby-II 0.5-12 Hz band-pass (the PaPaGei/Pulse-PPG preprocessing family)
  -> resample to 125 Hz (PaPaGei) / 50 Hz (Pulse-PPG) -> 10-s windows, 2.5-s stride
  -> per-window z-score -> frozen encoder -> embedding.

Models: PaPaGei-S, Pulse-PPG, Pulse-PPG architecture with random weights (control),
spectral baseline (log power 0.5-8 Hz; mostly heart rate).

Protocol (mirrors Seeing Red exp4, one-class cross-session):
  for every user u and every session s of u:
    enrol   = all windows of u's OTHER sessions
    genuine = windows of s
    impostor= windows of all other users (all sessions)
  EER per (user, held-out session) -> mean over sessions -> mean (and median) over users.
Scorers:
  ocsvm  : StandardScaler + OneClassSVM(nu=0.1) fit on enrolment windows only (like Seeing Red).
  cosine : cosine to the mean enrolment embedding. No other users' data used.
  logreg : u's enrolment vs. a BACKGROUND half of the other users; impostors are scored only
           from the other, UNSEEN half.
Decisions use k consecutive windows of the held-out session (score averaged):
  k=1 -> 10 s of signal, k=3 -> 15 s, k=all -> whole session (~27 s).
  (Seeing Red's w=20 beats is roughly 15-20 s at typical heart rates.)

Usage:
  python scripts/seeing_red_fm.py --extracted <extracted/> \
      --papagei_repo <clone> --papagei_weights papagei_s.pt \
      --pulseppg_repo <clone> --pulseppg_ckpt <.../checkpoint_best.pkl> \
      --out results/seeing_red_fm [--sr_summary runs_sr/summary_by_variant.csv]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dalia_verification import (bandpass, eer, embed, l2n, papagei_model,  # noqa: E402
                                pulseppg_model, pulseppg_net, resample, zscore_rows)

FS_IN, CUT_S, WIN_S, STRIDE_S = 240, 3.0, 10.0, 2.5


# ----------------------------------------------------------------------------- data
def load_sessions(extracted):
    out = []
    for user in sorted(os.listdir(extracted)):
        d = os.path.join(extracted, user)
        if not os.path.isdir(d):
            continue
        for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
            x = pd.read_csv(f, usecols=["luma_mean"]).luma_mean.to_numpy(float)
            out.append((str(user), os.path.splitext(os.path.basename(f))[0], x))
    if not out:
        raise SystemExit(f"no <user>/<session>.csv under {extracted}")
    return out


def session_windows(x, polarity):
    x = x[int(CUT_S * FS_IN):]
    x = x[np.isfinite(x)]
    if len(x) < WIN_S * FS_IN:
        return None, None
    if polarity == "invert":
        x = -x
    x = (x - x.mean()) / (x.std() + 1e-8)
    x = bandpass(x, FS_IN)
    x50, x125 = resample(x, FS_IN, 50), resample(x, FS_IN, 125)
    n = int((len(x) / FS_IN - WIN_S) // STRIDE_S) + 1
    w50 = np.stack([x50[int(i * STRIDE_S * 50): int(i * STRIDE_S * 50) + int(WIN_S * 50)] for i in range(n)])
    w125 = np.stack([x125[int(i * STRIDE_S * 125): int(i * STRIDE_S * 125) + int(WIN_S * 125)] for i in range(n)])
    return w50, w125


def spectral50(w50):
    f, P = sps.periodogram(w50, fs=50, axis=1)
    keep = (f >= 0.5) & (f <= 8)
    P = np.log(P[:, keep] + 1e-8)
    return P - P.mean(1, keepdims=True)


# ----------------------------------------------------------------------------- scoring
def agg(scores, k):
    if k == "all":
        return np.array([scores.mean()])
    k = int(k)
    if len(scores) < k:
        return np.array([])
    return np.array([scores[i:i + k].mean() for i in range(0, len(scores) - k + 1, k)])


def evaluate(E, meta, scorers, ks, seed=0):
    rows = []
    users = sorted(meta.user.unique())
    rng = np.random.default_rng(seed)
    for u in users:
        others = [o for o in users if o != u]
        perm = list(rng.permutation(others))
        bg, unseen = perm[: len(perm) // 2], perm[len(perm) // 2:]
        for s in sorted(meta[meta.user == u].session.unique()):
            enr = ((meta.user == u) & (meta.session != s)).values
            gen = ((meta.user == u) & (meta.session == s)).values
            if enr.sum() < 5 or gen.sum() == 0:
                continue
            for sc in scorers:
                if sc == "ocsvm":
                    ss = StandardScaler().fit(E[enr])
                    m = OneClassSVM(nu=0.1, gamma="scale").fit(ss.transform(E[enr]))
                    f = lambda X: m.decision_function(ss.transform(X))
                    imp_users = others
                elif sc == "cosine":
                    t = l2n(E[enr].mean(0, keepdims=True))[0]
                    f = lambda X: l2n(X) @ t
                    imp_users = others
                else:
                    neg = meta.user.isin(bg).values
                    X = np.r_[E[enr], E[neg]]
                    y = np.r_[np.ones(enr.sum()), np.zeros(neg.sum())]
                    ss = StandardScaler().fit(X)
                    m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(ss.transform(X), y)
                    f = lambda X: m.decision_function(ss.transform(X))
                    imp_users = unseen
                g_scores = f(E[gen])
                imp_sessions = [(o, os_) for o in imp_users for os_ in meta[meta.user == o].session.unique()]
                for k in ks:
                    g = agg(g_scores, k)
                    imp = []
                    for o, os_ in imp_sessions:
                        m_ = ((meta.user == o) & (meta.session == os_)).values
                        imp.append(agg(f(E[m_]), k))
                    imp = np.concatenate(imp) if imp else np.array([])
                    e, frr = eer(g, imp)
                    rows.append(dict(user=u, held_out=s, scorer=sc, k=str(k), eer=e, frr_at_far1=frr,
                                     n_gen=len(g), n_imp=len(imp)))
    return rows


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", required=True)
    ap.add_argument("--papagei_repo"); ap.add_argument("--papagei_weights")
    ap.add_argument("--pulseppg_repo"); ap.add_argument("--pulseppg_ckpt")
    ap.add_argument("--out", default="results/seeing_red_fm")
    ap.add_argument("--polarities", nargs="+", default=["invert", "raw"])
    ap.add_argument("--scorers", nargs="+", default=["ocsvm", "cosine", "logreg"])
    ap.add_argument("--ks", nargs="+", default=["1", "3", "all"])
    ap.add_argument("--sr_summary", help="optional: runs_sr/summary_by_variant.csv from the Seeing Red runs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sessions = load_sessions(a.extracted)
    print(f"{len(sessions)} sessions from {len(set(s[0] for s in sessions))} users")
    models = {}
    if a.papagei_repo and a.papagei_weights:
        models["papagei_s"] = papagei_model(a.papagei_repo, a.papagei_weights, device)
    if a.pulseppg_repo:
        if a.pulseppg_ckpt:
            models["pulseppg"] = pulseppg_model(a.pulseppg_repo, a.pulseppg_ckpt, device)
        torch.manual_seed(0)
        models["pulseppg_random_init"] = (pulseppg_net(a.pulseppg_repo, device), lambda o: o)
    notes = [] if "papagei_s" in models else ["PaPaGei not given: skipped."]
    if "pulseppg" not in models:
        notes.append("Pulse-PPG weights not given: skipped.")

    all_rows = []
    for pol in a.polarities:
        meta, W50, W125 = [], [], []
        for user, sess, x in sessions:
            w50, w125 = session_windows(x, pol)
            if w50 is None:
                notes.append(f"{user}/{sess}: shorter than {CUT_S + WIN_S:.0f} s, skipped") if pol == a.polarities[0] else None
                continue
            meta += [dict(user=user, session=sess, win=i) for i in range(len(w50))]
            W50.append(w50); W125.append(w125)
        meta = pd.DataFrame(meta)
        W50, W125 = np.concatenate(W50), np.concatenate(W125)
        meta.to_csv(os.path.join(a.out, f"windows_meta_{pol}.csv"), index=False)
        embs = {"spectral_baseline": spectral50(W50)}
        for name, (m, post) in models.items():
            X = W125 if name == "papagei_s" else W50
            embs[name] = embed(m, post, zscore_rows(X), device)
        for name, E in embs.items():
            np.save(os.path.join(a.out, f"emb_{name}_{pol}.npy"), E.astype(np.float32))
            if name == "spectral_baseline" and pol != a.polarities[0]:
                continue  # power spectrum does not depend on sign
            for r in evaluate(E, meta, a.scorers, a.ks):
                all_rows.append(dict(model=name, polarity=pol if name != "spectral_baseline" else "-", **r))
            print(f"done {pol} {name}")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(a.out, "results_long.csv"), index=False)

    # per user: mean over held-out sessions
    pu = df.groupby(["model", "polarity", "scorer", "k", "user"]).agg(
        eer=("eer", "mean"), frr=("frr_at_far1", "mean")).reset_index()
    pu.to_csv(os.path.join(a.out, "per_user.csv"), index=False)
    rng = np.random.default_rng(0)

    def ci(v):
        b = rng.choice(v, (2000, len(v)))
        return np.percentile(b.mean(1), [2.5, 97.5])

    tab = []
    for keys, g in pu.groupby(["model", "polarity", "scorer", "k"]):
        lo, hi = ci(g.eer.values)
        tab.append(dict(zip(["model", "polarity", "scorer", "k"], keys), eer_mean=g.eer.mean(), eer_median=g.eer.median(),
                        ci_lo=lo, ci_hi=hi, frr_at_far1=g.frr.mean(), n_users=len(g)))
    tab = pd.DataFrame(tab)
    tab.to_csv(os.path.join(a.out, "summary_by_model.csv"), index=False)

    lines = ["# Frozen PPG foundation models on Seeing Red (one-class cross-session, leave-one-session-out)", "",
             f"{pu.user.nunique()} users. EER (%) = mean over users [95% bootstrap CI over users]; "
             "k = consecutive 10-s windows averaged per decision (1 = 10 s, 3 = 15 s, all = whole session).", ""]
    lines += [f"- {n}" for n in notes if n] + [""]
    for sc in a.scorers:
        lines += [f"## scorer: {sc}", "", "| model | polarity | " + " | ".join(f"k={k}" for k in a.ks) + " |",
                  "|---|---|" + "---|" * len(a.ks)]
        for (m, p), g in tab[tab.scorer == sc].groupby(["model", "polarity"]):
            cells = []
            for k in a.ks:
                r = g[g.k == str(k)]
                cells.append("–" if r.empty else f"{100*r.eer_mean.iloc[0]:.1f} [{100*r.ci_lo.iloc[0]:.1f}, {100*r.ci_hi.iloc[0]:.1f}]")
            lines.append(f"| {m} | {p} | " + " | ".join(cells) + " |")
        lines.append("")

    # paired tests on per-user EER (k=3, ocsvm, invert): every model vs spectral baseline
    ref = pu[(pu.model == "spectral_baseline") & (pu.scorer == "ocsvm") & (pu.k == "3")].set_index("user").eer
    lines += ["## Paired Wilcoxon signed-rank vs. spectral baseline (per-user EER, ocsvm, k=3)", "",
              "| model | polarity | mean EER diff (pp) | p |", "|---|---|---|---|"]
    for (m, p), g in pu[(pu.scorer == "ocsvm") & (pu.k == "3") & (pu.model != "spectral_baseline")].groupby(["model", "polarity"]):
        s = g.set_index("user").eer
        common = ref.index.intersection(s.index)
        d = (s[common] - ref[common]).values
        pval = wilcoxon(d).pvalue if np.any(d != 0) and len(d) >= 5 else np.nan
        lines.append(f"| {m} | {p} | {100*d.mean():+.1f} | {pval:.3g} |")
    lines.append("")

    if a.sr_summary and os.path.exists(a.sr_summary):
        sr = pd.read_csv(a.sr_summary)
        sr = sr[(sr.exp == "exp4_crosssession") & sr.clf.isin(["OSVM", "OSVM+IsFrst"]) & sr.window.isin([1, 20])]
        lines += ["## Hand-crafted Seeing Red pipeline, same users (exp4 cross-session, from summary_by_variant.csv)", "",
                  "w = beats aggregated (w=20 is roughly 15-20 s, compare with k=3).", "",
                  sr[["variant", "features", "clf", "window", "eer_mean", "eer_std"]]
                  .assign(eer_mean=lambda d: (100 * d.eer_mean).round(1), eer_std=lambda d: (100 * d.eer_std).round(1))
                  .to_markdown(index=False), "",
                  "Caveat: different decision units (beats vs. 10-s windows), and the Seeing Red exp4 holds out ONE random "
                  "session per repetition while this script holds out every session in turn.", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
