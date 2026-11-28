"""Collect EERs from every variant/seed into tidy CSVs and a markdown table.

    python scripts/summarize_seeing_red.py --workdir runs_sr

Writes <workdir>/summary_long.csv  (one row per variant, seed, exp, features, clf, window, user)
       <workdir>/summary_table.md  (mean +- std over seeds of the user-averaged EER, plus median user)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def load(rdir, exp, fta):
    f = os.path.join(rdir, exp, "all-fta.npy" if fta else "all.npy")
    d = os.path.join(rdir, exp, "descr.json")
    if not (os.path.exists(f) and os.path.exists(d)):
        return None, None
    return np.load(f), json.load(open(d))


def long_rows(workdir):
    rows = []
    for rdir in sorted(glob.glob(os.path.join(workdir, "*", "results", "seed_*"))):
        variant = rdir.split(os.sep)[-3]
        seed = int(rdir.split("_")[-1])
        for fta in (False, True):
            feats = "post-FTA" if fta else "ALL"
            arr, de = load(rdir, "exp1", fta)
            if arr is not None:  # fold, clf, window, user
                for ci, c in enumerate(de["clf"]):
                    for wi, w in enumerate(de["window_size"]):
                        for ui, u in enumerate(de["user"]):
                            rows.append((variant, seed, "exp1_multiclass", feats, c, w, u,
                                         float(np.nanmean(arr[:, ci, wi, ui]))))
            for exp, name in (("exp3", "exp3_oneclass"), ("exp4", "exp4_crosssession")):
                arr, de = load(rdir, exp, fta)
                if arr is None:
                    continue  # train, enrol, window, user, clf
                # exp3: use the largest training size (30 beats); exp4 ignores its train axis
                sub = arr[-1] if exp == "exp3" else arr.reshape(-1, *arr.shape[2:])
                for ci, c in enumerate(de["clf"]):
                    for wi, w in enumerate(de["window_size"]):
                        for ui, u in enumerate(de["user"]):
                            rows.append((variant, seed, name, feats, c, w, u,
                                         float(np.nanmean(sub[:, wi, ui, ci]))))
    return pd.DataFrame(rows, columns=["variant", "seed", "exp", "features", "clf", "window", "user", "eer"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="runs_sr")
    a = ap.parse_args()
    df = long_rows(a.workdir)
    if df.empty:
        raise SystemExit("no results found")
    df.to_csv(os.path.join(a.workdir, "summary_long.csv"), index=False)

    per_seed = df.groupby(["variant", "exp", "features", "clf", "window", "seed"]).eer.agg(
        mean_user="mean", median_user="median").reset_index()
    agg = per_seed.groupby(["variant", "exp", "features", "clf", "window"]).agg(
        eer_mean=("mean_user", "mean"), eer_std=("mean_user", "std"),
        median_user=("median_user", "mean"), n_seeds=("seed", "nunique")).reset_index()
    agg.to_csv(os.path.join(a.workdir, "summary_by_variant.csv"), index=False)

    # compact table: fused one-class classifier (exp3/exp4) and SVM (exp1), windows 1 and 20
    order = ["v1", "v2", "v2_strict", "v1+savgol", "v1+zerophase_lpf", "v1+adaptive_bpm",
             "v1+chrom", "v1+peruser_fta", "v1+clf_params"]
    pick = {"exp1_multiclass": "SVM", "exp3_oneclass": "OSVM+IsFrst", "exp4_crosssession": "OSVM+IsFrst"}
    lines = ["| variant | features | " + " | ".join(
        f"{e.split('_')[0]} {pick[e]} w={w}" for e in pick for w in (1, 20)) + " |",
        "|" + "---|" * (2 + 6)]
    for v in [o for o in order if o in set(agg.variant)]:
        for feats in ("ALL", "post-FTA"):
            cells = []
            for e, c in pick.items():
                for w in (1, 20):
                    r = agg[(agg.variant == v) & (agg.exp == e) & (agg.features == feats)
                            & (agg.clf == c) & (agg.window == w)]
                    if r.empty:
                        cells.append("–")
                    else:
                        r = r.iloc[0]
                        sd = "" if np.isnan(r.eer_std) else f" ± {100*r.eer_std:.1f}"
                        cells.append(f"{100*r.eer_mean:.1f}{sd}")
            lines.append(f"| {v} | {feats} | " + " | ".join(cells) + " |")
    md = ("EER (%) averaged over users, then mean ± std over seeds. "
          "w = number of beats aggregated per decision. Lower is better.\n"
          "exp1 = multi-class (random split), exp3 = one-class (random split), "
          "exp4 = one-class CROSS-SESSION (the realistic one).\n"
          "Paper reference (Lovisotto et al. 2020): ~8% with aggregation; ~20% average cross-session.\n\n"
          + "\n".join(lines) + "\n")
    open(os.path.join(a.workdir, "summary_table.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
