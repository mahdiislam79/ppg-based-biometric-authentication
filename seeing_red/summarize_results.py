"""
Summarizes the seeing-red pipeline's EER results for review.
Run from inside the `code/` directory (or adjust RESULTS_DIR below), e.g.:

    python summarize_results.py

Paste the full printed output back for feedback.
"""
import numpy as np
import json
import os

RESULTS_DIR = "../data_v2/results"  # adjust if you run this from elsewhere

WINDOW_SIZES = [1, 2, 5, 10, 20]


def load(expid, variant):
    fname = "all.npy" if variant == "ALL" else "all-fta.npy"
    arr = np.load(os.path.join(RESULTS_DIR, expid, fname))
    descr = json.load(open(os.path.join(RESULTS_DIR, expid, "descr.json")))
    return arr, descr


def summarize_exp1(variant):
    arr, descr = load("exp1", variant)  # dims: fold, clf, window_size, user
    clf_names = descr["clf"]
    print(f"\n--- exp1 (multi-class), {variant} ---")
    print(f"shape {arr.shape} matches header {descr['header']}")
    for ci, cname in enumerate(clf_names):
        for wi, w in enumerate(WINDOW_SIZES):
            vals = arr[:, ci, wi, :]  # fold x user
            print(f"  clf={cname:5s} window={w:2d}  mean_EER={np.nanmean(vals)*100:5.2f}%  "
                  f"median={np.nanmedian(vals)*100:5.2f}%  n={np.sum(~np.isnan(vals))}")


def summarize_one_class(expid, variant, train_label):
    arr, descr = load(expid, variant)  # dims: train_size, enrol_rep, window_size, user, clf
    clf_names = descr["clf"]
    train_sizes = descr.get(descr["header"][0], None)
    print(f"\n--- {expid} ({'one-class' if expid=='exp3' else 'one-class cross-session'}), {variant} ---")
    print(f"shape {arr.shape} matches header {descr['header']}")
    for ci, cname in enumerate(clf_names):
        print(f"  classifier={cname}")
        for ti in range(arr.shape[0]):
            for wi, w in enumerate(WINDOW_SIZES):
                vals = arr[ti, :, wi, :, ci]  # enrol_rep x user
                print(f"    {train_label}={ti+1 if expid=='exp4' else [10,20,30][ti]:>3}  "
                      f"window={w:2d}  mean_EER={np.nanmean(vals)*100:5.2f}%  "
                      f"median={np.nanmedian(vals)*100:5.2f}%")


def per_user_breakdown(expid, variant, window_idx=4):
    arr, descr = load(expid, variant)
    clf_names = descr["clf"]
    print(f"\n--- {expid} {variant}: per-user EER at window_size={WINDOW_SIZES[window_idx]} (like paper Fig 8) ---")
    for ci, cname in enumerate(clf_names[:2]):  # OSVM, IsFrst only, skip fusion for readability
        # average over train_size and enrolment_rep, keep user axis
        vals = np.nanmean(arr[:, :, window_idx, :, ci], axis=(0, 1))
        print(f"  {cname}: " + ", ".join(f"u{ui}={v*100:.1f}%" for ui, v in enumerate(vals)))


if __name__ == "__main__":
    for variant in ["ALL", "post-FTA"]:
        summarize_exp1(variant)
        summarize_one_class("exp3", variant, train_label="enrol_beats")
        summarize_one_class("exp4", variant, train_label="enrol_sessions")
        per_user_breakdown("exp3", variant)
        per_user_breakdown("exp4", variant)

    print("\n\nPaper's reported headline numbers for comparison:")
    print("  Multi-class (exp1):        single-beat EER ~15%, <5% at window>=10, SVM best (<1% at window=20)")
    print("  One-class (exp3):          best ~4% EER at 20 enrolment samples (post-FTA, IsFrst)")
    print("  One-class cross-session (exp4): most configs >20% EER on average, high variance")