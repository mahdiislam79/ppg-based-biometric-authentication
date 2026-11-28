"""Run the Seeing Red pipeline for several variants x seeds, starting from your extracted/ folder.

Usage (from the repo root):
    python scripts/run_seeing_red.py --extracted /path/to/extracted --workdir runs_sr \
        --variants core --seeds 1 2 3

    --variants core        -> v1, v2, v2_strict                      (do this first)
    --variants ablation    -> v1 + each single v2 change               (1 seed is fine)
    --variants all         -> both
    --variants v1,v2       -> explicit list

Re-running the same command resumes: finished stages and seeds are skipped
(delete <workdir>/<variant>/_done_* markers to force a stage to re-run).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = os.path.join(ROOT, "seeing_red")

ON = dict(SR_SAVGOL="1", SR_LPF_ZEROPHASE="1", SR_FTA_REF="per_user", SR_STRICT_SCALER="0")
OFF = dict(SR_SAVGOL="0", SR_LPF_ZEROPHASE="0", SR_FTA_REF="global", SR_STRICT_SCALER="0")

# yaml edits relative to params_v2.yaml
YAML_V1 = dict(adaptive=False, chrom=False, clf_v2=False)
YAML_V2 = dict(adaptive=True, chrom=True, clf_v2=True)

# name: (env, yaml, reuse_features_from)
VARIANTS = {
    "v1":               (OFF, YAML_V1, None),
    "v2":               (ON, YAML_V2, None),
    "v2_strict":        ({**ON, "SR_STRICT_SCALER": "1"}, YAML_V2, "v2"),
    "v1+savgol":        ({**OFF, "SR_SAVGOL": "1"}, YAML_V1, None),
    "v1+zerophase_lpf": ({**OFF, "SR_LPF_ZEROPHASE": "1"}, YAML_V1, None),
    "v1+adaptive_bpm":  (OFF, {**YAML_V1, "adaptive": True}, None),
    "v1+chrom":         (OFF, {**YAML_V1, "chrom": True}, None),
    "v1+peruser_fta":   ({**OFF, "SR_FTA_REF": "per_user"}, YAML_V1, None),
    "v1+clf_params":    (OFF, {**YAML_V1, "clf_v2": True}, "v1"),
}
GROUPS = {
    "core": ["v1", "v2", "v2_strict"],
    "ablation": ["v1+savgol", "v1+zerophase_lpf", "v1+adaptive_bpm", "v1+chrom",
                 "v1+peruser_fta", "v1+clf_params"],
}
GROUPS["all"] = GROUPS["core"] + GROUPS["ablation"]


def make_yaml(spec, path, has_chrom):
    p = yaml.safe_load(open(os.path.join(SR, "params_v2.yaml")))
    for block in ("beat_detection", "beat_separation"):
        for b in p[block]:
            b["params"]["adaptive_max_bpm"] = bool(spec["adaptive"])
    use_chrom = spec["chrom"] and has_chrom
    src = "chrom_mean" if use_chrom else "luma_mean"
    p["beat_separation"][0]["params"]["processed_column_name"] = src + ">roll_avg>sub>lpf>cut_start"
    p["preprocessor"]["sources"] = ["luma_mean", "chrom_mean"] if use_chrom else ["luma_mean"]
    c = p["classification"]["classifiers"]
    if spec["clf_v2"]:
        c[0]["params"]["nu"] = 0.1
        c[1]["params"].update(contamination=0.1, n_estimators=100, random_state=42)
    else:
        c[0]["params"]["nu"] = 0.5
        c[1]["params"].update(contamination=0.5, n_estimators=50, random_state=42)
    yaml.safe_dump(p, open(path, "w"), sort_keys=False)


def detect_chrom(extracted):
    for user in sorted(os.listdir(extracted)):
        d = os.path.join(extracted, user)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".csv"):
                    cols = pd.read_csv(os.path.join(d, f), nrows=2).columns
                    print(f"[info] extracted columns (from {user}/{f}): {list(cols)}")
                    return "chrom_mean" in cols
    raise SystemExit(f"No <user>/<session>.csv files found under {extracted}")


def run(cmd, env, log):
    t = time.time()
    with open(log, "a") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=SR, env=env, stdout=fh, stderr=subprocess.STDOUT)
    print(f"    {' '.join(cmd[1:3])}  ->  rc={r.returncode}  ({(time.time()-t)/60:.1f} min)")
    if r.returncode != 0:
        raise RuntimeError(f"stage failed, see {log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", required=True, help="your extracted/ folder (<user>/<session>.csv)")
    ap.add_argument("--workdir", default=os.path.join(ROOT, "runs_sr"))
    ap.add_argument("--variants", default="core")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n_enrol", type=int, default=10, help="enrolment repetitions inside classify.py")
    a = ap.parse_args()

    extracted = os.path.abspath(a.extracted)
    has_chrom = detect_chrom(extracted)
    names = GROUPS.get(a.variants, a.variants.split(","))
    if not has_chrom:
        print("[warn] extracted/ has no chrom_mean column (it was made by v1's extractor). "
              "CHROM needs the videos, so 'v1+chrom' is skipped and v2 runs with luma_mean. "
              "Say so when you report v2.")
        names = [n for n in names if n != "v1+chrom"]
    os.makedirs(a.workdir, exist_ok=True)
    json.dump({"has_chrom": has_chrom, "variants": names, "seeds": a.seeds, "n_enrol": a.n_enrol},
              open(os.path.join(a.workdir, "run_config.json"), "w"), indent=2)

    # variants that reuse another variant's features need that variant to exist
    for n in list(names):
        src = VARIANTS[n][2]
        if src and src not in names and not os.path.exists(os.path.join(a.workdir, src, "_done_fsel2")):
            print(f"[info] adding '{src}' (its features are reused by '{n}')")
            names.append(src)
    # run feature-producing variants before the ones that reuse their features
    names = sorted(names, key=lambda n: VARIANTS[n][2] is not None)
    for name in names:
        env_over, yspec, reuse = VARIANTS[name]
        vdir = os.path.abspath(os.path.join(a.workdir, name))
        os.makedirs(vdir, exist_ok=True)
        cfg = os.path.join(vdir, "params.yaml")
        make_yaml(yspec, cfg, has_chrom)
        log = os.path.join(vdir, "pipeline.log")
        data_dir = os.path.abspath(os.path.join(a.workdir, reuse)) if reuse else vdir
        env = {**os.environ, **env_over, "SR_DATA": data_dir, "PYTHONUNBUFFERED": "1",
               "MPLBACKEND": "Agg"}
        print(f"=== {name}  env={env_over}  features_from={reuse or name}")
        py = sys.executable
        stages = [
            ("preprocess", [py, "signal_preprocessor.py", "-p", cfg, "-d", extracted + os.sep]),
            ("beats", [py, "signal_beat_separation.py", "-p", cfg]),
            ("fiducials", [py, "signal_fiducial_points_detection.py", "-p", cfg]),
            ("avgbeat", [py, "fta_average_beat.py"]),
            ("fta", [py, "signal_beat_fta.py", "-p", cfg]),
            ("features", [py, "feature_extractor.py", "-p", cfg]),
            ("fsel1", [py, "feature_selection1.py", "-p", cfg]),
            ("fsel2", [py, "feature_selection2.py", "-p", cfg]),
        ]
        if reuse is None:
            for sname, cmd in stages:
                marker = os.path.join(vdir, f"_done_{sname}")
                if os.path.exists(marker):
                    continue
                run(cmd, env, log)
                open(marker, "w").close()
        for seed in a.seeds:
            rdir = os.path.join(vdir, "results", f"seed_{seed}")
            marker = os.path.join(rdir, "_done")
            if os.path.exists(marker):
                continue
            shutil.rmtree(rdir, ignore_errors=True)
            os.makedirs(rdir)
            run([py, "classify.py", "-p", cfg, "-seed", str(seed), "-ne", str(a.n_enrol)],
                {**env, "SR_RESULTS": rdir}, log)
            open(marker, "w").close()
    print("\nDone. Now run:  python scripts/summarize_seeing_red.py --workdir", a.workdir)


if __name__ == "__main__":
    main()
