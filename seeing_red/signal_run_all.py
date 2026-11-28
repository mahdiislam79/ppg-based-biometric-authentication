import argparse
import sys
from subprocess import call

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-r', '--force_redo', action="store_true",)
    parser.add_argument('-f', '--features_onwards', action="store_true", )
    parser.add_argument('-o', '--offset', action="store", type=int, default=0)
    # UPGRADE (v2): this flag previously didn't exist at all -- signal_run_all.py
    # called every stage with no -p argument, silently falling back to each
    # script's own individual default. That was harmless in v1 (there was only
    # one params.yaml), but in v2 it meant running this orchestrator would
    # silently skip every config-gated upgrade (CHROM signal source, adaptive
    # max_bpm toggle, corrected classifier hyperparameters) unless you ran each
    # stage manually with -p params_v2.yaml yourself.
    parser.add_argument('-p', '--params', action='store', default='params_v2.yaml')

    args = parser.parse_args()

    scripts_offset = args.offset

    if args.features_onwards:
        scripts_offset = 5

    scripts = [
        "signal_extractor.py",  # video to signal
        "signal_preprocessor.py",  # preprocess signal
        "signal_beat_separation.py",  # separate beats
        "signal_fiducial_points_detection.py",  # find fiducial points
        "fta_average_beat.py",  # find average beat (needed for failure to acquire)
        "signal_beat_fta.py",  # filter bad beats
        "feature_extractor.py",  # extract features
        "feature_selection1.py",  # feature selection one
        "feature_selection2.py",  # feature selection two
        "classify.py"  # run experiments
    ][scripts_offset:]

    for s in scripts:
        # Use sys.executable (the interpreter currently running this script) instead of
        # the bare string "python3". Hardcoding "python3" re-resolves it via PATH for
        # every subprocess, which silently picks up a *different* Python installation
        # than the one you intended whenever multiple Pythons are on PATH (e.g. Homebrew
        # vs. a conda env) -- causing "ModuleNotFoundError" even though pip install
        # succeeded in the "right" environment.
        #
        # fta_average_beat.py doesn't take a -p/--params flag (it has no
        # per-experiment params to read), so it's excluded from the forwarded
        # -p below to avoid an "unrecognized argument" error.
        cmd = [sys.executable, s] + (["-r"] if args.force_redo else [])
        if s != "fta_average_beat.py":
            cmd += ["-p", args.params]
        print("###### %s ######" % " ".join(cmd))
        call(cmd)


