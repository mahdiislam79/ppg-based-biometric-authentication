"""Single source of truth for data locations (replaces the hard-coded Mac paths).

SR_DATA    : root holding extracted/, preprocessed/, beats/, ... for ONE pipeline variant
SR_RESULTS : where classify.py writes exp1/exp3/exp4 (one folder per seed)
"""
import os

DATA = os.environ.get("SR_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_sr"))
RESULTS = os.environ.get("SR_RESULTS", os.path.join(DATA, "results"))
