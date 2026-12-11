# -*- coding: utf-8 -*-
"""Central paths (overridable by environment variables, used by run_all.py --quick)."""
import os

BENCH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RESULTS = os.environ.get("HHC_RESULTS", os.path.join(BENCH, "results"))
RAW = os.environ.get("HHC_RAW_DIR", os.path.join(RESULTS, "raw"))
TUNE = os.environ.get("HHC_TUNE_DIR", os.path.join(RESULTS, "tuning_l16"))
MANUSCRIPT = os.environ.get("HHC_MANUSCRIPT", os.path.normpath(os.path.join(BENCH, "..", "Manuscript")))
TABLES = os.path.join(MANUSCRIPT, "tables")
FIGURES = os.path.join(MANUSCRIPT, "figures")


def results(*parts):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, *parts)
