"""Paths and fixed settings. Everything stays inside the project folder."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The Kaggle CSV is not committed (68 MB). Put it at data/legal_text_classification.csv or set LEGALCLF_CSV.
DATA_CSV = Path(os.environ.get("LEGALCLF_CSV", ROOT / "data" / "legal_text_classification.csv"))
SPLITS_CSV = ROOT / "data" / "splits.csv"  # committed: case_id -> train / val / test
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

SEED = 42
# A linked group bigger than this share of all rows always goes to train (one group holds ~11% of the data and would
# otherwise swallow most of a test fold).
BIG_GROUP_FRAC = 0.02
N_FOLDS = 7  # test = 1 of 7 folds of the remaining rows; val = 1 of 6 folds of what is left after that
