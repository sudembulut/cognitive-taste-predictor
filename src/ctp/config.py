"""Project-wide paths, constants, and seeding.

Every module imports its paths and its seed from here. Nothing else defines them.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
FEATURES_DIR = PROCESSED_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42

# ChemTastesDB "Class taste" values mapped to our labels.
# A value absent from this map is deliberately out of scope:
#   Saltiness      - only 12 molecules, and they are salts that desalting reduces
#                    to bare ions, so structure-based prediction is meaningless.
#   Non-sweetness  - a negative definition, not a taste.
#   Multitaste     - more than one label per molecule; this is a single-label task.
#   Miscellaneous  - unlabeled residue.
CLASS_TASTE_MAP: dict[str, str] = {
    "Bitterness": "bitter",
    "Sourness": "sour",
    "Sweetness": "sweet",
    "Tastelessness": "tasteless",
    "Umaminess": "umami",
}

# Canonical label order. Index in this list IS the integer label everywhere in the
# project, so it must stay alphabetical and must never be reordered.
TASTE_CLASSES: list[str] = sorted(set(CLASS_TASTE_MAP.values()))

# Out-of-scope values kept only so EDA can report what was excluded and why.
EXCLUDED_CLASS_TASTES: tuple[str, ...] = (
    "Saltiness",
    "Non-sweetness",
    "Multitaste",
    "Miscellaneous",
)


def set_seed(seed: int = SEED) -> None:
    """Seed every source of randomness this project uses."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    """Create the data and output directories if they do not exist."""
    for directory in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
