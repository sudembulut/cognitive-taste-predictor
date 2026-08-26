"""Project-wide paths, constants, and seeding.

Every module imports its paths and its seed from here. Nothing else defines them.
This module also owns the canonical label-encoding convention: `TASTE_CLASSES`
fixes the taste-name-to-integer-code order, and `encode_labels`/`decode_labels`
are the single place that convert between the two.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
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


def encode_labels(labels: Sequence[str]) -> np.ndarray:
    """Map taste names to their canonical integer codes.

    XGBoost rejects string targets outright, and mixing string labels for some
    estimators with integer labels for others would mean two different code paths
    for reading back probabilities. Everything is encoded once, here.
    """
    code_of = {name: index for index, name in enumerate(TASTE_CLASSES)}
    return np.array([code_of[label] for label in labels], dtype=int)


def decode_labels(codes: Sequence[int]) -> np.ndarray:
    """Inverse of `encode_labels`."""
    return np.array([TASTE_CLASSES[int(code)] for code in codes])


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


def ensure_dirs() -> None:
    """Create the data and output directories if they do not exist."""
    for directory in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
