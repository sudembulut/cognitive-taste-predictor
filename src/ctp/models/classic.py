"""Pipeline builders for the classical baselines.

Preprocessing lives inside the pipeline rather than being applied to the whole
dataset beforehand. That is not a style preference: an imputer fitted on all rows
learns the median of the test set, and SMOTE applied before splitting places
synthetic relatives of test molecules into training. Both leak, both inflate
scores, and both are invisible in the final numbers. Putting them in the pipeline
makes the mistake structurally impossible.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ctp.config import FEATURES_DIR, SEED, TASTE_CLASSES

MODELS = ("logreg", "rf", "xgb")
FEATURE_KINDS = ("morgan", "maccs", "mordred")
RESAMPLING = ("class_weight", "smote", "none")

# Bit vectors are complete and already on a 0/1 scale; descriptors are neither.
DENSE_NUMERIC_FEATURES = {"mordred"}

FEATURE_FILES = {
    "morgan": FEATURES_DIR / "morgan_1024.npy",
    "maccs": FEATURES_DIR / "maccs.npy",
    "mordred": FEATURES_DIR / "mordred.parquet",
}


def _make_model(model: str, seed: int, use_class_weight: bool):
    if model == "logreg":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced" if use_class_weight else None,
            random_state=seed,
        )
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            n_jobs=-1,
            class_weight="balanced" if use_class_weight else None,
            random_state=seed,
        )
    if model == "xgb":
        # XGBoost has no class_weight parameter; imbalance is handled by sample
        # weights at fit time in train_classic.py, or by SMOTE in the pipeline.
        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"unknown model: {model!r}")


def build_pipeline(
    model: str,
    feature_kind: str,
    seed: int = SEED,
    resampling: str = "class_weight",
) -> Pipeline:
    """Assemble the preprocessing and estimator steps for one experiment."""
    if model not in MODELS:
        raise ValueError(f"unknown model: {model!r}")
    if feature_kind not in FEATURE_KINDS:
        raise ValueError(f"unknown feature kind: {feature_kind!r}")
    if resampling not in RESAMPLING:
        raise ValueError(f"unknown resampling: {resampling!r}")

    steps: list[tuple[str, object]] = []

    if feature_kind in DENSE_NUMERIC_FEATURES:
        steps.append(("impute", SimpleImputer(strategy="median")))
        if model == "logreg":
            steps.append(("scale", StandardScaler()))

    if resampling == "smote":
        # k_neighbors must stay below the smallest class size; sour has ~26 training
        # molecules, so the default of 5 is safe but is set explicitly to document it.
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=5)))

    steps.append(("model", _make_model(model, seed, use_class_weight=(resampling == "class_weight"))))
    return Pipeline(steps)


def load_features(kind: str) -> tuple[np.ndarray, list[str]]:
    """Load a feature matrix and the molecule ids its rows correspond to."""
    if kind not in FEATURE_KINDS:
        raise ValueError(f"unknown feature kind: {kind!r}")

    path = FEATURE_FILES[kind]
    if path.suffix == ".npy":
        matrix = np.load(path)
    else:
        matrix = pd.read_parquet(path).to_numpy(dtype=float)

    ids = json.loads((FEATURES_DIR / "feature_index.json").read_text())
    if len(ids) != matrix.shape[0]:
        raise ValueError(
            f"feature matrix for {kind!r} has {matrix.shape[0]} rows "
            f"but the index lists {len(ids)} ids"
        )
    return matrix, ids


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
