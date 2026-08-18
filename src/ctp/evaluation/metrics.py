"""The single metric function every model in this project reports through.

Accuracy is included for completeness but is never the headline: with roughly half
the dataset labelled bitter, a model that answers "bitter" to everything scores
close to 0.5 accuracy while being useless. Macro-F1 weights every class equally and
is the number to compare.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from ctp.config import RESULTS_DIR, TASTE_CLASSES


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
) -> dict:
    """Compute the project's standard metric set.

    `y_proba` columns must be ordered to match `labels`.
    """
    labels = list(labels) if labels is not None else list(TASTE_CLASSES)
    y_true = list(y_true)
    y_pred = list(y_pred)

    support = {label: int(sum(1 for value in y_true if value == label)) for label in labels}

    present = [label for label in labels if support[label] > 0]
    per_class_raw = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    per_class = {label: float(score) for label, score in zip(present, per_class_raw)}

    # A class with no samples in y_true has an undefined F1. Reporting None rather
    # than 0.0 keeps "we could not measure this" distinct from "the model failed".
    per_class_f1: dict[str, float | None] = {
        label: per_class.get(label) if support[label] > 0 else None for label in labels
    }

    macro_roc_auc: float | None = None
    if y_proba is not None and len(present) > 1:
        proba = np.asarray(y_proba, dtype=float)
        present_idx = [labels.index(label) for label in present]
        restricted = proba[:, present_idx]
        row_sums = restricted.sum(axis=1, keepdims=True)
        restricted = np.divide(
            restricted, row_sums, out=np.zeros_like(restricted), where=row_sums > 0
        )
        if len(present) == 2:
            # scikit-learn's roc_auc_score infers a "binary" y_true type whenever
            # exactly two classes are present, and in that case it always expects a
            # 1D score array (probability of one designated positive class), never
            # the 2-column matrix multi_class="ovr" implies. Passing a 2-column
            # matrix here raises, even with multi_class="ovr" set explicitly.
            # Compute it ourselves: use the second class in `present` order as the
            # positive class. This is well-defined and, for perfectly separated
            # classes, AUC is 1.0 regardless of which class is called positive.
            y_true_binary = [1 if value == present[1] else 0 for value in y_true]
            macro_roc_auc = float(roc_auc_score(y_true_binary, restricted[:, 1]))
        else:
            macro_roc_auc = float(
                roc_auc_score(
                    y_true, restricted, labels=present, multi_class="ovr", average="macro"
                )
            )

    return {
        "labels": labels,
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": per_class_f1,
        "per_class_support": support,
        "macro_roc_auc_ovr": macro_roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_metrics(name: str, payload: dict, results_dir: Path = RESULTS_DIR) -> Path:
    """Write a metrics payload to results/<name>.json."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path
