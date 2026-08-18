import json

import numpy as np
import pytest

from ctp.evaluation import metrics


def test_perfect_prediction_scores_one():
    y = ["bitter", "sweet", "umami", "bitter"]
    out = metrics.classification_metrics(y, y, labels=["bitter", "sweet", "umami"])

    assert out["macro_f1"] == pytest.approx(1.0)
    assert out["balanced_accuracy"] == pytest.approx(1.0)


def test_macro_f1_matches_a_hand_computed_value():
    # Two classes, hand-worked:
    #   bitter: TP=2, FP=1, FN=0 -> P=2/3, R=1,   F1=0.8
    #   sweet : TP=1, FP=0, FN=1 -> P=1,   R=0.5, F1=2/3
    #   macro F1 = (0.8 + 0.6667) / 2 = 0.7333
    y_true = ["bitter", "bitter", "sweet", "sweet"]
    y_pred = ["bitter", "bitter", "bitter", "sweet"]

    out = metrics.classification_metrics(y_true, y_pred, labels=["bitter", "sweet"])

    assert out["macro_f1"] == pytest.approx(0.7333, abs=1e-4)
    assert out["per_class_f1"]["bitter"] == pytest.approx(0.8)
    assert out["per_class_f1"]["sweet"] == pytest.approx(2 / 3)


def test_a_class_absent_from_the_truth_reports_none_not_zero():
    # Reporting 0.0 for a class with no test samples would look like a model
    # failure rather than an absence of evidence.
    y_true = ["bitter", "bitter", "sweet"]
    y_pred = ["bitter", "bitter", "sweet"]

    out = metrics.classification_metrics(y_true, y_pred, labels=["bitter", "sweet", "sour"])

    assert out["per_class_f1"]["sour"] is None
    assert out["per_class_support"]["sour"] == 0


def test_roc_auc_is_none_when_probabilities_are_not_supplied():
    y = ["bitter", "sweet"]
    out = metrics.classification_metrics(y, y, labels=["bitter", "sweet"])

    assert out["macro_roc_auc_ovr"] is None


def test_roc_auc_is_computed_when_probabilities_are_supplied():
    y_true = ["bitter", "bitter", "sweet", "sweet"]
    y_pred = ["bitter", "bitter", "sweet", "sweet"]
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])

    out = metrics.classification_metrics(y_true, y_pred, y_proba=proba, labels=["bitter", "sweet"])

    assert out["macro_roc_auc_ovr"] == pytest.approx(1.0)


def test_confusion_matrix_is_json_serialisable():
    y_true = ["bitter", "sweet"]
    y_pred = ["bitter", "bitter"]

    out = metrics.classification_metrics(y_true, y_pred, labels=["bitter", "sweet"])

    assert json.loads(json.dumps(out["confusion_matrix"])) == out["confusion_matrix"]


def test_save_metrics_writes_readable_json(tmp_path):
    payload = {"macro_f1": 0.5}
    path = metrics.save_metrics("demo", payload, results_dir=tmp_path)

    assert path == tmp_path / "demo.json"
    assert json.loads(path.read_text())["macro_f1"] == 0.5
