"""Tests for `_fit_and_score`'s highest-risk logic: the encode/decode round trip
and the probability-column reindexing that makes column j mean TASTE_CLASSES[j].

These are synthetic-data tests only. They pass matrices/ids/labels/splits directly
to `_fit_and_score` and must not touch `data/processed/`.
"""

from __future__ import annotations

import numpy as np
import pytest

from ctp.config import SEED, TASTE_CLASSES
from ctp.evaluation.metrics import classification_metrics
from ctp.models import classic, train_classic


def _bit_features(rng, class_code, n_samples, n_features=8, marker_prob=0.85, noise_prob=0.3):
    """A small binary feature matrix that correlates imperfectly with `class_code`.

    Every feature is an independent noisy bit; one column (chosen by class code)
    is biased toward 1 for this class but is not deterministic, so classes overlap
    and separation stays imperfect rather than trivial.
    """
    X = (rng.random((n_samples, n_features)) < noise_prob).astype(np.uint8)
    marker_col = class_code % n_features
    X[:, marker_col] = (rng.random(n_samples) < marker_prob).astype(np.uint8)
    return X


def _build_dataset(rng, counts: dict, train_frac: float = 0.7, id_prefix: str = "m", **bit_kwargs):
    """Build a synthetic (X, ids, y, split) dataset from {class_code: n_samples}.

    `id_prefix` keeps ids distinct across separate calls that will later be
    concatenated (e.g. one call per fold), so molecule ids never collide.
    """
    ids, X_rows, y_codes = [], [], []
    split = {"train": [], "test": []}
    counter = 0
    for code, n in counts.items():
        X = _bit_features(rng, code, n, **bit_kwargs)
        n_train = int(round(n * train_frac))
        for i, row in enumerate(X):
            mol_id = f"{id_prefix}{counter}"
            counter += 1
            ids.append(mol_id)
            X_rows.append(row)
            y_codes.append(code)
            (split["train"] if i < n_train else split["test"]).append(mol_id)
    return np.array(X_rows), ids, np.array(y_codes, dtype=int), split


def _spy_on_classification_metrics(monkeypatch, captured: dict):
    """Replace train_classic's bound `classification_metrics` with one that also
    records its arguments, so the array actually passed to it can be inspected.
    """
    original = train_classic.classification_metrics

    def spy(y_true, y_pred, y_proba=None, labels=None):
        captured["y_true"] = y_true
        captured["y_pred"] = y_pred
        captured["y_proba"] = y_proba
        captured["labels"] = labels
        return original(y_true, y_pred, y_proba=y_proba, labels=labels)

    monkeypatch.setattr(train_classic, "classification_metrics", spy)


# ---------------------------------------------------------------------------
# 1. Encode/decode round trip
# ---------------------------------------------------------------------------


def test_encode_decode_round_trip_uses_canonical_codes():
    names = list(TASTE_CLASSES)

    codes = classic.encode_labels(names)

    # Not merely self-consistent: the code for each name must be its actual
    # index in TASTE_CLASSES, the canonical order used everywhere else.
    assert list(codes) == list(range(len(TASTE_CLASSES)))
    assert list(classic.decode_labels(codes)) == names

    for index, name in enumerate(TASTE_CLASSES):
        assert classic.encode_labels([name])[0] == index
        assert classic.decode_labels([index])[0] == name


# ---------------------------------------------------------------------------
# 2. Probability columns land in canonical order
# ---------------------------------------------------------------------------


def test_probability_columns_are_in_canonical_order():
    rng = np.random.default_rng(11)

    # Non-contiguous, asymmetric class subset: sour, sweet, umami (codes 1, 2, 4 -
    # skipping 3). A perfectly separated, symmetric case would hide a column
    # swap; this one would not.
    sour, sweet, umami = (TASTE_CLASSES.index(name) for name in ("sour", "sweet", "umami"))
    counts = {sour: 60, sweet: 25, umami: 15}

    X_all, ids, y_all, split = _build_dataset(rng, counts)

    result = train_classic._fit_and_score("logreg", "morgan", X_all, ids, y_all, split)

    # Independently recompute the expected AUC: fit the same pipeline ourselves
    # and place predict_proba's columns by the estimator's actual class codes,
    # rather than trusting _fit_and_score's own reindexing.
    index_of = {mol_id: i for i, mol_id in enumerate(ids)}
    train_pos = [index_of[i] for i in split["train"]]
    test_pos = [index_of[i] for i in split["test"]]
    X_train, y_train = X_all[train_pos], y_all[train_pos]
    X_test, y_test = X_all[test_pos], y_all[test_pos]

    pipeline = classic.build_pipeline("logreg", "morgan", seed=SEED)
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)
    classes_ = pipeline.named_steps["model"].classes_

    correct = np.zeros((len(X_test), len(TASTE_CLASSES)))
    for j, code in enumerate(classes_):
        correct[:, code] = proba[:, j]
    y_pred = classic.decode_labels(pipeline.predict(X_test))
    expected = classification_metrics(
        classic.decode_labels(y_test), y_pred, y_proba=correct, labels=TASTE_CLASSES
    )

    assert result["macro_roc_auc_ovr"] == pytest.approx(expected["macro_roc_auc_ovr"])

    # A naive positional placement (ignoring the actual class codes, just
    # dropping predict_proba's columns into slots 0..k-1) must give a different
    # number here - proof that this scenario is sensitive to column placement,
    # i.e. that the assertion above is not vacuous.
    wrong = np.zeros((len(X_test), len(TASTE_CLASSES)))
    for j in range(len(classes_)):
        wrong[:, j] = proba[:, j]
    wrong_metrics = classification_metrics(
        classic.decode_labels(y_test), y_pred, y_proba=wrong, labels=TASTE_CLASSES
    )
    assert wrong_metrics["macro_roc_auc_ovr"] != pytest.approx(result["macro_roc_auc_ovr"])


# ---------------------------------------------------------------------------
# 3. A training fold missing some classes still produces correctly-positioned
#    columns.
# ---------------------------------------------------------------------------


def test_training_fold_missing_classes_still_places_columns_correctly(monkeypatch):
    rng = np.random.default_rng(7)

    bitter, sour, sweet, tasteless, umami = (
        TASTE_CLASSES.index(name) for name in ("bitter", "sour", "sweet", "tasteless", "umami")
    )

    # Training fold only ever sees bitter, sweet, umami - sour and tasteless are
    # entirely absent from train. rf (not xgb) is used deliberately: xgboost's
    # sklearn API requires a contiguous 0..k-1 range of encoded labels in the
    # training fold and would raise rather than run here.
    train_counts = {bitter: 20, sweet: 15, umami: 10}
    X_train_all, train_ids, y_train_all, train_split = _build_dataset(
        rng, train_counts, train_frac=1.0, id_prefix="tr"
    )

    # Test fold covers all five classes, including the two absent from training.
    test_counts = {bitter: 4, sour: 4, sweet: 4, tasteless: 4, umami: 4}
    X_test_all, test_ids, y_test_all, _ = _build_dataset(
        rng, test_counts, train_frac=0.0, id_prefix="te"
    )

    ids = train_ids + test_ids
    X_all = np.vstack([X_train_all, X_test_all])
    y_all = np.concatenate([y_train_all, y_test_all])
    split = {"train": train_split["train"], "test": test_ids}

    captured: dict = {}
    _spy_on_classification_metrics(monkeypatch, captured)

    train_classic._fit_and_score("rf", "morgan", X_all, ids, y_all, split)

    proba = captured["y_proba"]
    labels = captured["labels"]
    assert labels == list(TASTE_CLASSES)

    absent = {"sour", "tasteless"}
    for name in TASTE_CLASSES:
        j = labels.index(name)
        if name in absent:
            assert np.allclose(proba[:, j], 0.0)
        else:
            assert proba[:, j].sum() > 0

    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# 4. The XGBoost sample-weight path fires.
# ---------------------------------------------------------------------------


def test_xgb_sample_weight_path_fires(monkeypatch):
    rng = np.random.default_rng(5)

    # bitter (0) and sour (1): contiguous codes, since xgboost's sklearn API
    # requires the encoded labels in y to form a contiguous 0..k-1 range.
    bitter, sour = (TASTE_CLASSES.index(name) for name in ("bitter", "sour"))
    # Strongly imbalanced: an unweighted fit has every incentive to just answer
    # "bitter" on ambiguous points; a class-weighted fit does not.
    counts = {bitter: 200, sour: 20}

    X_all, ids, y_all, split = _build_dataset(
        rng, counts, train_frac=0.8, marker_prob=0.75, noise_prob=0.35
    )

    captured_preds: list[np.ndarray] = []
    original = train_classic.classification_metrics

    def spy(y_true, y_pred, y_proba=None, labels=None):
        captured_preds.append(np.asarray(y_pred))
        return original(y_true, y_pred, y_proba=y_proba, labels=labels)

    monkeypatch.setattr(train_classic, "classification_metrics", spy)

    train_classic._fit_and_score(
        "xgb", "morgan", X_all, ids, y_all, split, resampling="class_weight"
    )
    train_classic._fit_and_score("xgb", "morgan", X_all, ids, y_all, split, resampling="none")

    weighted_pred, unweighted_pred = captured_preds
    assert not np.array_equal(weighted_pred, unweighted_pred)
