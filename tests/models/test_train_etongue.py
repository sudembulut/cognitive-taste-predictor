"""Tests for `train_etongue`'s own novel arithmetic: the summarising and the
comparison block. This is the file's only untested logic - everything else it
composes (the CNN head, the baseline forest, the GAF encoder, the metrics
function) is tested elsewhere.

These tests call `_summarise` and `_compare_methods` directly on hand-built
inputs. They never run cross-validation, load the real dataset, or touch
torch - the whole point is to check the arithmetic without paying for I/O.
"""

from __future__ import annotations

import math

import pytest

from ctp.models.train_etongue import _compare_methods, _summarise


def _fold(macro_f1: float) -> dict:
    """A minimal fold-result dict carrying only the field `_summarise` reads."""
    return {"macro_f1": macro_f1}


# ---------------------------------------------------------------------------
# _summarise
# ---------------------------------------------------------------------------


def test_summarise_computes_mean_std_min_max():
    scores = [0.9047619047619048, 0.9523809523809523, 1.0, 0.9523809523809523, 1.0]
    fold_results = [_fold(s) for s in scores]

    summary = _summarise(fold_results)

    assert summary["folds"] == fold_results
    assert summary["macro_f1_mean"] == pytest.approx(sum(scores) / len(scores))
    assert summary["macro_f1_min"] == pytest.approx(min(scores))
    assert summary["macro_f1_max"] == pytest.approx(max(scores))

    # Hand-computed population std (ddof=0, matching np.std's default).
    mean = sum(scores) / len(scores)
    expected_std = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
    assert summary["macro_f1_std"] == pytest.approx(expected_std)


def test_summarise_zero_spread_when_every_fold_ties():
    fold_results = [_fold(1.0) for _ in range(5)]

    summary = _summarise(fold_results)

    assert summary["macro_f1_mean"] == pytest.approx(1.0)
    assert summary["macro_f1_std"] == pytest.approx(0.0)
    assert summary["macro_f1_min"] == pytest.approx(1.0)
    assert summary["macro_f1_max"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# _compare_methods: RMS pooled spread
# ---------------------------------------------------------------------------


def test_compare_methods_pooled_std_is_rms_not_mean_of_sds():
    # The exact numbers from the review finding: CNN spread 0.041029827101977175,
    # baseline spread 0.0. Mean-of-SDs would give 0.020514913550988587 (half the
    # CNN spread); RMS gives the value below - about 0.029013, not 0.021.
    cnn = {"macro_f1_mean": 0.9504761904761903, "macro_f1_std": 0.041029827101977175}
    baseline = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}

    comparison = _compare_methods(cnn, baseline)

    expected_rms = math.sqrt((0.041029827101977175 ** 2 + 0.0 ** 2) / 2)
    assert comparison["pooled_fold_std"] == pytest.approx(expected_rms)
    assert comparison["pooled_fold_std"] == pytest.approx(0.029013, abs=1e-6)

    # Proof the fix actually changed the number: the old buggy mean-of-SDs
    # formula would have produced a materially different (smaller) value.
    old_mean_of_sds = (0.041029827101977175 + 0.0) / 2
    assert comparison["pooled_fold_std"] != pytest.approx(old_mean_of_sds)

    expected_gap = cnn["macro_f1_mean"] - baseline["macro_f1_mean"]
    assert comparison["gap_cnn_minus_baseline"] == pytest.approx(expected_gap)
    assert comparison["gap_in_pooled_std"] == pytest.approx(abs(expected_gap) / expected_rms)
    # ~1.71x, not the old buggy ~2.41x.
    assert comparison["gap_in_pooled_std"] == pytest.approx(1.71, abs=0.01)


def test_compare_methods_rms_with_two_nonzero_unequal_spreads():
    # A generic case (neither spread is zero, they're unequal) to check the RMS
    # formula itself, independent of the ceiling scenario above.
    cnn = {"macro_f1_mean": 0.80, "macro_f1_std": 0.06}
    baseline = {"macro_f1_mean": 0.70, "macro_f1_std": 0.02}

    comparison = _compare_methods(cnn, baseline)

    expected_rms = math.sqrt((0.06 ** 2 + 0.02 ** 2) / 2)
    assert comparison["pooled_fold_std"] == pytest.approx(expected_rms)
    # RMS must sit strictly between the two individual spreads' mean and the
    # larger of the two, never below the mean-of-SDs value and never above the
    # larger individual spread. Both bounds are checked against the function's own
    # returned value, not against locally recomputed arithmetic.
    assert comparison["pooled_fold_std"] > (0.06 + 0.02) / 2
    assert comparison["pooled_fold_std"] < max(0.06, 0.02)


# ---------------------------------------------------------------------------
# _compare_methods: zero-spread case (both methods tied, no variation at all)
# ---------------------------------------------------------------------------


def test_compare_methods_both_zero_spread_gives_none_ratio_not_error():
    cnn = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}
    baseline = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["pooled_fold_std"] == pytest.approx(0.0)
    assert comparison["gap_in_pooled_std"] is None
    assert comparison["distinguishable"] is False
    assert comparison["ceiling_effect_present"] is True


# ---------------------------------------------------------------------------
# _compare_methods: ceiling-detection flag
# ---------------------------------------------------------------------------


def test_ceiling_effect_present_fires_when_baseline_is_pinned_at_ceiling():
    cnn = {"macro_f1_mean": 0.95, "macro_f1_std": 0.04}
    baseline = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["ceiling_effect_present"] is True


def test_ceiling_effect_present_fires_when_cnn_is_pinned_at_ceiling():
    cnn = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}
    baseline = {"macro_f1_mean": 0.90, "macro_f1_std": 0.03}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["ceiling_effect_present"] is True


def test_ceiling_effect_present_does_not_fire_for_ordinary_scores():
    cnn = {"macro_f1_mean": 0.95, "macro_f1_std": 0.04}
    baseline = {"macro_f1_mean": 0.90, "macro_f1_std": 0.03}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["ceiling_effect_present"] is False


def test_ceiling_effect_present_does_not_fire_for_zero_spread_below_ceiling():
    # A method that is perfectly *consistent* but not at the maximum possible
    # score is not a ceiling artifact - zero spread away from 1.0 is not
    # automatically suspect the same way.
    cnn = {"macro_f1_mean": 0.95, "macro_f1_std": 0.04}
    baseline = {"macro_f1_mean": 0.80, "macro_f1_std": 0.0}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["ceiling_effect_present"] is False


# ---------------------------------------------------------------------------
# _compare_methods: sign of the gap and per-method spread reporting
# ---------------------------------------------------------------------------


def test_gap_sign_is_cnn_minus_baseline():
    cnn = {"macro_f1_mean": 0.95, "macro_f1_std": 0.04}
    baseline = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}

    comparison = _compare_methods(cnn, baseline)

    # CNN scored lower than baseline, so the gap must be negative.
    assert comparison["gap_cnn_minus_baseline"] < 0
    assert comparison["gap_cnn_minus_baseline"] == pytest.approx(-0.05)


def test_gap_sign_flips_when_cnn_beats_baseline():
    cnn = {"macro_f1_mean": 0.85, "macro_f1_std": 0.03}
    baseline = {"macro_f1_mean": 0.70, "macro_f1_std": 0.02}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["gap_cnn_minus_baseline"] > 0
    assert comparison["gap_cnn_minus_baseline"] == pytest.approx(0.15)


def test_fold_std_by_method_reports_each_methods_own_spread_unpooled():
    cnn = {"macro_f1_mean": 0.9504761904761903, "macro_f1_std": 0.041029827101977175}
    baseline = {"macro_f1_mean": 1.0, "macro_f1_std": 0.0}

    comparison = _compare_methods(cnn, baseline)

    assert comparison["fold_std_by_method"] == {
        "gaf_cnn": cnn["macro_f1_std"],
        "summary_rf": baseline["macro_f1_std"],
    }


def test_distinguishable_requires_gap_to_exceed_pooled_std():
    # Gap smaller than pooled std -> not distinguishable.
    cnn = {"macro_f1_mean": 0.81, "macro_f1_std": 0.05}
    baseline = {"macro_f1_mean": 0.80, "macro_f1_std": 0.05}
    comparison = _compare_methods(cnn, baseline)
    assert comparison["distinguishable"] is False

    # Gap larger than pooled std -> distinguishable.
    cnn = {"macro_f1_mean": 0.95, "macro_f1_std": 0.01}
    baseline = {"macro_f1_mean": 0.70, "macro_f1_std": 0.01}
    comparison = _compare_methods(cnn, baseline)
    assert comparison["distinguishable"] is True
