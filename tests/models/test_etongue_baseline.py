import numpy as np
import pytest
from sklearn.model_selection import cross_val_score

from ctp.data.chemsense import CHANNELS
from ctp.models import etongue_baseline as baseline


def test_summary_features_produce_five_numbers_per_channel():
    X = np.random.default_rng(0).normal(size=(4, 80, 15))

    features, names = baseline.summary_features(X)

    assert features.shape == (4, len(CHANNELS) * len(baseline.BASELINE_STATISTICS))
    assert features.shape[1] == 75
    assert len(names) == 75
    assert len(set(names)) == 75


def test_feature_names_pair_every_channel_with_every_statistic():
    _, names = baseline.summary_features(np.zeros((1, 80, 15)))

    assert names[0] == f"{CHANNELS[0]}_mean"
    for channel in CHANNELS:
        for statistic in baseline.BASELINE_STATISTICS:
            assert f"{channel}_{statistic}" in names


def test_statistics_are_computed_over_time_not_across_channels():
    # Channel k is the constant k, so each channel's mean is k, its std 0, its
    # slope 0. Computing across channels instead would give every channel the
    # same mean of 7.0 and a non-zero spread.
    X = np.tile(np.arange(15, dtype=float), (1, 80, 1))

    features, names = baseline.summary_features(X)
    lookup = dict(zip(names, features[0]))

    assert lookup[f"{CHANNELS[3]}_mean"] == pytest.approx(3.0)
    assert lookup[f"{CHANNELS[3]}_std"] == pytest.approx(0.0)
    assert lookup[f"{CHANNELS[3]}_slope"] == pytest.approx(0.0, abs=1e-9)


def test_slope_recovers_a_known_linear_trend():
    # A channel rising by exactly 2 per timestep must report slope 2.
    ramp = np.arange(80, dtype=float) * 2.0
    X = np.zeros((1, 80, 15))
    X[0, :, 0] = ramp
    X[0, :, 1:] = np.random.default_rng(1).normal(size=(80, 14))

    features, names = baseline.summary_features(X)
    lookup = dict(zip(names, features[0]))

    assert lookup[f"{CHANNELS[0]}_slope"] == pytest.approx(2.0)
    assert lookup[f"{CHANNELS[0]}_min"] == pytest.approx(0.0)
    assert lookup[f"{CHANNELS[0]}_max"] == pytest.approx(158.0)


def test_features_are_deterministic():
    X = np.random.default_rng(2).normal(size=(3, 80, 15))

    assert np.array_equal(baseline.summary_features(X)[0], baseline.summary_features(X)[0])


def test_baseline_is_seeded_and_learns_a_separable_problem():
    # A 500-tree forest fits its own training set almost tautologically, so scoring
    # on held-out folds (cross_val_score) is the real test of "learns a separable
    # problem" -- training-set accuracy alone would pass even for a model that
    # generalises badly.
    rng = np.random.default_rng(3)
    X = np.concatenate([rng.normal(0.0, 0.1, size=(10, 80, 15)),
                        rng.normal(5.0, 0.1, size=(10, 80, 15))])
    y = np.array(["a"] * 10 + ["b"] * 10)
    features, _ = baseline.summary_features(X)

    model = baseline.build_baseline()
    assert model.random_state == 42

    scores = cross_val_score(model, features, y, cv=5)
    assert scores.mean() == pytest.approx(1.0)
