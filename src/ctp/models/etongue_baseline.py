"""The baseline method 3 has to beat.

Five summary statistics per channel, fed to a Random Forest. This is what an
engineer would reach for before a pretrained CNN, it costs milliseconds, and it uses
exactly the same 68 samples on exactly the same folds. Its purpose is to make the
GAF+CNN result falsifiable: an encoding that produces striking images but does not
beat five numbers per channel has not earned a claim.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ctp.config import SEED
from ctp.data.chemsense import CHANNELS

BASELINE_STATISTICS: tuple[str, ...] = ("mean", "std", "slope", "min", "max")


def summary_features(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Reduce `(n_samples, n_timesteps, n_channels)` traces to `(n_samples, 75)`.

    Every statistic is computed **along time, within one channel**. `slope` is the
    least-squares gradient against the timestep index, which is the one statistic
    here that sees the ordering of the series at all — mean, std, min, and max are
    all invariant to shuffling time.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"expected (n_samples, n_timesteps, n_channels), got {X.shape}")
    if X.shape[2] != len(CHANNELS):
        raise ValueError(f"expected {len(CHANNELS)} channels, got {X.shape[2]}")

    n_timesteps = X.shape[1]
    time = np.arange(n_timesteps, dtype=np.float64)
    centred_time = time - time.mean()
    time_variance = float((centred_time ** 2).sum())

    # Least-squares slope in closed form: cov(t, x) / var(t), computed for every
    # (sample, channel) at once rather than looping through np.polyfit.
    slope = np.tensordot(X - X.mean(axis=1, keepdims=True), centred_time, axes=([1], [0]))
    slope = slope / time_variance

    per_statistic = {
        "mean": X.mean(axis=1),
        "std": X.std(axis=1),
        "slope": slope,
        "min": X.min(axis=1),
        "max": X.max(axis=1),
    }

    columns, names = [], []
    for channel_index, channel in enumerate(CHANNELS):
        for statistic in BASELINE_STATISTICS:
            columns.append(per_statistic[statistic][:, channel_index])
            names.append(f"{channel}_{statistic}")

    return np.column_stack(columns), names


def build_baseline(seed: int = SEED) -> RandomForestClassifier:
    """A Random Forest sized for 68 samples and 75 features.

    `class_weight="balanced"` because the classes are 9 or 10 samples each — close to
    even, but the folds are small enough that the difference shows.
    """
    return RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
