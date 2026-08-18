import numpy as np
import pytest
from imblearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from ctp.models import classic


def test_build_pipeline_returns_an_imblearn_pipeline():
    pipeline = classic.build_pipeline("rf", "morgan")

    assert isinstance(pipeline, Pipeline)


def test_bit_vector_features_get_no_imputer_or_scaler():
    # Morgan bits are never missing and are already 0/1, so imputing or scaling
    # them would only add steps that can go wrong.
    pipeline = classic.build_pipeline("rf", "morgan")
    step_names = [name for name, _ in pipeline.steps]

    assert "impute" not in step_names
    assert "scale" not in step_names


def test_descriptor_features_get_an_imputer_inside_the_pipeline():
    # Inside the pipeline is the point: the median must come from training folds
    # only, never from the full dataset.
    pipeline = classic.build_pipeline("logreg", "mordred")
    step_names = [name for name, _ in pipeline.steps]

    assert step_names.index("impute") < step_names.index("model")
    assert isinstance(dict(pipeline.steps)["impute"], SimpleImputer)


def test_smote_is_a_pipeline_step_not_a_preprocessing_call():
    pipeline = classic.build_pipeline("rf", "morgan", resampling="smote")
    step_names = [name for name, _ in pipeline.steps]

    assert "smote" in step_names
    assert step_names.index("smote") < step_names.index("model")


def test_class_weight_resampling_adds_no_smote_step():
    pipeline = classic.build_pipeline("rf", "morgan", resampling="class_weight")

    assert "smote" not in [name for name, _ in pipeline.steps]


def test_build_pipeline_rejects_unknown_arguments():
    with pytest.raises(ValueError, match="unknown model"):
        classic.build_pipeline("nonsense", "morgan")

    with pytest.raises(ValueError, match="unknown feature kind"):
        classic.build_pipeline("rf", "nonsense")

    with pytest.raises(ValueError, match="unknown resampling"):
        classic.build_pipeline("rf", "morgan", resampling="nonsense")


def test_pipeline_fits_and_predicts_on_a_small_synthetic_problem():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.integers(0, 2, (40, 20)), rng.integers(0, 2, (40, 20))]).astype(np.uint8)
    X[:40, 0] = 1
    X[40:, 0] = 0
    y = np.array(["bitter"] * 40 + ["sweet"] * 40)

    pipeline = classic.build_pipeline("rf", "morgan")
    pipeline.fit(X, y)
    predictions = pipeline.predict(X)

    assert set(predictions) <= {"bitter", "sweet"}
    assert (predictions == y).mean() > 0.9


def test_pipelines_are_reproducible_across_two_identical_fits():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, (60, 15)).astype(np.uint8)
    y = np.array(["bitter", "sweet", "umami"] * 20)

    first = classic.build_pipeline("rf", "morgan").fit(X, y).predict(X)
    second = classic.build_pipeline("rf", "morgan").fit(X, y).predict(X)

    assert np.array_equal(first, second)
