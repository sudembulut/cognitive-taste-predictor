import numpy as np
import pytest
import torch

from ctp import persistence
from ctp.config import TASTE_CLASSES
from ctp.models.classic import build_pipeline
from ctp.models.gnn import build_model


def _fitted_pipeline(n_classes: int = len(TASTE_CLASSES)):
    # `n_classes` below five simulates a training fold in which some taste never
    # appeared — the case a checkpoint's stored class list has to be able to report.
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(40, 167))
    y = np.array([index % n_classes for index in range(40)])
    pipeline = build_pipeline("rf", "maccs")
    pipeline.fit(X, y)
    return pipeline


def test_classic_checkpoint_round_trips_and_predicts_identically(tmp_path):
    pipeline = _fitted_pipeline()
    probe = np.random.default_rng(1).integers(0, 2, size=(3, 167))
    before = pipeline.predict_proba(probe)

    persistence.save_classic(pipeline, feature_kind="maccs", n_train=40, models_dir=tmp_path)
    restored, metadata = persistence.load_classic(models_dir=tmp_path)

    assert np.allclose(restored.predict_proba(probe), before)
    assert metadata["feature_kind"] == "maccs"
    assert metadata["n_train"] == 40
    assert metadata["classes"] == list(TASTE_CLASSES)


def test_gnn_checkpoint_round_trips_and_predicts_identically(tmp_path):
    model = build_model(node_dim=41, edge_dim=10, hidden_channels=32)
    model.eval()
    x = torch.rand(5, 41)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.int64)
    edge_attr = torch.rand(4, 10)
    batch = torch.zeros(5, dtype=torch.int64)
    with torch.no_grad():
        before = model(x, edge_index, edge_attr, batch)

    config = {"hidden_channels": 32, "num_layers": 2, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3}
    persistence.save_gnn(model, config=config, node_dim=41, edge_dim=10, n_train=40, models_dir=tmp_path)
    restored, metadata = persistence.load_gnn(models_dir=tmp_path)

    with torch.no_grad():
        after = restored(x, edge_index, edge_attr, batch)

    assert torch.allclose(before, after, atol=1e-6)
    assert metadata["node_dim"] == 41
    assert metadata["edge_dim"] == 10
    assert metadata["config"]["hidden_channels"] == 32


def test_loaded_gnn_is_in_eval_mode(tmp_path):
    # Dropout active at inference would make the demo return a different answer
    # every time the user pressed the button.
    model = build_model(node_dim=41, edge_dim=10, hidden_channels=32)
    model.train()
    persistence.save_gnn(model, config={"hidden_channels": 32, "num_layers": 2,
                                        "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
                         node_dim=41, edge_dim=10, n_train=40, models_dir=tmp_path)

    restored, _ = persistence.load_gnn(models_dir=tmp_path)

    assert not restored.training


def test_missing_classic_checkpoint_names_the_make_target(tmp_path):
    with pytest.raises(persistence.MissingArtefactError) as excinfo:
        persistence.load_classic(models_dir=tmp_path)

    assert excinfo.value.make_target == "make checkpoints"
    assert "make checkpoints" in str(excinfo.value)


def test_missing_gnn_checkpoint_names_the_make_target(tmp_path):
    with pytest.raises(persistence.MissingArtefactError) as excinfo:
        persistence.load_gnn(models_dir=tmp_path)

    assert excinfo.value.make_target == "make checkpoints"


def test_a_checkpoint_with_a_foreign_class_order_is_rejected(tmp_path):
    # If TASTE_CLASSES were ever reordered, an old checkpoint's column 0 would
    # silently mean something else. Better to refuse to load it.
    pipeline = _fitted_pipeline()
    persistence.save_classic(pipeline, feature_kind="maccs", n_train=40, models_dir=tmp_path)

    import joblib
    path = tmp_path / persistence.CLASSIC_CHECKPOINT
    payload = joblib.load(path)
    payload["metadata"]["classes"] = ["umami", "sweet", "sour", "tasteless", "bitter"]
    joblib.dump(payload, path)

    with pytest.raises(ValueError, match="class order"):
        persistence.load_classic(models_dir=tmp_path)


def test_a_gnn_checkpoint_with_a_foreign_class_order_is_rejected(tmp_path):
    # Same hazard as the classic checkpoint, but for the graph loader: if
    # TASTE_CLASSES were ever reordered, an old checkpoint's column 0 would
    # silently mean something else. Better to refuse to load it.
    model = build_model(node_dim=41, edge_dim=10, hidden_channels=32)
    model.eval()
    config = {"hidden_channels": 32, "num_layers": 2, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3}
    persistence.save_gnn(model, config=config, node_dim=41, edge_dim=10, n_train=40, models_dir=tmp_path)

    path = tmp_path / persistence.GNN_CHECKPOINT
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["metadata"]["classes"] = ["umami", "sweet", "sour", "tasteless", "bitter"]
    torch.save(payload, path)

    with pytest.raises(ValueError, match="class order"):
        persistence.load_gnn(models_dir=tmp_path)


def test_a_classic_checkpoint_records_the_classes_the_estimator_actually_learned(tmp_path):
    # The stored class list must describe this pipeline's probability columns, not
    # restate TASTE_CLASSES. A fold missing `umami` produces four columns, and saying
    # so is the only way the loader can tell.
    pipeline = _fitted_pipeline(n_classes=len(TASTE_CLASSES) - 1)

    persistence.save_classic(pipeline, feature_kind="maccs", n_train=40, models_dir=tmp_path)

    import joblib
    payload = joblib.load(tmp_path / persistence.CLASSIC_CHECKPOINT)
    assert payload["metadata"]["classes"] == list(TASTE_CLASSES)[:-1]


def test_a_checkpoint_fitted_without_one_of_the_classes_is_refused(tmp_path):
    # `inference._as_prediction` zips TASTE_CLASSES against predict_proba's columns
    # positionally, so a pipeline that never saw `umami` would have its four columns
    # read as the first four tastes and silently drop the fifth. Refuse it on load
    # rather than serve four right-looking numbers and one missing taste.
    pipeline = _fitted_pipeline(n_classes=len(TASTE_CLASSES) - 1)
    persistence.save_classic(pipeline, feature_kind="maccs", n_train=40, models_dir=tmp_path)

    with pytest.raises(ValueError, match="class order"):
        persistence.load_classic(models_dir=tmp_path)
