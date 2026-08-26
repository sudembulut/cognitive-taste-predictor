import numpy as np
import torch
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

from ctp.config import SEED, TASTE_CLASSES
from ctp.features import graphs
from ctp.models import gnn


def tiny_dataset():
    """Twelve molecules over three classes, small enough to train in a moment."""
    smiles = [
        "CCO", "CCC", "CCCC",
        "c1ccccc1", "c1ccncc1", "c1ccc2ccccc2c1",
        "CC(=O)O", "CCC(=O)O", "CC(=O)OC",
        "CN", "CCN", "CCCN",
    ]
    tastes = ["bitter"] * 4 + ["sweet"] * 4 + ["umami"] * 4
    vocab = graphs.build_vocabulary(smiles)
    code_of = {name: index for index, name in enumerate(TASTE_CLASSES)}

    dataset = []
    for entry, taste in zip(smiles, tastes):
        data = graphs.encode_graph(entry, vocab)
        data.y = torch.tensor([code_of[taste]], dtype=torch.int64)
        data.mol_id = entry
        dataset.append(data)
    return dataset, vocab


def test_build_model_accepts_the_vocabulary_widths():
    dataset, vocab = tiny_dataset()
    model = gnn.build_model(vocab.node_width(), vocab.edge_width())

    loader = DataLoader(dataset, batch_size=4)
    batch = next(iter(loader))
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)

    assert out.shape == (4, len(TASTE_CLASSES))
    assert torch.isfinite(out).all()


def test_build_model_is_reproducible_for_a_fixed_seed():
    dataset, vocab = tiny_dataset()
    loader = DataLoader(dataset, batch_size=4)
    batch = next(iter(loader))

    first = gnn.build_model(vocab.node_width(), vocab.edge_width(), seed=SEED)
    second = gnn.build_model(vocab.node_width(), vocab.edge_width(), seed=SEED)
    first.eval()
    second.eval()

    with torch.no_grad():
        a = first(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        b = second(batch.x, batch.edge_index, batch.edge_attr, batch.batch)

    assert torch.allclose(a, b)


def test_class_weights_are_inverse_to_frequency():
    dataset, _ = tiny_dataset()
    weights = gnn.class_weights(dataset)

    assert weights.shape == (len(TASTE_CLASSES),)
    # bitter, sweet, umami each have 4 members; sour and tasteless have none.
    present = [TASTE_CLASSES.index(name) for name in ("bitter", "sweet", "umami")]
    assert torch.allclose(weights[present], weights[present][0].expand(3))
    # An absent class must not produce inf or nan.
    assert torch.isfinite(weights).all()


def test_predict_returns_probabilities_in_canonical_class_order():
    dataset, vocab = tiny_dataset()
    model = gnn.build_model(vocab.node_width(), vocab.edge_width())
    loader = DataLoader(dataset, batch_size=4)

    y_true, proba = gnn.predict(model, loader)

    assert y_true.shape == (len(dataset),)
    assert proba.shape == (len(dataset), len(TASTE_CLASSES))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(y_true.tolist()) <= set(range(len(TASTE_CLASSES)))


def test_predict_preserves_dataset_order():
    dataset, vocab = tiny_dataset()
    model = gnn.build_model(vocab.node_width(), vocab.edge_width())
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    y_true, _ = gnn.predict(model, loader)
    expected = np.array([int(d.y) for d in dataset])

    assert np.array_equal(y_true, expected)


def test_fit_reduces_training_loss_and_records_history():
    dataset, vocab = tiny_dataset()
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    weights = gnn.class_weights(dataset)

    result = gnn.fit(model, loader, loader, weights, max_epochs=30, patience=30)

    assert len(result["history"]) > 0
    assert result["history"][0]["train_loss"] > result["history"][-1]["train_loss"]
    assert 0.0 <= result["best_val_macro_f1"] <= 1.0
    assert result["best_epoch"] >= 1


def test_fit_stops_early_when_validation_stops_improving():
    dataset, vocab = tiny_dataset()
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    weights = gnn.class_weights(dataset)

    result = gnn.fit(model, loader, loader, weights, max_epochs=200, patience=3)

    # With patience 3 on a 12-molecule problem, training must not run all 200 epochs.
    assert len(result["history"]) < 200


def overfitting_split():
    """A training/validation split small and mismatched enough that the model
    memorises the training set and validation macro-F1 peaks early, then degrades
    as training continues -- the scenario `test_fit_restores_best_epoch_weights`
    needs to pin that `fit` restores the best epoch rather than the last one.
    """
    train_smiles = ["CCO", "CCC", "c1ccccc1", "c1ccncc1", "CC(=O)O", "CCC(=O)O"]
    train_tastes = ["bitter", "bitter", "sweet", "sweet", "umami", "umami"]
    val_smiles = ["CCCC", "c1ccc2ccccc2c1", "CC(=O)OC", "CN", "CCN", "CCCN"]
    val_tastes = ["bitter", "sweet", "umami", "bitter", "sweet", "umami"]

    vocab = graphs.build_vocabulary(train_smiles + val_smiles)
    code_of = {name: index for index, name in enumerate(TASTE_CLASSES)}

    def make_dataset(smiles, tastes):
        dataset = []
        for entry, taste in zip(smiles, tastes):
            data = graphs.encode_graph(entry, vocab)
            data.y = torch.tensor([code_of[taste]], dtype=torch.int64)
            dataset.append(data)
        return dataset

    return make_dataset(train_smiles, train_tastes), make_dataset(val_smiles, val_tastes), vocab


def test_fit_restores_best_epoch_weights():
    """`fit` must leave `model` holding the best-epoch weights, not the last epoch's.

    With a 6-molecule training set, a mismatched 6-molecule validation set, and
    enough epochs/patience to keep training well past the peak, the model overfits:
    validation macro-F1 rises then falls as training loss keeps shrinking toward
    zero. That makes best_epoch strictly earlier than the last epoch, so a `fit`
    that forgot to restore `best_state` (and simply left the last epoch's weights
    in place) would be caught by comparing the *recomputed* validation macro-F1 of
    the returned model against the history entries for both epochs.
    """
    train_dataset, val_dataset, vocab = overfitting_split()
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), seed=SEED)
    train_loader = DataLoader(train_dataset, batch_size=6, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=6, shuffle=False)
    weights = gnn.class_weights(train_dataset)

    result = gnn.fit(model, train_loader, val_loader, weights, max_epochs=60, patience=60, seed=SEED)
    history = result["history"]
    best_epoch = result["best_epoch"]
    last_epoch = history[-1]["epoch"]

    # The scenario must actually exercise the property under test: if the run
    # happened to peak on the last epoch, restoring best_state vs. not would be
    # indistinguishable, and the assertions below would pass vacuously.
    assert best_epoch < last_epoch, (
        f"scenario did not produce an early peak (best_epoch={best_epoch}, "
        f"last_epoch={last_epoch}); this test needs best_epoch < last_epoch to be meaningful"
    )

    best_entry = next(h for h in history if h["epoch"] == best_epoch)
    last_entry = history[-1]
    # A genuine peak-then-decline, not a plateau that would make the two epochs
    # indistinguishable by score alone.
    assert best_entry["val_macro_f1"] > last_entry["val_macro_f1"]

    # Recompute validation macro-F1 from the model's state as returned by `fit`.
    y_true, proba = gnn.predict(model, val_loader)
    y_pred = proba.argmax(axis=1)
    recomputed_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    assert recomputed_f1 == best_entry["val_macro_f1"]
    assert recomputed_f1 != last_entry["val_macro_f1"]


def test_fit_is_reproducible_for_a_fixed_seed():
    """Two independently constructed models and loaders with the same seed must
    produce bit-identical training histories."""

    def run():
        dataset, vocab = tiny_dataset()
        model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32, seed=SEED)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        weights = gnn.class_weights(dataset)
        return gnn.fit(model, loader, loader, weights, max_epochs=10, patience=10, seed=SEED)

    first = run()
    second = run()

    assert first["history"] == second["history"]
    assert first["best_epoch"] == second["best_epoch"]
    assert first["best_val_macro_f1"] == second["best_val_macro_f1"]
