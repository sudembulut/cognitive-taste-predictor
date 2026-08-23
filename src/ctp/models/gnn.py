"""AttentiveFP construction, training, and prediction.

AttentiveFP is a graph attention network: each atom exchanges messages with its
neighbours, and learned attention weights decide how much each neighbour matters.
Unlike a fingerprint, nothing about the molecule is discarded before the model sees
it — the topology is the input.

Training runs on CPU. Measured on this dataset, an epoch takes 0.4 s on CPU against
15.4 s on MPS: the graphs are small enough that per-kernel launch overhead dominates
and the accelerator is a 38x pessimisation.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn.models import AttentiveFP

from ctp.config import SEED, TASTE_CLASSES
from ctp.openmp import single_threaded as _single_threaded

DEVICE = "cpu"


def build_model(
    node_dim: int,
    edge_dim: int,
    n_classes: int = len(TASTE_CLASSES),
    hidden_channels: int = 64,
    num_layers: int = 2,
    num_timesteps: int = 2,
    dropout: float = 0.2,
    seed: int = SEED,
) -> AttentiveFP:
    """Construct AttentiveFP with reproducible initial weights."""
    torch.manual_seed(seed)
    with _single_threaded():
        return AttentiveFP(
            in_channels=node_dim,
            hidden_channels=hidden_channels,
            out_channels=n_classes,
            edge_dim=edge_dim,
            num_layers=num_layers,
            num_timesteps=num_timesteps,
            dropout=dropout,
        )


def class_weights(dataset: Sequence[Data], n_classes: int = len(TASTE_CLASSES)) -> torch.Tensor:
    """Inverse-frequency weights, matching `class_weight="balanced"` in Plan 1.

    A class with no members in this dataset gets weight zero rather than infinity,
    so an absent class cannot make the loss undefined.
    """
    counts = torch.zeros(n_classes, dtype=torch.float32)
    for data in dataset:
        counts[int(data.y)] += 1

    present = counts > 0
    weights = torch.zeros(n_classes, dtype=torch.float32)
    weights[present] = counts[present].sum() / (present.sum() * counts[present])
    return weights


def train_one_epoch(model, loader: DataLoader, optimizer, weights: torch.Tensor, device: str = DEVICE) -> float:
    """One pass over the training set. Returns the mean loss per molecule."""
    model.train()
    total = 0.0
    seen = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        with _single_threaded():
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = F.cross_entropy(out, batch.y.view(-1), weight=weights.to(device))
            loss.backward()
            # Adam's own elementwise parameter update also dispatches multi-threaded
            # kernels and segfaults under the same OpenMP conflict if left outside
            # this scope — confirmed empirically, not just the AttentiveFP forward
            # pass. See `ctp.openmp.single_threaded`'s docstring.
            optimizer.step()

        total += loss.item() * batch.num_graphs
        seen += batch.num_graphs

    return total / max(seen, 1)


@torch.no_grad()
def predict(model, loader: DataLoader, device: str = DEVICE) -> tuple[np.ndarray, np.ndarray]:
    """Return true label codes and class probabilities in TASTE_CLASSES order."""
    model.eval()
    truths = []
    probabilities = []

    for batch in loader:
        batch = batch.to(device)
        with _single_threaded():
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            # F.softmax itself is a crash site (see `ctp.openmp.single_threaded`'s
            # docstring), so it must stay inside this scope, not just the model call.
            proba = F.softmax(out, dim=1)
        probabilities.append(proba.cpu().numpy())
        truths.append(batch.y.view(-1).cpu().numpy())

    return np.concatenate(truths), np.concatenate(probabilities)


def fit(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    weights: torch.Tensor,
    max_epochs: int = 200,
    patience: int = 25,
    lr: float = 1e-3,
    device: str = DEVICE,
    seed: int = SEED,
) -> dict:
    """Train with early stopping on validation macro-F1.

    Macro-F1 rather than loss is the stopping criterion because it is the metric the
    project reports, and because with `sour` at 37 molecules a loss improvement can
    come entirely from the majority classes.

    On return, `model` holds the weights from the best epoch, not the last one.
    """
    torch.manual_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_score = -1.0
    best_epoch = 0
    history: list[dict] = []
    since_improvement = 0

    # `copy.deepcopy(model.state_dict())` and `model.load_state_dict(...)` are
    # ordinary tensor-copy ops, not AttentiveFP internals, but they crash here too
    # when left outside `_single_threaded()` — see `ctp.openmp.single_threaded`'s
    # docstring. The whole checkpoint/loop body is wrapped for that reason, not
    # just the model calls inside `train_one_epoch`/`predict` (which also wrap
    # themselves, so calling them standalone outside `fit` is safe too).
    with _single_threaded():
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(1, max_epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, weights, device)

            y_true, proba = predict(model, val_loader, device)
            y_pred = proba.argmax(axis=1)
            val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

            history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_macro_f1})

            if val_macro_f1 > best_score:
                best_score = val_macro_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                since_improvement = 0
            else:
                since_improvement += 1
                if since_improvement >= patience:
                    break

        model.load_state_dict(best_state)

    return {"best_epoch": best_epoch, "best_val_macro_f1": best_score, "history": history}
