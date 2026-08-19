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

# OpenMP thread-count guard, additional to the import-order guards in
# conftest.py and ctp/__init__.py.
#
# Those two guards force xgboost's OpenMP runtime to win the race against
# torch's bundled copy, which avoids a segfault when xgboost later fits a
# model. But it introduces a different one: once xgboost's OpenMP runtime
# has claimed the process, torch's own multi-threaded kernels (observed here
# in AttentiveFP's forward pass, e.g. inside `F.softmax`) segfault the first
# time they actually dispatch parallel work — reproduced with a plain
# `import xgboost; import torch; ...; F.softmax(...)` script, exit code 139.
# Restricting torch to a single thread avoids the crash, and costs nothing
# here: these graphs are tiny enough that thread dispatch overhead already
# dominates over any parallelism benefit (see the CPU-vs-MPS note below).
torch.set_num_threads(1)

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
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = F.cross_entropy(out, batch.y.view(-1), weight=weights.to(device))
        loss.backward()
        optimizer.step()

        total += float(loss) * batch.num_graphs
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
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        probabilities.append(F.softmax(out, dim=1).cpu().numpy())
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
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []
    since_improvement = 0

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
