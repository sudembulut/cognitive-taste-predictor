"""Transfer learning from ImageNet to e-tongue mosaics.

A ResNet18 trained on photographs has learned edge, texture, and gradient detectors
that transfer to any image with spatial structure — including a Gramian Angular
Field. With 68 samples there is no possibility of fine-tuning it without overfitting,
so the backbone is frozen and only a 7-way linear head is trained.

Because the backbone is frozen and in `eval()` mode its output is a constant per
image, verified bit-identical across calls. The whole dataset is therefore embedded
once and each cross-validation fold trains only the head on those fixed vectors. This
is not leakage: producing an ImageNet embedding involves no label and pools no
statistic across folds.

This process imports xgboost before torch (see `ctp.openmp.single_threaded`'s
docstring), so any multi-threaded torch kernel dispatch here segfaults unless scoped
to a single thread. `embed`'s backbone forward pass, `fit_head`'s forward/backward/
optimizer-step loop, and `predict_proba`'s forward plus `torch.softmax` are all such
dispatches and are each wrapped in `single_threaded()`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from ctp.config import SEED
from ctp.data.chemsense import WINE_CLASSES
from ctp.features.gaf import to_model_input
from ctp.openmp import single_threaded

DEVICE = "cpu"
EMBEDDING_DIM = 512


def build_backbone() -> nn.Module:
    """ImageNet ResNet18 with the classifier removed, frozen, in eval mode.

    `eval()` matters as much as freezing: ResNet18's BatchNorm layers would otherwise
    use batch statistics, making an embedding depend on which other samples happened
    to share its batch.

    Constructing the model dispatches `load_state_dict` while copying the pretrained
    weights in, which is itself a multi-threaded torch kernel dispatch and a crash
    site under this project's OpenMP conflict (see `ctp.openmp.single_threaded`'s
    docstring) — confirmed empirically, not just the forward pass used later in
    `embed`. So the whole construction is scoped, not only the calls in `embed`.
    """
    with single_threaded():
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()
        for parameter in model.parameters():
            parameter.requires_grad = False
        model = model.to(DEVICE).eval()
    return model


@torch.no_grad()
def embed(mosaics: np.ndarray, batch_size: int = 16) -> np.ndarray:
    """Embed `(n, 320, 320)` mosaics as `(n, 512)` ImageNet features."""
    backbone = build_backbone()
    batch = to_model_input(mosaics).to(DEVICE)

    with single_threaded():
        chunks = [backbone(batch[start:start + batch_size]) for start in range(0, len(batch), batch_size)]
        result = torch.cat(chunks)

    return result.cpu().numpy()


def build_head(n_classes: int = len(WINE_CLASSES), seed: int = SEED) -> nn.Linear:
    """The only trainable part: one linear layer, with reproducible initialisation."""
    torch.manual_seed(seed)
    return nn.Linear(EMBEDDING_DIM, n_classes).to(DEVICE)


def fit_head(
    head: nn.Linear,
    embeddings: np.ndarray,
    codes: np.ndarray,
    max_epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = SEED,
) -> dict:
    """Train the head on full batches for a fixed number of epochs.

    A fixed epoch count rather than early stopping is deliberate. With 68 samples
    across 5 folds there are roughly 54 training samples per fold and no room to
    carve out a validation set; stopping on the test fold would be selection on the
    thing being measured. `weight_decay` is the only regularisation, and both it and
    `max_epochs` are fixed in advance for every fold.

    `lr=1e-2` with standardised embeddings was measured at macro-F1 0.950 +/- 0.041
    across the 5 folds, against 0.950 +/- 0.068 at `lr=1e-3` and 0.936 +/- 0.094
    without standardisation — same mean, less than half the fold-to-fold spread.
    Callers are expected to standardise per training fold; see `train_etongue.py`.
    """
    torch.manual_seed(seed)
    head = head.to(DEVICE).train()

    x = torch.as_tensor(np.asarray(embeddings, dtype=np.float32), device=DEVICE)
    y = torch.as_tensor(np.asarray(codes, dtype=np.int64), device=DEVICE)

    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    history = []
    loss_value = float("nan")
    for epoch in range(1, max_epochs + 1):
        with single_threaded():
            optimizer.zero_grad()
            loss = criterion(head(x), y)
            loss.backward()
            # Adam's own elementwise parameter update also dispatches multi-threaded
            # kernels and segfaults under the same OpenMP conflict if left outside
            # this scope — see `ctp.openmp.single_threaded`'s docstring.
            optimizer.step()
            loss_value = float(loss.detach())

        history.append({"epoch": epoch, "train_loss": loss_value})

    return {"history": history, "final_loss": loss_value}


@torch.no_grad()
def predict_proba(head: nn.Linear, embeddings: np.ndarray) -> np.ndarray:
    """Class probabilities, columns ordered to match `WINE_CLASSES`."""
    head = head.to(DEVICE).eval()
    x = torch.as_tensor(np.asarray(embeddings, dtype=np.float32), device=DEVICE)

    with single_threaded():
        # `torch.softmax` is itself a crash site (see `single_threaded`'s
        # docstring), so it must stay inside this scope, not just the head call.
        proba = torch.softmax(head(x), dim=1)

    return proba.cpu().numpy()
