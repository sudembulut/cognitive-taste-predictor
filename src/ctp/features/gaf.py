"""E-tongue time series as images, via Gramian Angular Fields.

A Gramian Angular Summation Field rescales a series to [-1, 1], reads each value as
an angle, and fills an n-by-n matrix with the cosine of the *sum* of each pair of
angles. The result encodes the temporal correlation structure as a picture, which is
what lets a network pretrained on photographs say anything useful about a voltage
trace.

Each sample here has 15 channels, so it produces 15 fields. They are tiled into one
4x4 mosaic rather than mapped onto RGB: three colour planes cannot represent fifteen
channels without asserting that three of them matter more than the rest.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from pyts.image import GramianAngularField

from ctp.data.chemsense import CHANNELS
from ctp.openmp import single_threaded

GAF_IMAGE_SIZE = 80          # equals the number of timesteps: no resampling
MOSAIC_GRID = 4              # 4x4 cells holds 15 channels with one cell to spare
MOSAIC_SIZE = MOSAIC_GRID * GAF_IMAGE_SIZE
MODEL_INPUT_SIZE = 224       # what the ImageNet stem was trained on

# ResNet18_Weights.IMAGENET1K_V1.transforms()
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

_ENCODER = GramianAngularField(image_size=GAF_IMAGE_SIZE, method="summation")


def encode_fields(series: np.ndarray) -> np.ndarray:
    """Encode each row of `(n_channels, n_timesteps)` as its own GAF.

    `pyts` rescales every series independently, which is required here: the channels
    sit at wildly different offsets (measured global range -333 to +191) while each
    one varies by only a few units within a sample (median range 5.32). Scaling them
    together would flatten almost every channel to a constant.
    """
    series = np.asarray(series, dtype=np.float64)
    if series.ndim != 2:
        raise ValueError(f"expected (n_channels, n_timesteps), got shape {series.shape}")

    flat = np.flatnonzero(series.std(axis=1) == 0)
    if flat.size:
        raise ValueError(
            f"cannot encode constant series at channel indices {flat.tolist()}: "
            "a Gramian Angular Field has no defined rescaling for zero variance"
        )

    return _ENCODER.transform(series)


def tile_mosaic(fields: np.ndarray) -> np.ndarray:
    """Tile `(n_channels, size, size)` fields row-major into one square mosaic."""
    n_channels, height, width = fields.shape
    capacity = MOSAIC_GRID * MOSAIC_GRID
    if n_channels > capacity:
        raise ValueError(f"{n_channels} channels do not fit a {MOSAIC_GRID}x{MOSAIC_GRID} grid")

    mosaic = np.zeros((MOSAIC_GRID * height, MOSAIC_GRID * width), dtype=np.float32)
    for index in range(n_channels):
        row, column = divmod(index, MOSAIC_GRID)
        mosaic[row * height:(row + 1) * height, column * width:(column + 1) * width] = fields[index]
    return mosaic


def encode_dataset(X: np.ndarray) -> np.ndarray:
    """Encode `(n_samples, n_timesteps, n_channels)` traces into mosaic images."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"expected (n_samples, n_timesteps, n_channels), got {X.shape}")
    if X.shape[2] != len(CHANNELS):
        raise ValueError(f"expected {len(CHANNELS)} channels, got {X.shape[2]}")

    # Transpose so each sample is (n_channels, n_timesteps), the layout pyts wants.
    return np.stack([tile_mosaic(encode_fields(sample.T)) for sample in X])


def to_model_input(mosaics: np.ndarray) -> torch.Tensor:
    """Turn mosaics into an ImageNet-normalised `(n, 3, 224, 224)` batch.

    The mosaic is grayscale and is replicated across the three planes. Replication
    rather than an invented colour mapping keeps the RGB axis free of meaning; the
    per-plane ImageNet statistics are still applied, because those are the statistics
    the pretrained stem's first convolution expects.

    The torch work below runs inside `single_threaded()`: `F.interpolate(...,
    mode="bilinear")` is a multi-threaded torch kernel dispatch, and this process
    imports xgboost before torch (see `ctp.openmp.single_threaded`'s docstring),
    which makes any such dispatch segfault unless scoped to a single thread.
    """
    images = torch.as_tensor(np.asarray(mosaics, dtype=np.float32))
    if images.ndim != 3:
        raise ValueError(f"expected (n_samples, height, width), got {tuple(images.shape)}")

    with single_threaded():
        images = images.unsqueeze(1)  # (n, 1, H, W)
        images = F.interpolate(
            images, size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), mode="bilinear", align_corners=False
        )
        images = images.repeat(1, 3, 1, 1)

        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        result = (images - mean) / std

    return result
