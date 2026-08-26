"""The IBM chemsense red-wine e-tongue traces.

68 samples across 7 wine varieties, each a matrix of 80 timesteps by 15
differential-voltage channels. The variety is encoded in the filename as
`<WineName>_<n>.txt`; there is no label column inside the files.

This module owns method 3's label space. It deliberately does **not** reuse
`ctp.config.encode_labels`, which is hardwired to the five taste classes — the two
label spaces are unrelated and sharing an encoder between them would silently
produce wrong integer codes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ctp.config import RAW_DIR

CHEMSENSE_DIRNAME = "chemsense_red_wines"

TIME_COLUMN = "Time [s]"

# Channel order as it appears in every file's header. Fixed here so that the GAF
# mosaic in `ctp.features.gaf` tiles the same channel into the same cell every run.
CHANNELS: tuple[str, ...] = (
    "V3-5", "V4-6", "V5-7", "V6-8", "V7-9",
    "V8-10", "V9-11", "V10-12", "V11-13", "V12-14",
    "V13-15", "V14-16", "V15-17", "V16-18", "V17-18",
)

# Canonical label order. Index in this tuple IS the integer label for method 3.
WINE_CLASSES: tuple[str, ...] = (
    "AmaroneValpolicella",
    "BarberaDAlba2017",
    "Barolo2014",
    "PalazzoDellaTorre",
    "PasseggiandInVigna",
    "Profasio2014",
    "Valpolicella2018",
)

_SAMPLE_PATTERN = re.compile(r"^(?P<variety>.+)_(?P<index>\d+)$")


def _variety_of(stem: str) -> str:
    """Recover the wine variety from a filename stem such as `Barolo2014_7`."""
    match = _SAMPLE_PATTERN.match(stem)
    if match is None:
        raise ValueError(f"filename does not follow '<WineName>_<n>.txt': {stem!r}")

    variety = match.group("variety")
    if variety not in WINE_CLASSES:
        raise ValueError(f"unknown wine variety {variety!r} in {stem!r}")
    return variety


def load_traces(raw_dir: Path = RAW_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load every trace into one array, sorted by filename for a stable sample order.

    Returns `(X, y, sample_ids)` with `X` shaped `(n_samples, n_timesteps, n_channels)`.
    The `Time [s]` column is dropped: it is 1..80 in every file, so it is constant
    across the dataset and carries nothing a model could use.
    """
    directory = raw_dir / CHEMSENSE_DIRNAME
    if not directory.is_dir():
        raise FileNotFoundError(
            f"{directory} not found. Run `make data` to download the chemsense traces."
        )

    paths = sorted(directory.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(
            f"{directory} contains no .txt traces. Run `make data` to re-download."
        )

    traces, labels, sample_ids = [], [], []
    for path in paths:
        frame = pd.read_csv(path)
        missing = [name for name in CHANNELS if name not in frame.columns]
        if missing:
            raise ValueError(f"{path.name} is missing channels: {missing}")

        traces.append(frame[list(CHANNELS)].to_numpy(dtype=np.float64))
        labels.append(_variety_of(path.stem))
        sample_ids.append(path.stem)

    return np.stack(traces), np.array(labels), sample_ids


def encode_wine_labels(names: Sequence[str]) -> np.ndarray:
    """Map wine variety names to their canonical integer codes."""
    code_of = {name: index for index, name in enumerate(WINE_CLASSES)}
    return np.array([code_of[name] for name in names], dtype=int)


def decode_wine_labels(codes: Sequence[int]) -> np.ndarray:
    """Inverse of `encode_wine_labels`."""
    return np.array([WINE_CLASSES[int(code)] for code in codes])
