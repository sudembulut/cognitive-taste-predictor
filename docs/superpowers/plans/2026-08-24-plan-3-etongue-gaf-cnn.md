# Cognitive Taste Predictor — Plan 3: E-Tongue Sensor Signals

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Classify a red wine into one of 7 varieties from its 15-channel e-tongue trace, by encoding the time series as Gramian Angular Field images for a pretrained CNN — and measure that method against a summary-statistics baseline on identical cross-validation folds, so a visually impressive encoding cannot pass as a result it did not earn.

**Architecture:** Each sample's 15 channels become 15 separate 80×80 Gramian Angular Summation Fields, tiled into one 320×320 mosaic. The mosaic is replicated to 3 channels, resized to 224×224, and pushed through an ImageNet-pretrained ResNet18 whose backbone is frozen — so the backbone runs **once** for the whole dataset and only a 7-way linear head is trained per fold. The mandatory baseline extracts 5 summary statistics per channel (75 features) and fits a Random Forest. Both are scored by stratified 5-fold cross-validation on the same folds, reported as mean ± standard deviation.

**Tech Stack:** pyts 0.13.0, torchvision 0.28.0, PyTorch 2.13.0, scikit-learn 1.9.0, existing `ctp` package.

**Spec:** `docs/superpowers/specs/2026-08-18-cognitive-taste-predictor-design.md` (§ "Method 3 — E-Tongue Sensor Signals")
**Predecessors:** `docs/superpowers/plans/2026-08-18-plan-1-foundation-and-classical-ml.md`, `docs/superpowers/plans/2026-08-19-plan-2-graph-neural-network.md`

**Scope of this plan:** Method 3 only — the e-tongue modality and notebook 05. The Streamlit demo app, and the model-checkpoint persistence it needs, are **Plan 4**. Nothing in this plan touches molecules, the committed molecular splits, or notebooks 01–04 and 06.

## Global Constraints

- Python 3.13 on macOS arm64. Plain `venv` + `pip`. No conda, no Docker.
- **CPU only.** The frozen backbone runs once over 68 samples in 1.7 s (measured); there is nothing here that justifies a device abstraction.
- Wine classes, exactly these seven: `AmaroneValpolicella`, `BarberaDAlba2017`, `Barolo2014`, `PalazzoDellaTorre`, `PasseggiandInVigna`, `Profasio2014`, `Valpolicella2018`. `ctp.data.chemsense.WINE_CLASSES` is the canonical order (alphabetical) and the integer label code is the index into it.
- **Do not reuse `ctp.config.encode_labels` / `decode_labels` here.** Those are hardwired to `TASTE_CLASSES` (the five tastes). Method 3 has its own label space; mixing the two would silently produce wrong codes. Task 1 defines separate wine encoders.
- Every model reports through `ctp.evaluation.metrics.classification_metrics(..., labels=list(WINE_CLASSES))`. Macro-F1 is the headline; accuracy never is.
- **The baseline is not optional and not decorative.** If GAF+CNN does not beat it, the notebook and the README say so plainly. No re-encoding, no extra tuning, no seed shopping to reverse the outcome.
- Torch seeding follows the established house pattern: `torch.manual_seed(seed)` is called **inside** the constructor/fit function that needs it (as `ctp.models.gnn.build_model` and `.fit` do). `ctp.config.set_seed` seeds only `random` and `numpy` — do not change it in this plan.
- `results/*.json` are committed. `data/processed/` and `models/` are not.
- Single seed base `ctp.config.SEED = 42`.
- All code, comments, docstrings, and notebook prose in English.

---

## What Plans 1 and 2 established that this plan consumes

Fixed interfaces — do not rename them:

- `ctp.config`: `RAW_DIR`, `PROCESSED_DIR`, `RESULTS_DIR`, `SEED = 42`, `set_seed()`, `ensure_dirs()`.
- `ctp.evaluation.metrics`: `classification_metrics(y_true, y_pred, y_proba=None, labels=None) -> dict` returning `labels, macro_f1, balanced_accuracy, accuracy, per_class_f1, per_class_support, macro_roc_auc_ovr, confusion_matrix`; `save_metrics(name, payload, results_dir=RESULTS_DIR) -> Path`. `y_proba` columns must be ordered to match the `labels` argument, and `per_class_f1[label]` is `None` when that label has zero support in `y_true`.
- `ctp.data.download`: `download_chemsense(raw_dir=RAW_DIR) -> Path`, already implemented and already run. It extracts the IBM tarball member `src/chemsense/vision/resources/datasets/red_wines` into `data/raw/chemsense_red_wines/`.
- `conftest.py` at the repo root imports `xgboost` before any test module, which fixes the OpenMP load order. Verified with this plan's new dependencies: `xgboost`, `torch`, `torchvision`, and `pyts` coexist in one process without a segfault.
- Plan 2's reporting convention, which this plan copies: a stochastic method is reported as a **mean with a spread**, and any gap against a competitor is stated in units of that spread rather than eyeballed.

## Facts measured against the real data before writing this plan

All verified on 2026-08-24 against `data/raw/chemsense_red_wines/` with pyts 0.13.0 / torchvision 0.28.0 / torch 2.13.0:

- **68 files, and every one is exactly 80 rows × 16 columns.** No ragged samples, no missing files. Header is identical across all 68: `Time [s]` plus 15 channels `V3-5, V4-6, V5-7, V6-8, V7-9, V8-10, V9-11, V10-12, V11-13, V12-14, V13-15, V14-16, V15-17, V16-18, V17-18`.
- `Time [s]` is `1..80` in every file, so it carries no information and is dropped. The stacked array is `(68, 80, 15)` float64 with **zero NaNs**.
- Class counts from the filename stem: `AmaroneValpolicella` 9, `BarberaDAlba2017` 10, `Barolo2014` 9, `PalazzoDellaTorre` 10, `PasseggiandInVigna` 10, `Profasio2014` 10, `Valpolicella2018` 10. Total 68. With 5 stratified folds every class has at least 1 sample in every test fold, so `per_class_f1` is never `None`.
- **Scaling must be per-series, not global.** Global value range is −333.50 … +191.06, but the median within-channel range for a single sample is only **5.32** (min 0.25, max 17.50). A single global min-max would flatten almost every channel to a constant. `pyts.image.GramianAngularField` rescales each series independently by default, which is the behaviour this plan wants — do not override it.
- **Zero constant channels: 0 of 1020 (sample × channel) series have zero variance.** This matters because GAF cannot rescale a constant series; there is no NaN hazard in this dataset and no fallback branch is needed. Task 2's test pins this property so a future data change surfaces it.
- `GramianAngularField(image_size=80, method="summation").transform(series)` on a `(15, 80)` block returns `(15, 80, 80)` float64 in the range −1.000 … +1.000, zero NaNs. `image_size=80` equals the number of timesteps, so there is no internal resampling. Encoding all 68 samples takes **0.08 s**.
- The 4×4 mosaic is `(320, 320)` with the 16th cell all zeros.
- `torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` downloads 44.7 MB to `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth` on first use (needs network once). Its `fc` is `Linear(in_features=512, out_features=1000)`. `ResNet18_Weights.IMAGENET1K_V1.transforms()` specifies `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`, bilinear interpolation.
- With the backbone frozen and in `eval()` mode, embedding all 68 samples takes **1.7 s** and is bit-identical across repeated calls. This is why Task 4 computes embeddings **once** rather than per fold: it is both faster and strictly more reproducible.
- `pip install pyts==0.13.0 torchvision==0.28.0 streamlit==1.62.0` resolves **without changing any already-installed package** — in particular torch stays at 2.13.0. (`streamlit` belongs to Plan 4 and is not added here.)
- The existing 91-test suite still passes with `pyts` and `torchvision` installed.

### Calibration runs: what this pipeline actually scores

A throwaway end-to-end prototype was run before writing the tasks, so that the plan
fixes hyperparameters that work rather than plausible-looking ones. Results, 5-fold
stratified CV, seed 42:

- **The baseline scores macro-F1 1.000 — perfectly, in every one of the 5 folds.** 75 summary statistics separate the 7 varieties without a single error.
- **GAF + frozen ResNet18 + linear head scores 0.92–0.95** depending on head hyperparameters, and **no configuration tried beat the baseline.** The spec's contingency is therefore the expected outcome, not a remote possibility: this plan is very likely reporting that the image encoding added nothing, and Task 6 must be written to say so without hedging.
- Head hyperparameter sweep, mean ± sd over the same folds: `lr=1e-3/200ep` 0.918 ± 0.087; `lr=1e-2/200ep` 0.936 ± 0.094; `lr=1e-1/300ep` 0.952 ± 0.095. With per-fold standardisation of the embeddings: `lr=1e-3/200ep` 0.950 ± 0.068; **`lr=1e-2/200ep` 0.950 ± 0.041** — same mean as the best unstandardised run at less than half the spread. Task 4 and Task 5 use standardisation with `lr=1e-2`, `max_epochs=200`.
- Embeddings are non-negative (post-ReLU), range 0.00–12.43, mean 0.710 — which is why standardising them before a linear head helps.

**A perfect baseline score demands scrutiny, so the task was probed for triviality.** It is not trivial:

| Feature subset | macro-F1 |
|---|---|
| stratified dummy classifier | 0.071 |
| one channel's mean only (1 feature) | 0.106 |
| the first timestep, all channels (15) | 0.139 |
| all channel means (15) | 0.672 |
| the last timestep, all channels (15) | 0.824 |
| the full 75 summary statistics | **1.000** |

No single channel gives the answer away, and the first timestep is at chance. The
discriminative signal is multi-channel and concentrated in where the sensors *settle*
— which is what an electronic tongue is supposed to measure. Task 6 reports this
ablation, because a perfect score presented without it reads as a leak.

### One deliberate deviation from the spec, stated up front

The spec says the mosaic is "replicated across 3 channels and resized to 224×224 for the ImageNet stem". Downscaling a 320×320 mosaic to 224×224 shrinks each 80×80 field to 56×56, discarding 51% of the GAF pixels. This plan follows the spec anyway — matching the ImageNet input size the pretrained stem was trained on is the reason to use a pretrained stem at all, and inventing a different input size would be a silent departure from a spec that was written deliberately. **Task 6 reports the discarded-pixel figure in the notebook** rather than letting it pass unmentioned, so a reader can judge the trade-off.

---

## File Structure

| Path | Responsibility |
|---|---|
| `requirements.txt` | Add `pyts` and `torchvision` pins |
| `src/ctp/data/chemsense.py` | Read the 68 traces into one array, derive labels from filenames, own the wine label space |
| `src/ctp/features/gaf.py` | Series → GAF fields → 4×4 mosaic → ImageNet-ready tensor |
| `src/ctp/models/etongue_baseline.py` | Summary-statistics features and the Random Forest baseline |
| `src/ctp/models/etongue_cnn.py` | Frozen ResNet18 embedding and the trainable 7-way linear head |
| `src/ctp/models/train_etongue.py` | Entrypoint: identical 5-fold CV for both methods, writes `results/etongue_cv.json` |
| `notebooks/05_etongue_gaf_cnn.ipynb` | The narrative: what a GAF is, both methods, the verdict |
| `tests/data/test_chemsense.py`, `tests/features/test_gaf.py`, `tests/models/test_etongue_baseline.py`, `tests/models/test_etongue_cnn.py` | Unit tests |
| `Makefile`, `README.md` | `make etongue` target; results table and layout |

---

## Task 1: Dependencies and the chemsense loader

**Files:**
- Modify: `requirements.txt`
- Create: `src/ctp/data/chemsense.py`
- Test: `tests/data/test_chemsense.py`

**Interfaces:**
- Consumes: `ctp.config.{RAW_DIR, SEED}`
- Produces:
  - `WINE_CLASSES: tuple[str, ...]` — the 7 class names, alphabetical, canonical order
  - `CHANNELS: tuple[str, ...]` — the 15 channel names in file order
  - `CHEMSENSE_DIRNAME = "chemsense_red_wines"`
  - `load_traces(raw_dir: Path = RAW_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]` — `(X, y, sample_ids)` where `X` is `(68, 80, 15)` float64, `y` is `(68,)` of class-name strings, `sample_ids` are the filename stems
  - `encode_wine_labels(names: Sequence[str]) -> np.ndarray` — int codes, index into `WINE_CLASSES`
  - `decode_wine_labels(codes: Sequence[int]) -> np.ndarray` — inverse

- [ ] **Step 1: Add the dependencies**

Add to `requirements.txt`, after the `# Graph neural networks` block and before `# Machine learning`:

```
# E-tongue time series as images (method 3)
# torchvision 0.28.0 is the build that pairs with torch 2.13.0; installing it does
# not move the torch pin. pyts provides the Gramian Angular Field encoding.
pyts==0.13.0
torchvision==0.28.0
```

Then run: `.venv/bin/pip install -r requirements.txt`

- [ ] **Step 2: Write the failing test**

Create `tests/data/test_chemsense.py`:

```python
import numpy as np
import pytest

from ctp.config import RAW_DIR
from ctp.data import chemsense


pytestmark = pytest.mark.skipif(
    not (RAW_DIR / chemsense.CHEMSENSE_DIRNAME).is_dir(),
    reason="chemsense traces not downloaded; run `make data`",
)


def test_wine_classes_are_the_seven_alphabetical_varieties():
    assert chemsense.WINE_CLASSES == (
        "AmaroneValpolicella",
        "BarberaDAlba2017",
        "Barolo2014",
        "PalazzoDellaTorre",
        "PasseggiandInVigna",
        "Profasio2014",
        "Valpolicella2018",
    )
    assert list(chemsense.WINE_CLASSES) == sorted(chemsense.WINE_CLASSES)


def test_load_traces_returns_one_matrix_per_sample():
    X, y, sample_ids = chemsense.load_traces()

    assert X.shape == (68, 80, 15)
    assert X.dtype == np.float64
    assert y.shape == (68,)
    assert len(sample_ids) == 68


def test_every_class_is_present_with_its_measured_count():
    _, y, _ = chemsense.load_traces()

    counts = {name: int((y == name).sum()) for name in chemsense.WINE_CLASSES}
    assert counts == {
        "AmaroneValpolicella": 9,
        "BarberaDAlba2017": 10,
        "Barolo2014": 9,
        "PalazzoDellaTorre": 10,
        "PasseggiandInVigna": 10,
        "Profasio2014": 10,
        "Valpolicella2018": 10,
    }
    assert sum(counts.values()) == 68


def test_traces_carry_no_missing_values():
    # A NaN here would propagate silently through GAF encoding into the images.
    X, _, _ = chemsense.load_traces()

    assert not np.isnan(X).any()


def test_the_time_column_is_dropped_not_kept_as_a_channel():
    # `Time [s]` is 1..80 in every file, identical everywhere, so it carries no
    # information. If it leaked in as a 16th channel it would be a constant-ish
    # ramp the model could not use but the GAF would happily encode.
    X, _, _ = chemsense.load_traces()

    assert X.shape[2] == len(chemsense.CHANNELS) == 15
    assert "Time [s]" not in chemsense.CHANNELS


def test_loading_is_deterministic_in_sample_order():
    first = chemsense.load_traces()
    second = chemsense.load_traces()

    assert first[2] == second[2]
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_label_encoding_round_trips():
    names = ["Barolo2014", "AmaroneValpolicella", "Valpolicella2018"]

    codes = chemsense.encode_wine_labels(names)

    assert codes.tolist() == [2, 0, 6]
    assert chemsense.decode_wine_labels(codes).tolist() == names


def test_missing_directory_raises_a_message_naming_the_fix():
    with pytest.raises(FileNotFoundError, match="make data"):
        chemsense.load_traces(raw_dir=RAW_DIR / "definitely-not-here")
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/data/test_chemsense.py -v`
Expected: FAIL — `ImportError: cannot import name 'chemsense' from 'ctp.data'`

- [ ] **Step 4: Write `src/ctp/data/chemsense.py`**

```python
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
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/data/test_chemsense.py -v`
Expected: PASS, 8 passed.

- [ ] **Step 6: Commit**

```bash
git add requirements.txt src/ctp/data/chemsense.py tests/data/test_chemsense.py
git commit -m "feat: load the chemsense e-tongue traces with their own label space"
```

---

## Task 2: GAF mosaic featurization

**Files:**
- Create: `src/ctp/features/gaf.py`
- Test: `tests/features/test_gaf.py`

**Interfaces:**
- Consumes: `ctp.data.chemsense.{CHANNELS, load_traces}`
- Produces:
  - `GAF_IMAGE_SIZE = 80`, `MOSAIC_GRID = 4`, `MOSAIC_SIZE = 320`, `MODEL_INPUT_SIZE = 224`
  - `IMAGENET_MEAN`, `IMAGENET_STD` — 3-tuples
  - `encode_fields(series: np.ndarray) -> np.ndarray` — `(n_channels, n_timesteps)` → `(n_channels, 80, 80)`
  - `tile_mosaic(fields: np.ndarray) -> np.ndarray` — `(15, 80, 80)` → `(320, 320)` float32
  - `encode_dataset(X: np.ndarray) -> np.ndarray` — `(n, 80, 15)` → `(n, 320, 320)` float32
  - `to_model_input(mosaics: np.ndarray) -> torch.Tensor` — `(n, 320, 320)` → `(n, 3, 224, 224)` float32, ImageNet-normalised

**Why a mosaic rather than stacking channels into image depth.** Fifteen channels do not map onto three colour planes. Any assignment picking three channels for R, G, B would assert that those three matter more than the other twelve, which is a claim about the sensor array nobody has made. Tiling keeps all fifteen visible to the network as spatial structure and keeps the RGB axis meaningless-by-replication.

- [ ] **Step 1: Write the failing test**

Create `tests/features/test_gaf.py`:

```python
import numpy as np
import pytest
import torch

from ctp.features import gaf


@pytest.fixture
def series():
    # 15 channels x 80 timesteps, each channel a distinguishable non-constant signal.
    # The phase shift is what makes the channels different from one another, which
    # the mosaic-placement test relies on.
    time = np.linspace(0.0, 4.0 * np.pi, 80)
    return np.stack([np.sin(time + k) * (k + 1) for k in range(15)])


def test_encode_fields_returns_one_square_field_per_channel(series):
    fields = gaf.encode_fields(series)

    assert fields.shape == (15, gaf.GAF_IMAGE_SIZE, gaf.GAF_IMAGE_SIZE)


def test_fields_are_bounded_and_finite(series):
    fields = gaf.encode_fields(series)

    assert np.isfinite(fields).all()
    assert fields.min() >= -1.0 - 1e-9
    assert fields.max() <= 1.0 + 1e-9


def test_each_channel_is_scaled_independently():
    # Two channels carrying the SAME shape at very different amplitudes and offsets
    # must produce the same field, because GAF rescales each series on its own. If
    # scaling were global instead, the small-amplitude channel would collapse toward
    # a constant and its field would differ. This is the property the real data
    # depends on: measured within-channel range is a median 5.32 against a global
    # spread of -333 to +191.
    #
    # atol is 1e-6, not tighter: the rescaling is float arithmetic and the measured
    # difference between a series and 15x that series is ~2e-8, not zero.
    time = np.linspace(0.0, 4.0 * np.pi, 80)
    shape = np.sin(time)
    pair = np.stack([shape, shape * 15.0 - 300.0])

    fields = gaf.encode_fields(pair)

    assert np.allclose(fields[0], fields[1], atol=1e-6)


def test_tile_mosaic_places_fifteen_fields_and_zero_fills_the_sixteenth(series):
    fields = gaf.encode_fields(series)

    mosaic = gaf.tile_mosaic(fields)

    assert mosaic.shape == (gaf.MOSAIC_SIZE, gaf.MOSAIC_SIZE)
    assert mosaic.dtype == np.float32
    size = gaf.GAF_IMAGE_SIZE
    # Channel 5 belongs in row 1, column 1 (row-major over a 4x4 grid).
    assert np.allclose(mosaic[size:2 * size, size:2 * size], fields[5], atol=1e-6)
    # The 16th cell has no channel and must be exactly zero.
    assert (mosaic[3 * size:, 3 * size:] == 0).all()


def test_encode_dataset_maps_every_sample(series):
    X = np.stack([series.T, (series * 2.0).T])  # (2, 80, 15)

    mosaics = gaf.encode_dataset(X)

    assert mosaics.shape == (2, gaf.MOSAIC_SIZE, gaf.MOSAIC_SIZE)


def test_encoding_is_deterministic(series):
    X = series.T[np.newaxis, :, :]

    assert np.array_equal(gaf.encode_dataset(X), gaf.encode_dataset(X))


def test_to_model_input_produces_a_normalised_three_channel_batch(series):
    mosaics = gaf.encode_dataset(series.T[np.newaxis, :, :])

    batch = gaf.to_model_input(mosaics)

    assert batch.shape == (1, 3, gaf.MODEL_INPUT_SIZE, gaf.MODEL_INPUT_SIZE)
    assert batch.dtype == torch.float32

    # The three planes are replicas of one grayscale image, not three signals.
    # Undo each plane's own ImageNet normalisation and they must coincide.
    planes = [batch[0, c] * gaf.IMAGENET_STD[c] + gaf.IMAGENET_MEAN[c] for c in range(3)]
    assert torch.allclose(planes[0], planes[1], atol=1e-5)
    assert torch.allclose(planes[0], planes[2], atol=1e-5)


def test_a_constant_series_is_rejected_rather_than_silently_encoded():
    # Measured: 0 of 1020 series in the real dataset are constant, so this never
    # fires on our data. It exists so that if that ever changes, it fails loudly
    # here instead of producing a degenerate field nobody notices.
    flat = np.ones((15, 80))

    with pytest.raises(ValueError, match="constant"):
        gaf.encode_fields(flat)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/features/test_gaf.py -v`
Expected: FAIL — `ImportError: cannot import name 'gaf' from 'ctp.features'`

- [ ] **Step 3: Write `src/ctp/features/gaf.py`**

```python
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
    """
    images = torch.as_tensor(np.asarray(mosaics, dtype=np.float32))
    if images.ndim != 3:
        raise ValueError(f"expected (n_samples, height, width), got {tuple(images.shape)}")

    images = images.unsqueeze(1)  # (n, 1, H, W)
    images = F.interpolate(
        images, size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), mode="bilinear", align_corners=False
    )
    images = images.repeat(1, 3, 1, 1)

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/features/test_gaf.py -v`
Expected: PASS, 8 passed.

- [ ] **Step 5: Verify the real dataset encodes end to end**

Run:

```bash
.venv/bin/python -c "
from ctp.data.chemsense import load_traces
from ctp.features.gaf import encode_dataset, to_model_input
X, y, ids = load_traces()
mosaics = encode_dataset(X)
batch = to_model_input(mosaics)
print('traces ', X.shape)
print('mosaics', mosaics.shape, 'range %.3f..%.3f' % (mosaics.min(), mosaics.max()))
print('batch  ', tuple(batch.shape), batch.dtype)
"
```

Expected: `traces (68, 80, 15)`, `mosaics (68, 320, 320)` in roughly −1..1, `batch (68, 3, 224, 224) torch.float32`. If any sample raises the constant-series error, stop and report it — the measured fact that no series is constant would have changed.

- [ ] **Step 6: Commit**

```bash
git add src/ctp/features/gaf.py tests/features/test_gaf.py
git commit -m "feat: encode e-tongue traces as tiled Gramian Angular Field mosaics"
```

---

## Task 3: The summary-statistics baseline

**Files:**
- Create: `src/ctp/models/etongue_baseline.py`
- Test: `tests/models/test_etongue_baseline.py`

**Interfaces:**
- Consumes: `ctp.config.SEED`, `ctp.data.chemsense.CHANNELS`
- Produces:
  - `BASELINE_STATISTICS: tuple[str, ...] = ("mean", "std", "slope", "min", "max")`
  - `summary_features(X: np.ndarray) -> tuple[np.ndarray, list[str]]` — `(n, 80, 15)` → `(n, 75)` plus 75 feature names
  - `build_baseline(seed: int = SEED) -> RandomForestClassifier`

**This task exists to make the CNN falsifiable.** Five numbers per channel is what a competent engineer would try before reaching for a pretrained network, and it takes milliseconds. If the CNN cannot beat it, the honest report is that the image encoding added nothing.

- [ ] **Step 1: Write the failing test**

Create `tests/models/test_etongue_baseline.py`:

```python
import numpy as np
import pytest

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
    rng = np.random.default_rng(3)
    X = np.concatenate([rng.normal(0.0, 0.1, size=(10, 80, 15)),
                        rng.normal(5.0, 0.1, size=(10, 80, 15))])
    y = np.array(["a"] * 10 + ["b"] * 10)
    features, _ = baseline.summary_features(X)

    model = baseline.build_baseline()
    model.fit(features, y)

    assert model.random_state == 42
    assert (model.predict(features) == y).all()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/models/test_etongue_baseline.py -v`
Expected: FAIL — `ImportError: cannot import name 'etongue_baseline' from 'ctp.models'`

- [ ] **Step 3: Write `src/ctp/models/etongue_baseline.py`**

```python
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/models/test_etongue_baseline.py -v`
Expected: PASS, 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ctp/models/etongue_baseline.py tests/models/test_etongue_baseline.py
git commit -m "feat: summary-statistics Random Forest baseline for the e-tongue task"
```

---

## Task 4: Frozen ResNet18 embedding and the trainable head

**Files:**
- Create: `src/ctp/models/etongue_cnn.py`
- Test: `tests/models/test_etongue_cnn.py`

**Interfaces:**
- Consumes: `ctp.config.SEED`, `ctp.data.chemsense.WINE_CLASSES`, `ctp.features.gaf.to_model_input`
- Produces:
  - `DEVICE = "cpu"`, `EMBEDDING_DIM = 512`
  - `build_backbone() -> torch.nn.Module` — ImageNet ResNet18, `fc` replaced by `Identity`, frozen, `eval()`
  - `embed(mosaics: np.ndarray, batch_size: int = 16) -> np.ndarray` — `(n, 320, 320)` → `(n, 512)`
  - `build_head(n_classes: int = len(WINE_CLASSES), seed: int = SEED) -> torch.nn.Linear`
  - `fit_head(head, embeddings, codes, max_epochs=200, lr=1e-2, weight_decay=1e-4, seed=SEED) -> dict` — returns `{"history": [{"epoch", "train_loss"}], "final_loss": float}`
  - `predict_proba(head, embeddings) -> np.ndarray` — `(n, n_classes)`, rows sum to 1

**Why the backbone runs once instead of per fold.** It is frozen and in `eval()` mode, so its output for a given image is a constant — measured bit-identical across repeated calls. Recomputing it inside each fold would produce the same numbers five times over at five times the cost. Embedding once and training only the head per fold is therefore both faster and strictly more reproducible. It is **not** leakage: no label is involved in producing an ImageNet embedding, and no statistic is pooled across folds.

- [ ] **Step 1: Write the failing test**

Create `tests/models/test_etongue_cnn.py`:

```python
import numpy as np
import pytest
import torch

from ctp.data.chemsense import WINE_CLASSES
from ctp.models import etongue_cnn


@pytest.fixture(scope="module")
def mosaics():
    rng = np.random.default_rng(0)
    return rng.uniform(-1.0, 1.0, size=(6, 320, 320)).astype(np.float32)


def test_backbone_is_frozen_and_in_eval_mode():
    backbone = etongue_cnn.build_backbone()

    assert not backbone.training
    assert all(not parameter.requires_grad for parameter in backbone.parameters())


def test_embed_returns_one_vector_per_sample(mosaics):
    embeddings = etongue_cnn.embed(mosaics)

    assert embeddings.shape == (6, etongue_cnn.EMBEDDING_DIM)
    assert np.isfinite(embeddings).all()


def test_embedding_is_deterministic(mosaics):
    # The whole "embed once, train the head per fold" design rests on this.
    assert np.allclose(etongue_cnn.embed(mosaics), etongue_cnn.embed(mosaics), atol=1e-6)


def test_embedding_is_independent_of_batch_size(mosaics):
    # BatchNorm in train mode would make this fail; it passes only because the
    # backbone is in eval mode and uses its running statistics.
    assert np.allclose(
        etongue_cnn.embed(mosaics, batch_size=2),
        etongue_cnn.embed(mosaics, batch_size=6),
        atol=1e-5,
    )


def test_head_is_shaped_for_the_seven_wine_classes():
    head = etongue_cnn.build_head()

    assert head.in_features == etongue_cnn.EMBEDDING_DIM
    assert head.out_features == len(WINE_CLASSES) == 7


def test_head_initialisation_is_seeded():
    first = etongue_cnn.build_head(seed=7)
    second = etongue_cnn.build_head(seed=7)
    different = etongue_cnn.build_head(seed=8)

    assert torch.allclose(first.weight, second.weight)
    assert not torch.allclose(first.weight, different.weight)


def test_fit_head_drives_the_loss_down_on_a_separable_problem():
    rng = np.random.default_rng(1)
    embeddings = np.concatenate([
        rng.normal(offset, 0.05, size=(5, etongue_cnn.EMBEDDING_DIM))
        for offset in range(7)
    ]).astype(np.float32)
    embeddings = (embeddings - embeddings.mean(axis=0)) / (embeddings.std(axis=0) + 1e-8)
    codes = np.repeat(np.arange(7), 5)

    head = etongue_cnn.build_head()
    outcome = etongue_cnn.fit_head(head, embeddings, codes)

    # Measured on this exact synthetic problem with the default lr and epochs:
    # 1.926 -> 0.547. The assertion is "loss more than halved", not an absolute
    # floor — 35 synthetic 512-d vectors converge far more slowly than the real
    # ReLU embeddings do (those reach ~0.035), and an absolute threshold tuned to
    # the real data would fail here for no useful reason.
    first_loss = outcome["history"][0]["train_loss"]
    assert outcome["final_loss"] < first_loss / 2
    assert len(outcome["history"]) == 200


def test_predict_proba_returns_normalised_rows():
    rng = np.random.default_rng(2)
    embeddings = rng.normal(size=(4, etongue_cnn.EMBEDDING_DIM)).astype(np.float32)
    head = etongue_cnn.build_head()

    proba = etongue_cnn.predict_proba(head, embeddings)

    assert proba.shape == (4, len(WINE_CLASSES))
    assert (proba >= 0).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/models/test_etongue_cnn.py -v`
Expected: FAIL — `ImportError: cannot import name 'etongue_cnn' from 'ctp.models'`

- [ ] **Step 3: Write `src/ctp/models/etongue_cnn.py`**

```python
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
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from ctp.config import SEED
from ctp.data.chemsense import WINE_CLASSES
from ctp.features.gaf import to_model_input

DEVICE = "cpu"
EMBEDDING_DIM = 512


def build_backbone() -> nn.Module:
    """ImageNet ResNet18 with the classifier removed, frozen, in eval mode.

    `eval()` matters as much as freezing: ResNet18's BatchNorm layers would otherwise
    use batch statistics, making an embedding depend on which other samples happened
    to share its batch.
    """
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model.to(DEVICE).eval()


@torch.no_grad()
def embed(mosaics: np.ndarray, batch_size: int = 16) -> np.ndarray:
    """Embed `(n, 320, 320)` mosaics as `(n, 512)` ImageNet features."""
    backbone = build_backbone()
    batch = to_model_input(mosaics).to(DEVICE)

    chunks = [backbone(batch[start:start + batch_size]) for start in range(0, len(batch), batch_size)]
    return torch.cat(chunks).cpu().numpy()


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
        optimizer.zero_grad()
        loss = criterion(head(x), y)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach())
        history.append({"epoch": epoch, "train_loss": loss_value})

    return {"history": history, "final_loss": loss_value}


@torch.no_grad()
def predict_proba(head: nn.Linear, embeddings: np.ndarray) -> np.ndarray:
    """Class probabilities, columns ordered to match `WINE_CLASSES`."""
    head = head.to(DEVICE).eval()
    x = torch.as_tensor(np.asarray(embeddings, dtype=np.float32), device=DEVICE)
    return torch.softmax(head(x), dim=1).cpu().numpy()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/models/test_etongue_cnn.py -v`
Expected: PASS, 8 passed. First run downloads 44.7 MB of ImageNet weights and needs network access; later runs read `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`.

- [ ] **Step 5: Commit**

```bash
git add src/ctp/models/etongue_cnn.py tests/models/test_etongue_cnn.py
git commit -m "feat: frozen ImageNet ResNet18 embedding with a trainable 7-way head"
```

---

## Task 5: Cross-validated comparison entrypoint

**Files:**
- Create: `src/ctp/models/train_etongue.py`
- Modify: `Makefile`

**Interfaces:**
- Consumes: everything from Tasks 1–4, plus `ctp.evaluation.metrics.{classification_metrics, save_metrics}`
- Produces: `results/etongue_cv.json` with top-level keys `n_samples`, `n_folds`, `classes`, `sample_ids`, `chance_level_macro_f1`, `methods` (`gaf_cnn` and `summary_rf`, each holding `folds` plus `macro_f1_{mean,std,min,max}`), and `comparison`; module-level `N_FOLDS = 5`, `run_cross_validation() -> dict`

**The one number this task exists to produce** is not the CNN's macro-F1. It is the gap between the CNN and the baseline expressed in units of the fold-to-fold spread — the same test Plan 2 applied to the GNN. With 68 samples, a difference smaller than the spread is not a finding.

- [ ] **Step 1: Write `src/ctp/models/train_etongue.py`**

```python
"""Method 3 end to end: GAF+CNN against the summary-statistics baseline.

Both methods see the same 68 samples on the same stratified folds, and both report
through the project's standard metric function. The comparison at the end states the
gap in units of the fold-to-fold standard deviation, because with 68 samples and
roughly 14 test samples per fold a small difference means nothing.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ctp.config import RESULTS_DIR, SEED, set_seed
from ctp.data.chemsense import WINE_CLASSES, encode_wine_labels, load_traces
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.gaf import encode_dataset
from ctp.models.etongue_baseline import build_baseline, summary_features
from ctp.models.etongue_cnn import build_head, embed, fit_head, predict_proba

N_FOLDS = 5


def _fold_metrics(y_true_names, y_pred_names, proba) -> dict:
    return classification_metrics(
        y_true_names, y_pred_names, y_proba=proba, labels=list(WINE_CLASSES)
    )


def _summarise(fold_results: list[dict]) -> dict:
    scores = [result["macro_f1"] for result in fold_results]
    return {
        "folds": fold_results,
        "macro_f1_mean": float(np.mean(scores)),
        "macro_f1_std": float(np.std(scores)),
        "macro_f1_min": float(np.min(scores)),
        "macro_f1_max": float(np.max(scores)),
    }


def run_cross_validation() -> dict:
    set_seed()

    X, y_names, sample_ids = load_traces()
    codes = encode_wine_labels(y_names)

    print(f"loaded {X.shape[0]} traces of shape {X.shape[1:]} across {len(WINE_CLASSES)} classes")

    # Encode and embed once. The backbone is frozen and label-blind, so this is a
    # fixed transformation of the inputs, not something fitted on the data.
    mosaics = encode_dataset(X)
    embeddings = embed(mosaics)
    baseline_features, _ = summary_features(X)
    print(f"mosaics {mosaics.shape}, embeddings {embeddings.shape}, "
          f"baseline features {baseline_features.shape}")

    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_assignments = list(splitter.split(np.zeros(len(codes)), codes))

    cnn_results, baseline_results = [], []
    for fold_index, (train_idx, test_idx) in enumerate(fold_assignments, start=1):
        y_test_names = y_names[test_idx]

        # Standardise on the training fold only, then apply to test. Fitting the
        # scaler on all 68 rows would let test-fold statistics into training — a
        # small leak on this dataset, but exactly the kind that makes a 68-sample
        # result untrustworthy. Measured worth it: standardising cut the fold-to-fold
        # spread from 0.094 to 0.041 at the same mean.
        scaler = StandardScaler().fit(embeddings[train_idx])

        head = build_head(seed=SEED + fold_index)
        fit_head(head, scaler.transform(embeddings[train_idx]), codes[train_idx],
                 seed=SEED + fold_index)
        cnn_proba = predict_proba(head, scaler.transform(embeddings[test_idx]))
        cnn_pred = np.array([WINE_CLASSES[index] for index in cnn_proba.argmax(axis=1)])
        cnn_metrics = _fold_metrics(y_test_names, cnn_pred, cnn_proba)
        cnn_metrics["fold"] = fold_index
        cnn_metrics["n_test"] = int(len(test_idx))
        cnn_results.append(cnn_metrics)

        forest = build_baseline(seed=SEED + fold_index)
        forest.fit(baseline_features[train_idx], y_names[train_idx])
        forest_proba_raw = forest.predict_proba(baseline_features[test_idx])
        # Re-order the forest's columns into WINE_CLASSES order; a fold whose training
        # split lacks a class would otherwise silently misalign the probabilities.
        forest_proba = np.zeros((len(test_idx), len(WINE_CLASSES)))
        for column, name in enumerate(forest.classes_):
            forest_proba[:, WINE_CLASSES.index(name)] = forest_proba_raw[:, column]
        forest_pred = forest.predict(baseline_features[test_idx])
        forest_metrics = _fold_metrics(y_test_names, forest_pred, forest_proba)
        forest_metrics["fold"] = fold_index
        forest_metrics["n_test"] = int(len(test_idx))
        baseline_results.append(forest_metrics)

        print(f"  fold {fold_index}: n_test {len(test_idx):2d}  "
              f"CNN {cnn_metrics['macro_f1']:.3f}  baseline {forest_metrics['macro_f1']:.3f}")

    cnn = _summarise(cnn_results)
    baseline = _summarise(baseline_results)

    gap = cnn["macro_f1_mean"] - baseline["macro_f1_mean"]
    # Root-mean-square, not the mean of the two SDs: standard deviations do not
    # average, variances pool. The two agree only when the SDs are equal and diverge
    # most when one is zero — which is exactly what this dataset produces. Note also
    # that a method scoring 1.000 on every fold has a zero spread as a CEILING
    # artifact, not as evidence of a zero noise floor; the comparison block flags that
    # so notebook 05 can caveat it rather than quoting the ratio bare.
    pooled_std = float(np.sqrt(np.mean([cnn["macro_f1_std"] ** 2, baseline["macro_f1_std"] ** 2])))
    payload = {
        "n_samples": int(X.shape[0]),
        "n_folds": N_FOLDS,
        "classes": list(WINE_CLASSES),
        "sample_ids": sample_ids,
        "chance_level_macro_f1": 1.0 / len(WINE_CLASSES),
        "methods": {"gaf_cnn": cnn, "summary_rf": baseline},
        "comparison": {
            "gap_cnn_minus_baseline": gap,
            "pooled_fold_std": pooled_std,
            "gap_in_pooled_std": float(abs(gap) / pooled_std) if pooled_std > 0 else None,
            "distinguishable": bool(pooled_std > 0 and abs(gap) > pooled_std),
        },
    }

    print()
    print(f"GAF+CNN  macro-F1 {cnn['macro_f1_mean']:.3f} +/- {cnn['macro_f1_std']:.3f}")
    print(f"baseline macro-F1 {baseline['macro_f1_mean']:.3f} +/- {baseline['macro_f1_std']:.3f}")
    print(f"gap {gap:+.3f}, pooled fold sd {pooled_std:.3f} -> "
          f"{'distinguishable' if payload['comparison']['distinguishable'] else 'NOT distinguishable'}")
    print(f"chance-level macro-F1 for {len(WINE_CLASSES)} balanced classes: "
          f"{payload['chance_level_macro_f1']:.3f}")

    return payload


def main() -> None:
    payload = run_cross_validation()
    path = save_metrics("etongue_cv", payload, results_dir=RESULTS_DIR)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add the Makefile target**

Add `etongue` to the `.PHONY` line and this target after `train-gnn`:

```makefile
etongue:
	$(PY) -m ctp.models.train_etongue
```

- [ ] **Step 3: Run the cross-validation**

Run: `make etongue`

Expected runtime: well under a minute — encoding is 0.08 s, embedding 1.7 s, and each fold trains one linear layer.

What to check rather than skim past:
- **Chance level is 1/7 = 0.143.** A method scoring near that has found nothing, whatever the other method does.
- The gap line. If it says `NOT distinguishable`, that is the finding and Task 6 reports it as such. Do not raise `max_epochs`, change the encoding, or try a different backbone to move it.
- Per-fold macro-F1 will swing widely on ~14 test samples. That spread is the point of reporting it.

- [ ] **Step 4: Verify the results file**

```bash
.venv/bin/python -c "
import json
from ctp.config import RESULTS_DIR
d = json.loads((RESULTS_DIR / 'etongue_cv.json').read_text())
for name, block in d['methods'].items():
    print(f\"{name:10s} {block['macro_f1_mean']:.3f} +/- {block['macro_f1_std']:.3f} \"
          f\"(min {block['macro_f1_min']:.3f}, max {block['macro_f1_max']:.3f})\")
    assert len(block['folds']) == d['n_folds']
print('comparison:', d['comparison'])
print('chance    :', round(d['chance_level_macro_f1'], 3))
"
```

- [ ] **Step 5: Commit**

```bash
git add src/ctp/models/train_etongue.py Makefile results/etongue_cv.json
git commit -m "feat: cross-validated GAF+CNN versus summary-statistics baseline"
```

---

## Task 6: The e-tongue notebook and the README

**Files:**
- Create: `notebooks/05_etongue_gaf_cnn.ipynb`
- Modify: `README.md`

**Interfaces:**
- Consumes: everything from Tasks 1–5 and `results/etongue_cv.json`
- Produces: no code interface. The deliverable is the narrative and the figures.

Build the notebook programmatically with `nbformat`, then execute it:

```
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/05_etongue_gaf_cnn.ipynb
```

Delete the generator script before committing. **Every number in prose must come from a cell in the same notebook** — do not copy figures from this plan into the markdown, read them from `results/etongue_cv.json`.

- [ ] **Step 1: Section — what the sensor data is**

```python
%matplotlib inline
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ctp.config import RESULTS_DIR
from ctp.data.chemsense import CHANNELS, WINE_CLASSES, load_traces

X, y, sample_ids = load_traces()
print("traces:", X.shape, "(samples, timesteps, channels)")
print("classes:", len(WINE_CLASSES))
print(pd.Series(y).value_counts().sort_index().to_string())
```

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for label, ax in zip(("Barolo2014", "Valpolicella2018"), axes):
    position = int(np.flatnonzero(y == label)[0])
    for channel_index, channel in enumerate(CHANNELS):
        ax.plot(X[position, :, channel_index], linewidth=0.9, label=channel)
    ax.set_title(f"{label} — {sample_ids[position]}")
    ax.set_xlabel("timestep"); ax.set_ylabel("differential voltage")
axes[1].legend(fontsize=6, ncol=2, loc="center right")
plt.tight_layout(); plt.show()
```

Add a markdown cell stating what this modality is for: **you do not always know the chemical formula of what you are tasting.** Methods 1 and 2 both require a SMILES string. An electronic tongue produces a voltage trace from a liquid whose composition is unknown, which is the situation a quality-control lab is actually in. Also state the honest size of the problem: 68 samples, 7 classes, 9–10 samples each.

- [ ] **Step 2: Section — the scaling fact that shapes the encoding**

```python
per_channel_range = X.max(axis=1) - X.min(axis=1)
print("global value range      : %.2f .. %.2f" % (X.min(), X.max()))
print("within-channel range    : min %.2f, median %.2f, max %.2f"
      % tuple(np.percentile(per_channel_range, [0, 50, 100])))
print("constant (zero-variance) series:", int((X.std(axis=1) == 0).sum()),
      "of", X.shape[0] * X.shape[2])
```

Add a markdown cell explaining what those two numbers force: the channels sit at very different offsets but each varies by only a few units within a sample, so any global rescaling would flatten almost every channel into a constant. GAF rescales each series independently, which is why it works here at all. Note that no series is constant, so there is no degenerate case in this dataset — and that `ctp.features.gaf.encode_fields` raises rather than silently encoding one if that ever changes.

- [ ] **Step 3: Section — what a Gramian Angular Field is**

```python
from ctp.features.gaf import GAF_IMAGE_SIZE, MOSAIC_SIZE, encode_fields, tile_mosaic

position = int(np.flatnonzero(y == "Barolo2014")[0])
fields = encode_fields(X[position].T)
mosaic = tile_mosaic(fields)
print("fields:", fields.shape, "-> mosaic:", mosaic.shape)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
axes[0].plot(X[position, :, 0]); axes[0].set_title(f"channel {CHANNELS[0]} over time")
axes[0].set_xlabel("timestep")
axes[1].imshow(fields[0], cmap="viridis"); axes[1].set_title(f"its GAF ({GAF_IMAGE_SIZE}x{GAF_IMAGE_SIZE})")
axes[1].axis("off")
axes[2].imshow(mosaic, cmap="viridis"); axes[2].set_title(f"all 15 channels tiled ({MOSAIC_SIZE}x{MOSAIC_SIZE})")
axes[2].axis("off")
plt.tight_layout(); plt.show()
```

```python
# What the resize to the ImageNet input size actually costs.
from ctp.features.gaf import MODEL_INPUT_SIZE

kept = (MODEL_INPUT_SIZE ** 2) / (MOSAIC_SIZE ** 2)
print(f"mosaic {MOSAIC_SIZE}x{MOSAIC_SIZE} -> model input {MODEL_INPUT_SIZE}x{MODEL_INPUT_SIZE}")
print(f"each {GAF_IMAGE_SIZE}x{GAF_IMAGE_SIZE} field becomes "
      f"{MODEL_INPUT_SIZE / 4:.0f}x{MODEL_INPUT_SIZE / 4:.0f}")
print(f"pixels retained: {kept:.1%}  (discarded: {1 - kept:.1%})")
```

Add a markdown cell covering three things. First, what the picture means: a GAF reads each rescaled value as an angle and fills cell `(i, j)` with the cosine of the sum of angles `i` and `j`, so the image is a map of the temporal correlation structure, and its diagonal is the series itself. Second, why 15 fields are tiled rather than mapped onto RGB — three colour planes cannot represent fifteen channels without asserting that three of them matter more. Third, the resize cost printed above, stated plainly: it is a real loss, accepted because matching the input size the stem was pretrained on is the entire reason to use a pretrained stem.

- [ ] **Step 4: Section — the two methods and the fold protocol**

```python
cv = json.loads((RESULTS_DIR / "etongue_cv.json").read_text())

rows = []
for method, block in cv["methods"].items():
    for fold in block["folds"]:
        rows.append({
            "method": method,
            "fold": fold["fold"],
            "n_test": fold["n_test"],
            "macro_f1": fold["macro_f1"],
            "balanced_acc": fold["balanced_accuracy"],
        })
folds = pd.DataFrame(rows)
print(folds.pivot(index="fold", columns="method", values="macro_f1").round(3).to_string())
print()
print(folds.groupby("method")["macro_f1"].agg(["mean", "std", "min", "max"]).round(3).to_string())
```

Add a markdown cell describing the protocol without dressing it up: 5-fold stratified cross-validation, identical folds for both methods, roughly 14 test samples per fold and about 2 per class. State that the CNN's backbone is frozen and its embeddings are computed once for the whole dataset, that this is a label-blind fixed transformation and therefore not leakage, and that only the 7-way linear head is refitted per fold.

- [ ] **Step 5: Section — the verdict against the baseline and against chance**

```python
cnn = cv["methods"]["gaf_cnn"]
rf = cv["methods"]["summary_rf"]
comparison = cv["comparison"]

print(f"GAF + ResNet18 head : {cnn['macro_f1_mean']:.3f} +/- {cnn['macro_f1_std']:.3f}"
      f"  (folds {cnn['macro_f1_min']:.3f}-{cnn['macro_f1_max']:.3f})")
print(f"summary stats + RF  : {rf['macro_f1_mean']:.3f} +/- {rf['macro_f1_std']:.3f}"
      f"  (folds {rf['macro_f1_min']:.3f}-{rf['macro_f1_max']:.3f})")
print(f"chance level        : {cv['chance_level_macro_f1']:.3f}")
print()
print(f"gap (CNN - baseline): {comparison['gap_cnn_minus_baseline']:+.3f}")
print(f"pooled fold sd      : {comparison['pooled_fold_std']:.3f}")
print(f"gap / pooled sd     : {comparison['gap_in_pooled_std']:.1f}x"
      if comparison["gap_in_pooled_std"] is not None else "gap / pooled sd: undefined")
print(f"distinguishable     : {comparison['distinguishable']}")
```

```python
fig, ax = plt.subplots(figsize=(7, 4))
positions = np.arange(2)
means = [cnn["macro_f1_mean"], rf["macro_f1_mean"]]
errors = [cnn["macro_f1_std"], rf["macro_f1_std"]]
ax.bar(positions, means, yerr=errors, capsize=6, color=["#4C72B0", "#DD8452"])
ax.axhline(cv["chance_level_macro_f1"], linestyle="--", color="grey", label="chance")
ax.set_xticks(positions); ax.set_xticklabels(["GAF + CNN", "summary stats + RF"])
ax.set_ylabel("macro-F1 (5-fold mean ± sd)"); ax.legend()
plt.tight_layout(); plt.show()
```

Write the verdict as a markdown cell, in this order:

- which method scored higher, by how much, and whether the gap exceeds the pooled fold-to-fold standard deviation — if it does not, say the two are **not distinguishable on 68 samples** and stop there;
- if `comparison` flags a method as sitting at the ceiling (mean macro-F1 1.000 with zero fold spread), say so plainly next to the ratio rather than quoting the ratio bare: a score pinned at the maximum cannot fluctuate upward, so its zero spread is a ceiling artifact and not evidence of a zero noise floor. Report each method's own fold spread alongside the pooled figure so the reader can see what went into it;
- where both sit relative to the 1/7 chance level, since a method can lose the comparison and still be far better than guessing, or win it and still be near chance;
- the honest limits: 68 samples, ~14 per test fold, ~2 per class, so a single misclassified sample moves a fold's macro-F1 by a visible amount;
- if GAF+CNN did **not** beat the baseline, say so in the first sentence. Five summary statistics per channel beating a pretrained CNN is a real and reportable outcome on a dataset this size, and it is the reason the baseline was mandatory.

- [ ] **Step 6: Section — is the task trivial, or is the baseline simply good?**

Run this **only if the baseline's macro-F1 is at or very near 1.000**, which the
calibration run says to expect. A perfect score reported without this ablation reads
as a leak, and the reader is right to suspect one.

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ctp.models.etongue_baseline import build_baseline, summary_features

full_features, _ = summary_features(X)
splitter = StratifiedKFold(n_splits=cv["n_folds"], shuffle=True, random_state=42)
codes = np.array([list(WINE_CLASSES).index(name) for name in y])


def probe(features, label):
    scores = cross_val_score(build_baseline(), features, codes, cv=splitter, scoring="f1_macro")
    print(f"  {label:38s} {features.shape[1]:3d} features -> macro-F1 {scores.mean():.3f}")


probe(np.repeat(X.mean(axis=1)[:, :1], 1, axis=1), "one channel's mean only")
probe(X[:, 0, :], "the first timestep, all channels")
probe(X.mean(axis=1), "all channel means")
probe(X[:, -1, :], "the last timestep, all channels")
probe(full_features, "the full summary statistics")

dummy = cross_val_score(DummyClassifier(strategy="stratified", random_state=42),
                        full_features, codes, cv=splitter, scoring="f1_macro")
print(f"  {'stratified dummy classifier':38s}     -> macro-F1 {dummy.mean():.3f}")
```

Add a markdown cell reading the ladder honestly: no single channel gives the answer
away and the first timestep sits near the dummy classifier, so the label is not
leaking through some trivial artefact. The signal is multi-channel and concentrated
in where the sensors **settle** rather than where they start — which is what an
electronic tongue is built to measure, so a strong score is the expected behaviour of
a working instrument on 7 clearly distinct wines. Then state the limit that survives
anyway: 68 samples from 7 varieties, roughly 14 per test fold, and almost certainly
one measurement session per variety. A perfect cross-validated score on data of that
shape demonstrates that these 7 wines are separable **by this instrument on this
day** — it is not evidence the model would identify a new bottle of Barolo months
later on a different sensor array.

- [ ] **Step 7: Section — where method 3 sits in the project**

Add a markdown cell only, no code. It must say: **method 3 is not comparable to methods 1 and 2 and is not placed in their table.** It uses different data and solves a different task — classifying wine samples, not molecules — so ranking it against them would be meaningless. It answers a different question: what do you do when you do not know the sample's chemical formula? Reference `notebooks/06_model_comparison.ipynb` as the place where methods 1 and 2 are compared, and state that notebook 06 is deliberately left unchanged by this plan.

- [ ] **Step 8: Update the README**

Add an e-tongue section after the "Method 2" section, with the numbers read from `results/etongue_cv.json` rather than typed by hand. Add `make etongue` to the Setup sequence after `make train-gnn`, and add notebook 05 to the Layout list. Generate the table in the notebook and paste the generated output:

```python
summary = pd.DataFrame([
    {"method": "GAF + frozen ResNet18", **{k: cnn[k] for k in ("macro_f1_mean", "macro_f1_std")}},
    {"method": "summary stats + RF", **{k: rf[k] for k in ("macro_f1_mean", "macro_f1_std")}},
]).round(3)
print(summary.to_markdown(index=False))
```

- [ ] **Step 9: Execute, verify, and commit**

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/05_etongue_gaf_cnn.ipynb
.venv/bin/python -c "
import nbformat
nb = nbformat.read('notebooks/05_etongue_gaf_cnn.ipynb', as_version=4)
code = [c for c in nb.cells if c.cell_type == 'code']
print('errored:', sum(1 for c in code if any(o.get('output_type')=='error' for o in c.get('outputs', []))))
print('no output:', sum(1 for c in code if not c.get('outputs')))
"
.venv/bin/pytest -q
git add notebooks/05_etongue_gaf_cnn.ipynb README.md
git commit -m "docs: e-tongue notebook with the GAF encoding and the baseline verdict"
```

Both counts must be 0 and the test suite must pass.

---

## Definition of Done

- [ ] `make test` passes with no failures, and the suite has grown by 30 tests (8 + 8 + 6 + 8)
- [ ] `requirements.txt` pins `pyts==0.13.0` and `torchvision==0.28.0`, and `pip install -r requirements.txt` does not move the `torch==2.13.0` pin
- [ ] All 68 traces load as a `(68, 80, 15)` array with zero NaNs, and the class counts match the measured 9/10/9/10/10/10/10
- [ ] Method 3 uses its own label space; `ctp.config.encode_labels` is not called anywhere in the new code
- [ ] Every sample encodes to a `(320, 320)` mosaic with the 16th cell zero-filled — verified on the real data, not assumed
- [ ] The ResNet18 backbone is frozen and in `eval()` mode, and its embeddings are verified deterministic and batch-size-independent by test
- [ ] `results/etongue_cv.json` is committed, with per-fold metrics for **both** methods on identical folds, plus the chance level and the gap analysis
- [ ] Both methods are reported as a mean with a spread over 5 folds, never as a single number
- [ ] The comparison states whether the CNN-versus-baseline gap exceeds the pooled fold-to-fold standard deviation, and the notebook reports the answer even when it is unfavourable to the CNN
- [ ] The pooled spread is a root-mean-square of the two methods' fold standard deviations, never their arithmetic mean, and each method's own spread is reported alongside it
- [ ] If either method sits at the ceiling (mean macro-F1 1.000, zero fold spread), the JSON flags it and notebook 05 states that its zero spread is a ceiling artifact rather than a measured noise floor
- [ ] Both methods are placed against the 1/7 chance level
- [ ] If the baseline scores at or near a perfect 1.000 — which the calibration run expects — notebook 05 carries the feature-ablation ladder and the "separable by this instrument on this day" caveat, so a perfect score is never presented bare
- [ ] The resize cost from 320×320 to 224×224 is computed and reported in notebook 05, not passed over
- [ ] Notebook 05 runs clean from a restarted kernel: zero errored cells, zero cells without output
- [ ] Notebook 06 and the molecular splits are untouched by this plan

## What Plan 4 will need from this plan

- Nothing from method 3 — the Streamlit app is about molecules and does not load any e-tongue artefact.
- The gap Plan 2 left open is still open and belongs to Plan 4: **neither `train_classic.py` nor `train_gnn.py` persists model weights**, and `models/` holds only `.gitkeep`. The app needs a fitted Random Forest and a trained AttentiveFP at startup, so Plan 4's first task must add checkpoint saving (`models/` is gitignored) with documented `make` targets, plus the graceful "run this notebook first" degradation the spec requires when an artefact is missing.
- `streamlit==1.62.0` resolves cleanly against this environment (verified 2026-08-24) and is Plan 4's dependency to add.
