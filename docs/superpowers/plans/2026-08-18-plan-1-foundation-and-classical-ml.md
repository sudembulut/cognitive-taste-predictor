# Cognitive Taste Predictor — Plan 1: Foundation and Classical ML

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data foundation (download, clean, split, featurize) and deliver a working five-class molecular taste classifier with SHAP explanations.

**Architecture:** A `src/ctp/` package holds all reusable logic and is imported by numbered notebooks that narrate the work. Data flows raw XLSX → cleaned parquet → committed split files → feature matrices → trained models → JSON metrics. Splits are generated before and independently of featurization so every model in this and later plans is scored on identical molecules.

**Tech Stack:** Python 3.13, RDKit, Mordred (community fork), scikit-learn, imbalanced-learn, XGBoost, SHAP, pandas, Jupyter.

**Spec:** `docs/superpowers/specs/2026-08-18-cognitive-taste-predictor-design.md`

**Scope of this plan:** Everything the spec describes except Method 2 (GNN), Method 3 (e-tongue), the comparison notebook, and the Streamlit app. Those become Plan 2 and Plan 3 and depend on the interfaces this plan establishes.

## Global Constraints

- Python 3.13 on macOS arm64. Plain `venv` + `pip`. No conda, no Docker.
- Target classes, exactly these five: `bitter`, `sour`, `sweet`, `tasteless`, `umami`. Alphabetical order is the canonical label index order and must not vary.
- `Saltiness`, `Non-sweetness`, `Multitaste`, `Miscellaneous`, and blank labels are excluded from the modeling set.
- Single seed `42`, defined once in `src/ctp/config.py` and used everywhere.
- Nothing is dropped silently. Every exclusion is counted and surfaced in a report object.
- SMOTE and imputation live **inside** a pipeline so they are fitted on training folds only.
- Accuracy is never reported as the headline metric. Macro-F1 is.
- Split files under `data/splits/` are committed. Everything under `data/raw/` and `data/processed/` is gitignored.
- All code, comments, docstrings, and notebook prose in English.

---

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml` | Package metadata, editable install, pytest config |
| `requirements.txt` | Pinned dependency versions |
| `Makefile` | `setup`, `data`, `clean-data`, `splits`, `features`, `train`, `test` targets |
| `.gitignore` | Excludes `.venv/`, `data/raw/`, `data/processed/`, `models/`, checkpoints |
| `src/ctp/config.py` | Paths, seed, class map, canonical class order |
| `src/ctp/data/download.py` | Fetch the three sources into `data/raw/` |
| `src/ctp/data/chemtastes.py` | Load, clean, and map ChemTastesDB to the modeling table |
| `src/ctp/data/bittersweet.py` | Load BitterSweet and strip molecules already in training |
| `src/ctp/splits.py` | Random and scaffold split generation, save/load |
| `src/ctp/features/fingerprints.py` | Morgan and MACCS bit vectors |
| `src/ctp/features/descriptors.py` | Mordred descriptor matrix and numeric coercion |
| `src/ctp/evaluation/metrics.py` | The one shared metric function every model reports through |
| `src/ctp/models/classic.py` | Pipeline builders for LogReg / RF / XGBoost |
| `src/ctp/models/train_classic.py` | Entrypoint: train all combinations, write `results/*.json` |
| `src/ctp/models/validate_external.py` | Entrypoint: overlap-aware BitterSweet validation |
| `notebooks/01_data_acquisition_and_eda.ipynb` | Data story, class distribution, cleaning report |
| `notebooks/02_molecular_featurization.ipynb` | What the representations look like |
| `notebooks/03_classic_ml_and_shap.ipynb` | Results, comparison, SHAP interpretation |
| `tests/` | Unit tests mirroring the `src/ctp/` layout |

---

## Task 1: Project scaffold, dependencies, and config

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore`, `Makefile`
- Create: `src/ctp/__init__.py`, `src/ctp/config.py`
- Create: `src/ctp/data/__init__.py`, `src/ctp/features/__init__.py`, `src/ctp/models/__init__.py`, `src/ctp/evaluation/__init__.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `ctp.config.SEED: int = 42`
  - `ctp.config.PROJECT_ROOT, RAW_DIR, PROCESSED_DIR, SPLITS_DIR, MODELS_DIR, RESULTS_DIR: pathlib.Path`
  - `ctp.config.FEATURES_DIR: pathlib.Path` = `PROCESSED_DIR / "features"`
  - `ctp.config.CLASS_TASTE_MAP: dict[str, str]`
  - `ctp.config.TASTE_CLASSES: list[str]`
  - `ctp.config.set_seed(seed: int = SEED) -> None`
  - `ctp.config.ensure_dirs() -> None`

- [ ] **Step 1: Create the virtual environment and directory skeleton**

```bash
cd ~/Documents/GitHub/cognitive-taste-predictor
python3.13 -m venv .venv
mkdir -p src/ctp/{data,features,models,evaluation} tests notebooks app results
mkdir -p data/{raw,processed,splits} models
touch src/ctp/__init__.py src/ctp/data/__init__.py src/ctp/features/__init__.py \
      src/ctp/models/__init__.py src/ctp/evaluation/__init__.py
```

- [ ] **Step 2: Write `requirements.txt`**

```
# Core scientific stack
numpy==2.5.2
pandas==3.0.5
scipy==1.18.0
pyarrow==25.0.1
openpyxl==3.1.5

# Cheminformatics
rdkit==2026.3.5
mordredcommunity==2.0.7

# Machine learning
scikit-learn==1.9.0
imbalanced-learn==0.14.2
xgboost==3.4.1
shap==0.52.0

# Networking
requests==2.34.2

# Visualisation and notebooks
matplotlib==3.11.1
seaborn==0.13.2
jupyterlab==4.6.3

# Testing
pytest==9.1.1
```

If pip reports that a pinned version does not exist, install the package unpinned,
run `pip freeze | grep <package>`, and write the resolved version back into this
file. Do not leave a dependency unpinned.

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "ctp"
version = "0.1.0"
description = "Cognitive Taste Predictor"
requires-python = ">=3.13"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v"
filterwarnings = ["ignore::DeprecationWarning"]
```

- [ ] **Step 4: Write `.gitignore`**

```
.venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.pytest_cache/
*.egg-info/

data/raw/
data/processed/
models/*
!models/.gitkeep

.DS_Store
```

- [ ] **Step 5: Install dependencies**

```bash
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

Expected: ends with `Successfully installed ctp-0.1.0`. This editable install is what
lets both tests and notebooks do `from ctp.config import ...` with no path hacks.

- [ ] **Step 6: Write the failing test**

Create `tests/test_config.py`:

```python
from ctp import config


def test_taste_classes_are_the_five_targets_in_alphabetical_order():
    assert config.TASTE_CLASSES == ["bitter", "sour", "sweet", "tasteless", "umami"]


def test_class_taste_map_covers_every_target_class_and_nothing_else():
    assert set(config.CLASS_TASTE_MAP.values()) == set(config.TASTE_CLASSES)
    assert "Saltiness" not in config.CLASS_TASTE_MAP
    assert "Multitaste" not in config.CLASS_TASTE_MAP
    assert "Non-sweetness" not in config.CLASS_TASTE_MAP
    assert "Miscellaneous" not in config.CLASS_TASTE_MAP


def test_seed_is_fixed():
    assert config.SEED == 42


def test_paths_are_anchored_at_the_repository_root():
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()
    assert config.RAW_DIR == config.PROJECT_ROOT / "data" / "raw"
    assert config.SPLITS_DIR == config.PROJECT_ROOT / "data" / "splits"
```

- [ ] **Step 7: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.config'`

- [ ] **Step 8: Write `src/ctp/config.py`**

```python
"""Project-wide paths, constants, and seeding.

Every module imports its paths and its seed from here. Nothing else defines them.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
FEATURES_DIR = PROCESSED_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42

# ChemTastesDB "Class taste" values mapped to our labels.
# A value absent from this map is deliberately out of scope:
#   Saltiness      - only 12 molecules, and they are salts that desalting reduces
#                    to bare ions, so structure-based prediction is meaningless.
#   Non-sweetness  - a negative definition, not a taste.
#   Multitaste     - more than one label per molecule; this is a single-label task.
#   Miscellaneous  - unlabeled residue.
CLASS_TASTE_MAP: dict[str, str] = {
    "Bitterness": "bitter",
    "Sourness": "sour",
    "Sweetness": "sweet",
    "Tastelessness": "tasteless",
    "Umaminess": "umami",
}

# Canonical label order. Index in this list IS the integer label everywhere in the
# project, so it must stay alphabetical and must never be reordered.
TASTE_CLASSES: list[str] = sorted(set(CLASS_TASTE_MAP.values()))

# Out-of-scope values kept only so EDA can report what was excluded and why.
EXCLUDED_CLASS_TASTES: tuple[str, ...] = (
    "Saltiness",
    "Non-sweetness",
    "Multitaste",
    "Miscellaneous",
)


def set_seed(seed: int = SEED) -> None:
    """Seed every source of randomness this project uses."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    """Create the data and output directories if they do not exist."""
    for directory in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 9: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: PASS, 4 passed

- [ ] **Step 10: Write the `Makefile`**

```makefile
PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup data clean-data splits features train test lab

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

data:
	$(PY) -m ctp.data.download

clean-data:
	$(PY) -m ctp.data.chemtastes

splits:
	$(PY) -m ctp.splits

features:
	$(PY) -m ctp.features.fingerprints
	$(PY) -m ctp.features.descriptors

train:
	$(PY) -m ctp.models.train_classic

test:
	.venv/bin/pytest

lab:
	.venv/bin/jupyter lab
```

- [ ] **Step 11: Commit**

```bash
touch models/.gitkeep
git add pyproject.toml requirements.txt .gitignore Makefile src tests models/.gitkeep
git commit -m "feat: project scaffold, pinned dependencies, and config module"
```

---

## Task 2: Data downloaders

**Files:**
- Create: `src/ctp/data/download.py`
- Test: `tests/data/test_download.py`

**Interfaces:**
- Consumes: `ctp.config.RAW_DIR`, `ctp.config.ensure_dirs`
- Produces:
  - `download_file(url: str, dest: Path, sha256: str | None = None) -> Path`
  - `download_chemtastes(raw_dir: Path = RAW_DIR) -> Path` → path to `ChemTastesDB_database.xlsx`
  - `download_bittersweet(raw_dir: Path = RAW_DIR) -> list[Path]` → four TSV paths
  - `download_chemsense(raw_dir: Path = RAW_DIR) -> Path` → directory holding 68 `.txt` files
  - `main() -> None`

- [ ] **Step 1: Write the failing test**

Create `tests/data/__init__.py` (empty) and `tests/data/test_download.py`:

```python
import hashlib

import pytest

from ctp.data import download


def test_download_file_writes_content_and_is_idempotent(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200
        headers = {}

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"hello world"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_get(url, stream=False, timeout=None):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(download.requests, "get", fake_get)

    dest = tmp_path / "sub" / "file.txt"
    digest = hashlib.sha256(b"hello world").hexdigest()

    first = download.download_file("http://example.test/f", dest, sha256=digest)
    assert first.read_bytes() == b"hello world"
    assert len(calls) == 1

    # Second call must not hit the network again.
    download.download_file("http://example.test/f", dest, sha256=digest)
    assert len(calls) == 1


def test_download_file_rejects_a_checksum_mismatch_and_leaves_no_file(tmp_path, monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"corrupted"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(download.requests, "get", lambda url, stream=False, timeout=None: FakeResponse())

    dest = tmp_path / "file.txt"
    with pytest.raises(ValueError, match="checksum"):
        download.download_file("http://example.test/f", dest, sha256="0" * 64)

    assert not dest.exists()
    assert not dest.with_suffix(dest.suffix + ".part").exists()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/data/test_download.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.data.download'`

- [ ] **Step 3: Write `src/ctp/data/download.py`**

```python
"""Fetch the three source datasets into data/raw/.

Downloads are idempotent (an existing file is left alone) and atomic (content is
written to a .part file and renamed only after the checksum passes), so an
interrupted run never leaves a half-written file that looks complete.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import requests

from ctp.config import RAW_DIR, ensure_dirs

CHEMTASTES_URL = (
    "https://zenodo.org/api/records/5747393/files/ChemTastesDB_database.xlsx/content"
)
CHEMTASTES_SHA256 = "683bf2eccddf77ac9722547aed4b88e37842307f9145ad953807bcf68ced29f3"

BITTERSWEET_BASE = "https://raw.githubusercontent.com/cosylabiiit/bittersweet/master/data"
BITTERSWEET_FILES = (
    "bitter-train.tsv",
    "bitter-test.tsv",
    "sweet-train.tsv",
    "sweet-test.tsv",
)

CHEMSENSE_TARBALL = (
    "https://github.com/IBM/AI-assisted-chemical-sensing/archive/refs/heads/main.tar.gz"
)
CHEMSENSE_MEMBER_DIR = "src/chemsense/vision/resources/datasets/red_wines"

_CHUNK = 1 << 16


def download_file(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Download `url` to `dest`, skipping the request if `dest` already exists.

    Raises ValueError if `sha256` is given and the downloaded bytes do not match.
    """
    if dest.exists():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()

    try:
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=_CHUNK):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)

        if sha256 is not None and digest.hexdigest() != sha256:
            raise ValueError(
                f"checksum mismatch for {url}: "
                f"expected {sha256}, got {digest.hexdigest()}"
            )
    except Exception:
        part.unlink(missing_ok=True)
        raise

    part.rename(dest)
    return dest


def download_chemtastes(raw_dir: Path = RAW_DIR) -> Path:
    """ChemTastesDB primary spreadsheet (Zenodo DOI 10.5281/zenodo.5747393)."""
    return download_file(
        CHEMTASTES_URL,
        raw_dir / "ChemTastesDB_database.xlsx",
        sha256=CHEMTASTES_SHA256,
    )


def download_bittersweet(raw_dir: Path = RAW_DIR) -> list[Path]:
    """BitterSweet train/test TSVs, used later for overlap-aware external validation.

    No checksum is pinned: these are served from a mutable git branch, so a pinned
    digest would break the download on any upstream commit rather than protect us.
    """
    target = raw_dir / "bittersweet"
    return [
        download_file(f"{BITTERSWEET_BASE}/{name}", target / name)
        for name in BITTERSWEET_FILES
    ]


def download_chemsense(raw_dir: Path = RAW_DIR) -> Path:
    """IBM chemsense red-wine e-tongue traces.

    The repository tarball is fetched once and only the wine directory is extracted;
    pulling 68 files individually would mean 68 requests for the same result.
    """
    target = raw_dir / "chemsense_red_wines"
    if target.exists() and any(target.glob("*.txt")):
        return target

    target.mkdir(parents=True, exist_ok=True)
    response = requests.get(CHEMSENSE_TARBALL, timeout=180)
    response.raise_for_status()

    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or CHEMSENSE_MEMBER_DIR not in member.name:
                continue
            if not member.name.endswith(".txt"):
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            (target / Path(member.name).name).write_bytes(extracted.read())

    return target


def main() -> None:
    ensure_dirs()
    chemtastes = download_chemtastes()
    print(f"ChemTastesDB  -> {chemtastes}")

    bittersweet = download_bittersweet()
    print(f"BitterSweet   -> {bittersweet[0].parent} ({len(bittersweet)} files)")

    chemsense = download_chemsense()
    n_traces = len(list(chemsense.glob("*.txt")))
    print(f"IBM chemsense -> {chemsense} ({n_traces} traces)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/data/test_download.py -v`
Expected: PASS, 2 passed

- [ ] **Step 5: Actually download the data**

Run: `make data`

Expected output:
```
ChemTastesDB  -> .../data/raw/ChemTastesDB_database.xlsx
BitterSweet   -> .../data/raw/bittersweet (4 files)
IBM chemsense -> .../data/raw/chemsense_red_wines (68 traces)
```

If the checksum for ChemTastesDB fails, do not edit the constant to match. Stop and
report it — a changed digest means Zenodo published a new revision and the
class counts this plan is built on need re-verification.

- [ ] **Step 6: Verify the downloads landed correctly**

```bash
.venv/bin/python -c "
import pandas as pd
from ctp.config import RAW_DIR
df = pd.read_excel(RAW_DIR / 'ChemTastesDB_database.xlsx', sheet_name='database')
print(df.shape)
print(sorted(df['Class taste'].dropna().unique()))
"
```

Expected: `(2947, 8)` and the nine class values including `Saltiness`.

- [ ] **Step 7: Commit**

```bash
git add src/ctp/data/download.py tests/data
git commit -m "feat: idempotent, checksum-verified downloaders for all three sources"
```

---

## Task 3: ChemTastesDB cleaning pipeline

**Files:**
- Create: `src/ctp/data/chemtastes.py`
- Test: `tests/data/test_chemtastes.py`

**Interfaces:**
- Consumes: `ctp.config.CLASS_TASTE_MAP`, `TASTE_CLASSES`, `RAW_DIR`, `PROCESSED_DIR`
- Produces:
  - `CleaningReport` dataclass with fields `n_input, n_missing_label, n_out_of_scope, n_parse_failed, n_duplicates_removed, n_conflicting_removed, n_output, class_counts, excluded_counts`, plus `CleaningReport.summary() -> str`
  - `load_raw(path: Path | None = None) -> pd.DataFrame`
  - `largest_fragment_smiles(smiles: str) -> str | None`
  - `clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]`
  - `build(path: Path | None = None, out: Path | None = None) -> tuple[pd.DataFrame, CleaningReport]`
  - Output parquet columns: `id, name, smiles_canonical, taste, pubchem_cid`
  - `main() -> None`

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_chemtastes.py`:

```python
import pandas as pd
import pytest

from ctp.data import chemtastes


def make_raw(rows):
    """Build a frame shaped like the real ChemTastesDB sheet."""
    return pd.DataFrame(
        rows,
        columns=["ID", "Name", "PubChem CID", "canonical SMILES", "Class taste"],
    )


def test_largest_fragment_keeps_the_organic_part_of_a_salt():
    assert chemtastes.largest_fragment_smiles("[Na+].[O-]C(=O)c1ccccc1") == "O=C([O-])c1ccccc1"


def test_largest_fragment_returns_none_for_unparseable_input():
    assert chemtastes.largest_fragment_smiles("not-a-molecule") is None


def test_clean_drops_out_of_scope_classes():
    raw = make_raw([
        ("0001", "Caffeine", 2519, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Bitterness"),
        ("0002", "Salt", 5234, "[Na+].[Cl-]", "Saltiness"),
        ("0003", "Something", 1, "CCO", "Multitaste"),
    ])
    out, report = chemtastes.clean(raw)

    assert list(out["taste"]) == ["bitter"]
    assert report.n_out_of_scope == 2
    assert report.excluded_counts["Saltiness"] == 1


def test_clean_deduplicates_molecules_that_differ_only_in_smiles_spelling():
    raw = make_raw([
        ("0001", "Benzene A", 1, "c1ccccc1", "Bitterness"),
        ("0002", "Benzene B", 1, "C1=CC=CC=C1", "Bitterness"),
    ])
    out, report = chemtastes.clean(raw)

    assert len(out) == 1
    assert report.n_duplicates_removed == 1


def test_clean_drops_a_molecule_labelled_with_two_different_tastes():
    raw = make_raw([
        ("0001", "Thing A", 1, "CCO", "Bitterness"),
        ("0002", "Thing B", 1, "CCO", "Sweetness"),
        ("0003", "Caffeine", 2, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Bitterness"),
    ])
    out, report = chemtastes.clean(raw)

    assert list(out["taste"]) == ["bitter"]
    assert list(out["name"]) == ["Caffeine"]
    assert report.n_conflicting_removed == 2


def test_clean_counts_unparseable_smiles_instead_of_silently_dropping_them():
    raw = make_raw([
        ("0001", "Broken", 1, "this is not smiles", "Bitterness"),
        ("0002", "Caffeine", 2, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Bitterness"),
    ])
    out, report = chemtastes.clean(raw)

    assert len(out) == 1
    assert report.n_parse_failed == 1


def test_clean_counts_missing_labels():
    raw = make_raw([
        ("0001", "Unlabelled", 1, "CCO", None),
        ("0002", "Caffeine", 2, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Bitterness"),
    ])
    out, report = chemtastes.clean(raw)

    assert len(out) == 1
    assert report.n_missing_label == 1


def test_report_accounts_for_every_input_row():
    raw = make_raw([
        ("0001", "Caffeine", 1, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Bitterness"),
        ("0002", "Salt", 2, "[Na+].[Cl-]", "Saltiness"),
        ("0003", "Broken", 3, "xxx", "Sweetness"),
        ("0004", "Unlabelled", 4, "CCO", None),
    ])
    out, report = chemtastes.clean(raw)

    accounted = (
        report.n_output
        + report.n_missing_label
        + report.n_out_of_scope
        + report.n_parse_failed
        + report.n_duplicates_removed
        + report.n_conflicting_removed
    )
    assert accounted == report.n_input
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/data/test_chemtastes.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.data.chemtastes'`

- [ ] **Step 3: Write `src/ctp/data/chemtastes.py`**

```python
"""Turn the raw ChemTastesDB spreadsheet into the modeling table.

Every row that leaves the pipeline is counted in a CleaningReport. The report is
the point: "we started with 2947 rows and modelled N" is only a defensible
sentence if the difference is itemised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from ctp.config import (
    CLASS_TASTE_MAP,
    PROCESSED_DIR,
    RAW_DIR,
    TASTE_CLASSES,
)

# RDKit logs a warning per unparseable SMILES. We count them ourselves and report
# the total, so the per-molecule noise adds nothing.
RDLogger.DisableLog("rdApp.*")

_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()

RAW_FILENAME = "ChemTastesDB_database.xlsx"
RAW_SHEET = "database"
OUTPUT_FILENAME = "tastants.parquet"


@dataclass
class CleaningReport:
    """A full account of what happened to every input row."""

    n_input: int = 0
    n_missing_label: int = 0
    n_out_of_scope: int = 0
    n_parse_failed: int = 0
    n_duplicates_removed: int = 0
    n_conflicting_removed: int = 0
    n_output: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    excluded_counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"input rows                  {self.n_input:>6}",
            f"  missing label             {self.n_missing_label:>6}",
            f"  out-of-scope class        {self.n_out_of_scope:>6}",
            f"  unparseable SMILES        {self.n_parse_failed:>6}",
            f"  duplicate structures      {self.n_duplicates_removed:>6}",
            f"  conflicting labels        {self.n_conflicting_removed:>6}",
            f"output rows                 {self.n_output:>6}",
            "",
            "class counts:",
        ]
        lines += [f"  {name:<12} {count:>6}" for name, count in sorted(self.class_counts.items())]
        if self.excluded_counts:
            lines += ["", "excluded classes:"]
            lines += [
                f"  {name:<14} {count:>6}"
                for name, count in sorted(self.excluded_counts.items())
            ]
        return "\n".join(lines)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the ChemTastesDB sheet exactly as published."""
    path = path or RAW_DIR / RAW_FILENAME
    return pd.read_excel(path, sheet_name=RAW_SHEET)


def largest_fragment_smiles(smiles: str) -> str | None:
    """Canonical SMILES of the largest fragment, or None if the input will not parse.

    Multi-component entries in ChemTastesDB are usually a tastant paired with a
    counter-ion (sodium benzoate, potassium acesulfame). The counter-ion carries no
    structural information about taste, and keeping it would make two salts of the
    same acid look like two different molecules.
    """
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(_LARGEST_FRAGMENT.choose(mol))


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the full cleaning pipeline and return the table plus its report."""
    report = CleaningReport(n_input=len(df))

    labels = df["Class taste"]

    missing = labels.isna()
    report.n_missing_label = int(missing.sum())
    working = df.loc[~missing].copy()

    in_scope = working["Class taste"].isin(CLASS_TASTE_MAP)
    excluded = working.loc[~in_scope, "Class taste"]
    report.n_out_of_scope = int(len(excluded))
    report.excluded_counts = {str(k): int(v) for k, v in excluded.value_counts().items()}
    working = working.loc[in_scope].copy()

    working["taste"] = working["Class taste"].map(CLASS_TASTE_MAP)
    working["smiles_canonical"] = working["canonical SMILES"].map(largest_fragment_smiles)

    unparseable = working["smiles_canonical"].isna()
    report.n_parse_failed = int(unparseable.sum())
    working = working.loc[~unparseable].copy()

    # A structure annotated with two different tastes is a data conflict we cannot
    # resolve, so every row involved is removed rather than one being picked.
    tastes_per_structure = working.groupby("smiles_canonical")["taste"].nunique()
    conflicted = set(tastes_per_structure[tastes_per_structure > 1].index)
    is_conflicted = working["smiles_canonical"].isin(conflicted)
    report.n_conflicting_removed = int(is_conflicted.sum())
    working = working.loc[~is_conflicted].copy()

    before_dedup = len(working)
    working = working.drop_duplicates(subset="smiles_canonical", keep="first").copy()
    report.n_duplicates_removed = before_dedup - len(working)

    out = pd.DataFrame(
        {
            "id": working["ID"].astype(str),
            "name": working["Name"].astype(str),
            "smiles_canonical": working["smiles_canonical"],
            "taste": pd.Categorical(working["taste"], categories=TASTE_CLASSES),
            "pubchem_cid": working["PubChem CID"],
        }
    ).reset_index(drop=True)

    report.n_output = len(out)
    report.class_counts = {
        str(k): int(v) for k, v in out["taste"].value_counts().items() if v > 0
    }
    return out, report


def build(path: Path | None = None, out: Path | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Load, clean, and persist the modeling table."""
    out = out or PROCESSED_DIR / OUTPUT_FILENAME
    frame, report = clean(load_raw(path))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    return frame, report


def main() -> None:
    frame, report = build()
    print(report.summary())
    print(f"\nwrote {len(frame)} rows to {PROCESSED_DIR / OUTPUT_FILENAME}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/data/test_chemtastes.py -v`
Expected: PASS, 7 passed

- [ ] **Step 5: Run the pipeline on the real data**

Run: `make clean-data`

Expected: a report accounting for all 2947 rows. Based on a dry run of this pipeline
on 2026-08-18, expect approximately:

```
input rows                    2947
  missing label                  3
  out-of-scope class           445
  unparseable SMILES             0
  duplicate structures         ~184
  conflicting labels           ~50
output rows                  ~2265

class counts:
  bitter        ~1090
  sour            ~37
  sweet          ~895
  tasteless      ~190
  umami           ~88
```

Exact numbers depend on RDKit's version, so treat these as a sanity range, not a
target. What must hold exactly: 2947 input rows, 3 missing labels, 445 out-of-scope,
and every row accounted for. If output falls below 2000 or above 2500, stop and
investigate before continuing.

- [ ] **Step 6: Commit**

```bash
git add src/ctp/data/chemtastes.py tests/data/test_chemtastes.py
git commit -m "feat: ChemTastesDB cleaning pipeline with full exclusion accounting"
```

---

## Task 4: Random and scaffold splits

**Files:**
- Create: `src/ctp/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Consumes: `ctp.config.SEED`, `SPLITS_DIR`, `PROCESSED_DIR`; the `tastants.parquet` columns `id`, `smiles_canonical`, `taste`
- Produces:
  - `Split = dict[str, list[str]]` with keys exactly `"train"`, `"val"`, `"test"`, values are lists of `id`
  - `random_split(df, seed=SEED, val_frac=0.15, test_frac=0.15) -> Split`
  - `scaffold_split(df, seed=SEED, val_frac=0.15, test_frac=0.15) -> Split`
  - `save_split(split: Split, path: Path) -> None`
  - `load_split(path: Path) -> Split`
  - `split_frame(df, split, fold) -> pd.DataFrame`
  - Files written: `data/splits/random.json`, `data/splits/scaffold.json`
  - `main() -> None`

- [ ] **Step 1: Write the failing test**

Create `tests/test_splits.py`:

```python
import json

import pandas as pd
import pytest

from ctp import splits
from ctp.config import SEED


@pytest.fixture
def frame():
    """120 molecules across 3 tastes, with repeated scaffolds and some acyclics."""
    rows = []
    cyclic = ["c1ccccc1", "C1CCCCC1", "c1ccncc1", "c1ccc2ccccc2c1"]
    for i in range(120):
        if i % 4 == 0:
            smiles = "C" * (i // 4 + 1) + "O"  # acyclic, no Murcko scaffold
        else:
            smiles = cyclic[i % len(cyclic)]
        rows.append(
            {
                "id": f"{i:04d}",
                "smiles_canonical": smiles,
                "taste": ["bitter", "sweet", "umami"][i % 3],
            }
        )
    return pd.DataFrame(rows)


def test_random_split_folds_are_disjoint_and_cover_everything(frame):
    split = splits.random_split(frame, seed=SEED)

    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    assert train & val == set()
    assert train & test == set()
    assert val & test == set()
    assert train | val | test == set(frame["id"])


def test_random_split_is_deterministic_for_a_fixed_seed(frame):
    assert splits.random_split(frame, seed=SEED) == splits.random_split(frame, seed=SEED)


def test_random_split_preserves_class_proportions(frame):
    split = splits.random_split(frame, seed=SEED)
    overall = frame["taste"].value_counts(normalize=True)

    for fold in ("train", "val", "test"):
        subset = frame[frame["id"].isin(split[fold])]
        share = subset["taste"].value_counts(normalize=True)
        for taste in overall.index:
            assert abs(share.get(taste, 0) - overall[taste]) < 0.15


def test_scaffold_split_never_puts_one_scaffold_in_two_folds(frame):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    split = splits.scaffold_split(frame, seed=SEED)
    fold_of = {mid: fold for fold, ids in split.items() for mid in ids}

    scaffold_folds: dict[str, set[str]] = {}
    for _, row in frame.iterrows():
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=Chem.MolFromSmiles(row["smiles_canonical"])
        )
        if scaffold == "":
            continue  # acyclic molecules are split randomly by design
        scaffold_folds.setdefault(scaffold, set()).add(fold_of[row["id"]])

    for scaffold, folds in scaffold_folds.items():
        assert len(folds) == 1, f"scaffold {scaffold} leaked across {folds}"


def test_scaffold_split_folds_are_disjoint_and_cover_everything(frame):
    split = splits.scaffold_split(frame, seed=SEED)

    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    assert train & val == set()
    assert train & test == set()
    assert val & test == set()
    assert train | val | test == set(frame["id"])


def test_save_and_load_round_trip(tmp_path, frame):
    split = splits.random_split(frame, seed=SEED)
    path = tmp_path / "random.json"

    splits.save_split(split, path)
    assert json.loads(path.read_text()).keys() == {"train", "val", "test"}
    assert splits.load_split(path) == split


def test_split_frame_returns_only_the_requested_fold(frame):
    split = splits.random_split(frame, seed=SEED)
    subset = splits.split_frame(frame, split, "test")

    assert set(subset["id"]) == set(split["test"])
    assert len(subset) == len(split["test"])
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_splits.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.splits'`

- [ ] **Step 3: Write `src/ctp/splits.py`**

```python
"""Canonical train/val/test assignments.

Splits are generated once, before and independently of featurization, and written
to disk as molecule-id lists. Every model in every plan reads the same files, so
"the GNN beat Random Forest" compares two numbers measured on the same molecules.

Two split strategies are produced:

random   - stratified by taste. Comparable to published literature.
scaffold - Bemis-Murcko scaffold grouping. Under a random split, close analogues of
           one skeleton land in both train and test and scores inflate; a scaffold
           split measures generalisation to skeletons the model has never seen.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from ctp.config import PROCESSED_DIR, SEED, SPLITS_DIR

RDLogger.DisableLog("rdApp.*")

Split = dict[str, list[str]]

FOLDS = ("train", "val", "test")


def _sorted_split(assignment: dict[str, list[str]]) -> Split:
    return {fold: sorted(assignment[fold]) for fold in FOLDS}


def random_split(
    df: pd.DataFrame,
    seed: int = SEED,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Split:
    """Stratified three-way split: each taste is divided in the same proportions."""
    rng = random.Random(seed)
    assignment: dict[str, list[str]] = {fold: [] for fold in FOLDS}

    for _, group in df.groupby("taste", observed=True):
        ids = sorted(group["id"].astype(str))
        rng.shuffle(ids)

        n = len(ids)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))

        assignment["test"].extend(ids[:n_test])
        assignment["val"].extend(ids[n_test : n_test + n_val])
        assignment["train"].extend(ids[n_test + n_val :])

    return _sorted_split(assignment)


def _murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def scaffold_split(
    df: pd.DataFrame,
    seed: int = SEED,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Split:
    """Group molecules by Bemis-Murcko scaffold, then fill folds largest-group-first.

    Acyclic molecules (sugars, amino acids, short-chain acids) have no Murcko
    scaffold at all - RDKit returns an empty string for roughly one molecule in
    seven here. Treating them as a single scaffold group would dump 14% of the data
    into one fold. Since "generalise to an unseen scaffold" is undefined for a
    molecule that has none, they are distributed at random instead.
    """
    rng = random.Random(seed)

    scaffolds: dict[str, list[str]] = defaultdict(list)
    acyclic: list[str] = []
    for _, row in df.iterrows():
        molecule_id = str(row["id"])
        scaffold = _murcko_scaffold(row["smiles_canonical"])
        if scaffold == "":
            acyclic.append(molecule_id)
        else:
            scaffolds[scaffold].append(molecule_id)

    n_total = len(df)
    quota = {
        "test": int(round(n_total * test_frac)),
        "val": int(round(n_total * val_frac)),
    }
    quota["train"] = n_total - quota["test"] - quota["val"]

    assignment: dict[str, list[str]] = {fold: [] for fold in FOLDS}
    priority = {"train": 0, "val": 1, "test": 2}

    def neediest_fold() -> str:
        """The fold furthest below its quota; ties go to train, then val, then test."""
        return min(FOLDS, key=lambda f: (len(assignment[f]) - quota[f], priority[f]))

    # Largest groups first: a big scaffold family placed late would overshoot a
    # small fold and force the split badly out of balance.
    for ids in sorted(scaffolds.values(), key=lambda group: (-len(group), group[0])):
        assignment[neediest_fold()].extend(ids)

    rng.shuffle(acyclic)
    for molecule_id in acyclic:
        assignment[neediest_fold()].append(molecule_id)

    return _sorted_split(assignment)


def save_split(split: Split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n")


def load_split(path: Path) -> Split:
    return json.loads(Path(path).read_text())


def split_frame(df: pd.DataFrame, split: Split, fold: str) -> pd.DataFrame:
    """Rows of `df` belonging to `fold`, in the frame's original order."""
    ids = set(split[fold])
    return df[df["id"].astype(str).isin(ids)].reset_index(drop=True)


def main() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")

    for name, builder in (("random", random_split), ("scaffold", scaffold_split)):
        split = builder(df)
        path = SPLITS_DIR / f"{name}.json"
        save_split(split, path)
        sizes = {fold: len(split[fold]) for fold in FOLDS}
        print(f"{name:<9} {sizes}  -> {path}")

        subset_counts = {
            fold: split_frame(df, split, fold)["taste"].value_counts().to_dict()
            for fold in FOLDS
        }
        for fold, counts in subset_counts.items():
            print(f"  {fold:<6} {counts}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/test_splits.py -v`
Expected: PASS, 7 passed

- [ ] **Step 5: Generate the real splits**

Run: `make splits`

Expected: roughly `{'train': ~1585, 'val': ~340, 'test': ~340}` for both strategies,
with per-fold class counts printed. Check that `sour` has at least 3 molecules in
each of val and test — with 37 total it will be thin, and if a fold gets zero the
per-class F1 for `sour` is undefined and must be reported as such rather than as 0.

- [ ] **Step 6: Commit the code and the split files**

The split files are committed deliberately: they are what makes the test set stable
across clones, across machines, and across the later plans.

```bash
git add src/ctp/splits.py tests/test_splits.py data/splits/random.json data/splits/scaffold.json
git commit -m "feat: stratified random and Bemis-Murcko scaffold splits"
```

---

## Task 5: EDA notebook

**Files:**
- Create: `notebooks/01_data_acquisition_and_eda.ipynb`

**Interfaces:**
- Consumes: `ctp.data.chemtastes.build`, `ctp.splits.load_split`, `ctp.splits.split_frame`, `ctp.config`
- Produces: no code interface. Deliverable is the narrative, the figures, and the stated cleaning account.

- [ ] **Step 1: Create the notebook and set the narrative structure**

```bash
.venv/bin/jupyter lab
```

Create `notebooks/01_data_acquisition_and_eda.ipynb` with these sections as markdown
headers, each followed by the code cells described below:

1. *What this notebook establishes*
2. *The raw database*
3. *Why five classes and not nine*
4. *The cleaning account*
5. *Class imbalance*
6. *Structural diversity*
7. *The splits*

- [ ] **Step 2: Section 2 — load and describe the raw sheet**

```python
import pandas as pd
import matplotlib.pyplot as plt

from ctp.config import CLASS_TASTE_MAP, EXCLUDED_CLASS_TASTES, RAW_DIR, SPLITS_DIR
from ctp.data import chemtastes
from ctp import splits

raw = chemtastes.load_raw()
print(raw.shape)
raw.head()
```

```python
raw["Class taste"].value_counts(dropna=False)
```

- [ ] **Step 3: Section 3 — show what is excluded and say why**

```python
counts = raw["Class taste"].value_counts(dropna=False)
scope = pd.DataFrame({
    "count": counts,
    "in scope": [str(idx) in CLASS_TASTE_MAP for idx in counts.index],
})
scope
```

Follow it with a markdown cell stating, in prose: `Non-sweetness` is a negative
definition rather than a taste; `Multitaste` carries more than one label and this is
a single-label task; `Miscellaneous` is unlabeled residue; and `Saltiness` holds only
12 molecules which are themselves salts, so the desalting step reduces them to bare
ions on which structure-based prediction is meaningless. Name the exclusion of
`Saltiness` explicitly as a judgement call, not an oversight.

- [ ] **Step 4: Section 4 — run the cleaning pipeline and print the full account**

```python
tastants, report = chemtastes.build()
print(report.summary())
```

Add a markdown cell that reads the numbers back in prose, including the count of
duplicate structures removed by desalting and the count of conflicting labels.

- [ ] **Step 5: Section 5 — visualise the imbalance**

```python
fig, ax = plt.subplots(figsize=(7, 4))
order = tastants["taste"].value_counts().index
tastants["taste"].value_counts().loc[order].plot.bar(ax=ax, color="#4C72B0")
ax.set_ylabel("molecules")
ax.set_xlabel("")
ax.set_title("Class distribution after cleaning")
for i, v in enumerate(tastants["taste"].value_counts().loc[order]):
    ax.text(i, v, str(v), ha="center", va="bottom")
plt.tight_layout()
```

Add a markdown cell noting the imbalance ratio between the largest and smallest
class, and stating that this is why macro-F1 rather than accuracy is the headline
metric for the rest of the project.

- [ ] **Step 6: Section 6 — structural diversity**

```python
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem.Scaffolds import MurckoScaffold

tastants["mol"] = tastants["smiles_canonical"].map(Chem.MolFromSmiles)
tastants["mol_weight"] = tastants["mol"].map(Descriptors.MolWt)
tastants["logp"] = tastants["mol"].map(Descriptors.MolLogP)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for taste in sorted(tastants["taste"].dropna().unique()):
    subset = tastants[tastants["taste"] == taste]
    axes[0].hist(subset["mol_weight"], bins=40, alpha=0.5, label=taste)
    axes[1].hist(subset["logp"], bins=40, alpha=0.5, label=taste)
axes[0].set_xlabel("molecular weight"); axes[0].legend()
axes[1].set_xlabel("logP"); axes[1].legend()
plt.tight_layout()
```

```python
scaffolds = tastants["smiles_canonical"].map(
    lambda s: MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
)
print("distinct scaffolds:", scaffolds.nunique())
print("acyclic (no scaffold):", (scaffolds == "").sum())
scaffolds.value_counts().head(10)
```

Add a markdown cell connecting this to the literature claim that bitter molecules
tend to be heavier and more hydrophobic than sweet ones — and say whether the plot
supports it, including if it does not.

- [ ] **Step 7: Section 7 — show the splits and prove they are clean**

```python
random_split = splits.load_split(SPLITS_DIR / "random.json")
scaffold_split = splits.load_split(SPLITS_DIR / "scaffold.json")

rows = []
for name, split in (("random", random_split), ("scaffold", scaffold_split)):
    for fold in ("train", "val", "test"):
        counts = splits.split_frame(tastants, split, fold)["taste"].value_counts()
        rows.append({"split": name, "fold": fold, "n": int(counts.sum()), **counts.to_dict()})
pd.DataFrame(rows)
```

```python
for name, split in (("random", random_split), ("scaffold", scaffold_split)):
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    assert not (train & val) and not (train & test) and not (val & test)
    print(f"{name}: folds disjoint, {len(train | val | test)} molecules total")
```

- [ ] **Step 8: Restart the kernel and run every cell top to bottom**

In JupyterLab: Kernel → Restart Kernel and Run All Cells.
Expected: no errors, every figure renders. A notebook that only works when run out
of order is not a deliverable.

- [ ] **Step 9: Commit**

```bash
git add notebooks/01_data_acquisition_and_eda.ipynb
git commit -m "docs: EDA notebook with cleaning account and split verification"
```

---

## Task 6: Molecular featurization

**Files:**
- Create: `src/ctp/features/fingerprints.py`, `src/ctp/features/descriptors.py`
- Create: `notebooks/02_molecular_featurization.ipynb`
- Test: `tests/features/test_fingerprints.py`, `tests/features/test_descriptors.py`

**Interfaces:**
- Consumes: `ctp.config.PROCESSED_DIR`; `tastants.parquet` column `smiles_canonical`
- Produces:
  - `fingerprints.morgan_fingerprint(smiles: str, n_bits: int = 1024, radius: int = 2) -> np.ndarray` — `uint8`, shape `(n_bits,)`
  - `fingerprints.maccs_keys(smiles: str) -> np.ndarray` — `uint8`, shape `(167,)`
  - `fingerprints.featurize(smiles: Sequence[str], kind: str = "morgan", **kwargs) -> np.ndarray` — shape `(n, n_bits)`; `kind` is `"morgan"` or `"maccs"`
  - `descriptors.compute(smiles: Sequence[str], n_jobs: int = 1) -> pd.DataFrame` — raw Mordred output coerced to numeric, NaN where uncomputable
  - `descriptors.drop_sparse_columns(df: pd.DataFrame, max_missing: float = 0.2) -> pd.DataFrame`
  - Files written: `data/processed/features/morgan_1024.npy`, `maccs.npy`, `mordred.parquet`, and `feature_index.json` (the `id` order every matrix row corresponds to)
  - `fingerprints.main()`, `descriptors.main()`

- [ ] **Step 1: Write the failing fingerprint test**

Create `tests/features/__init__.py` (empty) and `tests/features/test_fingerprints.py`:

```python
import numpy as np
import pytest

from ctp.features import fingerprints


def test_morgan_fingerprint_has_the_requested_shape_and_dtype():
    fp = fingerprints.morgan_fingerprint("CCO")

    assert fp.shape == (1024,)
    assert fp.dtype == np.uint8
    assert set(np.unique(fp)) <= {0, 1}


def test_morgan_fingerprint_is_deterministic():
    first = fingerprints.morgan_fingerprint("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    second = fingerprints.morgan_fingerprint("Cn1cnc2c1c(=O)n(C)c(=O)n2C")

    assert np.array_equal(first, second)


def test_different_molecules_give_different_fingerprints():
    ethanol = fingerprints.morgan_fingerprint("CCO")
    benzene = fingerprints.morgan_fingerprint("c1ccccc1")

    assert not np.array_equal(ethanol, benzene)


def test_maccs_keys_are_167_bits():
    keys = fingerprints.maccs_keys("CCO")

    assert keys.shape == (167,)
    assert keys.dtype == np.uint8


def test_featurize_stacks_rows_in_input_order():
    matrix = fingerprints.featurize(["CCO", "c1ccccc1"], kind="morgan")

    assert matrix.shape == (2, 1024)
    assert np.array_equal(matrix[0], fingerprints.morgan_fingerprint("CCO"))
    assert np.array_equal(matrix[1], fingerprints.morgan_fingerprint("c1ccccc1"))


def test_featurize_rejects_an_unknown_kind():
    with pytest.raises(ValueError, match="unknown fingerprint kind"):
        fingerprints.featurize(["CCO"], kind="nonsense")


def test_unparseable_smiles_raises_rather_than_returning_a_zero_vector():
    # A silent zero vector would be indistinguishable from a real all-zero
    # fingerprint and would poison training without any visible failure.
    with pytest.raises(ValueError, match="could not parse"):
        fingerprints.morgan_fingerprint("not a molecule")
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/features/test_fingerprints.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.features.fingerprints'`

- [ ] **Step 3: Write `src/ctp/features/fingerprints.py`**

```python
"""Bit-vector molecular representations.

Morgan (ECFP) fingerprints encode which circular substructures are present around
each atom; MACCS keys answer 167 fixed yes/no questions about functional groups.
Both are the classical input to tree models for structure-property prediction.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from ctp.config import FEATURES_DIR, PROCESSED_DIR

RDLogger.DisableLog("rdApp.*")

MORGAN_BITS = 1024
MORGAN_RADIUS = 2


def _mol_or_raise(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES: {smiles!r}")
    return mol


def morgan_fingerprint(
    smiles: str,
    n_bits: int = MORGAN_BITS,
    radius: int = MORGAN_RADIUS,
) -> np.ndarray:
    """Morgan/ECFP bit vector for one molecule."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return generator.GetFingerprintAsNumPy(_mol_or_raise(smiles)).astype(np.uint8)


def maccs_keys(smiles: str) -> np.ndarray:
    """167-bit MACCS structural key vector for one molecule."""
    return np.array(MACCSkeys.GenMACCSKeys(_mol_or_raise(smiles)), dtype=np.uint8)


def featurize(smiles: Sequence[str], kind: str = "morgan", **kwargs) -> np.ndarray:
    """Stack fingerprints for a sequence of SMILES, preserving input order."""
    if kind == "morgan":
        rows = [morgan_fingerprint(s, **kwargs) for s in smiles]
    elif kind == "maccs":
        rows = [maccs_keys(s) for s in smiles]
    else:
        raise ValueError(f"unknown fingerprint kind: {kind!r}")
    return np.vstack(rows)


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    smiles = df["smiles_canonical"].tolist()

    morgan = featurize(smiles, kind="morgan")
    np.save(FEATURES_DIR / f"morgan_{MORGAN_BITS}.npy", morgan)
    print(f"morgan  {morgan.shape} -> {FEATURES_DIR / f'morgan_{MORGAN_BITS}.npy'}")

    maccs = featurize(smiles, kind="maccs")
    np.save(FEATURES_DIR / "maccs.npy", maccs)
    print(f"maccs   {maccs.shape} -> {FEATURES_DIR / 'maccs.npy'}")

    # Every feature matrix is row-aligned to this id list. Without it, a matrix on
    # disk is just numbers with no way to know which molecule each row describes.
    index_path = FEATURES_DIR / "feature_index.json"
    index_path.write_text(json.dumps(df["id"].astype(str).tolist(), indent=2) + "\n")
    print(f"index   {len(df)} ids -> {index_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/features/test_fingerprints.py -v`
Expected: PASS, 7 passed

- [ ] **Step 5: Write the failing descriptor test**

Create `tests/features/test_descriptors.py`:

```python
import numpy as np
import pandas as pd

from ctp.features import descriptors


def test_compute_returns_one_row_per_molecule():
    out = descriptors.compute(["CCO", "c1ccccc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"])

    assert len(out) == 3
    assert out.shape[1] > 1000


def test_compute_coerces_uncomputable_cells_to_nan_rather_than_strings():
    out = descriptors.compute(["CCO", "c1ccccc1"])

    assert all(np.issubdtype(dtype, np.number) for dtype in out.dtypes)


def test_compute_is_deterministic():
    first = descriptors.compute(["CCO"])
    second = descriptors.compute(["CCO"])

    pd.testing.assert_frame_equal(first, second)


def test_drop_sparse_columns_removes_columns_above_the_missing_threshold():
    df = pd.DataFrame({
        "keep": [1.0, 2.0, 3.0, 4.0, 5.0],
        "drop": [1.0, np.nan, np.nan, np.nan, np.nan],
        "edge": [1.0, 2.0, 3.0, 4.0, np.nan],
    })

    out = descriptors.drop_sparse_columns(df, max_missing=0.2)

    assert list(out.columns) == ["keep", "edge"]
```

- [ ] **Step 6: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/features/test_descriptors.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.features.descriptors'`

- [ ] **Step 7: Write `src/ctp/features/descriptors.py`**

```python
"""Mordred physicochemical and topological descriptors.

Mordred computes ~1600 2D descriptors per molecule. Where a descriptor cannot be
computed it returns an error object rather than a number, so pandas infers an
object dtype and a naive `.values` would hand strings to scikit-learn. Everything
is coerced to numeric here, once, with failures becoming NaN for the pipeline's
imputer to handle on training folds only.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from mordred import Calculator, descriptors as mordred_descriptors
from rdkit import Chem, RDLogger

from ctp.config import FEATURES_DIR, PROCESSED_DIR

RDLogger.DisableLog("rdApp.*")

_CALCULATOR = Calculator(mordred_descriptors, ignore_3D=True)


def compute(smiles: Sequence[str], n_jobs: int = 1) -> pd.DataFrame:
    """Descriptor matrix for a sequence of SMILES, coerced to numeric dtypes."""
    mols = []
    for entry in smiles:
        mol = Chem.MolFromSmiles(entry)
        if mol is None:
            raise ValueError(f"could not parse SMILES: {entry!r}")
        mols.append(mol)

    raw = _CALCULATOR.pandas(mols, nproc=n_jobs, quiet=True)
    return raw.apply(pd.to_numeric, errors="coerce").reset_index(drop=True)


def drop_sparse_columns(df: pd.DataFrame, max_missing: float = 0.2) -> pd.DataFrame:
    """Drop descriptor columns that are missing for more than `max_missing` of rows.

    A column that fails on a quarter of the dataset carries more imputation
    artefact than signal, so it is removed outright instead of being filled in.
    """
    keep = df.columns[df.isna().mean() <= max_missing]
    return df[keep]


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")

    raw = compute(df["smiles_canonical"].tolist())
    print(f"computed {raw.shape[1]} descriptors for {raw.shape[0]} molecules")
    print(f"non-numeric cells coerced to NaN: {int(raw.isna().sum().sum())}")

    kept = drop_sparse_columns(raw)
    print(f"kept {kept.shape[1]} columns after dropping sparse ones")

    out = FEATURES_DIR / "mordred.parquet"
    kept.to_parquet(out, index=False)
    print(f"mordred {kept.shape} -> {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 8: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/features/test_descriptors.py -v`
Expected: PASS, 4 passed

- [ ] **Step 9: Generate the real feature matrices**

Run: `make features`

Expected: Morgan `(~2265, 1024)`, MACCS `(~2265, 167)`, Mordred computes 1613
descriptors and keeps somewhere near 1100–1400 after sparse-column removal. Mordred
takes roughly 1–3 minutes on this dataset; if it appears to hang past ten minutes,
interrupt and re-run with `n_jobs=1` explicitly before investigating further.

- [ ] **Step 10: Build `notebooks/02_molecular_featurization.ipynb`**

Sections, each with the code beneath it:

1. *Three ways to describe the same molecule* — take caffeine and show its Morgan
   bit count, MACCS bit count, and a handful of named Mordred descriptors side by side:

```python
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

from ctp.features import descriptors, fingerprints

caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
Draw.MolToImage(Chem.MolFromSmiles(caffeine), size=(300, 200))
```

```python
morgan = fingerprints.morgan_fingerprint(caffeine)
maccs = fingerprints.maccs_keys(caffeine)
desc = descriptors.compute([caffeine])

print("morgan bits set:", int(morgan.sum()), "of", morgan.size)
print("maccs bits set :", int(maccs.sum()), "of", maccs.size)
desc[["MW", "SLogP", "TPSA", "nHBAcc", "nHBDon"]]
```

2. *What a fingerprint bit actually means* — decode which substructure a set bit
   corresponds to:

```python
from rdkit.Chem import rdFingerprintGenerator

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
info = rdFingerprintGenerator.AdditionalOutput()
info.AllocateBitInfoMap()
generator.GetFingerprint(Chem.MolFromSmiles(caffeine), additionalOutput=info)

bit_map = info.GetBitInfoMap()
example_bits = sorted(bit_map)[:6]
Draw.DrawMorganBits(
    [(Chem.MolFromSmiles(caffeine), bit, bit_map) for bit in example_bits],
    molsPerRow=3,
    legends=[f"bit {bit}" for bit in example_bits],
)
```

3. *Sparsity and redundancy* — bit-frequency histogram over the whole dataset, and
   the count of Mordred columns dropped as sparse. Add a markdown cell stating how
   many Morgan bits are never set at all across 2265 molecules, and what that implies
   about using 1024 bits for this dataset.

4. *Descriptor distributions by taste* — box plots of `MW`, `SLogP`, and `TPSA`
   grouped by taste, with a markdown cell on whether the bitter-is-heavier-and-more-
   hydrophobic claim holds here.

- [ ] **Step 11: Restart the kernel and run every cell**

Kernel → Restart Kernel and Run All Cells. Expected: no errors.

- [ ] **Step 12: Commit**

```bash
git add src/ctp/features tests/features notebooks/02_molecular_featurization.ipynb
git commit -m "feat: Morgan, MACCS, and Mordred featurization with alignment index"
```

---

## Task 7: Shared metrics module

**Files:**
- Create: `src/ctp/evaluation/metrics.py`
- Test: `tests/evaluation/test_metrics.py`

**Interfaces:**
- Consumes: `ctp.config.TASTE_CLASSES`
- Produces:
  - `classification_metrics(y_true: Sequence[str], y_pred: Sequence[str], y_proba: np.ndarray | None = None, labels: Sequence[str] | None = None) -> dict`
  - Returned keys: `macro_f1: float`, `balanced_accuracy: float`, `accuracy: float`, `per_class_f1: dict[str, float | None]`, `per_class_support: dict[str, int]`, `macro_roc_auc_ovr: float | None`, `confusion_matrix: list[list[int]]`, `labels: list[str]`
  - `save_metrics(name: str, payload: dict, results_dir: Path = RESULTS_DIR) -> Path`

Every model in this and later plans reports through this one function, so a metric
never differs because two notebooks computed it two slightly different ways.

- [ ] **Step 1: Write the failing test**

Create `tests/evaluation/__init__.py` (empty) and `tests/evaluation/test_metrics.py`:

```python
import json

import numpy as np
import pytest

from ctp.evaluation import metrics


def test_perfect_prediction_scores_one():
    y = ["bitter", "sweet", "umami", "bitter"]
    out = metrics.classification_metrics(y, y, labels=["bitter", "sweet", "umami"])

    assert out["macro_f1"] == pytest.approx(1.0)
    assert out["balanced_accuracy"] == pytest.approx(1.0)


def test_macro_f1_matches_a_hand_computed_value():
    # Two classes, hand-worked:
    #   bitter: TP=2, FP=1, FN=0 -> P=2/3, R=1,   F1=0.8
    #   sweet : TP=1, FP=0, FN=1 -> P=1,   R=0.5, F1=2/3
    #   macro F1 = (0.8 + 0.6667) / 2 = 0.7333
    y_true = ["bitter", "bitter", "sweet", "sweet"]
    y_pred = ["bitter", "bitter", "bitter", "sweet"]

    out = metrics.classification_metrics(y_true, y_pred, labels=["bitter", "sweet"])

    assert out["macro_f1"] == pytest.approx(0.7333, abs=1e-4)
    assert out["per_class_f1"]["bitter"] == pytest.approx(0.8)
    assert out["per_class_f1"]["sweet"] == pytest.approx(2 / 3)


def test_a_class_absent_from_the_truth_reports_none_not_zero():
    # Reporting 0.0 for a class with no test samples would look like a model
    # failure rather than an absence of evidence.
    y_true = ["bitter", "bitter", "sweet"]
    y_pred = ["bitter", "bitter", "sweet"]

    out = metrics.classification_metrics(y_true, y_pred, labels=["bitter", "sweet", "sour"])

    assert out["per_class_f1"]["sour"] is None
    assert out["per_class_support"]["sour"] == 0


def test_roc_auc_is_none_when_probabilities_are_not_supplied():
    y = ["bitter", "sweet"]
    out = metrics.classification_metrics(y, y, labels=["bitter", "sweet"])

    assert out["macro_roc_auc_ovr"] is None


def test_roc_auc_is_computed_when_probabilities_are_supplied():
    y_true = ["bitter", "bitter", "sweet", "sweet"]
    y_pred = ["bitter", "bitter", "sweet", "sweet"]
    proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])

    out = metrics.classification_metrics(y_true, y_pred, y_proba=proba, labels=["bitter", "sweet"])

    assert out["macro_roc_auc_ovr"] == pytest.approx(1.0)


def test_confusion_matrix_is_json_serialisable():
    y_true = ["bitter", "sweet"]
    y_pred = ["bitter", "bitter"]

    out = metrics.classification_metrics(y_true, y_pred, labels=["bitter", "sweet"])

    assert json.loads(json.dumps(out["confusion_matrix"])) == out["confusion_matrix"]


def test_save_metrics_writes_readable_json(tmp_path):
    payload = {"macro_f1": 0.5}
    path = metrics.save_metrics("demo", payload, results_dir=tmp_path)

    assert path == tmp_path / "demo.json"
    assert json.loads(path.read_text())["macro_f1"] == 0.5
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/evaluation/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.evaluation.metrics'`

- [ ] **Step 3: Write `src/ctp/evaluation/metrics.py`**

```python
"""The single metric function every model in this project reports through.

Accuracy is included for completeness but is never the headline: with roughly half
the dataset labelled bitter, a model that answers "bitter" to everything scores
close to 0.5 accuracy while being useless. Macro-F1 weights every class equally and
is the number to compare.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from ctp.config import RESULTS_DIR, TASTE_CLASSES


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
) -> dict:
    """Compute the project's standard metric set.

    `y_proba` columns must be ordered to match `labels`.
    """
    labels = list(labels) if labels is not None else list(TASTE_CLASSES)
    y_true = list(y_true)
    y_pred = list(y_pred)

    support = {label: int(sum(1 for value in y_true if value == label)) for label in labels}

    present = [label for label in labels if support[label] > 0]
    per_class_raw = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    per_class = {label: float(score) for label, score in zip(present, per_class_raw)}

    # A class with no samples in y_true has an undefined F1. Reporting None rather
    # than 0.0 keeps "we could not measure this" distinct from "the model failed".
    per_class_f1: dict[str, float | None] = {
        label: per_class.get(label) if support[label] > 0 else None for label in labels
    }

    macro_roc_auc: float | None = None
    if y_proba is not None and len(present) > 1:
        proba = np.asarray(y_proba, dtype=float)
        present_idx = [labels.index(label) for label in present]
        restricted = proba[:, present_idx]
        row_sums = restricted.sum(axis=1, keepdims=True)
        restricted = np.divide(
            restricted, row_sums, out=np.zeros_like(restricted), where=row_sums > 0
        )
        macro_roc_auc = float(
            roc_auc_score(y_true, restricted, labels=present, multi_class="ovr", average="macro")
        )

    return {
        "labels": labels,
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": per_class_f1,
        "per_class_support": support,
        "macro_roc_auc_ovr": macro_roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_metrics(name: str, payload: dict, results_dir: Path = RESULTS_DIR) -> Path:
    """Write a metrics payload to results/<name>.json."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/evaluation/test_metrics.py -v`
Expected: PASS, 7 passed

- [ ] **Step 5: Commit**

```bash
git add src/ctp/evaluation tests/evaluation
git commit -m "feat: shared classification metric set with undefined-class handling"
```

---

## Task 8: Classical model pipelines and training entrypoint

**Files:**
- Create: `src/ctp/models/classic.py`, `src/ctp/models/train_classic.py`
- Test: `tests/models/test_classic.py`

**Interfaces:**
- Consumes: `ctp.config.SEED`, `TASTE_CLASSES`, `PROCESSED_DIR`, `SPLITS_DIR`, `RESULTS_DIR`; `ctp.splits.load_split`; `ctp.evaluation.metrics.classification_metrics`, `save_metrics`; feature files from Task 6
- Produces:
  - `build_pipeline(model: str, feature_kind: str, seed: int = SEED, resampling: str = "class_weight") -> imblearn.pipeline.Pipeline`
    - `model` in `{"logreg", "rf", "xgb"}`
    - `feature_kind` in `{"morgan", "maccs", "mordred"}` (controls whether imputation and scaling are inserted)
    - `resampling` in `{"class_weight", "smote", "none"}`
  - `load_features(kind: str) -> tuple[np.ndarray, list[str]]` — matrix and its row-aligned id list
  - `train_classic._fit_and_score(model: str, feature_kind: str, matrix: np.ndarray, ids: list[str], labels: np.ndarray, split: Split, resampling: str = "class_weight") -> dict` — returns a `classification_metrics` payload
  - `train_classic.main() -> None` — trains every (model × feature × split) combination and writes `results/classic_<split>.json`, plus the SMOTE comparison in `results/classic_smote_comparison.json`

- [ ] **Step 1: Write the failing test**

Create `tests/models/__init__.py` (empty) and `tests/models/test_classic.py`:

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/models/test_classic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.models.classic'`

- [ ] **Step 3: Write `src/ctp/models/classic.py`**

```python
"""Pipeline builders for the classical baselines.

Preprocessing lives inside the pipeline rather than being applied to the whole
dataset beforehand. That is not a style preference: an imputer fitted on all rows
learns the median of the test set, and SMOTE applied before splitting places
synthetic relatives of test molecules into training. Both leak, both inflate
scores, and both are invisible in the final numbers. Putting them in the pipeline
makes the mistake structurally impossible.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ctp.config import FEATURES_DIR, SEED, TASTE_CLASSES

MODELS = ("logreg", "rf", "xgb")
FEATURE_KINDS = ("morgan", "maccs", "mordred")
RESAMPLING = ("class_weight", "smote", "none")

# Bit vectors are complete and already on a 0/1 scale; descriptors are neither.
DENSE_NUMERIC_FEATURES = {"mordred"}

FEATURE_FILES = {
    "morgan": FEATURES_DIR / "morgan_1024.npy",
    "maccs": FEATURES_DIR / "maccs.npy",
    "mordred": FEATURES_DIR / "mordred.parquet",
}


def _make_model(model: str, seed: int, use_class_weight: bool):
    if model == "logreg":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced" if use_class_weight else None,
            random_state=seed,
        )
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            n_jobs=-1,
            class_weight="balanced" if use_class_weight else None,
            random_state=seed,
        )
    if model == "xgb":
        # XGBoost has no class_weight parameter; imbalance is handled by sample
        # weights at fit time in train_classic.py, or by SMOTE in the pipeline.
        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"unknown model: {model!r}")


def build_pipeline(
    model: str,
    feature_kind: str,
    seed: int = SEED,
    resampling: str = "class_weight",
) -> Pipeline:
    """Assemble the preprocessing and estimator steps for one experiment."""
    if model not in MODELS:
        raise ValueError(f"unknown model: {model!r}")
    if feature_kind not in FEATURE_KINDS:
        raise ValueError(f"unknown feature kind: {feature_kind!r}")
    if resampling not in RESAMPLING:
        raise ValueError(f"unknown resampling: {resampling!r}")

    steps: list[tuple[str, object]] = []

    if feature_kind in DENSE_NUMERIC_FEATURES:
        steps.append(("impute", SimpleImputer(strategy="median")))
        if model == "logreg":
            steps.append(("scale", StandardScaler()))

    if resampling == "smote":
        # k_neighbors must stay below the smallest class size; sour has ~26 training
        # molecules, so the default of 5 is safe but is set explicitly to document it.
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=5)))

    steps.append(("model", _make_model(model, seed, use_class_weight=(resampling == "class_weight"))))
    return Pipeline(steps)


def load_features(kind: str) -> tuple[np.ndarray, list[str]]:
    """Load a feature matrix and the molecule ids its rows correspond to."""
    if kind not in FEATURE_KINDS:
        raise ValueError(f"unknown feature kind: {kind!r}")

    path = FEATURE_FILES[kind]
    if path.suffix == ".npy":
        matrix = np.load(path)
    else:
        matrix = pd.read_parquet(path).to_numpy(dtype=float)

    ids = json.loads((FEATURES_DIR / "feature_index.json").read_text())
    if len(ids) != matrix.shape[0]:
        raise ValueError(
            f"feature matrix for {kind!r} has {matrix.shape[0]} rows "
            f"but the index lists {len(ids)} ids"
        )
    return matrix, ids
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/models/test_classic.py -v`
Expected: PASS, 8 passed

- [ ] **Step 5: Write `src/ctp/models/train_classic.py`**

```python
"""Train every classical model / feature / split combination and record results.

Both split strategies are run, and both sets of numbers are reported. The gap
between the random and scaffold results is the honest estimate of how much of the
random-split score comes from having seen close analogues during training.
"""

from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from ctp.config import PROCESSED_DIR, RESULTS_DIR, SEED, SPLITS_DIR, TASTE_CLASSES, set_seed
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.models.classic import FEATURE_KINDS, MODELS, build_pipeline, load_features
from ctp.splits import load_split

SPLIT_NAMES = ("random", "scaffold")


def _fit_and_score(
    model: str,
    feature_kind: str,
    matrix,
    ids,
    labels,
    split,
    resampling: str = "class_weight",
) -> dict:
    index_of = {molecule_id: position for position, molecule_id in enumerate(ids)}

    def rows(fold: str):
        positions = [index_of[i] for i in split[fold] if i in index_of]
        return matrix[positions], labels[positions]

    X_train, y_train = rows("train")
    X_test, y_test = rows("test")

    pipeline = build_pipeline(model, feature_kind, seed=SEED, resampling=resampling)

    if model == "xgb" and resampling == "class_weight":
        # XGBoost has no class_weight parameter, so balancing is supplied as
        # per-sample weights instead. Same intent, different mechanism.
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
        pipeline.fit(X_train, y_train, model__sample_weight=weights)
    else:
        pipeline.fit(X_train, y_train)

    y_pred = decode_labels(pipeline.predict(X_test))

    y_proba = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X_test)
        # The estimator's `classes_` are integer codes into TASTE_CLASSES. Rebuild
        # the column order so column j always means TASTE_CLASSES[j], whatever
        # subset of classes happened to appear in this training fold.
        column_for = {int(code): position for position, code in enumerate(pipeline.named_steps["model"].classes_)}
        y_proba = np.column_stack(
            [
                proba[:, column_for[code]] if code in column_for else np.zeros(len(proba))
                for code in range(len(TASTE_CLASSES))
            ]
        )

    return classification_metrics(
        decode_labels(y_test), y_pred, y_proba=y_proba, labels=TASTE_CLASSES
    )


def main() -> None:
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    label_of = dict(zip(tastants["id"].astype(str), tastants["taste"].astype(str)))

    for split_name in SPLIT_NAMES:
        split = load_split(SPLITS_DIR / f"{split_name}.json")
        runs: dict[str, dict] = {}

        for feature_kind, model in product(FEATURE_KINDS, MODELS):
            matrix, ids = load_features(feature_kind)
            labels = encode_labels([label_of[i] for i in ids])

            result = _fit_and_score(model, feature_kind, matrix, ids, labels, split)
            key = f"{feature_kind}__{model}"
            runs[key] = result
            print(
                f"{split_name:<9} {key:<18} "
                f"macro-F1 {result['macro_f1']:.3f}  "
                f"bal-acc {result['balanced_accuracy']:.3f}  "
                f"AUC {result['macro_roc_auc_ovr']:.3f}"
            )

        path = save_metrics(f"classic_{split_name}", runs)
        print(f"\nwrote {path}\n")

    compare_resampling(tastants, label_of)


def compare_resampling(tastants: pd.DataFrame, label_of: dict[str, str]) -> None:
    """Class weighting versus SMOTE, on the random split, for the tree models.

    The spec makes class weighting the primary strategy; this run is what justifies
    that choice with a number instead of an assertion. SMOTE interpolates between
    neighbouring minority samples, which is a questionable operation on molecular
    fingerprints - the midpoint of two bit vectors corresponds to no real molecule -
    so it is worth knowing whether it helps here at all.
    """
    split = load_split(SPLITS_DIR / "random.json")
    comparison: dict[str, dict] = {}

    for feature_kind, model, resampling in product(
        ("morgan", "mordred"), ("rf", "xgb"), ("class_weight", "smote", "none")
    ):
        matrix, ids = load_features(feature_kind)
        labels = encode_labels([label_of[i] for i in ids])

        result = _fit_and_score(
            model, feature_kind, matrix, ids, labels, split, resampling=resampling
        )
        key = f"{feature_kind}__{model}__{resampling}"
        comparison[key] = result
        print(f"smote-cmp {key:<28} macro-F1 {result['macro_f1']:.3f}")

    path = save_metrics("classic_smote_comparison", comparison)
    print(f"\nwrote {path}\n")


if __name__ == "__main__":
    main()
```

The label encoding helpers referenced above belong in `classic.py`. Add them there:

```python
def encode_labels(labels: Sequence[str]) -> np.ndarray:
    """Map taste names to their canonical integer codes.

    XGBoost rejects string targets outright, and mixing string labels for some
    estimators with integer labels for others would mean two different code paths
    for reading back probabilities. Everything is encoded once, here.
    """
    code_of = {name: index for index, name in enumerate(TASTE_CLASSES)}
    return np.array([code_of[label] for label in labels], dtype=int)


def decode_labels(codes: Sequence[int]) -> np.ndarray:
    """Inverse of `encode_labels`."""
    return np.array([TASTE_CLASSES[int(code)] for code in codes])
```

These use `Sequence`, `TASTE_CLASSES`, and `np`, all of which `classic.py` already
imports. Add to `train_classic.py`'s imports:

```python
from ctp.models.classic import (
    FEATURE_KINDS,
    MODELS,
    build_pipeline,
    decode_labels,
    encode_labels,
    load_features,
)
```

- [ ] **Step 6: Train the models**

Run: `make train`

Expected: 18 lines (3 features × 3 models × 2 splits) followed by two written JSON
files. Runtime is a few minutes, dominated by Random Forest and XGBoost on the
Mordred matrix.

Two things to check in the output rather than skim past:
- Scaffold-split macro-F1 should be **lower** than random-split macro-F1 for the same
  model. If it is not, the scaffold split is not doing its job and needs investigating.
- `sour` per-class F1 will be low or zero. With ~6 test molecules that is expected;
  it is reported, not fixed by tuning until it looks better.

- [ ] **Step 7: Commit the code and the results**

```bash
git add src/ctp/models tests/models results/classic_random.json results/classic_scaffold.json
git commit -m "feat: classical model training across features, models, and both splits"
```

---

## Task 9: SHAP interpretation and the results notebook

**Files:**
- Create: `notebooks/03_classic_ml_and_shap.ipynb`
- Modify: `README.md` (create it)

**Interfaces:**
- Consumes: `results/classic_random.json`, `results/classic_scaffold.json`, `ctp.models.classic`, `ctp.features.descriptors`
- Produces: no code interface. Deliverables are the notebook and a README whose tables are read from the results JSON rather than typed.

- [ ] **Step 1: Build the results comparison section**

Create `notebooks/03_classic_ml_and_shap.ipynb`. Section 1, *Results across features and models*:

```python
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ctp import splits
from ctp.config import PROCESSED_DIR, RESULTS_DIR, SPLITS_DIR, TASTE_CLASSES

rows = []
for split_name in ("random", "scaffold"):
    runs = json.loads((RESULTS_DIR / f"classic_{split_name}.json").read_text())
    for key, result in runs.items():
        feature_kind, model = key.split("__")
        rows.append({
            "split": split_name,
            "features": feature_kind,
            "model": model,
            "macro_f1": result["macro_f1"],
            "balanced_acc": result["balanced_accuracy"],
            "accuracy": result["accuracy"],
            "roc_auc_ovr": result["macro_roc_auc_ovr"],
        })

results = pd.DataFrame(rows)
results.pivot_table(index=["features", "model"], columns="split", values="macro_f1").round(3)
```

- [ ] **Step 2: Show the random-versus-scaffold gap explicitly**

```python
pivot = results.pivot_table(index=["features", "model"], columns="split", values="macro_f1")
pivot["gap"] = (pivot["random"] - pivot["scaffold"]).round(3)
pivot.sort_values("gap", ascending=False).round(3)
```

**The gap needs a confound stated before it is interpreted.** The scaffold split is
not class-stratified — it groups by skeleton, and class prevalence follows wherever
the skeletons fall. Measured on the committed splits, the scaffold test set carries
noticeably more `bitter` and noticeably less `tasteless` than the random test set
does. So part of any random-versus-scaffold difference is a change in class priors,
not a change in scaffold novelty. Show it rather than assert it:

```python
tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")

prevalence = {}
for split_name in ("random", "scaffold"):
    split = splits.load_split(SPLITS_DIR / f"{split_name}.json")
    test_fold = splits.split_frame(tastants, split, "test")
    prevalence[split_name] = test_fold["taste"].value_counts(normalize=True)

prevalence["overall"] = tastants["taste"].value_counts(normalize=True)
(pd.DataFrame(prevalence)[["overall", "random", "scaffold"]] * 100).round(1)
```

Then compare the two splits on a metric that is not moved by class priors — per-class
F1 on a class whose support is large enough to read, alongside the macro number:

```python
rows = []
for split_name in ("random", "scaffold"):
    runs = json.loads((RESULTS_DIR / f"classic_{split_name}.json").read_text())
    for key, result in runs.items():
        rows.append({
            "split": split_name,
            "run": key,
            "macro_f1": result["macro_f1"],
            "bitter_f1": result["per_class_f1"]["bitter"],
            "sweet_f1": result["per_class_f1"]["sweet"],
            "bitter_support": result["per_class_support"]["bitter"],
            "sweet_support": result["per_class_support"]["sweet"],
        })
pd.DataFrame(rows).pivot_table(
    index="run", columns="split", values=["macro_f1", "bitter_f1", "sweet_f1"]
).round(3)
```

**What the numbers actually showed, confirmed twice.** The gap came out *negative* —
scaffold macro-F1 was **higher** than random in 8 of 9 combinations, the opposite of
what a scaffold split is supposed to do. That is not a bug and it does not mean the
scaffold split failed. It is an artefact of macro-averaging, and the notebook must
explain the mechanism rather than report an unexplained anomaly:

`sour` has 37 molecules in total. Under random stratification its test fold gets 6;
under scaffold grouping it gets 10, because sour spans few distinct skeletons and
whole scaffold clusters land in one fold together. Its per-class F1 runs 0.15–0.40 on
random and 0.36–0.74 on scaffold. Macro-F1 weights all five classes equally, so a
class with 6 test molecules carries the same 20% of the score as one with 344 — and
sour's swing alone moves macro-F1 by roughly 0.06.

Recompute macro-F1 over the four classes excluding `sour` and the expected direction
returns: random is higher in 7 of 9 combinations. Show that explicitly:

```python
def macro_without(result, dropped):
    scores = [v for k, v in result["per_class_f1"].items() if k != dropped and v is not None]
    return sum(scores) / len(scores)

rows = []
for split_name in ("random", "scaffold"):
    runs = json.loads((RESULTS_DIR / f"classic_{split_name}.json").read_text())
    for key, result in runs.items():
        rows.append({
            "split": split_name,
            "run": key,
            "macro_f1": result["macro_f1"],
            "macro_f1_no_sour": macro_without(result, "sour"),
            "sour_f1": result["per_class_f1"]["sour"],
            "sour_support": result["per_class_support"]["sour"],
        })

comparison = pd.DataFrame(rows).pivot_table(
    index="run", columns="split",
    values=["macro_f1", "macro_f1_no_sour", "sour_f1", "sour_support"],
)
comparison.round(3)
```

Add a markdown cell that states this plainly: the headline gap is dominated by a
low-support class that does not stratify under scaffold grouping, the four-class
comparison recovers the expected direction, and therefore the scaffold split is
**not** easier — its macro-F1 is inflated by a better-estimated minority class.

State the residual honestly too: even with `sour` removed, two combinations
(`maccs__xgb` and `morgan__rf`) still favour scaffold by about 0.03. `tasteless` and
`umami` support also shift between the splits, so a small unexplained remainder
survives. Say that it survives rather than rounding the story off.

The conclusion to draw for the rest of the project: with a class this small, macro-F1
is not a safe headline for cross-split comparison. Report per-class F1 with support
alongside it, always.

- [ ] **Step 3: Show why accuracy would have misled**

```python
best = results.sort_values("macro_f1", ascending=False).iloc[0]
runs = json.loads((RESULTS_DIR / f"classic_{best['split']}.json").read_text())
result = runs[f"{best['features']}__{best['model']}"]

pd.DataFrame({
    "f1": result["per_class_f1"],
    "support": result["per_class_support"],
})
```

```python
cm = np.array(result["confusion_matrix"])
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(TASTE_CLASSES)), TASTE_CLASSES, rotation=45, ha="right")
ax.set_yticks(range(len(TASTE_CLASSES)), TASTE_CLASSES)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title(f"{best['features']} + {best['model']} ({best['split']} split)")
plt.colorbar(im); plt.tight_layout()
```

Add a markdown cell contrasting this model's accuracy with its macro-F1 and naming
which classes the accuracy figure is hiding.

- [ ] **Step 4: SHAP on the descriptor model**

```python
import shap
from ctp.models.classic import build_pipeline, load_features
from ctp.splits import load_split
from ctp.config import SEED

tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
label_of = dict(zip(tastants["id"].astype(str), tastants["taste"].astype(str)))

matrix, ids = load_features("mordred")
labels = np.array([label_of[i] for i in ids])
index_of = {molecule_id: position for position, molecule_id in enumerate(ids)}

split = load_split(SPLITS_DIR / "random.json")
train_rows = [index_of[i] for i in split["train"] if i in index_of]
test_rows = [index_of[i] for i in split["test"] if i in index_of]

pipeline = build_pipeline("rf", "mordred", seed=SEED)
pipeline.fit(matrix[train_rows], labels[train_rows])

descriptor_names = list(pd.read_parquet(PROCESSED_DIR / "features" / "mordred.parquet").columns)
imputed_test = pipeline.named_steps["impute"].transform(matrix[test_rows])

explainer = shap.TreeExplainer(pipeline.named_steps["model"])
shap_values = explainer.shap_values(imputed_test)
```

```python
model_classes = list(pipeline.named_steps["model"].classes_)

for taste in ["bitter", "sweet"]:
    position = model_classes.index(taste)
    # shap_values from a multiclass TreeExplainer is (n_samples, n_features, n_classes)
    # in shap>=0.45; index the class on the last axis.
    values = shap_values[:, :, position] if shap_values.ndim == 3 else shap_values[position]
    print(f"\n=== {taste} ===")
    shap.summary_plot(
        values,
        imputed_test,
        feature_names=descriptor_names,
        max_display=15,
        show=True,
    )
```

If `shap_values` has an unexpected shape, print `np.shape(shap_values)` and adapt
the indexing — SHAP's multiclass return layout changed across versions and the
version pinned here is what matters, not what an older tutorial shows.

- [ ] **Step 5: Connect SHAP output to the literature claim**

Add a markdown cell that names the top descriptors driving the `bitter` and `sweet`
classes, and states plainly whether they match the literature expectation that
bitter molecules are heavier and more hydrophobic (higher `MW`, higher `SLogP`)
while sweet molecules are smaller and more hydrophilic (higher `TPSA`, more hydrogen
bond donors). If the model's evidence does not support that, say so — a negative
result here is a finding, not a failure to be tuned away.

- [ ] **Step 6: Decode the fingerprint model's important bits into substructures**

SHAP on the descriptor model answers "which property matters". This answers the same
question for the fingerprint model, where a raw feature index means nothing on its
own. Add a section *What the fingerprint model actually looks at*:

```python
from rdkit import Chem
from rdkit.Chem import Draw, rdFingerprintGenerator

from ctp.features.fingerprints import MORGAN_BITS, MORGAN_RADIUS

morgan_matrix, morgan_ids = load_features("morgan")
morgan_labels = np.array([label_of[i] for i in morgan_ids])
morgan_index_of = {molecule_id: position for position, molecule_id in enumerate(morgan_ids)}
morgan_train = [morgan_index_of[i] for i in split["train"] if i in morgan_index_of]

morgan_pipeline = build_pipeline("rf", "morgan", seed=SEED)
morgan_pipeline.fit(morgan_matrix[morgan_train], morgan_labels[morgan_train])

importances = morgan_pipeline.named_steps["model"].feature_importances_
top_bits = np.argsort(importances)[::-1][:12]
print("top bits:", top_bits.tolist())
```

```python
tastants_indexed = pd.read_parquet(PROCESSED_DIR / "tastants.parquet").set_index("id")
generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)

# For each important bit, find one molecule that actually sets it and draw the
# substructure environment that switched it on.
examples = []
legends = []
for bit in top_bits[:6]:
    rows_with_bit = np.flatnonzero(morgan_matrix[:, bit] == 1)
    if rows_with_bit.size == 0:
        continue
    molecule_id = morgan_ids[rows_with_bit[0]]
    smiles = tastants_indexed.loc[molecule_id, "smiles_canonical"]
    mol = Chem.MolFromSmiles(smiles)

    info = rdFingerprintGenerator.AdditionalOutput()
    info.AllocateBitInfoMap()
    generator.GetFingerprint(mol, additionalOutput=info)
    bit_map = info.GetBitInfoMap()
    if int(bit) not in bit_map:
        continue

    examples.append((mol, int(bit), bit_map))
    legends.append(f"bit {bit} — {tastants_indexed.loc[molecule_id, 'taste']}")

Draw.DrawMorganBits(examples, molsPerRow=3, legends=legends)
```

Add a markdown cell naming what the drawn fragments have in common — aromatic rings,
hydroxyl groups, nitrogen heterocycles — and whether that agrees with the descriptor
model's SHAP story. Two independent representations pointing at the same chemistry is
a much stronger claim than either one alone.

- [ ] **Step 7: Restart the kernel and run every cell**

Kernel → Restart Kernel and Run All Cells. Expected: no errors, all plots render.

- [ ] **Step 8: Write `README.md`**

````markdown
# Cognitive Taste Predictor

Predicting the taste of a molecule from its chemical structure, and of a liquid
sample from electronic-tongue sensor signals.

This repository works through three machine learning modalities on the same
problem domain: classical models on molecular fingerprints and descriptors, graph
neural networks on molecular graphs, and computer vision on time-series sensor
data encoded as images.

## Task

Five-class single-label classification: `bitter`, `sour`, `sweet`, `tasteless`,
`umami`.

## Data

| Source | Content | Citation |
|---|---|---|
| ChemTastesDB | 2947 curated molecular tastants | Rojas et al., DOI [10.5281/zenodo.5747393](https://doi.org/10.5281/zenodo.5747393) |
| BitterSweet | bitter/sweet molecule sets | [cosylabiiit/bittersweet](https://github.com/cosylabiiit/bittersweet) |
| IBM chemsense | 68 red-wine e-tongue traces, 15 channels | [IBM/AI-assisted-chemical-sensing](https://github.com/IBM/AI-assisted-chemical-sensing) |

`Saltiness` (12 molecules), `Non-sweetness`, `Multitaste`, and `Miscellaneous` are
excluded from the modeling set; `notebooks/01_data_acquisition_and_eda.ipynb`
states the reasoning and accounts for every excluded row.

## Results

<!-- Generated from results/*.json — see notebooks/03. Do not edit by hand. -->

## Setup

```bash
python3.13 -m venv .venv
make setup
make data
make clean-data
make splits
make features
make train
make validate
make test
```

## Layout

- `notebooks/` — the narrative, run in numbered order
- `src/ctp/` — every reusable piece of logic, imported by the notebooks
- `data/splits/` — committed train/val/test assignments, so results reproduce exactly
- `results/` — metrics as JSON; the tables above are generated from these files
````

- [ ] **Step 9: Generate the README results table from the JSON**

Add a final cell to notebook 03 that prints a markdown table, and paste its output
into the README's Results section, replacing the comment:

```python
pivot = results.pivot_table(index=["features", "model"], columns="split", values="macro_f1")
pivot["gap"] = (pivot["random"] - pivot["scaffold"])
print(pivot.round(3).to_markdown())
```

- [ ] **Step 10: Run the full test suite**

Run: `make test`
Expected: all tests pass. Record the count.

- [ ] **Step 11: Commit**

```bash
git add notebooks/03_classic_ml_and_shap.ipynb README.md
git commit -m "docs: results notebook with SHAP and fingerprint bit decoding"
```

---

## Task 10: Overlap-aware external validation on BitterSweet

**Files:**
- Create: `src/ctp/data/bittersweet.py`
- Create: `src/ctp/models/validate_external.py`
- Test: `tests/data/test_bittersweet.py`
- Modify: `notebooks/03_classic_ml_and_shap.ipynb` (add a closing section)

**Interfaces:**
- Consumes: `ctp.data.chemtastes.largest_fragment_smiles`, `ctp.models.classic.build_pipeline`, `load_features`, `encode_labels`, `decode_labels`, `ctp.evaluation.metrics.classification_metrics`, `save_metrics`
- Produces:
  - `bittersweet.load(raw_dir: Path = RAW_DIR) -> pd.DataFrame` — columns `name, smiles_canonical, label` where `label` is `"bitter"` or `"sweet"`
  - `bittersweet.remove_overlap(external: pd.DataFrame, known_smiles: set[str]) -> tuple[pd.DataFrame, int]`
  - `validate_external.main() -> None` → writes `results/external_bittersweet.json`

**Why this task exists:** the spec flags that BitterSweet shares a source author with
ChemTastesDB, so calling it "external validation" without removing shared molecules
would be measuring the model on its own training data and reporting it as
generalisation. This task does the removal and reports how much was removed.

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_bittersweet.py`:

```python
import pandas as pd
import pytest

from ctp.data import bittersweet


def test_remove_overlap_drops_molecules_already_seen_in_training():
    external = pd.DataFrame({
        "name": ["A", "B", "C"],
        "smiles_canonical": ["CCO", "c1ccccc1", "CCC"],
        "label": ["sweet", "bitter", "bitter"],
    })
    known = {"CCO", "CCC"}

    kept, removed = bittersweet.remove_overlap(external, known)

    assert list(kept["smiles_canonical"]) == ["c1ccccc1"]
    assert removed == 2


def test_remove_overlap_keeps_everything_when_there_is_no_intersection():
    external = pd.DataFrame({
        "name": ["A"],
        "smiles_canonical": ["CCO"],
        "label": ["sweet"],
    })

    kept, removed = bittersweet.remove_overlap(external, {"c1ccccc1"})

    assert len(kept) == 1
    assert removed == 0


def test_parse_tsv_keeps_only_positive_rows_and_canonicalises(tmp_path):
    path = tmp_path / "bitter-test.tsv"
    path.write_text(
        "Name\tTaste\tReference\tSMILES\tCanonical SMILES\tBitter\n"
        "Quinine\tBitter\tref\tCCO\tCCO\tTrue\n"
        "Sucrose\tSweet\tref\tC1=CC=CC=C1\tC1=CC=CC=C1\tFalse\n"
    )

    out = bittersweet.parse_tsv(path, flag_column="Bitter", label="bitter")

    assert list(out["label"]) == ["bitter"]
    assert list(out["smiles_canonical"]) == ["CCO"]


def test_load_drops_molecules_labelled_both_bitter_and_sweet(tmp_path):
    (tmp_path / "bittersweet").mkdir()
    base = tmp_path / "bittersweet"
    (base / "bitter-train.tsv").write_text(
        "Name\tTaste\tReference\tSMILES\tCanonical SMILES\tBitter\n"
        "Both\tBitter\tref\tCCO\tCCO\tTrue\n"
        "OnlyBitter\tBitter\tref\tCCC\tCCC\tTrue\n"
    )
    (base / "bitter-test.tsv").write_text(
        "Name\tTaste\tReference\tSMILES\tCanonical SMILES\tBitter\n"
    )
    (base / "sweet-train.tsv").write_text(
        "Name\tTaste\tReference\tSMILES\tCanonical SMILES\tIn Bitter Domain\tSweet\n"
        "Both\tSweet\tref\tCCO\tCCO\t\tTrue\n"
    )
    (base / "sweet-test.tsv").write_text(
        "Name\tTaste\tReference\tSMILES\tCanonical SMILES\tIn Bitter Domain\tSweet\n"
    )

    out = bittersweet.load(raw_dir=tmp_path)

    assert set(out["smiles_canonical"]) == {"CCC"}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/data/test_bittersweet.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.data.bittersweet'`

- [ ] **Step 3: Write `src/ctp/data/bittersweet.py`**

```python
"""Load BitterSweet as a bitter-versus-sweet external validation set.

BitterSweet cites Rojas et al. (2017) as a source, and Rojas also authored
ChemTastesDB, so the two datasets share molecules. Treating BitterSweet as
"external" without removing the shared ones would report training performance as
generalisation. `remove_overlap` is the whole point of this module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ctp.config import RAW_DIR
from ctp.data.chemtastes import largest_fragment_smiles

FILES = (
    ("bitter-train.tsv", "Bitter", "bitter"),
    ("bitter-test.tsv", "Bitter", "bitter"),
    ("sweet-train.tsv", "Sweet", "sweet"),
    ("sweet-test.tsv", "Sweet", "sweet"),
)


def parse_tsv(path: Path, flag_column: str, label: str) -> pd.DataFrame:
    """Rows where `flag_column` is true, canonicalised through our own pipeline.

    BitterSweet's own "Canonical SMILES" column was produced by a different toolkit,
    so comparing it directly against ours would miss real overlaps. Everything is
    re-canonicalised with the same function the training data went through.
    """
    frame = pd.read_csv(path, sep="\t")
    if frame.empty or flag_column not in frame.columns:
        return pd.DataFrame(columns=["name", "smiles_canonical", "label"])

    positive = frame[frame[flag_column].astype(str).str.lower() == "true"].copy()
    positive["smiles_canonical"] = positive["Canonical SMILES"].map(largest_fragment_smiles)
    positive = positive[positive["smiles_canonical"].notna()]

    return pd.DataFrame(
        {
            "name": positive["Name"].astype(str),
            "smiles_canonical": positive["smiles_canonical"],
            "label": label,
        }
    ).reset_index(drop=True)


def load(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Combined bitter and sweet molecules, deduplicated and conflict-free."""
    base = raw_dir / "bittersweet"
    frames = [parse_tsv(base / name, flag, label) for name, flag, label in FILES]
    combined = pd.concat(frames, ignore_index=True)

    if combined.empty:
        return combined

    # A structure claimed as both bitter and sweet cannot serve as ground truth.
    labels_per_structure = combined.groupby("smiles_canonical")["label"].nunique()
    conflicted = set(labels_per_structure[labels_per_structure > 1].index)
    combined = combined[~combined["smiles_canonical"].isin(conflicted)]

    return combined.drop_duplicates(subset="smiles_canonical").reset_index(drop=True)


def remove_overlap(
    external: pd.DataFrame, known_smiles: set[str]
) -> tuple[pd.DataFrame, int]:
    """Drop external molecules that our model has already seen. Returns (kept, n_removed)."""
    overlapping = external["smiles_canonical"].isin(known_smiles)
    return external[~overlapping].reset_index(drop=True), int(overlapping.sum())
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/data/test_bittersweet.py -v`
Expected: PASS, 4 passed

- [ ] **Step 5: Write `src/ctp/models/validate_external.py`**

```python
"""Evaluate the classical model on BitterSweet molecules it has never seen.

Our model predicts five classes; BitterSweet labels only bitter and sweet. The
comparison is made fair by restricting the model's probability vector to those two
columns and taking the argmax between them, rather than by counting every
`tasteless` or `umami` prediction as an error on a question that was never asked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ctp.config import PROCESSED_DIR, SEED, SPLITS_DIR, TASTE_CLASSES, set_seed
from ctp.data import bittersweet
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.fingerprints import featurize
from ctp.models.classic import build_pipeline, decode_labels, encode_labels, load_features
from ctp.splits import load_split

MIN_USABLE = 100


def main() -> None:
    set_seed()

    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    label_of = dict(zip(tastants["id"].astype(str), tastants["taste"].astype(str)))
    smiles_of = dict(zip(tastants["id"].astype(str), tastants["smiles_canonical"]))

    split = load_split(SPLITS_DIR / "random.json")
    seen = {smiles_of[i] for i in split["train"] + split["val"] if i in smiles_of}

    external = bittersweet.load()
    usable, removed = bittersweet.remove_overlap(external, seen)

    print(f"BitterSweet molecules loaded : {len(external)}")
    print(f"overlapping with our training: {removed}")
    print(f"usable for external validation: {len(usable)}")

    if len(usable) < MIN_USABLE:
        payload = {
            "status": "insufficient",
            "n_loaded": int(len(external)),
            "n_overlapping": int(removed),
            "n_usable": int(len(usable)),
            "note": (
                "Fewer than 100 non-overlapping molecules remain, so no external "
                "validation claim is made. The overlap itself is the finding."
            ),
        }
        save_metrics("external_bittersweet", payload)
        print("\n" + payload["note"])
        return

    matrix, ids = load_features("morgan")
    labels = encode_labels([label_of[i] for i in ids])
    index_of = {molecule_id: position for position, molecule_id in enumerate(ids)}
    train_rows = [index_of[i] for i in split["train"] if i in index_of]

    pipeline = build_pipeline("rf", "morgan", seed=SEED)
    pipeline.fit(matrix[train_rows], labels[train_rows])

    X_external = featurize(usable["smiles_canonical"].tolist(), kind="morgan")
    proba = pipeline.predict_proba(X_external)

    column_for = {
        int(code): position
        for position, code in enumerate(pipeline.named_steps["model"].classes_)
    }
    bitter_code = TASTE_CLASSES.index("bitter")
    sweet_code = TASTE_CLASSES.index("sweet")

    bitter_p = proba[:, column_for[bitter_code]]
    sweet_p = proba[:, column_for[sweet_code]]
    y_pred = np.where(bitter_p >= sweet_p, "bitter", "sweet")

    binary_proba = np.column_stack([bitter_p, sweet_p])
    result = classification_metrics(
        usable["label"].tolist(), y_pred, y_proba=binary_proba, labels=["bitter", "sweet"]
    )
    result.update(
        {
            "status": "ok",
            "n_loaded": int(len(external)),
            "n_overlapping": int(removed),
            "n_usable": int(len(usable)),
        }
    )

    save_metrics("external_bittersweet", result)
    print(
        f"\nexternal macro-F1 {result['macro_f1']:.3f}  "
        f"AUC {result['macro_roc_auc_ovr']:.3f}"
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Add the Makefile target**

Add to `Makefile`, and add `validate` to the `.PHONY` line:

```makefile
validate:
	$(PY) -m ctp.models.validate_external
```

- [ ] **Step 7: Run the external validation**

Run: `make validate`

Expected: the three counts print, followed either by external metrics or by the
"insufficient" message. Both outcomes are acceptable results — if the overlap is
large enough that fewer than 100 molecules remain, that is a genuine finding about
the dataset ecosystem and gets reported as such, not worked around.

Compare the external macro-F1 against the held-out test macro-F1 from Task 8. If the
external score is much lower, the model is fitting ChemTastesDB's particular
composition rather than the underlying chemistry. Say so in the notebook.

- [ ] **Step 8: Add a closing section to notebook 03**

Section *Does it hold up on molecules from a different source?*:

```python
external = json.loads((RESULTS_DIR / "external_bittersweet.json").read_text())

if external["status"] == "insufficient":
    print(external["note"])
else:
    internal = json.loads((RESULTS_DIR / "classic_random.json").read_text())["morgan__rf"]
    pd.DataFrame({
        "held-out test (5-class)": {"macro_f1": internal["macro_f1"]},
        "BitterSweet (bitter vs sweet)": {"macro_f1": external["macro_f1"]},
    })
```

Add a markdown cell stating how many BitterSweet molecules were discarded as overlap,
and interpreting the gap between the two scores. Note explicitly that the two numbers
are not measuring the same task — five classes versus two — so the comparison is
directional, not arithmetic.

- [ ] **Step 9: Commit**

```bash
git add src/ctp/data/bittersweet.py src/ctp/models/validate_external.py \
        tests/data/test_bittersweet.py Makefile notebooks/03_classic_ml_and_shap.ipynb \
        results/external_bittersweet.json
git commit -m "feat: overlap-aware external validation against BitterSweet"
```

---

## Definition of Done

- [ ] `make test` passes with no failures
- [ ] `results/classic_random.json`, `results/classic_scaffold.json`, `results/classic_smote_comparison.json`, and `results/external_bittersweet.json` exist and are committed
- [ ] `data/splits/random.json` and `data/splits/scaffold.json` are committed
- [ ] Notebooks 01, 02, and 03 each run clean from a restarted kernel
- [ ] README results table is generated from the JSON, not typed by hand
- [ ] The cleaning report accounts for all 2947 input rows
- [ ] Scaffold-split scores are reported alongside random-split scores, with the
      observed inversion explained rather than flagged: scaffold macro-F1 came out
      HIGHER in 8/9 combinations because `sour` (n=37) gets 10 test molecules under
      scaffold grouping versus 6 under random stratification, and macro-F1 weights it
      equally with classes 50x its size. The four-class comparison excluding `sour`
      recovers the expected direction (random higher in 7/9), and the ~0.03 residual
      on two combinations is reported as unexplained rather than smoothed over
- [ ] The SMOTE-versus-class-weight comparison is reported, whichever way it comes out
- [ ] The BitterSweet overlap count is reported, and no external-validation claim is made on overlapping molecules
- [ ] SHAP (descriptors) and decoded Morgan bits are both interpreted, and agreement or disagreement between them is stated

## What Plan 2 will need from this plan

Plan 2 (GNN) and Plan 3 (e-tongue, comparison, Streamlit) consume these interfaces.
They are fixed by this plan and must not be renamed afterwards without updating
both plans:

- `data/processed/tastants.parquet` — columns `id, name, smiles_canonical, taste, pubchem_cid`
- `data/splits/{random,scaffold}.json` — `{"train": [...], "val": [...], "test": [...]}` of `id` strings
- `ctp.splits.load_split`, `ctp.splits.split_frame`
- `ctp.evaluation.metrics.classification_metrics`, `ctp.evaluation.metrics.save_metrics`
- `ctp.config.TASTE_CLASSES` as the canonical label order
- `results/<name>.json` as the metrics format
