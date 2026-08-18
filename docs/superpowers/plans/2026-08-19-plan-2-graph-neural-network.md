# Cognitive Taste Predictor — Plan 2: Graph Neural Network

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train an AttentiveFP graph neural network on molecular graphs, on the same task and the same committed splits as Plan 1's classical models, and compare the two honestly.

**Architecture:** Molecules become PyTorch Geometric graphs whose categorical atom and bond features are one-hot encoded against a vocabulary built from the **training fold only**, with an explicit unknown bucket for categories first seen at test time. AttentiveFP is trained with class-weighted cross-entropy, early-stopped on validation macro-F1, and run across several seeds so the comparison against Plan 1 reports a spread rather than one lucky number.

**Tech Stack:** PyTorch 2.13.0, PyTorch Geometric 2.8.0, RDKit, scikit-learn, existing `ctp` package.

**Spec:** `docs/superpowers/specs/2026-08-18-cognitive-taste-predictor-design.md`
**Predecessor:** `docs/superpowers/plans/2026-08-18-plan-1-foundation-and-classical-ml.md`

**Scope of this plan:** Method 2 (GNN) and the Methods 1-versus-2 comparison notebook. Method 3 (e-tongue) and the Streamlit app remain for Plan 3.

## Global Constraints

- Python 3.13 on macOS arm64. Plain `venv` + `pip`. No conda, no Docker.
- **Train on CPU, not MPS.** Measured on this dataset: 0.4 s per epoch on CPU against 15.4 s on MPS — a 38x penalty. The graphs are tiny (median 20 atoms) so kernel-launch overhead and PyG's scatter operations dominate, and MPS loses badly. The spec's "CPU/MPS" wording is superseded by this measurement.
- Target classes, exactly these five: `bitter`, `sour`, `sweet`, `tasteless`, `umami`. `ctp.config.TASTE_CLASSES` is the canonical order and the integer label code is the index into it.
- **The committed split files are fixed.** `data/splits/random.json` and `data/splits/scaffold.json` must be used exactly as they are and must not be regenerated. Every molecule in them must appear in the graph dataset — dropping even one would mean the GNN is scored on a different test set than Plan 1's models and the whole comparison becomes meaningless.
- Every model reports through `ctp.evaluation.metrics.classification_metrics`. Macro-F1 is the headline; accuracy never is.
- The feature vocabulary is built from the **training fold only**. Categories appearing first in val or test map to an unknown bucket.
- `results/*.json` are committed. `data/processed/` and `models/` are not.
- Single seed base `ctp.config.SEED = 42`; multi-seed runs use `SEED + i`.
- All code, comments, docstrings, and notebook prose in English.

---

## What Plan 1 established that this plan consumes

Fixed interfaces — do not rename them:

- `ctp.config`: `PROJECT_ROOT, DATA_DIR, RAW_DIR, PROCESSED_DIR, SPLITS_DIR, FEATURES_DIR, MODELS_DIR, RESULTS_DIR` (Paths), `SEED = 42`, `CLASS_TASTE_MAP`, `TASTE_CLASSES = ["bitter","sour","sweet","tasteless","umami"]`, `EXCLUDED_CLASS_TASTES`, `set_seed()`, `ensure_dirs()`.
- `ctp.splits`: `load_split(path) -> dict[str, list[str]]` with keys `train`/`val`/`test`; `split_frame(df, split, fold) -> pd.DataFrame`.
- `ctp.evaluation.metrics`: `classification_metrics(y_true, y_pred, y_proba=None, labels=None) -> dict` returning `labels, macro_f1, balanced_accuracy, accuracy, per_class_f1, per_class_support, macro_roc_auc_ovr, confusion_matrix`; `save_metrics(name, payload, results_dir=RESULTS_DIR) -> Path`. `y_proba` columns must be ordered to match the `labels` argument.
- `ctp.models.classic`: `encode_labels(names) -> np.ndarray[int]`, `decode_labels(codes) -> np.ndarray[str]`, `build_pipeline`, `load_features`.
- `data/processed/tastants.parquet`: 2289 rows, columns `id` (str), `name` (str), `smiles_canonical` (str), `taste` (Categorical), `pubchem_cid` (nullable Int64). Class counts: bitter 1095, sweet 877, tasteless 192, umami 88, sour 37.
- `data/splits/random.json` — 1601/344/344. `data/splits/scaffold.json` — 1603/343/343.
- Plan 1's results: best classical macro-F1 is `maccs__rf` at 0.679 (random test) and 0.729 (scaffold test).

## Facts measured against the real data before writing this plan

All verified on 2026-08-19 with torch 2.13.0 / PyG 2.8.0.post1:

- `torch_geometric.utils.from_smiles` converts all 2289 molecules with **zero failures**.
- It returns **integer-coded** features, not one-hot: `x` is `(n_atoms, 9)` int64, `edge_attr` is `(n_bonds, 3)` int64. Feeding those codes to a network as continuous numbers would assert an ordering that categorical features do not have — hence the one-hot step in Task 1.
- Observed vocabulary across the full dataset is far smaller than PyG's maps allow: one-hot width 35 for nodes (against a naive 177) and 7 for edges (against 30).
- **Three features are constant across the entire dataset**: `chirality` (1 value), `num_radical_electrons` (1 value), and edge `stereo` (1 value).
- **ChemTastesDB carries no stereochemistry at all** — 0 of 2944 raw SMILES contain `@`, `/`, or `\`. This is the source database, not our cleaning. Task 5 makes this a reported finding.
- Two molecules have **zero bonds**: `[OH-]` (id 1273, from calcium hydroxide) and `[Br-]` (id 1677, from lithium bromide), both labelled bitter — desalting artefacts. AttentiveFP accepts them and returns finite output; they are kept, because the splits are fixed.
- Atoms per molecule: min 1, median 20, max 109.
- Featurizing all 2289 molecules takes about 1 second.
- **One deliberate difference from the spec's feature list.** The spec names bond
  ring-membership as an edge feature. PyG's edge map carries `bond_type`, `stereo`,
  and `is_conjugated` but not ring membership; it exposes `is_in_ring` on atoms
  instead. Since every bond in a ring joins two atoms that are themselves in a ring,
  the node feature carries nearly the same information, and inventing a custom edge
  feature to match the spec's wording would mean hand-rolling a featurizer to gain
  almost nothing. The node-level flag is used and this difference is stated in
  notebook 04 rather than passed over.
- `AttentiveFP(in_channels, hidden_channels, out_channels, edge_dim, num_layers, num_timesteps, dropout=0.0)`; `forward(x, edge_index, edge_attr, batch)`.

---

## File Structure

| Path | Responsibility |
|---|---|
| `requirements.txt` | Add torch and torch_geometric pins |
| `src/ctp/features/graphs.py` | Vocabulary, SMILES → PyG `Data`, dataset assembly |
| `src/ctp/models/gnn.py` | AttentiveFP construction, training loop, early stopping, prediction |
| `src/ctp/models/train_gnn.py` | Entrypoint: hyperparameter search on val, multi-seed runs, writes results |
| `src/ctp/models/attention.py` | Per-atom attention extraction and molecule drawing |
| `notebooks/04_gnn_attentivefp.ipynb` | The GNN narrative: graphs, training curves, attention |
| `notebooks/06_model_comparison.ipynb` | Methods 1 versus 2 on the same test sets |
| `tests/features/test_graphs.py`, `tests/models/test_gnn.py` | Unit tests |

---

## Task 1: Graph featurization

**Files:**
- Modify: `requirements.txt`
- Create: `src/ctp/features/graphs.py`
- Test: `tests/features/test_graphs.py`

**Interfaces:**
- Consumes: `ctp.config.{PROCESSED_DIR, SPLITS_DIR, TASTE_CLASSES}`, `ctp.splits.{load_split, split_frame}`, `ctp.models.classic.encode_labels`
- Produces:
  - `NODE_FEATURES: tuple[str, ...]` and `EDGE_FEATURES: tuple[str, ...]` — the PyG feature names in column order
  - `GraphVocabulary` dataclass with fields `node: dict[str, list[int]]`, `edge: dict[str, list[int]]`, methods `node_width() -> int`, `edge_width() -> int`, `save(path) -> None`, classmethod `load(path) -> GraphVocabulary`
  - `build_vocabulary(smiles: Sequence[str]) -> GraphVocabulary`
  - `encode_graph(smiles: str, vocab: GraphVocabulary) -> Data` — `x` float32 `(n_atoms, vocab.node_width())`, `edge_attr` float32 `(n_bonds, vocab.edge_width())`
  - `build_dataset(df: pd.DataFrame, vocab: GraphVocabulary) -> list[Data]` — each `Data` carries `y` (int64, shape `(1,)`) and `mol_id` (str)
  - `main() -> None`
  - File written: `data/processed/graph_vocabulary.json`

**Why the vocabulary comes from the training fold only:** a one-hot encoder fitted on the whole dataset lets a category that only ever appears in the test set claim its own input column. That is label-free, so it is a mild leak rather than a serious one — but it is avoidable at the cost of one extra column per feature, and Plan 1 already carries an unavoidable version of the same thing in its descriptor filtering. Doing it properly here is cheap.

- [ ] **Step 1: Add the dependencies**

Add to `requirements.txt`, after the cheminformatics block:

```
# Graph neural networks
torch==2.13.0
torch_geometric==2.8.0.post1
```

Then install:

```bash
.venv/bin/pip install -r requirements.txt
```

Expected: torch and torch_geometric install (roughly 200 MB). Verify:

```bash
.venv/bin/python -c "import torch, torch_geometric; print(torch.__version__, torch_geometric.__version__)"
```
Expected: `2.13.0 2.8.0.post1`

- [ ] **Step 2: Write the failing test**

Create `tests/features/test_graphs.py`:

```python
import json

import pandas as pd
import pytest
import torch

from ctp.features import graphs


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
ETHANOL = "CCO"
BROMIDE = "[Br-]"


def test_vocabulary_records_only_observed_categories():
    vocab = graphs.build_vocabulary([ETHANOL])

    # Ethanol is carbon and oxygen only: atomic numbers 6 and 8.
    assert vocab.node["atomic_num"] == [6, 8]
    assert all(isinstance(v, list) for v in vocab.node.values())


def test_vocabulary_width_leaves_one_unknown_slot_per_feature():
    vocab = graphs.build_vocabulary([ETHANOL])

    expected = sum(len(values) + 1 for values in vocab.node.values())
    assert vocab.node_width() == expected

    expected_edge = sum(len(values) + 1 for values in vocab.edge.values())
    assert vocab.edge_width() == expected_edge


def test_encode_graph_produces_float_one_hot_rows_that_sum_to_the_feature_count():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)

    assert data.x.dtype == torch.float32
    assert data.x.shape[1] == vocab.node_width()
    # One hot per feature means each atom row sums to the number of node features.
    assert torch.allclose(data.x.sum(dim=1), torch.full((data.x.shape[0],), float(len(graphs.NODE_FEATURES))))

    assert data.edge_attr.dtype == torch.float32
    assert data.edge_attr.shape[1] == vocab.edge_width()
    assert torch.allclose(
        data.edge_attr.sum(dim=1), torch.full((data.edge_attr.shape[0],), float(len(graphs.EDGE_FEATURES)))
    )


def test_unseen_category_lands_in_the_unknown_slot_rather_than_erroring():
    # Vocabulary knows only carbon and oxygen; nitrogen must not raise.
    vocab = graphs.build_vocabulary([ETHANOL])
    data = graphs.encode_graph("CN", vocab)

    assert data.x.shape[1] == vocab.node_width()
    assert torch.isfinite(data.x).all()
    # Nitrogen is unknown, so the last slot of the atomic_num block is set.
    unknown_index = len(vocab.node["atomic_num"])
    assert data.x[1, unknown_index] == 1.0


def test_a_molecule_with_no_bonds_still_encodes():
    # [Br-] comes from desalting lithium bromide and has zero edges. It must survive:
    # the committed splits include it, and dropping it would change the test set.
    vocab = graphs.build_vocabulary([ETHANOL, BROMIDE])
    data = graphs.encode_graph(BROMIDE, vocab)

    assert data.x.shape[0] == 1
    assert data.edge_index.shape[1] == 0
    assert data.edge_attr.shape == (0, vocab.edge_width())


def test_encoding_is_deterministic():
    vocab = graphs.build_vocabulary([CAFFEINE])
    first = graphs.encode_graph(CAFFEINE, vocab)
    second = graphs.encode_graph(CAFFEINE, vocab)

    assert torch.equal(first.x, second.x)
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.edge_attr, second.edge_attr)


def test_vocabulary_round_trips_through_json(tmp_path):
    vocab = graphs.build_vocabulary([CAFFEINE, ETHANOL])
    path = tmp_path / "vocab.json"

    vocab.save(path)
    restored = graphs.GraphVocabulary.load(path)

    assert restored.node == vocab.node
    assert restored.edge == vocab.edge
    assert restored.node_width() == vocab.node_width()


def test_build_dataset_attaches_labels_and_ids_in_frame_order():
    vocab = graphs.build_vocabulary([CAFFEINE, ETHANOL])
    df = pd.DataFrame(
        {
            "id": ["0001", "0002"],
            "smiles_canonical": [CAFFEINE, ETHANOL],
            "taste": ["bitter", "sweet"],
        }
    )

    dataset = graphs.build_dataset(df, vocab)

    assert [d.mol_id for d in dataset] == ["0001", "0002"]
    assert dataset[0].y.tolist() == [0]  # bitter is index 0 of TASTE_CLASSES
    assert dataset[1].y.tolist() == [2]  # sweet is index 2
    assert dataset[0].y.dtype == torch.int64
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/features/test_graphs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.features.graphs'`

- [ ] **Step 4: Write `src/ctp/features/graphs.py`**

```python
"""SMILES to PyTorch Geometric graphs, with honest categorical encoding.

PyTorch Geometric's `from_smiles` returns atom and bond features as integer
category codes: hybridization SP is 2, SP2 is 3, SP3 is 4. Handing those to a
network as floats asserts that SP3 is "twice" SP2 and that the gap between SP and
SP2 equals the gap between SP2 and SP3. None of that is true. Every one of these
features is categorical, so every one is one-hot encoded here.

The vocabulary is built from the training fold alone. A category that first appears
in validation or test maps to an unknown slot instead of silently claiming its own
input column, which is what fitting the encoder on the whole dataset would allow.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_smiles
from torch_geometric.utils.smiles import e_map, x_map

from ctp.config import PROCESSED_DIR, SPLITS_DIR, TASTE_CLASSES
from ctp.splits import load_split, split_frame

# Column order in PyG's integer-coded tensors. Fixed by the library, restated here
# so the one-hot blocks below are readable rather than positional magic.
NODE_FEATURES: tuple[str, ...] = tuple(x_map)
EDGE_FEATURES: tuple[str, ...] = tuple(e_map)

VOCABULARY_FILENAME = "graph_vocabulary.json"


@dataclass
class GraphVocabulary:
    """Observed category codes per feature, in ascending order.

    Each feature's one-hot block is `len(values) + 1` wide: one slot per known
    category plus a trailing unknown slot.
    """

    node: dict[str, list[int]]
    edge: dict[str, list[int]]

    def node_width(self) -> int:
        return sum(len(values) + 1 for values in self.node.values())

    def edge_width(self) -> int:
        return sum(len(values) + 1 for values in self.edge.values())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"node": self.node, "edge": self.edge}, indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "GraphVocabulary":
        payload = json.loads(Path(path).read_text())
        return cls(node=payload["node"], edge=payload["edge"])


def build_vocabulary(smiles: Sequence[str]) -> GraphVocabulary:
    """Collect the category codes actually used by these molecules."""
    node_seen: dict[str, set[int]] = {name: set() for name in NODE_FEATURES}
    edge_seen: dict[str, set[int]] = {name: set() for name in EDGE_FEATURES}

    for entry in smiles:
        data = from_smiles(entry)
        for column, name in enumerate(NODE_FEATURES):
            node_seen[name].update(data.x[:, column].tolist())
        if data.edge_attr.numel():
            for column, name in enumerate(EDGE_FEATURES):
                edge_seen[name].update(data.edge_attr[:, column].tolist())

    return GraphVocabulary(
        node={name: sorted(values) for name, values in node_seen.items()},
        edge={name: sorted(values) for name, values in edge_seen.items()},
    )


def _one_hot(codes: torch.Tensor, vocabulary: dict[str, list[int]], names: tuple[str, ...], width: int) -> torch.Tensor:
    """Expand integer category codes into concatenated one-hot blocks."""
    rows = codes.shape[0]
    out = torch.zeros((rows, width), dtype=torch.float32)

    offset = 0
    for column, name in enumerate(names):
        known = vocabulary[name]
        index_of = {code: position for position, code in enumerate(known)}
        unknown = len(known)

        for row in range(rows):
            code = int(codes[row, column])
            out[row, offset + index_of.get(code, unknown)] = 1.0

        offset += len(known) + 1

    return out


def encode_graph(smiles: str, vocab: GraphVocabulary) -> Data:
    """One molecule as a PyG graph with one-hot node and edge features."""
    raw = from_smiles(smiles)

    x = _one_hot(raw.x, vocab.node, NODE_FEATURES, vocab.node_width())

    if raw.edge_attr.numel():
        edge_attr = _one_hot(raw.edge_attr, vocab.edge, EDGE_FEATURES, vocab.edge_width())
    else:
        # Bare ions left behind by desalting have no bonds at all. An empty tensor
        # of the right width keeps batching well-defined.
        edge_attr = torch.zeros((0, vocab.edge_width()), dtype=torch.float32)

    return Data(x=x, edge_index=raw.edge_index, edge_attr=edge_attr, smiles=smiles)


def build_dataset(df: pd.DataFrame, vocab: GraphVocabulary) -> list[Data]:
    """Encode every row, attaching the integer label and the molecule id."""
    code_of = {name: index for index, name in enumerate(TASTE_CLASSES)}

    dataset = []
    for _, row in df.iterrows():
        data = encode_graph(row["smiles_canonical"], vocab)
        data.y = torch.tensor([code_of[str(row["taste"])]], dtype=torch.int64)
        data.mol_id = str(row["id"])
        dataset.append(data)
    return dataset


def main() -> None:
    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    split = load_split(SPLITS_DIR / "random.json")
    train = split_frame(tastants, split, "train")

    vocab = build_vocabulary(train["smiles_canonical"].tolist())
    path = PROCESSED_DIR / VOCABULARY_FILENAME
    vocab.save(path)

    print(f"vocabulary built from {len(train)} training molecules")
    print(f"  node one-hot width: {vocab.node_width()}")
    print(f"  edge one-hot width: {vocab.edge_width()}")
    for name, values in vocab.node.items():
        marker = "  <- constant" if len(values) == 1 else ""
        print(f"    node {name:<24} {len(values):>3} categories{marker}")
    for name, values in vocab.edge.items():
        marker = "  <- constant" if len(values) == 1 else ""
        print(f"    edge {name:<24} {len(values):>3} categories{marker}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/features/test_graphs.py -v`
Expected: PASS, 8 passed

- [ ] **Step 6: Build the real vocabulary**

Run: `.venv/bin/python -m ctp.features.graphs`

Expected: a node width near 44 and an edge width near 10, with `chirality`,
`num_radical_electrons`, and `stereo` each marked constant. Record the exact widths
in your report — Task 2 needs them as the model's input dimensions, and they come
from this file rather than from a hardcoded number.

- [ ] **Step 7: Verify every split molecule encodes**

```bash
.venv/bin/python -c "
import pandas as pd
from ctp.config import PROCESSED_DIR, SPLITS_DIR
from ctp.features.graphs import GraphVocabulary, VOCABULARY_FILENAME, build_dataset
from ctp.splits import load_split, split_frame

tastants = pd.read_parquet(PROCESSED_DIR / 'tastants.parquet')
vocab = GraphVocabulary.load(PROCESSED_DIR / VOCABULARY_FILENAME)
for name in ('random', 'scaffold'):
    split = load_split(SPLITS_DIR / f'{name}.json')
    total = 0
    for fold in ('train', 'val', 'test'):
        frame = split_frame(tastants, split, fold)
        dataset = build_dataset(frame, vocab)
        assert len(dataset) == len(frame), (name, fold, len(dataset), len(frame))
        total += len(dataset)
    print(f'{name}: {total} graphs, all folds complete')
assert total == 2289
"
```

Expected: `random: 2289 graphs, all folds complete` and the same for scaffold. If any
count is short, stop — a missing molecule breaks the comparability guarantee this
whole plan rests on.

- [ ] **Step 8: Commit**

```bash
git add requirements.txt src/ctp/features/graphs.py tests/features/test_graphs.py
git commit -m "feat: one-hot molecular graph featurization with train-fold vocabulary"
```

---

## Task 2: AttentiveFP model and training loop

**Files:**
- Create: `src/ctp/models/gnn.py`
- Test: `tests/models/test_gnn.py`

**Interfaces:**
- Consumes: `ctp.config.{SEED, TASTE_CLASSES}`, `ctp.features.graphs.GraphVocabulary`
- Produces:
  - `DEVICE: str = "cpu"`
  - `build_model(node_dim: int, edge_dim: int, n_classes: int = 5, hidden_channels: int = 64, num_layers: int = 2, num_timesteps: int = 2, dropout: float = 0.2, seed: int = SEED) -> AttentiveFP`
  - `class_weights(dataset: Sequence[Data], n_classes: int = 5) -> torch.Tensor`
  - `train_one_epoch(model, loader, optimizer, weights, device=DEVICE) -> float`
  - `predict(model, loader, device=DEVICE) -> tuple[np.ndarray, np.ndarray]` — returns `(y_true_codes, proba)` where `proba` has one column per class in `TASTE_CLASSES` order
  - `fit(model, train_loader, val_loader, weights, max_epochs=200, patience=25, lr=1e-3, device=DEVICE, seed=SEED) -> dict` — returns `{"best_epoch": int, "best_val_macro_f1": float, "history": [{"epoch", "train_loss", "val_macro_f1"}]}` and leaves `model` holding the best-epoch weights

- [ ] **Step 1: Write the failing test**

Create `tests/models/test_gnn.py`:

```python
import numpy as np
import torch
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/models/test_gnn.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.models.gnn'`

- [ ] **Step 3: Write `src/ctp/models/gnn.py`**

```python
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
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/models/test_gnn.py -v`
Expected: PASS, 7 passed. Runtime around a minute — the fit tests actually train.

- [ ] **Step 5: Commit**

```bash
git add src/ctp/models/gnn.py tests/models/test_gnn.py
git commit -m "feat: AttentiveFP model, class weights, and early-stopping training loop"
```

---

## Task 3: Training entrypoint with validation-based selection and multiple seeds

**Files:**
- Create: `src/ctp/models/train_gnn.py`
- Modify: `Makefile`

**Interfaces:**
- Consumes: everything from Tasks 1 and 2, plus `ctp.splits.load_split`, `ctp.evaluation.metrics.{classification_metrics, save_metrics}`, `ctp.models.classic.decode_labels`
- Produces:
  - `HYPERPARAMETER_GRID: tuple[dict, ...]`
  - `SEEDS: tuple[int, ...]`
  - `load_graph_folds(split_name: str) -> dict[str, list[Data]]` — keys `train`/`val`/`test`
  - `search_hyperparameters(folds, vocab, seed=SEED) -> tuple[dict, list[dict]]` — returns the winning configuration and the full trial log, selected on **validation** macro-F1
  - `run_seed(folds, vocab, config, seed) -> dict` — a `classification_metrics` payload plus `best_epoch` and `history`
  - `main() -> None` — writes `results/gnn_random.json` and `results/gnn_scaffold.json`
  - Makefile target `train-gnn`

**This is where the `val` fold finally earns its keep.** Plan 1 hardcoded hyperparameters and never read `val`, which left 344 molecules withheld for a purpose that was never exercised. The spec's justification for a three-way split was that models tune on validation and report on an untouched test set. This task does exactly that.

- [ ] **Step 1: Write `src/ctp/models/train_gnn.py`**

```python
"""Train AttentiveFP on both splits, selecting on validation and reporting on test.

Two things distinguish this from Plan 1's classical training run.

First, hyperparameters are chosen on the validation fold. Plan 1 hardcoded them and
never touched `val`; the spec's justification for a three-way split assumed
otherwise, and this restores it.

Second, every configuration is trained under several seeds and reported as a mean
with a spread. A single GNN run is noisy enough that one number could beat or lose
to Plan 1's Random Forest by accident, and the comparison this plan exists to make
would then be reporting a coin flip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from ctp.config import PROCESSED_DIR, RESULTS_DIR, SEED, SPLITS_DIR, TASTE_CLASSES, set_seed
from ctp.evaluation.metrics import classification_metrics, save_metrics
from ctp.features.graphs import VOCABULARY_FILENAME, GraphVocabulary, build_dataset
from ctp.models.classic import decode_labels
from ctp.models.gnn import build_model, class_weights, fit, predict
from ctp.splits import load_split, split_frame

SPLIT_NAMES = ("random", "scaffold")

# Deliberately small. The point is to exercise validation-based selection honestly,
# not to squeeze the last hundredth out of macro-F1 — and a large grid searched on
# 344 validation molecules would mostly be fitting validation noise.
HYPERPARAMETER_GRID: tuple[dict, ...] = (
    {"hidden_channels": 64, "num_layers": 2, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_channels": 128, "num_layers": 2, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_channels": 64, "num_layers": 3, "num_timesteps": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_channels": 64, "num_layers": 2, "num_timesteps": 3, "dropout": 0.3, "lr": 1e-3},
)

SEEDS: tuple[int, ...] = (SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4)

BATCH_SIZE = 64
MAX_EPOCHS = 200
PATIENCE = 25


def load_graph_folds(split_name: str) -> dict[str, list]:
    """Encode each fold of a committed split as PyG graphs."""
    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    vocab = GraphVocabulary.load(PROCESSED_DIR / VOCABULARY_FILENAME)
    split = load_split(SPLITS_DIR / f"{split_name}.json")

    folds = {}
    for fold in ("train", "val", "test"):
        frame = split_frame(tastants, split, fold)
        dataset = build_dataset(frame, vocab)
        if len(dataset) != len(frame):
            raise ValueError(
                f"{split_name}/{fold}: encoded {len(dataset)} graphs for {len(frame)} molecules. "
                "Every split molecule must encode, or this model is scored on a different "
                "test set than Plan 1's."
            )
        folds[fold] = dataset
    return folds


def _loaders(folds: dict[str, list], seed: int) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(folds["train"], batch_size=BATCH_SIZE, shuffle=True, generator=generator),
        "val": DataLoader(folds["val"], batch_size=BATCH_SIZE, shuffle=False),
        "test": DataLoader(folds["test"], batch_size=BATCH_SIZE, shuffle=False),
    }


def search_hyperparameters(folds: dict[str, list], vocab: GraphVocabulary, seed: int = SEED) -> tuple[dict, list[dict]]:
    """Pick a configuration on validation macro-F1. The test fold is not touched."""
    weights = class_weights(folds["train"])
    loaders = _loaders(folds, seed)

    trials = []
    for config in HYPERPARAMETER_GRID:
        model = build_model(
            vocab.node_width(),
            vocab.edge_width(),
            hidden_channels=config["hidden_channels"],
            num_layers=config["num_layers"],
            num_timesteps=config["num_timesteps"],
            dropout=config["dropout"],
            seed=seed,
        )
        outcome = fit(
            model,
            loaders["train"],
            loaders["val"],
            weights,
            max_epochs=MAX_EPOCHS,
            patience=PATIENCE,
            lr=config["lr"],
            seed=seed,
        )
        trials.append({"config": config, "val_macro_f1": outcome["best_val_macro_f1"], "best_epoch": outcome["best_epoch"]})
        print(f"    {config} -> val macro-F1 {outcome['best_val_macro_f1']:.3f} @ epoch {outcome['best_epoch']}")

    best = max(trials, key=lambda trial: trial["val_macro_f1"])
    return best["config"], trials


def run_seed(folds: dict[str, list], vocab: GraphVocabulary, config: dict, seed: int) -> dict:
    """Train one model under one seed and score it on the test fold."""
    weights = class_weights(folds["train"])
    loaders = _loaders(folds, seed)

    model = build_model(
        vocab.node_width(),
        vocab.edge_width(),
        hidden_channels=config["hidden_channels"],
        num_layers=config["num_layers"],
        num_timesteps=config["num_timesteps"],
        dropout=config["dropout"],
        seed=seed,
    )
    outcome = fit(
        model,
        loaders["train"],
        loaders["val"],
        weights,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        lr=config["lr"],
        seed=seed,
    )

    y_true_codes, proba = predict(model, loaders["test"])
    y_pred_codes = proba.argmax(axis=1)

    payload = classification_metrics(
        decode_labels(y_true_codes),
        decode_labels(y_pred_codes),
        y_proba=proba,
        labels=TASTE_CLASSES,
    )
    payload["seed"] = seed
    payload["best_epoch"] = outcome["best_epoch"]
    payload["best_val_macro_f1"] = outcome["best_val_macro_f1"]
    payload["history"] = outcome["history"]
    return payload


def main() -> None:
    set_seed()
    vocab = GraphVocabulary.load(PROCESSED_DIR / VOCABULARY_FILENAME)

    for split_name in SPLIT_NAMES:
        print(f"\n=== {split_name} split ===")
        folds = load_graph_folds(split_name)
        print(f"  folds: {[(k, len(v)) for k, v in folds.items()]}")

        print("  hyperparameter search on validation:")
        config, trials = search_hyperparameters(folds, vocab)
        print(f"  selected: {config}")

        runs = [run_seed(folds, vocab, config, seed) for seed in SEEDS]
        scores = [run["macro_f1"] for run in runs]
        print(f"  test macro-F1 over {len(SEEDS)} seeds: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")

        payload = {
            "selected_config": config,
            "search_trials": trials,
            "seeds": list(SEEDS),
            "runs": runs,
            "macro_f1_mean": float(np.mean(scores)),
            "macro_f1_std": float(np.std(scores)),
            "macro_f1_min": float(np.min(scores)),
            "macro_f1_max": float(np.max(scores)),
        }
        path = save_metrics(f"gnn_{split_name}", payload)
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Add the Makefile target**

Add to `Makefile` and to the `.PHONY` line:

```makefile
graphs:
	$(PY) -m ctp.features.graphs

train-gnn:
	$(PY) -m ctp.models.train_gnn
```

- [ ] **Step 3: Run the training**

Run: `make train-gnn`

Expected runtime: roughly 4 trials plus 5 seeds, twice — around 20–40 minutes on CPU.
Run it in the foreground with an explicit long timeout. Do not background it.

What to check in the output rather than skim past:
- The selected configuration may differ between the two splits. That is fine and worth reporting.
- The seed spread matters more than the mean. If the standard deviation across seeds is larger than the gap between the GNN's mean and Plan 1's `maccs__rf` (0.679 random, 0.729 scaffold), then the two methods are not distinguishable on this dataset, and that is the honest conclusion — not a reason to pick the best seed.
- `sour` per-class F1 will be low. Report it; do not tune for it.

- [ ] **Step 4: Verify the results files**

```bash
.venv/bin/python -c "
import json
from ctp.config import RESULTS_DIR
for name in ('random', 'scaffold'):
    d = json.loads((RESULTS_DIR / f'gnn_{name}.json').read_text())
    print(f\"{name}: {d['macro_f1_mean']:.3f} +/- {d['macro_f1_std']:.3f} \"
          f\"(min {d['macro_f1_min']:.3f}, max {d['macro_f1_max']:.3f}), config {d['selected_config']}\")
    assert len(d['runs']) == len(d['seeds'])
"
```

- [ ] **Step 5: Commit**

```bash
git add src/ctp/models/train_gnn.py Makefile results/gnn_random.json results/gnn_scaffold.json
git commit -m "feat: GNN training with validation-selected hyperparameters across five seeds"
```

---

## Task 4: Attention weights on atoms

**Files:**
- Create: `src/ctp/models/attention.py`
- Test: `tests/models/test_attention.py`

**Interfaces:**
- Consumes: `ctp.features.graphs.{GraphVocabulary, encode_graph}`, `ctp.models.gnn.{build_model, DEVICE}`
- Produces:
  - `forward_with_attention(model, x, edge_index, edge_attr, batch) -> tuple[Tensor, list[Tensor]]` — logits identical to `model(...)`, plus one attention tensor per timestep
  - `atom_attention(model, data, device=DEVICE) -> np.ndarray` — one score per atom, non-negative, summing to 1
  - `draw_molecule_with_attention(smiles: str, attention: np.ndarray, size=(400, 300))` — PIL image with atoms shaded by score

**Where these numbers come from, and what they mean.** `AttentiveFP.forward` neither
accepts nor returns attention weights, but its molecule-readout layer `mol_conv` is a
`GATConv` whose edges run from every atom to its own molecule — so that layer's
attention *is* a distribution over the atoms. `GATConv` returns it when asked. This
task re-runs the published forward pass step by step, asking `mol_conv` for its
weights on the way through. Verified against PyG 2.8.0: the re-run produces logits
identical to `model(...)`, and the attention is one value per atom summing to 1.0.

Two honesty points that belong in the notebook, not buried here:
- The re-implementation mirrors library internals, so it can silently drift if PyG
  changes `AttentiveFP.forward`. The first test below pins that by asserting the
  re-run matches the official forward — if PyG changes, the test fails loudly rather
  than the pictures quietly becoming wrong.
- This attention shapes the **molecule's representation**; it is not conditioned on
  the predicted class. It answers "which atoms did the model build this molecule's
  embedding from", not "which atoms made it call this bitter". Those are different
  questions and the notebook must not blur them.

- [ ] **Step 1: Write the failing test**

Create `tests/models/test_attention.py`:

```python
import numpy as np
import torch

from ctp.features import graphs
from ctp.models import attention, gnn


CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def batch_of_one(data):
    return torch.zeros(data.x.shape[0], dtype=torch.int64)


def test_forward_with_attention_reproduces_the_official_forward_exactly():
    # This is the load-bearing test. `attention.py` re-implements AttentiveFP's
    # forward pass in order to reach mol_conv's attention weights. If PyTorch
    # Geometric ever changes that forward pass, this fails loudly instead of the
    # attention pictures silently becoming wrong.
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32, dropout=0.0)
    model.eval()

    with torch.no_grad():
        official = model(data.x, data.edge_index, data.edge_attr, batch_of_one(data))
        mirrored, _ = attention.forward_with_attention(
            model, data.x, data.edge_index, data.edge_attr, batch_of_one(data)
        )

    assert torch.allclose(official, mirrored, atol=1e-5)


def test_atom_attention_returns_one_normalised_score_per_atom():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)

    scores = attention.atom_attention(model, data)

    assert scores.shape == (data.x.shape[0],)
    assert (scores >= 0).all()
    assert np.isclose(scores.sum(), 1.0)


def test_atom_attention_is_deterministic():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)

    assert np.allclose(attention.atom_attention(model, data), attention.atom_attention(model, data))


def test_atom_attention_handles_a_molecule_with_no_bonds():
    # [Br-] is a desalting leftover with one atom and zero edges. It is in the
    # committed splits, so it must not crash — and its single atom must carry all
    # the attention rather than producing nan.
    vocab = graphs.build_vocabulary(["CCO", "[Br-]"])
    data = graphs.encode_graph("[Br-]", vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)

    scores = attention.atom_attention(model, data)

    assert scores.shape == (1,)
    assert np.isclose(scores[0], 1.0)


def test_draw_molecule_returns_an_image_sized_as_requested():
    vocab = graphs.build_vocabulary([CAFFEINE])
    data = graphs.encode_graph(CAFFEINE, vocab)
    model = gnn.build_model(vocab.node_width(), vocab.edge_width(), hidden_channels=32)
    scores = attention.atom_attention(model, data)

    image = attention.draw_molecule_with_attention(CAFFEINE, scores, size=(300, 200))

    assert image.size == (300, 200)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/models/test_attention.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ctp.models.attention'`

- [ ] **Step 3: Write `src/ctp/models/attention.py`**

```python
"""Which atoms AttentiveFP builds a molecule's representation from.

`AttentiveFP.forward` does not return attention weights. But its molecule-readout
layer, `mol_conv`, is a `GATConv` whose edge list runs from every atom to its own
molecule — so that layer's attention is precisely a distribution over the atoms, and
`GATConv` will hand it over when asked.

`forward_with_attention` therefore mirrors the published forward pass, asking
`mol_conv` for its weights on the way through. That mirroring is the fragile part:
it depends on library internals, so a test pins it against the official forward.

What the numbers mean: this attention shapes the molecule's embedding. It is not
conditioned on the predicted class, so it answers "which atoms did the model read
this molecule from", not "which atoms made it answer bitter".
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.nn import global_add_pool

from ctp.models.gnn import DEVICE


def forward_with_attention(
    model, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Tensor
) -> tuple[Tensor, list[Tensor]]:
    """AttentiveFP's forward pass, additionally returning per-timestep atom attention.

    Mirrors `torch_geometric.nn.models.AttentiveFP.forward` (PyG 2.8.0). The
    accompanying test asserts the logits match the official implementation, so a
    library change surfaces as a test failure rather than as wrong pictures.
    """
    x = F.leaky_relu_(model.lin1(x))

    h = F.elu_(model.gate_conv(x, edge_index, edge_attr))
    h = F.dropout(h, p=model.dropout, training=model.training)
    x = model.gru(h, x).relu_()

    for conv, gru in zip(model.atom_convs, model.atom_grus):
        h = F.elu(conv(x, edge_index))
        h = F.dropout(h, p=model.dropout, training=model.training)
        x = gru(h, x).relu()

    # Molecule readout: one edge from each atom to the molecule it belongs to.
    row = torch.arange(batch.size(0), device=batch.device)
    readout_edge_index = torch.stack([row, batch], dim=0)

    out = global_add_pool(x, batch).relu_()
    attentions: list[Tensor] = []
    for _ in range(model.num_timesteps):
        h, (_, alpha) = model.mol_conv(
            (x, out), readout_edge_index, return_attention_weights=True
        )
        attentions.append(alpha)
        h = F.dropout(F.elu_(h), p=model.dropout, training=model.training)
        out = model.mol_gru(h, out).relu_()

    out = F.dropout(out, p=model.dropout, training=model.training)
    return model.lin2(out), attentions


@torch.no_grad()
def atom_attention(model, data: Data, device: str = DEVICE) -> np.ndarray:
    """Per-atom attention for a single molecule, averaged over readout timesteps."""
    model = model.to(device).eval()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.to(device)
    batch = torch.zeros(x.shape[0], dtype=torch.int64, device=device)

    _, attentions = forward_with_attention(model, x, edge_index, edge_attr, batch)

    stacked = torch.stack([alpha.view(-1) for alpha in attentions])
    scores = stacked.mean(dim=0).cpu().numpy()

    total = scores.sum()
    if total <= 0:
        return np.full(x.shape[0], 1.0 / x.shape[0])
    return scores / total


def draw_molecule_with_attention(
    smiles: str, attention: np.ndarray, size: tuple[int, int] = (400, 300)
) -> Image.Image:
    """Draw the molecule with atoms shaded in proportion to their attention."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES: {smiles!r}")

    peak = float(attention.max()) or 1.0
    highlight = {}
    radii = {}
    for atom in range(mol.GetNumAtoms()):
        share = float(attention[atom]) / peak
        highlight[atom] = (1.0, 1.0 - 0.85 * share, 1.0 - 0.85 * share)
        radii[atom] = 0.3 + 0.3 * share

    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightAtomColors=highlight,
        highlightAtomRadii=radii,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `.venv/bin/pytest tests/models/test_attention.py -v`
Expected: PASS, 5 passed.

If the first test fails, do **not** loosen its tolerance — it is the guard that keeps
the attention honest. A mismatch means PyG's `AttentiveFP.forward` differs from the
version this was written against; read the installed source with
`inspect.getsource(AttentiveFP.forward)` and update `forward_with_attention` to match
it, then re-run.

If `MolDraw2DCairo` is unavailable in this RDKit build, substitute
`rdMolDraw2D.MolDraw2DSVG`, return the SVG string, and adjust the size assertion in
the test. Report the substitution.

- [ ] **Step 5: Commit**

```bash
git add src/ctp/models/attention.py tests/models/test_attention.py
git commit -m "feat: extract AttentiveFP readout attention and shade molecules by it"
```

---

## Task 5: The GNN notebook

**Files:**
- Create: `notebooks/04_gnn_attentivefp.ipynb`

**Interfaces:**
- Consumes: everything from Tasks 1–4 and `results/gnn_*.json`
- Produces: no code interface. The deliverable is the narrative and the figures.

Build the notebook programmatically with `nbformat`, then execute it:

```
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 notebooks/04_gnn_attentivefp.ipynb
```

Delete any generator script before committing. Every number in prose must come from
a cell in the same notebook.

- [ ] **Step 1: Section — what a molecular graph is**

Show caffeine as a graph: atom count, bond count, the shape of `x` and `edge_attr`
before and after one-hot encoding, and a table of the vocabulary widths per feature.

```python
%matplotlib inline
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from ctp.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, SPLITS_DIR, TASTE_CLASSES
from ctp.features.graphs import (
    EDGE_FEATURES,
    NODE_FEATURES,
    VOCABULARY_FILENAME,
    GraphVocabulary,
    encode_graph,
)
from torch_geometric.utils import from_smiles

vocab = GraphVocabulary.load(PROCESSED_DIR / VOCABULARY_FILENAME)
caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"

raw = from_smiles(caffeine)
encoded = encode_graph(caffeine, vocab)
print("PyG integer codes :", tuple(raw.x.shape), raw.x.dtype)
print("one-hot encoded   :", tuple(encoded.x.shape), encoded.x.dtype)
print("bonds             :", raw.edge_index.shape[1])
```

```python
rows = [
    {"feature": name, "kind": "node", "categories": len(vocab.node[name]), "block width": len(vocab.node[name]) + 1}
    for name in NODE_FEATURES
] + [
    {"feature": name, "kind": "edge", "categories": len(vocab.edge[name]), "block width": len(vocab.edge[name]) + 1}
    for name in EDGE_FEATURES
]
pd.DataFrame(rows)
```

Add a markdown cell explaining why the integer codes are one-hot encoded rather than
cast to float: hybridization SP=2, SP2=3, SP3=4 are labels, not quantities, and
feeding them raw would assert an ordering and a spacing that do not exist.

- [ ] **Step 2: Section — the stereochemistry finding**

This is the most consequential thing in the notebook and it is a limitation, not a
result. Compute it, do not assert it:

```python
tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
raw_smiles = pd.read_excel(
    RAW_DIR / "ChemTastesDB_database.xlsx", sheet_name="database"
)["canonical SMILES"].dropna().astype(str)

print("cleaned molecules with @ (tetrahedral stereo):", int(tastants["smiles_canonical"].str.contains("@").sum()))
print("cleaned molecules with / or \\\\ (double-bond stereo):",
      int(tastants["smiles_canonical"].str.contains(r"[/\\]", regex=True).sum()))
print()
print("raw ChemTastesDB with @:", int(raw_smiles.str.contains("@").sum()), "of", len(raw_smiles))
print("raw ChemTastesDB with / or \\\\:", int(raw_smiles.str.contains(r"[/\\]", regex=True).sum()))
print()
constant = [name for name in NODE_FEATURES if len(vocab.node[name]) == 1]
print("node features with a single observed category:", constant)
print("edge features with a single observed category:",
      [name for name in EDGE_FEATURES if len(vocab.edge[name]) == 1])
```

Then a markdown cell making the point: ChemTastesDB carries no stereochemistry at
all — this is the source database, not our cleaning — so the `chirality` node feature
and the `stereo` bond feature are constant and carry no information. Taste is
famously stereospecific: D- and L-amino acids differ in taste, and enantiomer pairs
are a standard example in the structure-taste literature. **No model in this
project, classical or graph-based, can distinguish enantiomers**, because the
representation it is given does not contain the distinction. State this as a ceiling
on what any result here can mean, and note the corollary: if two enantiomers with
different tastes were present, Plan 1's cleaning would have seen one structure with
two labels and dropped both as a conflict.

- [ ] **Step 3: Section — training curves**

```python
gnn_random = json.loads((RESULTS_DIR / "gnn_random.json").read_text())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for run in gnn_random["runs"]:
    history = pd.DataFrame(run["history"])
    axes[0].plot(history["epoch"], history["train_loss"], alpha=0.7, label=f"seed {run['seed']}")
    axes[1].plot(history["epoch"], history["val_macro_f1"], alpha=0.7, label=f"seed {run['seed']}")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training loss"); axes[0].legend(fontsize=8)
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation macro-F1"); axes[1].legend(fontsize=8)
axes[1].axhline(gnn_random["macro_f1_mean"], linestyle="--", color="grey")
plt.tight_layout(); plt.show()
```

- [ ] **Step 4: Section — the hyperparameter search**

```python
for split_name in ("random", "scaffold"):
    payload = json.loads((RESULTS_DIR / f"gnn_{split_name}.json").read_text())
    trials = pd.DataFrame([
        {**trial["config"], "val_macro_f1": trial["val_macro_f1"], "best_epoch": trial["best_epoch"]}
        for trial in payload["search_trials"]
    ])
    print(f"=== {split_name} ===")
    print(trials.sort_values("val_macro_f1", ascending=False).to_string(index=False))
    print(f"selected: {payload['selected_config']}\n")
```

Add a markdown cell noting that this selection used the validation fold and that the
test fold was untouched until the seeds were run — and that Plan 1's classical models
did no tuning at all, so the GNN got a small advantage the comparison should
acknowledge.

- [ ] **Step 5: Section — seed spread**

```python
rows = []
for split_name in ("random", "scaffold"):
    payload = json.loads((RESULTS_DIR / f"gnn_{split_name}.json").read_text())
    for run in payload["runs"]:
        rows.append({
            "split": split_name,
            "seed": run["seed"],
            "macro_f1": run["macro_f1"],
            "balanced_acc": run["balanced_accuracy"],
            "sour_f1": run["per_class_f1"]["sour"],
            "best_epoch": run["best_epoch"],
        })
seeds = pd.DataFrame(rows)
print(seeds.to_string(index=False))
print()
print(seeds.groupby("split")["macro_f1"].agg(["mean", "std", "min", "max"]).round(3))
```

Add a markdown cell stating the spread in plain terms and what it implies for the
comparison in notebook 06: if the standard deviation across seeds is comparable to
the gap against Plan 1's best classical model, the two are not distinguishable here.

- [ ] **Step 6: Section — which atoms the model depends on**

Pick three molecules the model classifies confidently and correctly — one bitter, one
sweet, one umami — and draw each with per-atom importance. Retrain a single model on
the random split's training fold with the selected configuration to do this (the
training run does not persist weights).

```python
from torch_geometric.loader import DataLoader

from ctp.models.attention import atom_attention, draw_molecule_with_attention
from ctp.models.gnn import build_model, class_weights, fit, predict
from ctp.models.train_gnn import BATCH_SIZE, MAX_EPOCHS, PATIENCE, load_graph_folds
from ctp.config import SEED

payload = json.loads((RESULTS_DIR / "gnn_random.json").read_text())
config = payload["selected_config"]

folds = load_graph_folds("random")
weights = class_weights(folds["train"])
generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(folds["train"], batch_size=BATCH_SIZE, shuffle=True, generator=generator)
val_loader = DataLoader(folds["val"], batch_size=BATCH_SIZE, shuffle=False)

model = build_model(
    vocab.node_width(), vocab.edge_width(),
    hidden_channels=config["hidden_channels"], num_layers=config["num_layers"],
    num_timesteps=config["num_timesteps"], dropout=config["dropout"], seed=SEED,
)
outcome = fit(model, train_loader, val_loader, weights,
              max_epochs=MAX_EPOCHS, patience=PATIENCE, lr=config["lr"], seed=SEED)
print(f"retrained for the picture: best epoch {outcome['best_epoch']}, "
      f"val macro-F1 {outcome['best_val_macro_f1']:.3f}")
```

```python
test_loader = DataLoader(folds["test"], batch_size=BATCH_SIZE, shuffle=False)
y_true, proba = predict(model, test_loader)
y_pred = proba.argmax(axis=1)
confidence = proba.max(axis=1)

chosen = []
for taste in ("bitter", "sweet", "umami"):
    code = TASTE_CLASSES.index(taste)
    correct = np.flatnonzero((y_true == code) & (y_pred == code))
    if correct.size:
        chosen.append(int(correct[np.argmax(confidence[correct])]))

images = []
for position in chosen:
    data = folds["test"][position]
    scores = atom_attention(model, data)
    images.append((data.smiles, TASTE_CLASSES[int(data.y)], float(confidence[position]), scores))

fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 4))
for ax, (smiles, taste, conf, scores) in zip(np.atleast_1d(axes), images):
    ax.imshow(draw_molecule_with_attention(smiles, scores))
    ax.set_title(f"{taste} (p={conf:.2f})", fontsize=10)
    ax.axis("off")
plt.tight_layout(); plt.show()
```

Add a markdown cell that says plainly what this picture is and is not. It **is**
AttentiveFP's own readout attention — the `mol_conv` layer's weights over the atoms,
extracted from the real forward pass, one value per atom summing to 1. It is **not**
conditioned on the predicted class: it shows which atoms the model built the
molecule's embedding from, not which atoms made it answer "bitter". Do not blur those
two.

Then say what the shaded regions have in common across the three molecules, and
whether that matches the SHAP story from notebook 03 — where hydrophobicity separated
bitter from sweet and molecular weight did not. If the two do not agree, say so; two
representations disagreeing is a result, not a failure.

- [ ] **Step 7: Execute and commit**

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 notebooks/04_gnn_attentivefp.ipynb
.venv/bin/python -c "
import nbformat
nb = nbformat.read('notebooks/04_gnn_attentivefp.ipynb', as_version=4)
code = [c for c in nb.cells if c.cell_type == 'code']
print('errored:', sum(1 for c in code if any(o.get('output_type')=='error' for o in c.get('outputs', []))))
print('no output:', sum(1 for c in code if not c.get('outputs')))
"
git add notebooks/04_gnn_attentivefp.ipynb
git commit -m "docs: GNN notebook with training curves, seed spread, and attention maps"
```

Both counts must be 0.

---

## Task 6: Methods 1 versus 2 comparison and README update

**Files:**
- Create: `notebooks/06_model_comparison.ipynb`
- Modify: `README.md`

**Interfaces:**
- Consumes: `results/classic_random.json`, `results/classic_scaffold.json`, `results/gnn_random.json`, `results/gnn_scaffold.json`
- Produces: no code interface.

**The comparison is the point of this plan, and it has three traps to avoid.**

1. Plan 1's classical numbers are single runs; the GNN's are means over five seeds. Comparing a single number against a mean without stating the asymmetry overstates whatever conclusion follows.
2. The GNN's hyperparameters were selected on validation; the classical models' were hardcoded. The GNN had an advantage.
3. Macro-F1 on this dataset is dominated by `sour` (37 molecules) — Plan 1 established that this single class can flip the sign of a split comparison. Report per-class F1 with support alongside every aggregate.

- [ ] **Step 1: The comparison table**

```python
%matplotlib inline
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ctp.config import RESULTS_DIR, TASTE_CLASSES

rows = []
for split_name in ("random", "scaffold"):
    classic = json.loads((RESULTS_DIR / f"classic_{split_name}.json").read_text())
    for key, result in classic.items():
        feature_kind, model = key.split("__")
        rows.append({
            "split": split_name, "method": "classical", "model": f"{feature_kind}+{model}",
            "macro_f1": result["macro_f1"], "macro_f1_std": np.nan, "runs": 1,
            "sour_f1": result["per_class_f1"]["sour"], "sour_support": result["per_class_support"]["sour"],
        })

    gnn = json.loads((RESULTS_DIR / f"gnn_{split_name}.json").read_text())
    sour_scores = [run["per_class_f1"]["sour"] for run in gnn["runs"]]
    rows.append({
        "split": split_name, "method": "GNN", "model": "AttentiveFP",
        "macro_f1": gnn["macro_f1_mean"], "macro_f1_std": gnn["macro_f1_std"], "runs": len(gnn["runs"]),
        "sour_f1": float(np.mean(sour_scores)), "sour_support": gnn["runs"][0]["per_class_support"]["sour"],
    })

comparison = pd.DataFrame(rows)
comparison.sort_values(["split", "macro_f1"], ascending=[True, False]).round(3)
```

- [ ] **Step 2: Is the difference larger than the noise?**

```python
for split_name in ("random", "scaffold"):
    gnn = json.loads((RESULTS_DIR / f"gnn_{split_name}.json").read_text())
    classic = json.loads((RESULTS_DIR / f"classic_{split_name}.json").read_text())
    best_key = max(classic, key=lambda k: classic[k]["macro_f1"])
    best_classic = classic[best_key]["macro_f1"]

    gap = gnn["macro_f1_mean"] - best_classic
    print(f"{split_name}:")
    print(f"  best classical    {best_key:<18} {best_classic:.3f}  (single run)")
    print(f"  GNN mean          AttentiveFP        {gnn['macro_f1_mean']:.3f} +/- {gnn['macro_f1_std']:.3f}"
          f"  (range {gnn['macro_f1_min']:.3f}-{gnn['macro_f1_max']:.3f}, {len(gnn['runs'])} seeds)")
    print(f"  gap               {gap:+.3f}")
    print(f"  gap vs seed sd    {'LARGER — a real difference' if abs(gap) > gnn['macro_f1_std'] else 'SMALLER — not distinguishable'}")
    print()
```

- [ ] **Step 3: Per-class comparison**

```python
rows = []
for split_name in ("random", "scaffold"):
    classic = json.loads((RESULTS_DIR / f"classic_{split_name}.json").read_text())
    best_key = max(classic, key=lambda k: classic[k]["macro_f1"])
    gnn = json.loads((RESULTS_DIR / f"gnn_{split_name}.json").read_text())

    for taste in TASTE_CLASSES:
        gnn_scores = [run["per_class_f1"][taste] for run in gnn["runs"] if run["per_class_f1"][taste] is not None]
        rows.append({
            "split": split_name, "taste": taste,
            "support": classic[best_key]["per_class_support"][taste],
            f"classical ({best_key})": classic[best_key]["per_class_f1"][taste],
            "GNN mean": float(np.mean(gnn_scores)) if gnn_scores else None,
        })
pd.DataFrame(rows).round(3)
```

- [ ] **Step 4: Write the verdict**

Add a markdown cell stating, in this order:
- which method scored higher on each split, and by how much;
- whether that gap exceeds the GNN's own seed-to-seed standard deviation, and therefore whether the two methods are distinguishable on this dataset at all;
- the two asymmetries in the comparison — single run versus five-seed mean, and hyperparameters tuned on validation versus hardcoded — both of which favour the GNN;
- which classes each method actually wins, with supports, since macro-F1 here is heavily influenced by `sour` at 37 molecules;
- the stereochemistry ceiling from notebook 04: neither method can distinguish enantiomers, because the representation does not carry the distinction.

If the GNN does not beat the classical baseline, write that plainly. A graph network
failing to beat a Random Forest on 2289 molecules is an ordinary and well-documented
outcome — small datasets favour lower-variance models — and reporting it honestly is
worth more than a result engineered to look better.

- [ ] **Step 5: Update the README**

Add an `AttentiveFP` row to the Results table generated from the JSON, add
`make graphs` and `make train-gnn` to the Setup sequence after `make train`, and add
notebooks 04 and 06 to the Layout section. Generate the table rather than typing it:

```python
print(comparison.pivot_table(index=["method", "model"], columns="split", values="macro_f1").round(3).to_markdown())
```

- [ ] **Step 6: Execute and commit**

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1800 notebooks/06_model_comparison.ipynb
.venv/bin/pytest -q
git add notebooks/06_model_comparison.ipynb README.md
git commit -m "docs: Methods 1 vs 2 comparison with seed spread and per-class breakdown"
```

---

## Definition of Done

- [ ] `make test` passes with no failures
- [ ] `data/processed/graph_vocabulary.json` is generated from the training fold and its widths are reported
- [ ] Every one of the 2289 molecules in both splits encodes as a graph — verified, not assumed
- [ ] `results/gnn_random.json` and `results/gnn_scaffold.json` are committed, each with the selected configuration, the search trials, and one entry per seed
- [ ] The GNN is reported as a mean with a spread across five seeds, never as a single number
- [ ] The comparison states whether the gap against Plan 1 exceeds the seed-to-seed noise
- [ ] The comparison names both asymmetries that favour the GNN: five-seed mean versus single run, and validation-tuned versus hardcoded hyperparameters
- [ ] The stereochemistry ceiling is reported: ChemTastesDB carries no stereo, so no model in this project can distinguish enantiomers
- [ ] The attention figure is described accurately: it is AttentiveFP's readout attention over atoms, extracted from a forward pass verified to match the library's own, and it is NOT conditioned on the predicted class
- [ ] Notebooks 04 and 06 run clean from a restarted kernel
- [ ] The committed split files are byte-for-byte unchanged

## What Plan 3 will need from this plan

- `ctp.features.graphs.{GraphVocabulary, encode_graph, build_dataset}` and `data/processed/graph_vocabulary.json` — the Streamlit app encodes a user-supplied SMILES through exactly these.
- `ctp.models.gnn.{build_model, fit, predict}` and the selected configuration recorded in `results/gnn_random.json`.
- **A gap this plan leaves open:** `train_gnn.py` does not persist model weights. The Streamlit app needs a trained AttentiveFP at startup, so Plan 3 must either save a checkpoint here or retrain on load. Saving a checkpoint to `models/` (gitignored) with a documented `make` target is the cleaner option and belongs in Plan 3's Task 1.
