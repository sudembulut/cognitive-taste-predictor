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

from ctp.config import PROCESSED_DIR, SPLITS_DIR
from ctp.models.classic import encode_labels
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

    if raw.x.shape[0] == 0:
        # `from_smiles` does not raise on unparseable input: it silently falls
        # back to an empty (0-atom, 0-edge) `Data` instead of erroring. Letting
        # that through would replace a garbled SMILES with a graph that is
        # indistinguishable from "molecule with no atoms" - a silent zero,
        # exactly the failure mode `fingerprints._mol_or_raise` refuses. Raise
        # here for the same reason. This is a zero-*atom* check only; zero-bond,
        # single-atom molecules such as [OH-] and [Br-] are real and must not
        # trip it.
        raise ValueError(f"could not parse SMILES: {smiles!r}")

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
    # Reuse the classical pipeline's label encoder rather than re-deriving the
    # name -> index mapping here, so the two paths cannot drift apart.
    labels = encode_labels(df["taste"].astype(str).tolist())

    dataset = []
    for (_, row), label in zip(df.iterrows(), labels):
        data = encode_graph(row["smiles_canonical"], vocab)
        data.y = torch.tensor([int(label)], dtype=torch.int64)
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
