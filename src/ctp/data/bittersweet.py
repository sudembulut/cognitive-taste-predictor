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
