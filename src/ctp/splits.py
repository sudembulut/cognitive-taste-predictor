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

    Unlike `random_split`, this split is NOT class-stratified: scaffold groups are
    assigned to folds by size, with no regard for which taste labels ride along
    with them. Because scaffold families are not evenly distributed across tastes
    (large, easily-scaffolded families tend to skew bitter; small or acyclic
    families skew toward the rarer classes), the resulting val and test folds have
    a class prior that measurably differs from both the overall dataset and from
    `random_split`'s folds - see `data/splits/README.md` for the exact per-class
    numbers. This matters because the project's main use of the two splits is to
    read the gap between a model's random-split score and its scaffold-split score
    as a measure of "how much of the random-split score came from training on close
    analogues." That reading is only valid if the two splits differ solely in
    scaffold overlap. Since they also differ in class prevalence, part of any
    observed gap in an aggregate metric (accuracy, macro-F1, etc.) is a class-prior
    effect rather than a novelty effect - most visibly, `tasteless` prevalence in
    the scaffold folds drops to roughly half of its overall share, while `bitter`
    prevalence rises several points. Anyone interpreting a random-vs-scaffold gap
    should look at the per-class support and per-class scores alongside the
    aggregate number, not attribute the whole gap to scaffold novelty.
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
