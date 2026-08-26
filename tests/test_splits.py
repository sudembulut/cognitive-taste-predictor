import json

import pandas as pd
import pytest

from ctp import splits
from ctp.config import PROCESSED_DIR, SEED, SPLITS_DIR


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


def test_scaffold_split_deviates_from_overall_class_distribution_more_than_random_split(
    frame,
):
    """Pins the class-prior caveat documented in `scaffold_split`'s docstring and
    `data/splits/README.md` to a checked fact: because `scaffold_split` groups
    molecules by scaffold with no regard for taste label, its val/test folds drift
    further from the overall class distribution than `random_split`'s stratified
    folds do. The assertion is qualitative (one split deviates more than the
    other), not a pin on exact percentages, so it survives incidental changes to
    the fixture or the fold sizes. If this ever fails, `scaffold_split` has
    become (accidentally or intentionally) stratified, and the docs describing
    the class-prior skew need to be revisited.
    """
    overall = frame["taste"].value_counts(normalize=True)

    def max_deviation(split: splits.Split) -> float:
        deviations = []
        for fold in ("val", "test"):
            subset = frame[frame["id"].isin(split[fold])]
            share = subset["taste"].value_counts(normalize=True)
            for taste in overall.index:
                deviations.append(abs(share.get(taste, 0) - overall[taste]))
        return max(deviations)

    random_deviation = max_deviation(splits.random_split(frame, seed=SEED))
    scaffold_deviation = max_deviation(splits.scaffold_split(frame, seed=SEED))

    assert scaffold_deviation > random_deviation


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


@pytest.mark.skipif(
    not (PROCESSED_DIR / "tastants.parquet").exists(),
    reason=(
        "data/processed/tastants.parquet is gitignored and not present in this "
        "checkout. Regenerate it with `make clean-data` to run this test."
    ),
)
@pytest.mark.parametrize("split_name", ["random", "scaffold"])
def test_committed_split_canonical_smiles_are_pairwise_disjoint(split_name):
    """Leakage regression test (spec-mandated).

    id-disjointness alone does not prove there is no leakage: two different ids
    could still carry the same canonical SMILES if a future change to the data
    pipeline moved deduplication after splitting. This test reads the real,
    committed split files and the real processed table and checks the thing that
    actually matters - that no canonical SMILES string appears in more than one
    fold - so that invariant is pinned rather than merely implied by pipeline
    ordering.
    """
    tastants = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    smiles_of = dict(zip(tastants["id"].astype(str), tastants["smiles_canonical"]))

    split = splits.load_split(SPLITS_DIR / f"{split_name}.json")
    smiles_by_fold = {
        fold: {smiles_of[molecule_id] for molecule_id in split[fold] if molecule_id in smiles_of}
        for fold in ("train", "val", "test")
    }

    n_collected = sum(len(smiles) for smiles in smiles_by_fold.values())
    assert n_collected == len(tastants), (
        f"the three folds of '{split_name}' collected {n_collected} canonical "
        f"SMILES between them but tastants.parquet has {len(tastants)} rows - "
        "some split id was silently dropped (not found in smiles_of), which "
        "would let the disjointness assertions below pass trivially on "
        "emptied-out fold sets instead of actually checking for leakage"
    )

    assert smiles_by_fold["train"] & smiles_by_fold["val"] == set()
    assert smiles_by_fold["train"] & smiles_by_fold["test"] == set()
    assert smiles_by_fold["val"] & smiles_by_fold["test"] == set()
