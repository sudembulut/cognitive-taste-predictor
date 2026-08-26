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
