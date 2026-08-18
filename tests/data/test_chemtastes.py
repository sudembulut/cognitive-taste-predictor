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


def test_clean_coerces_pubchem_cid_to_nullable_int_and_nulls_non_cid_values():
    raw = make_raw([
        ("0001", "Caffeine", 2519, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Bitterness"),
        ("0002", "Placeholder", "*", "CCO", "Bitterness"),
        ("0003", "CAS number", "25353-74-6", "c1ccccc1", "Bitterness"),
        ("0004", "Missing", None, "CCN", "Bitterness"),
    ])
    out, report = chemtastes.clean(raw)

    assert str(out["pubchem_cid"].dtype) == "Int64"
    by_id = out.set_index("id")["pubchem_cid"]
    assert by_id["0001"] == 2519
    assert pd.isna(by_id["0002"])
    assert pd.isna(by_id["0003"])
    assert pd.isna(by_id["0004"])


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
