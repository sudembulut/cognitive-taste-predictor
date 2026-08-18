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
