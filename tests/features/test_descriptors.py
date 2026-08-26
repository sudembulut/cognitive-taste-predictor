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
