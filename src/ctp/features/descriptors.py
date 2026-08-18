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
    coerced = raw.apply(pd.to_numeric, errors="coerce")
    # A handful of Mordred columns (e.g. Lipinski, GhoseFilter) are native bool
    # dtype, which `pd.to_numeric` leaves untouched since it is already "numeric"
    # in pandas' eyes. `np.issubdtype(bool, np.number)` is False, though, so an
    # explicit float cast is needed to make every column genuinely numeric.
    return coerced.astype(float).reset_index(drop=True)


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
