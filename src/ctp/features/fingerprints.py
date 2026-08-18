"""Bit-vector molecular representations.

Morgan (ECFP) fingerprints encode which circular substructures are present around
each atom; MACCS keys answer 167 fixed yes/no questions about functional groups.
Both are the classical input to tree models for structure-property prediction.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from ctp.config import FEATURES_DIR, PROCESSED_DIR

RDLogger.DisableLog("rdApp.*")

MORGAN_BITS = 1024
MORGAN_RADIUS = 2


def _mol_or_raise(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"could not parse SMILES: {smiles!r}")
    return mol


def morgan_fingerprint(
    smiles: str,
    n_bits: int = MORGAN_BITS,
    radius: int = MORGAN_RADIUS,
) -> np.ndarray:
    """Morgan/ECFP bit vector for one molecule."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return generator.GetFingerprintAsNumPy(_mol_or_raise(smiles)).astype(np.uint8)


def maccs_keys(smiles: str) -> np.ndarray:
    """167-bit MACCS structural key vector for one molecule."""
    return np.array(MACCSkeys.GenMACCSKeys(_mol_or_raise(smiles)), dtype=np.uint8)


def featurize(smiles: Sequence[str], kind: str = "morgan", **kwargs) -> np.ndarray:
    """Stack fingerprints for a sequence of SMILES, preserving input order."""
    if kind == "morgan":
        rows = [morgan_fingerprint(s, **kwargs) for s in smiles]
    elif kind == "maccs":
        rows = [maccs_keys(s) for s in smiles]
    else:
        raise ValueError(f"unknown fingerprint kind: {kind!r}")
    return np.vstack(rows)


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED_DIR / "tastants.parquet")
    smiles = df["smiles_canonical"].tolist()

    morgan = featurize(smiles, kind="morgan")
    np.save(FEATURES_DIR / f"morgan_{MORGAN_BITS}.npy", morgan)
    print(f"morgan  {morgan.shape} -> {FEATURES_DIR / f'morgan_{MORGAN_BITS}.npy'}")

    maccs = featurize(smiles, kind="maccs")
    np.save(FEATURES_DIR / "maccs.npy", maccs)
    print(f"maccs   {maccs.shape} -> {FEATURES_DIR / 'maccs.npy'}")

    # Every feature matrix is row-aligned to this id list. Without it, a matrix on
    # disk is just numbers with no way to know which molecule each row describes.
    index_path = FEATURES_DIR / "feature_index.json"
    index_path.write_text(json.dumps(df["id"].astype(str).tolist(), indent=2) + "\n")
    print(f"index   {len(df)} ids -> {index_path}")


if __name__ == "__main__":
    main()
