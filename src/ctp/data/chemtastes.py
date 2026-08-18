"""Turn the raw ChemTastesDB spreadsheet into the modeling table.

Every row that leaves the pipeline is counted in a CleaningReport. The report is
the point: "we started with 2947 rows and modelled N" is only a defensible
sentence if the difference is itemised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from ctp.config import (
    CLASS_TASTE_MAP,
    PROCESSED_DIR,
    RAW_DIR,
    TASTE_CLASSES,
)

# RDKit logs a warning per unparseable SMILES. We count them ourselves and report
# the total, so the per-molecule noise adds nothing.
RDLogger.DisableLog("rdApp.*")

_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()

RAW_FILENAME = "ChemTastesDB_database.xlsx"
RAW_SHEET = "database"
OUTPUT_FILENAME = "tastants.parquet"


@dataclass
class CleaningReport:
    """A full account of what happened to every input row."""

    n_input: int = 0
    n_missing_label: int = 0
    n_out_of_scope: int = 0
    n_parse_failed: int = 0
    n_duplicates_removed: int = 0
    n_conflicting_removed: int = 0
    n_output: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    excluded_counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"input rows                  {self.n_input:>6}",
            f"  missing label             {self.n_missing_label:>6}",
            f"  out-of-scope class        {self.n_out_of_scope:>6}",
            f"  unparseable SMILES        {self.n_parse_failed:>6}",
            f"  duplicate structures      {self.n_duplicates_removed:>6}",
            f"  conflicting labels        {self.n_conflicting_removed:>6}",
            f"output rows                 {self.n_output:>6}",
            "",
            "class counts:",
        ]
        lines += [f"  {name:<12} {count:>6}" for name, count in sorted(self.class_counts.items())]
        if self.excluded_counts:
            lines += ["", "excluded classes:"]
            lines += [
                f"  {name:<14} {count:>6}"
                for name, count in sorted(self.excluded_counts.items())
            ]
        return "\n".join(lines)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the ChemTastesDB sheet exactly as published."""
    path = path or RAW_DIR / RAW_FILENAME
    return pd.read_excel(path, sheet_name=RAW_SHEET)


def largest_fragment_smiles(smiles: str) -> str | None:
    """Canonical SMILES of the largest fragment, or None if the input will not parse.

    Multi-component entries in ChemTastesDB are usually a tastant paired with a
    counter-ion (sodium benzoate, potassium acesulfame). The counter-ion carries no
    structural information about taste, and keeping it would make two salts of the
    same acid look like two different molecules.
    """
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return Chem.MolToSmiles(_LARGEST_FRAGMENT.choose(mol))


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the full cleaning pipeline and return the table plus its report."""
    report = CleaningReport(n_input=len(df))

    labels = df["Class taste"]

    missing = labels.isna()
    report.n_missing_label = int(missing.sum())
    working = df.loc[~missing].copy()

    in_scope = working["Class taste"].isin(CLASS_TASTE_MAP)
    excluded = working.loc[~in_scope, "Class taste"]
    report.n_out_of_scope = int(len(excluded))
    report.excluded_counts = {str(k): int(v) for k, v in excluded.value_counts().items()}
    working = working.loc[in_scope].copy()

    working["taste"] = working["Class taste"].map(CLASS_TASTE_MAP)
    working["smiles_canonical"] = working["canonical SMILES"].map(largest_fragment_smiles)

    unparseable = working["smiles_canonical"].isna()
    report.n_parse_failed = int(unparseable.sum())
    working = working.loc[~unparseable].copy()

    # A structure annotated with two different tastes is a data conflict we cannot
    # resolve, so every row involved is removed rather than one being picked.
    tastes_per_structure = working.groupby("smiles_canonical")["taste"].nunique()
    conflicted = set(tastes_per_structure[tastes_per_structure > 1].index)
    is_conflicted = working["smiles_canonical"].isin(conflicted)
    report.n_conflicting_removed = int(is_conflicted.sum())
    working = working.loc[~is_conflicted].copy()

    before_dedup = len(working)
    working = working.drop_duplicates(subset="smiles_canonical", keep="first").copy()
    report.n_duplicates_removed = before_dedup - len(working)

    out = pd.DataFrame(
        {
            "id": working["ID"].astype(str),
            "name": working["Name"].astype(str),
            "smiles_canonical": working["smiles_canonical"],
            "taste": pd.Categorical(working["taste"], categories=TASTE_CLASSES),
            # PubChem CID is nominally numeric but the raw sheet mixes ints, CAS
            # numbers, "*" placeholders, and blanks in this column, so pyarrow
            # cannot infer a single type. A value that is not a genuine PubChem CID
            # must not sit in a column named pubchem_cid, so anything that does not
            # coerce to a number (CAS strings, "*" placeholders, blanks) becomes a
            # null rather than being preserved or silently turned into the string
            # "nan". Real CIDs are stored as pandas' nullable Int64 dtype, which
            # pyarrow writes without complaint.
            "pubchem_cid": pd.to_numeric(working["PubChem CID"], errors="coerce").astype("Int64"),
        }
    ).reset_index(drop=True)

    report.n_output = len(out)
    report.class_counts = {
        str(k): int(v) for k, v in out["taste"].value_counts().items() if v > 0
    }
    return out, report


def build(path: Path | None = None, out: Path | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Load, clean, and persist the modeling table."""
    out = out or PROCESSED_DIR / OUTPUT_FILENAME
    frame, report = clean(load_raw(path))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    return frame, report


def main() -> None:
    frame, report = build()
    print(report.summary())
    print(f"\nwrote {len(frame)} rows to {PROCESSED_DIR / OUTPUT_FILENAME}")


if __name__ == "__main__":
    main()
