"""Fetch the three source datasets into data/raw/.

Downloads are idempotent (an existing file is left alone) and atomic (content is
written to a .part file and renamed only after the checksum passes), so an
interrupted run never leaves a half-written file that looks complete.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import tarfile
from pathlib import Path

import requests

from ctp.config import RAW_DIR, ensure_dirs

CHEMTASTES_URL = (
    "https://zenodo.org/api/records/5747393/files/ChemTastesDB_database.xlsx/content"
)
CHEMTASTES_SHA256 = "683bf2eccddf77ac9722547aed4b88e37842307f9145ad953807bcf68ced29f3"

BITTERSWEET_BASE = "https://raw.githubusercontent.com/cosylabiiit/bittersweet/master/data"
BITTERSWEET_FILES = (
    "bitter-train.tsv",
    "bitter-test.tsv",
    "sweet-train.tsv",
    "sweet-test.tsv",
)

CHEMSENSE_TARBALL = (
    "https://github.com/IBM/AI-assisted-chemical-sensing/archive/refs/heads/main.tar.gz"
)
CHEMSENSE_MEMBER_DIR = "src/chemsense/vision/resources/datasets/red_wines"

_CHUNK = 1 << 16


def download_file(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Download `url` to `dest`, skipping the request if `dest` already exists.

    Raises ValueError if `sha256` is given and the downloaded bytes do not match.
    """
    if dest.exists():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()

    try:
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=_CHUNK):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    digest.update(chunk)

        if sha256 is not None and digest.hexdigest() != sha256:
            raise ValueError(
                f"checksum mismatch for {url}: "
                f"expected {sha256}, got {digest.hexdigest()}"
            )
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    part.rename(dest)
    return dest


def download_chemtastes(raw_dir: Path = RAW_DIR) -> Path:
    """ChemTastesDB primary spreadsheet (Zenodo DOI 10.5281/zenodo.5747393)."""
    return download_file(
        CHEMTASTES_URL,
        raw_dir / "ChemTastesDB_database.xlsx",
        sha256=CHEMTASTES_SHA256,
    )


def download_bittersweet(raw_dir: Path = RAW_DIR) -> list[Path]:
    """BitterSweet train/test TSVs, used later for overlap-aware external validation.

    No checksum is pinned: these are served from a mutable git branch, so a pinned
    digest would break the download on any upstream commit rather than protect us.
    """
    target = raw_dir / "bittersweet"
    return [
        download_file(f"{BITTERSWEET_BASE}/{name}", target / name)
        for name in BITTERSWEET_FILES
    ]


def download_chemsense(raw_dir: Path = RAW_DIR) -> Path:
    """IBM chemsense red-wine e-tongue traces.

    The repository tarball is fetched once and only the wine directory is extracted;
    pulling 68 files individually would mean 68 requests for the same result.

    Extraction is staged into a sibling ``.part`` directory and only renamed to the
    final `target` name once every member has been written without error, so an
    interrupted run never leaves a partial extraction that looks complete.
    """
    target = raw_dir / "chemsense_red_wines"
    if target.exists():
        return target

    staging = target.with_name(target.name + ".part")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        response = requests.get(CHEMSENSE_TARBALL, timeout=180)
        response.raise_for_status()

        with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile() or CHEMSENSE_MEMBER_DIR not in member.name:
                    continue
                if not member.name.endswith(".txt"):
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                (staging / Path(member.name).name).write_bytes(extracted.read())
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    staging.rename(target)
    return target


def main() -> None:
    ensure_dirs()
    chemtastes = download_chemtastes()
    print(f"ChemTastesDB  -> {chemtastes}")

    bittersweet = download_bittersweet()
    print(f"BitterSweet   -> {bittersweet[0].parent} ({len(bittersweet)} files)")

    chemsense = download_chemsense()
    n_traces = len(list(chemsense.glob("*.txt")))
    print(f"IBM chemsense -> {chemsense} ({n_traces} traces)")


if __name__ == "__main__":
    main()
