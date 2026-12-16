"""Download the three raw datasets into data/raw/ and unpack them.

Usage (from the repository root):

    python scripts/download_data.py            # all three
    python scripts/download_data.py unas mmm   # only some

Each archive is checked against a known SHA-256 hash, so every team member
builds from exactly the same files. Nothing here is stored in Git.

Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"

# name -> (url, archive file name, expected SHA-256)
SOURCES = {
    # Pyramid of Unas, original archive from the dataset author (Franken and
    # van Gemert, 2013). Linked from https://github.com/morrisfranken/glyphreader
    "unas": (
        "http://iamai.nl/downloads/GlyphDataset.zip",
        "GlyphDataset.zip",
        "4acedc6bb2667a6ce80aa6b142db5705e54dc79402d09551358969733e852fc9",
    ),
    # MMM and MEH, linked from
    # https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets (CC BY-SA 4.0)
    "mmm": (
        DRIVE.format("1EGntzp66OnPi8VtlYg-2EBNoLTl4Huul"),
        "MMM.zip",
        "5c43b2622b8322497d03d220e912ab0f63f0bcf2803dd182156952f1b500a7ad",
    ),
    "meh": (
        DRIVE.format("1lM-XDgHpBcQ4-2JDyp5ZvDYgcvssT6an"),
        "MEH.zip",
        "7cc7eec6fa6f79fab92a61f006ce6859e26cedd9b6c31bb6754870c659207d11",
    ),
}


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hash of a file as a hex string."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    """Download ``url`` to ``target`` (skipped if the file is already there)."""
    if target.exists():
        print(f"  already downloaded: {target.name}")
        return
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    partial = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
    partial.rename(target)
    print(f"  downloaded {target.name}: {target.stat().st_size / 1e6:.1f} MB")


def unpack(archive: Path, folder: Path) -> None:
    """Unpack a zip archive into ``folder``, refusing paths that leave it."""
    if not zipfile.is_zipfile(archive):
        raise SystemExit(f"{archive.name} is not a zip file. Delete it and try again.")
    root = folder.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            destination = (folder / member).resolve()
            if root != destination and root not in destination.parents:
                raise SystemExit(f"Unsafe path in {archive.name}: {member}")
        bundle.extractall(folder)
    print(f"  unpacked into {folder.relative_to(REPO_ROOT)}")


def main(names: list[str]) -> None:
    for name in names or list(SOURCES):
        if name not in SOURCES:
            raise SystemExit(f"Unknown dataset '{name}'. Choose from: {', '.join(SOURCES)}")
        url, file_name, expected = SOURCES[name]
        folder = RAW_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / file_name
        print(f"{name}:")
        download(url, archive)
        actual = sha256_of(archive)
        if expected and actual != expected:
            raise SystemExit(
                f"  SHA-256 mismatch for {file_name}.\n"
                f"  expected {expected}\n  got      {actual}\n"
                "  The file changed at the source or the download broke. Tell the team."
            )
        print(f"  sha256 {actual}")
        unpack(archive, folder)


if __name__ == "__main__":
    main(sys.argv[1:])
