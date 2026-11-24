"""
Load EHUNAM .mat files from data/mat_files/ if they are there, otherwise
read them straight out of the Figshare zip (no 72 GB extraction).

    from ehunam_data import load_mat, mat_available
    d = load_mat(DATA_DIR / "MC1_01B_1_PC_a_#_#_#_01.mat")   # dict, like loadmat

Lookup order for a path like DATA_DIR / name:
    1. the file itself, if it exists          (original behaviour, unchanged)
    2. member `name` inside the EHUNAM zip    (fallback, via ehunam_zip.EhunamZip)

The zip is found at $EHUNAM_ZIP, else <project>/data/28541225.zip.
Set EHUNAM_CACHE_MATS=1 to also save each file read from the zip into
data/mat_files/, so later runs take the fast path.
"""

import io
import os
from functools import lru_cache
from pathlib import Path

from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent  # project folder
DEFAULT_ZIP = ROOT / "data" / "28541225.zip"
DEFAULT_MAT_DIR = ROOT / "data" / "mat_files"


def find_zip():
    """Path to the EHUNAM Figshare zip, or None if it cannot be found."""
    env = os.environ.get("EHUNAM_ZIP")
    for p in ([Path(env)] if env else []) + [DEFAULT_ZIP]:
        if p.is_file():
            return p
    return None


@lru_cache(maxsize=1)
def _zip():
    path = find_zip()
    if path is None:
        return None
    from ehunam_zip import EhunamZip   # needs `pip install inflate64`
    return EhunamZip(path)


@lru_cache(maxsize=1)
def _zip_names():
    z = _zip()
    return frozenset(z.names()) if z is not None else frozenset()


def mat_available(path):
    """True if `path` exists on disk or its file name is inside the zip."""
    path = Path(path)
    return path.exists() or path.name in _zip_names()


def read_mat_bytes(path):
    """Raw bytes of a .mat file, from disk if present, else from the zip."""
    path = Path(path)
    if path.exists():
        return path.read_bytes()
    elif path.name in _zip_names():
        data = _zip().read(path.name)
        if os.environ.get("EHUNAM_CACHE_MATS") == "1":
            DEFAULT_MAT_DIR.mkdir(parents=True, exist_ok=True)
            (DEFAULT_MAT_DIR / path.name).write_bytes(data)
        return data
    raise FileNotFoundError(
        f"{path.name}: not found at {path} and not in the EHUNAM zip "
        f"({find_zip() or 'zip not found: set EHUNAM_ZIP or put it at ' + str(DEFAULT_ZIP)})")


def load_mat(path, **kwargs):
    """Drop-in replacement for scipy.io.loadmat(path) with the zip fallback."""
    path = Path(path)
    if path.exists():
        return loadmat(path, **kwargs)
    return loadmat(io.BytesIO(read_mat_bytes(path)), **kwargs)
