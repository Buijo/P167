"""Zips the whole project folder next to it (Downloads/ISAC_P167.zip), skipping smoke-test output
and Jupyter checkpoints."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = ROOT.parent / "ISAC_P167.zip"
skip = ("quick_test", ".ipynb_checkpoints", "__pycache__")
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and not any(s in p.parts for s in skip):
            z.write(p, Path(ROOT.name) / p.relative_to(ROOT))
            n += 1
with zipfile.ZipFile(out) as z:
    bad = z.testzip()
print(f"{out}  files={n}  size={out.stat().st_size / 1e6:.0f} MB  integrity={'ok' if bad is None else 'BAD: ' + bad}")
