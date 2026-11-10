"""Checks that every notebook's settings cell finds the data and results folders from notebooks/,
and that the src scripts import and resolve their default paths."""
import os, sys, subprocess
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "notebooks")  # Jupyter runs notebooks from their own folder
for nb_path in sorted(Path(".").glob("*.ipynb")):
    nb = nbformat.read(nb_path, as_version=4)
    cell = next(c.source for c in nb.cells if c.cell_type == "code" and "ROOT =" in c.source)
    lines = [l for l in cell.splitlines() if l.startswith(("ROOT", "DATA_DIR", "RESULTS_DIR", "RES ="))]
    g = {}
    exec("import os\nfrom pathlib import Path\n" + "\n".join(lines), g)
    found = {k: Path(g[k]).is_dir() for k in ("DATA_DIR", "RESULTS_DIR", "RES") if k in g}
    print(nb_path.name, found, "mat files:", len(list(Path(g["DATA_DIR"]).glob("*.mat"))) if "DATA_DIR" in g else "-")

os.chdir(ROOT)
for script in ("privacy_har.py", "height_privacy.py", "prepare_har_data.py"):
    r = subprocess.run([sys.executable, str(ROOT / "src" / script), "--help"], capture_output=True, text=True)
    print(script, "help ok" if r.returncode == 0 else r.stderr[-500:])
sys.path.insert(0, str(ROOT / "src"))
import privacy_har, height_privacy
print("cache exists:", (privacy_har.ROOT / "data" / "cache" / "ehunam_har.npz").exists(),
      (height_privacy.ROOT / "data" / "cache" / "ehunam_empty.npz").exists())
