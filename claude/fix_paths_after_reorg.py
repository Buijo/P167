"""One-off: updates paths and file names inside notebooks/ and src/ after the folder reorganisation.
Executed records in results/ are left as they were."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent.parent
ROOT_LINE = 'ROOT = Path.cwd() if (Path.cwd() / "data").is_dir() else Path.cwd().parent  # project folder\n'

CODE = [
    ('DATA_DIR = Path(os.environ.get("EHUNAM_MAT_DIR", "./mat_files"))\n',
     ROOT_LINE + 'DATA_DIR = Path(os.environ.get("EHUNAM_MAT_DIR", ROOT / "data" / "mat_files"))\n'),
    ('RESULTS_DIR = Path("./height_attacker_comparison")', 'RESULTS_DIR = ROOT / "results" / "dataset1_height"'),
    ('RES = Path("./height_attacker_comparison")', ROOT_LINE + 'RES = ROOT / "results" / "dataset1_height"'),
    ('Path("results_height_blur/results.json")', 'ROOT / "results" / "dataset2_height_blur" / "results.json"'),
]
TEXT = [  # order matters: longer names first
    ("height_static_blur_analysis.ipynb", "D_static_blur_analysis.ipynb"),
    ("height_static_blur.ipynb", "D_static_blur.ipynb"),
    ("height_attacker_residual_edit.ipynb", "C_residual_edit.ipynb"),
    ("height_attacker_on_output_CSI.ipynb", "B_height_attacker_on_output_CSI.ipynb"),
    ("height_attacker_on_Z.ipynb", "A_height_attacker_on_Z.ipynb"),
    ("height_attacker_comparison/", "results/dataset1_height/"),
    ("`./mat_files`", "`data/mat_files`"),
    ("`height_privacy.py --out results_height_blur`", "`src/height_privacy.py --out results/dataset2_height_blur`"),
    ("`results_height_blur/`", "`results/dataset2_height_blur/`"),
    ('"results_height_blur/ not found yet"', '"results/dataset2_height_blur/ not found yet"'),
]

for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(nb_path, as_version=4)
    n = 0
    for cell in nb.cells:
        src = cell.source
        for a, b in CODE + TEXT:
            if a in src and b not in src:
                src = src.replace(a, b)
        if src != cell.source:
            cell.source, n = src, n + 1
    nbformat.write(nb, nb_path)
    print(f"{nb_path.name}: {n} cells updated")

SRC = {
    "privacy_har.py": [('default="cache/ehunam_har.npz"', 'default=str(ROOT / "data" / "cache" / "ehunam_har.npz")'),
                       ('ap.add_argument("--out", default="results")',
                        'ap.add_argument("--out", default=str(ROOT / "results" / "dataset2_har"))')],
    "height_privacy.py": [('default="cache/ehunam_har.npz"', 'default=str(ROOT / "data" / "cache" / "ehunam_har.npz")'),
                          ('default="cache/ehunam_empty.npz"', 'default=str(ROOT / "data" / "cache" / "ehunam_empty.npz")'),
                          ('default="results_height"', 'default=str(ROOT / "results" / "dataset2_height")')],
    "prepare_har_data.py": [('"cache/ehunam_empty.npz" if args.empty else "cache/ehunam_har.npz"',
                             'str(ROOT / "data" / "cache" / ("ehunam_empty.npz" if args.empty else "ehunam_har.npz"))')],
    "ehunam_zip.py": [('"./mat_files"', '"data/mat_files"')],
}
for name, reps in SRC.items():
    p = ROOT / "src" / name
    s = p.read_text(encoding="utf-8")
    for a, b in reps:
        assert a in s, (name, a)
        s = s.replace(a, b)
    if "ROOT" in s and "ROOT = " not in s:
        s = s.replace("from pathlib import Path\n",
                      "from pathlib import Path\n\nROOT = Path(__file__).resolve().parent.parent  # project folder\n", 1)
    p.write_text(s, encoding="utf-8")
    print(f"src/{name}: updated")
