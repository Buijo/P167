"""One-off: makes QUICK_RUN smoke tests write to results/dataset1_height/quick_test/ so they never
overwrite the real results."""
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent.parent
LINE = 'QUICK_RUN = os.environ.get("QUICK_RUN", "0") == "1"\n'
ADD = ('if QUICK_RUN:  # keep smoke-test output away from the real results\n'
       '    RESULTS_DIR = RESULTS_DIR / "quick_test"\n'
       '    RESULTS_DIR.mkdir(exist_ok=True)\n')
for name in ("A_height_attacker_on_Z", "B_height_attacker_on_output_CSI", "C_residual_edit", "D_static_blur"):
    p = ROOT / "notebooks" / f"{name}.ipynb"
    nb = nbformat.read(p, as_version=4)
    cell = next(c for c in nb.cells if c.cell_type == "code" and LINE in c.source)
    if ADD not in cell.source:
        cell.source = cell.source.replace(LINE, LINE + ADD)
    nbformat.write(nb, p)
    print(name, "ok")
