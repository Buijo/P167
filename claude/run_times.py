"""Prints how long each executed notebook took, from the per-cell timestamps nbconvert/Jupyter store."""
from datetime import datetime
from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parent.parent
paths = sorted((ROOT / "notebooks").glob("*.ipynb")) + sorted((ROOT / "results").rglob("*.ipynb"))
for p in paths:
    nb = nbformat.read(p, as_version=4)
    ts = []
    for c in nb.cells:
        ex = c.get("metadata", {}).get("execution", {})
        for k in ("iopub.execute_input", "shell.execute_reply"):
            if k in ex:
                ts.append(datetime.fromisoformat(ex[k].replace("Z", "+00:00")))
    if ts:
        print(f"{p.relative_to(ROOT)}: {(max(ts) - min(ts)).total_seconds() / 3600:.1f} h")
    else:
        print(f"{p.relative_to(ROOT)}: no timing")
