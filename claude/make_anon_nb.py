"""Build notebooks/E_bottleneck_anonymizer.ipynb (Method E).

The notebook is a thin wrapper: all model and evaluation code lives in
src/anon_sanitizer.py and src/privacy_har.py.   Run:  python claude/make_anon_nb.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "E_bottleneck_anonymizer.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Method E: bottleneck anonymizer (height + gait privacy)

**Problem with A–C and `adversarial`:** they fool only the adversary they were trained against. An
attacker that is *retrained* on the released CSI still recovers identity (~0.84) and height.
Static removal does protect privacy, but costs activity accuracy (0.885 → 0.76).

**Method E** releases CSI in the same format (an ISAC device can still run HAR on it) and combines four pieces:

| Piece | What it does | Leak it targets |
|---|---|---|
| Posture codebook (v3) | each window's static profile → small encoder → one of 16 learned codes → decoder (≤ 4 bits per window), trained toward the coarse band profile *and* against the adversaries | height / body size and the per-recording static fingerprint (the main identity leak) |
| Content bottleneck | dynamics → conv encoder (25 Hz) → instance norm → 64-code VQ codebook → decoder | residual identity in motion, gait micro-signature |
| Tempo jitter | content resampled in time by ±10 % (training and release) | stride cadence |
| Adversary ensemble with resets | 2 CNN + 1 feature-MLP identity adversaries and a height CNN; one is re-initialised every 2 epochs | "fools only its own adversary" |

**Evaluation** (dataset 2: MC1-05/06 HAR, 6 activities, 7 people, 4 Rx), every attacker trained **fresh** on the released data:
activity accuracy (utility); identity accuracy (CNN, logistic, boosting → **worst case**); gait = identity from walking windows;
**cross-session gait** (train on 05, test on 06: the person, not the recording); height MAE (CNN, identity→height, ridge, boosting → **worst case**).

Code: `src/anon_sanitizer.py` (method), `src/privacy_har.py` (evaluation). Set `QUICK_RUN=1` for a smoke test."""),
    code("""import os
import sys
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / "data").is_dir() else Path.cwd().parent  # project folder
QUICK_RUN = os.environ.get("QUICK_RUN", "0") == "1"
RERUN = os.environ.get("RERUN", "1") == "1"      # RERUN=0: only re-plot saved results
GPU_MEM_GB = float(os.environ.get("GPU_MEM_GB", "10"))   # TensorFlow memory cap (12 GiB card)

RESULTS_DIR = ROOT / "results" / "dataset2_anon"
METHODS = [
    "none",                     # raw CSI (the "before")
    "static_removal",           # strongest earlier privacy baseline
    "static_coarse:15",         # fixed band-averaged static profile (Method E v2 front end)
    "adversarial:1.0",          # earlier learned sanitizer
    "anon:0.3", "anon:1.0", "anon:3.0",                       # Method E, privacy weight sweep
    "anon:1.0/coarsestatic",                                  # v2: fixed static instead of posture codebook
    "anon:1.0/nostatic", "anon:1.0/novq",                     # ablations: drop one piece
    "anon:1.0/noresets", "anon:1.0/notempo",
]
if QUICK_RUN:
    RESULTS_DIR = RESULTS_DIR / "quick_test"
    METHODS = ["none", "anon:1.0"]
print("Results ->", RESULTS_DIR)"""),
    md("## Run the sweep\nRuns `src/privacy_har.py` in a subprocess (GPU memory is released when it ends). "
       "Expect ~5–10 min per baseline and ~25 min per Method E run on a 12 GB GPU (~5 h for the full list)."),
    code("""if RERUN or not (RESULTS_DIR / "results.json").exists():
    cmd = [sys.executable, str(ROOT / "src" / "privacy_har.py"),
           "--methods", ",".join(METHODS), "--out", str(RESULTS_DIR),
           "--gpu-mem-gb", str(GPU_MEM_GB)] + (["--quick"] if QUICK_RUN else [])
    print(" ".join(cmd), flush=True)
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2"}
    with subprocess.Popen(cmd, cwd=ROOT / "src", stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, env=env) as proc:
        for line in proc.stdout:
            print(line, end="")
    if proc.returncode:
        raise RuntimeError(f"privacy_har.py failed (exit {proc.returncode})")
else:
    print("RERUN=0: using saved", RESULTS_DIR / "results.json")"""),
    md("## Results table"),
    code("""res = pd.DataFrame(json.loads((RESULTS_DIR / "results.json").read_text())["results"])
cols = {
    "method": "method",
    "act_acc": "activity acc",
    "act_acc_raw_model": "raw HAR model acc",
    "id_acc_best": "ID acc (worst case)",
    "id_acc_xact": "ID acc (cross-act)",
    "id_acc_walk": "gait ID (walk only)",
    "gait_xsession_acc": "gait ID (cross-session)",
    "id_acc_xsession": "ID (cross-session)",
    "height_mae_best_cm": "height MAE cm (worst case)",
    "distortion_mse": "distortion",
    "gpu_peak_mb": "GPU peak MB",
}
table = res[list(cols)].rename(columns=cols).set_index("method")
print(f"Chance: identity {1/7:.3f}, cross-session identity {res['xsession_chance'].iloc[0]:.3f}; "
      f"height predict-the-mean baseline {res['height_baseline_mae_cm'].iloc[0]:.1f} cm")
display(table.style.format(precision=3))"""),
    md("## Privacy vs utility per method\nOne panel per metric, same method order everywhere. Dashed line = "
       "chance (identity) or predict-the-mean baseline (height). Method E rows are violet."),
    code("""FAMILY_COLORS = {"none": "#2a78d6", "noise": "#eb6834", "freq_pool": "#1baf7a",
                 "static_removal": "#eda100", "adversarial": "#e87ba4",
                 "static_coarse": "#008300", "anon": "#6250d6"}   # fixed categorical order
INK2, MUTED, GRID, SURFACE = "#52514e", "#898781", "#e8e7e3", "#fcfcfb"
family = lambda m: m.split("+")[-1].split(":")[0]

panels = [
    ("act_acc", "Activity accuracy\\n(higher = more useful)", None, None),
    ("id_acc_best", "Identity acc, worst case\\n(lower = more private)", 1 / 7, "chance"),
    ("gait_xsession_acc", "Gait ID across sessions\\n(lower = more private)",
     res["xsession_chance"].iloc[0], "chance"),
    ("height_mae_best_cm", "Height MAE cm, worst case\\n(higher = more private)",
     res["height_baseline_mae_cm"].iloc[0], "baseline"),
]
methods = list(res["method"])
y = np.arange(len(methods))[::-1]
fig, axes = plt.subplots(1, len(panels), figsize=(15, 0.42 * len(methods) + 1.6),
                         sharey=True, facecolor=SURFACE)
for ax, (key, title, ref, ref_label) in zip(axes, panels):
    ax.set_facecolor(SURFACE)
    ax.barh(y, res[key], height=0.62, color=[FAMILY_COLORS.get(family(m), MUTED) for m in methods],
            edgecolor=SURFACE, linewidth=2, zorder=2)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls="--", zorder=3)
        ax.text(ref, 1.0, f" {ref_label}", color=MUTED, fontsize=8, va="bottom",
                transform=ax.get_xaxis_transform())
    ax.set_title(title, color=INK2, fontsize=10, loc="left", pad=16)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
axes[0].set_yticks(y, methods)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "method_E_panels.png", dpi=160, facecolor=SURFACE)
plt.show()"""),
    md("""## How to read it
* **Success** = a Method E row with activity accuracy above `static_removal` *and* worst-case identity and
  cross-session gait near the dashed chance line, height MAE near the baseline.
* **Ablations** show which piece removes which leak: `coarsestatic` (v2: fixed band average, no posture codebook)
  and `nostatic` → identity and height come back through the static profile; `novq` / `notempo` → leaks through
  the dynamics; `noresets` → retrained attackers recover identity (the A–C failure).
* Development check (one seed): v2 `anon:1.0/coarsestatic` gave act 0.71, worst-case ID 0.63, height 4.0 cm;
  v3 `anon:1.0` gave act 0.80, worst-case ID 0.30, height 6.7 cm (`static_removal`: 0.75 / 0.50 / 5.9 cm).
* `ID (cross-session)` and `gait ID (cross-session)` on **raw** (`none`) are the ceiling: if raw is already near
  chance there, that test cannot show a gain (as in the dataset-1 cross-setup results).
* `raw HAR model acc` = a HAR model trained on raw CSI, run on released CSI (deployment without retraining)."""),
    code("""display(Image(str(RESULTS_DIR / "tradeoff.png")))
display(Markdown((RESULTS_DIR / "summary.md").read_text()))"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT)
