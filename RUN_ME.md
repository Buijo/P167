# RUN_ME: everything you need to run

Run all commands from this folder (`ISAC P167`). The examples use **PowerShell**; on Linux/macOS write
`QUICK_RUN=0 jupyter nbconvert ...` instead of `$env:QUICK_RUN="0"; jupyter nbconvert ...`.

Every result is already in `results/`. You only need to rerun something if you change the code or want to
check a number. Times are from this PC's CPU (24 threads, with several jobs running at once). One job alone,
or a GPU machine, will be faster.

---

## 0. Setup (once per computer)

1. Copy the **whole folder**, including `data/` (about 850 MB).
2. Install Python 3.10+ and the packages:
   ```
   pip install tensorflow numpy pandas scipy scikit-learn matplotlib jupyter nbconvert nbformat inflate64
   ```
3. Quick check that everything loads (a few minutes). With `QUICK_RUN=1` every notebook writes to
   `results/dataset1_height/quick_test/`, so the real results are never overwritten:
   ```
   $env:QUICK_RUN="1"; $env:CONFIG_ONLY="MC1_01B"; jupyter nbconvert --to notebook --execute --output-dir results/dataset1_height/quick_test --output smoke_test.ipynb "notebooks/D_static_blur (Archive).ipynb"
   ```
   Then close that window (or set `$env:QUICK_RUN="0"`) before the real runs.

> Rebuilding `data/cache/` is only needed if it is missing. It needs the original EHUNAM zip and
> `pip install inflate64`: `python src/prepare_har_data.py --zip "<path to 28541225.zip>"`, then the same
> again with `--empty` added (about 6 minutes each).

---

## 1. Long training: run these on the separate computer

The jobs don't depend on each other, so they can run in parallel, **except** that C's final comparison
plot reads A's and B's results (run A and B first if you want that plot). Each command saves an executed
copy of the notebook under `results/.../executed_runs/`, so `notebooks/` stays clean.

| # | What | Time | Writes |
|---|---|---|---|
| 1 | Method A: adversary on the latent Z | ~1 h | `results/dataset1_height/results_latent_z.csv` |
| 2 | Method B: adversary on the output CSI | ~1 h | `results/dataset1_height/results_output_csi.csv` |
| 3 | Method C: original + edit, 3 weights | ~1 h each | `results/dataset1_height/results_residual_edit*.csv` |
| 4 | (Archive) old Method D: static blur, one job per room | ~1.5 h each | `results/dataset1_height/static_blur/*_<room>.csv` |
| 5 | (Archive) old Method D: cross-recording test | ~1.5 h | `results/dataset1_height/static_blur/cross_setup*.csv` |
| 6 | Dataset 2: blur sweep (presence + height) | ~2 h | `results/dataset2_height_blur/` |
| 7 | Dataset 2: activity before/after obfuscation | ~1 h | `results/dataset2_har/` |
| 8 | **Method E**: bottleneck anonymizer + ablations (GPU, ≤12 GB) | ~5 h | `results/dataset2_anon/` |

```
# 1. Method A
$env:QUICK_RUN="0"; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/executed_runs --output A_height_attacker_on_Z.ipynb notebooks/A_height_attacker_on_Z.ipynb

# 2. Method B
$env:QUICK_RUN="0"; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/executed_runs --output B_height_attacker_on_output_CSI.ipynb notebooks/B_height_attacker_on_output_CSI.ipynb

# 3. Method C (one line per reconstruction weight)
$env:QUICK_RUN="0"; $env:RECON_WEIGHT="1";    jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/executed_runs --output C_residual_edit_rw1.ipynb    notebooks/C_residual_edit.ipynb
$env:QUICK_RUN="0"; $env:RECON_WEIGHT="0.1";  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/executed_runs --output C_residual_edit_rw0.1.ipynb  notebooks/C_residual_edit.ipynb
$env:QUICK_RUN="0"; $env:RECON_WEIGHT="0.01"; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/executed_runs --output C_residual_edit_rw0.01.ipynb notebooks/C_residual_edit.ipynb

# 4. (Archive) old Method D, one line per room setup
$env:QUICK_RUN="0"; $env:CROSS_SETUP="0"; $env:CONFIG_ONLY="MC1_01B"; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/static_blur/executed_runs --output "run_MC1_01B (Archive).ipynb" "notebooks/D_static_blur (Archive).ipynb"
$env:QUICK_RUN="0"; $env:CROSS_SETUP="0"; $env:CONFIG_ONLY="MC1_03";  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/static_blur/executed_runs --output "run_MC1_03 (Archive).ipynb"  "notebooks/D_static_blur (Archive).ipynb"
$env:QUICK_RUN="0"; $env:CROSS_SETUP="0"; $env:CONFIG_ONLY="MC1_04";  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/static_blur/executed_runs --output "run_MC1_04 (Archive).ipynb"  "notebooks/D_static_blur (Archive).ipynb"

# 5. (Archive) old Method D, cross-recording test (train on 2 rooms, test on the 3rd)
$env:QUICK_RUN="0"; $env:CROSS_SETUP="1"; Remove-Item Env:CONFIG_ONLY -ErrorAction SilentlyContinue; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset1_height/static_blur/executed_runs --output "run_cross_setup (Archive).ipynb" "notebooks/D_static_blur (Archive).ipynb"

# 6. Dataset 2: blur sweep
python src/height_privacy.py --out results/dataset2_height_blur --methods "none,static_coarse:2,static_coarse:4,static_coarse:15,static_coarse:30,static_coarse:60,static_removal"

# 7. Dataset 2: activity recognition before/after obfuscation
python src/privacy_har.py

# 8. Method E (src/anon_sanitizer.py): sweep + ablations, evaluated with fresh attackers incl. gait tests
$env:QUICK_RUN="0"; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset2_anon/executed_runs --output E_bottleneck_anonymizer.ipynb notebooks/E_bottleneck_anonymizer.ipynb
#    or directly: python src/privacy_har.py --out results/dataset2_anon --methods "none,static_removal,static_coarse:15,adversarial:1.0,anon:0.3,anon:1.0,anon:3.0,anon:1.0/coarsestatic,anon:1.0/nostatic,anon:1.0/novq,anon:1.0/noresets,anon:1.0/notempo"
#    smoke test (~6 min): python src/privacy_har.py --quick --methods none,anon:1.0 --out results/dataset2_anon/quick_test
```

**Data for notebooks A–D / Novermber10:** if `data/mat_files/` is missing, the 15 `.mat` files are read
straight out of `data/28541225.zip` (via `src/ehunam_data.py` + `inflate64`, no extraction). Point to a zip
elsewhere with `$env:EHUNAM_ZIP="D:\path\28541225.zip"`; set `$env:EHUNAM_CACHE_MATS="1"` to also save the
files into `data/mat_files/` on first read.

Each line sets its own environment variables, but they stay set in that PowerShell window. Use a new
window per job, or keep the full lines as written.

**When the jobs finish:** copy `results/` back into this folder on your main computer, overwriting the
old files, then run step 2 below.

---

## 2. Quick: run on any computer (about a minute)

```
jupyter nbconvert --to notebook --execute --inplace "notebooks/D_static_blur_analysis (Archive).ipynb"
```
This rebuilds all old (archived) Method D tables and figures in `results/dataset1_height/static_blur/` from the CSVs above
(and the comparison with A, B, C and dataset 2). Or open it in Jupyter (`Open Jupyter.bat`) and run all cells.

---

## Folder map

| Folder / file | What's in it |
|---|---|
| `RUN_ME.md` | This file |
| `P167_11.10.pptx` | The current progress deck (`P167_10.28.pptx` = last week's) |
| `README.md` | Background: the dataset, the evaluation protocol, dataset-2 results |
| `notebooks/` | The experiments: A, B, C, and the old Method D (Archive) with its analysis |
| `src/` | Dataset-2 pipeline scripts and the EHUNAM zip reader |
| `data/mat_files/` | Dataset 1: the 15 EHUNAM `.mat` recordings (MC1_01B, MC1_03, MC1_04 × people a–e); optional, read from `data/28541225.zip` if absent |
| `data/cache/` | Dataset 2: pre-processed MC1-05/06 recordings (`.npz`) |
| `results/dataset1_height/` | A/B/C results; `static_blur/` = old Method D (Archive); `executed_runs/` = executed notebooks |
| `results/dataset2_*` | Dataset-2 results (`har`, `height`, `height_blur`) |
| `docs/` | Reference PDFs, extra slides, `deck_backups/` |
| `claude/` | Claude's helper scripts (slide builders, notebook generators). You don't need to run these |
| `Open Jupyter.bat` | Starts Jupyter in this folder |
