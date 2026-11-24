# past_methods/: earlier methods, kept for the record

Everything here came before the current method (Method E, `src/anon_sanitizer.py`). It was moved here
unchanged (2026-11-23) so the top of the repo shows only the current pipeline. Nothing in the current
pipeline uses these files.

| Folder / file | What it is |
|---|---|
| `notebooks/A_height_attacker_on_Z.ipynb` | Method A: autoencoder; the height adversary reads the latent Z (dataset 1) |
| `notebooks/B_height_attacker_on_output_CSI.ipynb` | Method B: same, but the adversary reads the released CSI |
| `notebooks/C_residual_edit.ipynb` | Method C: released CSI = original + learned edit |
| `notebooks/D_static_blur (Archive).ipynb`, `D_static_blur_analysis (Archive).ipynb` | Old Method D: training-free blur of the static profile, and its analysis |
| `Novermber10.ipynb` | 11/10 study: fixed-rule obfuscation attacked across room setups |
| `fixed_obfuscation_results/` | Output of `Novermber10.ipynb` |
| `src/height_privacy.py` | Dataset 2: presence detection vs height for the earlier obfuscation methods |
| `results/dataset1_height/` | Results of Methods A, B, C and old D (`static_blur/`) |
| `results/dataset2_har/` | Dataset 2: activity before/after the earlier obfuscation methods (`src/privacy_har.py` default run) |
| `results/dataset2_height/`, `results/dataset2_height_blur/` | Output of `src/height_privacy.py` |

**Running them:** these notebooks and `height_privacy.py` were written for the original layout (`notebooks/`,
`src/` and `results/` at the project root), so they do not run from this folder unchanged. To rerun one, copy
it back to its original place, or use the git history from before the move (commit `d88ba1e`).

Dataset 1 (Methods A-D, `Novermber10.ipynb`) uses the 15 `MC1_01B / MC1_03 / MC1_04` people-counting `.mat`
files in `data/mat_files/` (not on GitHub).

## Earlier dataset-2 results (moved from the main README)

`src/privacy_har.py` default sweep, single seed, CPU, ~55 min. Full table: `results/dataset2_har/summary.md`,
plot: `results/dataset2_har/tradeoff.png`.

| method | activity acc | ID acc (cross-act) | height MAE |
|---|---|---|---|
| none (before) | 90.2 % | 67.9 % | 3.3 cm |
| noise:1.0 | 64.3 % | 55.5 % | 4.1 cm |
| static_removal | 64.1 % | 25.8 % | 6.7 cm |
| **static_coarse:60** | **80.5 %** | **34.8 %** | **6.7 cm** |
| adversarial:1.0 | 90.5 % | 65.0 % | 2.8 cm |

Chance: activity 16.7 %, identity 14.3 %; predict-the-mean height MAE 7.0 cm.

* **Identity and height leak strongly from raw CSI** (68–83 % ID, 3.3 cm height).
* **Noise is a poor obfuscator**: utility drops faster than privacy.
* **The static multipath profile carries most of the PII.** Removing it takes ID close to chance and height to
  the mean-baseline, but full removal also erases posture (stand ↔ seated) and motion intensity (jump → walk).
* **`static_coarse:60`** keeps 80 % activity accuracy while halving cross-activity ID and removing height.
* **The adversarial sanitizer gives a false sense of privacy**: its own adversary and a naive attacker drop to
  chance (~16 %), but a *fresh attacker retrained on sanitized data* still gets 65 %+. These findings led to
  Method E.

## Notes on the earlier notebook (`ENUMAN.ipynb`)

* `WINDOW_SIZE = 25` packets ≈ 25 ms at ~1 kHz: fine for static traits like height, far too short for
  activities (a jump/sit cycle is ~1–3 s). The dataset-2 pipeline uses 2 s windows at 100 Hz.
* Its GRL model has no utility objective, only reconstruction, so the adversary fights the decoder.
* Its latent `Z` is not CSI, so a standard activity model can't consume it; sanitizing in the CSI domain keeps
  before/after comparisons meaningful.
* `TimeStamp` contains rare corrupt values (e.g. −1.6e9), filtered in `prepare_har_data.py`.
