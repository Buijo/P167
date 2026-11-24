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
