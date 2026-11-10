# claude/: Claude's helper scripts

You don't need to run anything here. These scripts are kept so every slide and generated notebook can
be traced back to the code that made it.

| Script | What it made |
|---|---|
| `make_residual_nb.py` | Generated the Method C notebook from Method B's cells (written before the reorganisation, so it uses the old file names) |
| `make_blur_nb.py` | Generated the Method D notebooks from Method B's cells (old file names, as above) |
| `make_picture.py` | The raw / B / C released-CSI figure (`results/dataset1_height/released_csi_raw_B_C.png`) |
| `add_methodC_slides.py`, `add_sweep_slides.py`, `add_methodD_slides.py` | Added slides 8–24 to `P167_10.28.pptx` (needs `python-pptx`) |
| `add_followup_slides.py` | Added slides 25–30 (reading the results, the cross-recording test plan, mmHSense, folder map) and the appendix (now slides 34–38); uses `deck_helpers.py` |
| `summarize_D.py` | Printed the Method D evidence tables used for the slides |
| `fix_paths_after_reorg.py`, `quick_run_folder.py` | One-off updates to the notebooks and `src/` paths after the folder reorganisation |
| `check_paths.py` | Checks that the notebooks and scripts find `data/` and `results/` |
| `zip_project.py` | Makes `Downloads/ISAC_P167.zip` of the whole folder (skips `quick_test/`) |
| `run_times.py` | Reads how long each executed notebook took (the times in `RUN_ME.md`) |
| `add_literature_slides.py` | Added slides 31–32 (literature related to Method D) |
| `make_1110_template.py` | Builds `P167_11.10.pptx` (paper → Method D deck); slides 2–8 filled, 9–13 still templates; sources in speaker notes |
| `swap_widar_for_iranmanesh.py` | Replaced Widar3.0 with Iranmanesh et al. (IEEE Access 2026) on slides 31–32 |
