# RUN_ME: everything you need to run

Run all commands from this folder. The examples use **PowerShell**; on Linux/macOS write
`QUICK_RUN=0 jupyter nbconvert ...` instead of `$env:QUICK_RUN="0"; jupyter nbconvert ...`.

This covers the **current method, Method E** (`src/anon_sanitizer.py`). Every result is already in
`results/dataset2_anon/`; you only need to rerun if you change the code or want to check a number.
Earlier methods are kept in [`past_methods/`](past_methods/README.md).

---

## 0. Setup (once per computer)

1. Install Python 3.10+ and the packages:
   ```
   pip install tensorflow numpy pandas scipy scikit-learn matplotlib jupyter nbconvert nbformat inflate64
   ```
2. Get the data (not on GitHub; see `data/README.md`). Method E needs only
   `data/cache/ehunam_har.npz` (188 MB).

> Rebuilding `data/cache/` is only needed if it is missing. With the MC1_05 / MC1_06 `.mat` files extracted
> into `data/mat_files/` (see `data/README.md`): `python dataset_organizer/prepare_har_data.py` (~5 min), then
> again with `--empty` (~2 min). Or read straight from the EHUNAM download by adding
> `--zip "<path to 28541225.zip>"` (needs `inflate64`).

---

## 1. Method E

```
# smoke test (~6 min): checks the whole pipeline runs
python src/privacy_har.py --quick --methods none,anon:1.0 --out results/dataset2_anon/quick_test

# full sweep + ablations, evaluated with fresh attackers incl. gait tests (GPU <= 12 GB, ~5 h)
$env:QUICK_RUN="0"; jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir results/dataset2_anon/executed_runs --output E_bottleneck_anonymizer.ipynb notebooks/E_bottleneck_anonymizer.ipynb
#    or directly: python src/privacy_har.py --out results/dataset2_anon --methods "none,static_removal,static_coarse:15,adversarial:1.0,anon:0.3,anon:1.0,anon:3.0,anon:1.0/coarsestatic,anon:1.0/nostatic,anon:1.0/novq,anon:1.0/noresets,anon:1.0/notempo"

# Method E only (raw CSI "none" is always added as the baseline); CPU ~25 min
python src/privacy_har.py --methods anon:1.0 --out results/dataset2_anon/method_e_only

# repeat runs with other seeds, then mean +/- std across seeds
python src/privacy_har.py --seed 43 --methods "none,static_removal,static_coarse:15,anon:1.0" --out results/dataset2_anon/seeds/seed43
python src/privacy_har.py --seed 44 --methods "none,static_removal,static_coarse:15,anon:1.0" --out results/dataset2_anon/seeds/seed44
python src/aggregate_seeds.py
```

Each run writes `results.csv`, `results.json`, `summary.md` and `tradeoff.png` to its `--out` folder.

---

## Folder map

| Folder / file | What's in it |
|---|---|
| `RUN_ME.md` | This file |
| `README.md` | Background: the dataset subset, the evaluation protocol, the obfuscation methods |
| `src/anon_sanitizer.py` | **Method E**, the model |
| `src/privacy_har.py` | Test harness: windows the data, trains Method E, then trains fresh activity / identity / height / gait models on its output and writes the results |
| `src/dataset_info.py` | The labels: activities, people and their heights |
| `src/aggregate_seeds.py` | Combines repeat runs (seeds) into mean +/- std |
| `dataset_organizer/` | Builds the input data (`data/cache/*.npz`): `prepare_har_data.py` (reads `data/mat_files/`, or the zip with `--zip`) plus the zip readers `ehunam_zip.py`, `ehunam_data.py`. Not part of training or testing |
| `script_explanations/` | Explanations to read: a step-by-step notebook of `prepare_har_data.py`, the "How our inputs are created" PDF, and the data-flow diagram |
| `notebooks/E_bottleneck_anonymizer.ipynb` | Runs the Method E sweep through `privacy_har.py` and plots the results |
| `results/dataset2_anon/` | Method E results: main sweep, `dev_check_v3/`, `seeds/` |
| `data/` | Datasets (not on GitHub): `cache/` for Method E, `mat_files/` for the past methods |
| `docs/` | Reference PDFs |
| `past_methods/` | Earlier methods (A–D, the 11/10 study, earlier dataset-2 sweeps) and their results, kept for the record |
| `Open Jupyter.bat` | Starts Jupyter in this folder |
