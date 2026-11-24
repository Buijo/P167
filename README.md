# P167: Wi-Fi sensing that keeps activity and hides identity (Method E)

Wi-Fi channel measurements (CSI) can recognise what a person is doing, but the same signal also reveals
**who** they are and **how tall** they are. This project builds **Method E**, a model that transforms CSI so
that activity recognition still works while identity and height become hard to recover, and tests it the
strict way: every attacker is **trained fresh on the transformed data**.

**To run it: see [RUN_ME.md](RUN_ME.md).** Earlier methods (A–D, the 11/10 study, earlier dataset-2 sweeps) are
kept in [`past_methods/`](past_methods/README.md).

## Results

EHUNAM MC1-05 + MC1-06 (classroom, 7 people, 6 activities). Mean ± std over 3 seeds (42, 43, 44).
Full tables: `results/dataset2_anon/summary.md` (all variants) and `results/dataset2_anon/seeds/summary_seeds.md`.

| method | activity acc ↑ | worst-case identity acc ↓ | identity, unseen activities ↓ | worst-case height error ↑ |
|---|---|---|---|---|
| raw CSI (before) | 88.3 % ± 2.2 | 83.8 % ± 0.0 | 67.0 % ± 0.4 | 2.0 cm ± 0.3 |
| static_removal (baseline) | 73.1 % ± 3.6 | 49.6 % ± 0.0 | 31.3 % ± 2.5 | 5.9 cm ± 0.0 |
| static_coarse:15 (baseline) | 79.6 % ± 0.7 | 65.2 % ± 0.0 | 46.9 % ± 2.5 | 4.2 cm ± 0.3 |
| **Method E** (`anon:1.0`) | **81.7 % ± 1.7** | **29.3 % ± 1.2** | **20.1 % ± 1.5** | **6.7 cm ± 0.1** |
| *reference* | *chance 16.7 %* | *chance 14.3 %* | *chance 14.3 %* | *guessing the mean: 7.0 cm* |

*Worst case* = the strongest of several fresh attackers (CNN, logistic regression, gradient boosting; for height
also ridge regression and "identify the person, then look up their height").

**What this shows**

* **Method E keeps most of the activity information**: 81.7 % vs 88.3 % on raw CSI, better than both simple
  baselines.
* **Identity drops from 83.8 % to 29.3 %**, about half of what the best baseline leaves, but still about
  **2× chance**.
* **Height is close to hidden**: the best attacker's error is 6.7 cm, against 7.0 cm for simply guessing
  everyone's average height.
* **Results are stable across seeds** (std ≤ 1.7 points), and an independent re-run of Method E alone
  (CPU instead of GPU, seed 42) gave the same picture: 83.0 % activity, 30.7 % identity, 6.7 cm height.

**Limitations**

* **Cross-session gait leak**: an attacker trained on walking in session 05 and tested on session 06 gets
  28.6 % ± 1.8 on Method E's output, above both chance (20 %) and raw CSI (14.5 %). Removing the per-recording
  fingerprint appears to expose a weak person-specific walking signal.
* **Not a drop-in replacement**: an activity model trained on raw CSI scores only ~17 % on Method E's output;
  a model has to be trained on released data.
* **Scope**: 7 people, one room (two sessions), amplitude only (phase not used), one person at a time.

## How Method E works

`src/anon_sanitizer.py`. Each 2 s window is split into a **static part** (the time-average of each subcarrier:
body shape and position) and a **movement part** (what changes over time). Four pieces, each aimed at a leak
seen in earlier methods:

1. **Posture codebook**: the static part is replaced by one of 16 learned codes, so only a coarse posture
   survives, not the body's fingerprint.
2. **Movement bottleneck**: the movement is squeezed through a small learned codebook (64 codes), leaving room
   for "which motion" but little for "whose motion".
3. **Tempo jitter**: the movement is stretched or squeezed in time by up to ±10 %, breaking stride rhythm.
4. **Fresh-adversary training**: during training it faces an ensemble of identity and height attackers, one of
   which is reset every 2 epochs, so it cannot just fool one fixed attacker.

The released data has the same shape as the input (200 × 60 per window).

**What each piece contributes** (single seed, `results/dataset2_anon/summary.md`):

| variant | activity | worst-case identity | height error |
|---|---|---|---|
| Method E | 81.5 % | 28.6 % | 6.7 cm |
| without posture codebook (raw static part released) | 88.0 % | 85.6 % | 2.2 cm |
| fixed coarse static part instead of the codebook | 69.5 % | 62.3 % | 4.0 cm |
| without movement codebook | 81.1 % | 31.8 % | 6.7 cm |
| without adversary resets | 79.9 % | 30.4 % | 6.8 cm |
| without tempo jitter | 78.8 % | 29.1 % | 6.8 cm |
| privacy weight λ = 0.3 / 3.0 | 80.7 % / 76.8 % | 30.7 % / 30.1 % | 6.9 / 6.7 cm |

The **posture codebook is the key piece**: releasing the raw static part brings identity straight back to 85.6 %.

## Data

EHUNAM Wi-Fi CSI dataset (*Scientific Data*, 2025; Figshare item 28541225), sets MC1-05
and MC1-06: 802.11ac, 80 MHz, 4 Raspberry Pi receivers. Only single-person activity recordings are used:
people a–f (MC1-05) and a, b, c, e, f, g (MC1-06), activities walk, jump, stand, lie down, sit/stand up, seated.

`dataset_organizer/prepare_har_data.py` turns 287 recordings into `data/cache/ehunam_har.npz` (276 kept; 11 receiver-4
recordings with under 50 % packet coverage are skipped): amplitude in dB, 15 unused subcarriers dropped,
resampled to an even 100 Hz, neighbouring subcarriers averaged in groups of 4 (241 → 60). Heights come from the
EHUNAM paper. The data is not on GitHub; see `data/README.md`. Every step and the reason for it is explained in
[`script_explanations/`](script_explanations/).

## Evaluation protocol

* Each recording is split **by time, 60/20/20** (train / validation / test); 2 s windows never cross a split.
* **Utility**: activity accuracy (chance 16.7 %).
* **Privacy**: identity accuracy (chance 14.3 %) and height error vs guessing the mean (7.0 cm), plus
  identity on held-out activities, gait (walking windows only) and cross-session identity (train 05, test 06).
* **Every attacker is trained fresh on the released data**. Scores from the model's own training adversaries,
  or from attackers trained on raw CSI, look much better and are not used for privacy claims.

## Files

| File | What it does |
|---|---|
| `src/anon_sanitizer.py` | **Method E**, the model. Not run on its own; `privacy_har.py` uses it for `--methods anon:<λ>` |
| `src/privacy_har.py` | Test harness: loads the data, cuts windows, trains Method E (and baselines), then trains fresh activity / identity / height / gait models on the output and writes `results.csv`, `results.json`, `summary.md`, `tradeoff.png` |
| `src/dataset_info.py` | The labels: activities, people and their heights (from the EHUNAM paper) |
| `src/aggregate_seeds.py` | Mean ± std across the repeat-seed runs |
| **`dataset_organizer/`** | **Builds the input data; not part of training or testing.** Only needed to recreate `data/cache/` |
| `dataset_organizer/prepare_har_data.py` | Builds `data/cache/*.npz` from the extracted `.mat` files in `data/mat_files/` (or straight from the zip with `--zip`), one function per step |
| `dataset_organizer/ehunam_zip.py`, `ehunam_data.py` | Read `.mat` files straight out of the 72 GB EHUNAM zip (needs `inflate64`); used by `--zip` and by `past_methods/` |
| `notebooks/E_bottleneck_anonymizer.ipynb` | Runs the Method E sweep and ablations, then plots them |
| `results/dataset2_anon/` | Method E results: main sweep, `seeds/`, `dev_check_v3/` |
| **`script_explanations/`** | **Explanations of the code, for reading.** `prepare_data_explained.ipynb` walks through `prepare_har_data.py` step by step on real recordings; `P167_How_Inputs_Are_Created.pdf` explains every step and its reasoning; `P167_Data_Flow.png` shows how data flows through the project |
