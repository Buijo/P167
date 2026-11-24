# EHUNAM — activity recognition before vs after PII obfuscation

**What to run, and the folder layout: see [RUN_ME.md](RUN_ME.md).** This file is background on the
dataset-2 pipeline (MC1-05/06) that the current method (Method E, `src/anon_sanitizer.py`) uses. Earlier
methods (A–D on dataset 1, the 11/10 study, and the earlier dataset-2 sweeps below) are kept in
[`past_methods/`](past_methods/README.md).

## Files

| File | What it does |
|---|---|
| `src/ehunam_zip.py` | Reads single `.mat` files straight out of `28541225.zip → EHUNAM.zip` (Deflate64) without extracting 72 GB. Needs `pip install inflate64`. |
| `src/prepare_har_data.py` | Builds `data/cache/ehunam_har.npz`: MC1-05 + MC1-06 single-person HAR recordings, amplitude dB, resampled to 100 Hz, 241 → 60 subcarrier groups. ~6 min. |
| `src/privacy_har.py` | For each obfuscation method: obfuscate → train **fresh** activity classifier, identity attacker, height attacker → write `summary.md`, `results.csv`, `tradeoff.png` to `--out` (Method E: `results/dataset2_anon/`). |
| `src/anon_sanitizer.py` | **Method E**, the current model; used by `privacy_har.py` for `--methods anon:<λ>`. |
| `src/aggregate_seeds.py` | Mean ± std of Method E over repeat runs with different seeds. |
| `past_methods/src/height_privacy.py` | (earlier) Presence detection (utility) vs height leak → `past_methods/results/dataset2_height/`. |

```
pip install inflate64
python src/prepare_har_data.py
python src/privacy_har.py --quick          # 2-minute pipeline check
python src/privacy_har.py                  # full sweep
python src/privacy_har.py --methods "none,static_removal+noise:0.5,adversarial:3"
```

From Jupyter: `%run src/prepare_har_data.py` / `%run src/privacy_har.py --quick`.

## Data subset and why

MC1-05 / MC1-06 (Classroom, 802.11ac 80 MHz, 4 Raspberry Pi receivers) is the only
part of EHUNAM with **both** many activities and many people:

| code | activity | | code | activity |
|---|---|---|---|---|
| W | walk (Andar) | | F | lie down ×6 (Tumbarse) |
| J | jump (Saltar) | | G | sit down / stand up |
| S | standing (De pie) | | T | seated (Sentado) |

MC1-05: persons a–f, MC1-06: a, b, c, e, f, g → 287 recordings (276 kept; 11 Rx-4
files with < 50 % packet coverage are skipped). Each recording is 60 s at ~1 kHz.

## Evaluation protocol

* Each recording is split **chronologically 60/20/20** (train/val/test); 2 s windows
  never cross a split boundary.
* **Utility** — activity accuracy / macro-F1 (chance 16.7 %).
* **Privacy** — identity accuracy (chance 14.3 %) and height MAE vs. predict-the-mean.
* Every metric uses a **fresh model trained on obfuscated data** (an *informed*
  attacker). Also reported: a raw-trained HAR model on obfuscated data
  (drop-in compatibility) and a raw-trained *naive* attacker (always looks rosier —
  don't use it for privacy claims).
* `ID acc (cross-act)` trains the identity attacker on W/S/F/G and tests on J/T
  recordings. The chronological ID score is inflated because the attacker can
  memorise a *recording* fingerprint; the cross-activity score measures recognising
  the *person*. Report both.

## Obfuscation methods

| method | idea |
|---|---|
| `noise:σ` | Gaussian noise — naive baseline; hurts utility as fast as privacy. |
| `freq_pool:k` | Destroy frequency-selective detail (body-shape multipath) by averaging subcarrier bands. |
| `static_removal` | Subtract each window's per-subcarrier temporal mean and rescale. Hypothesis: identity/height live largely in the **static** multipath profile, activity in the **temporal dynamics**. |
| `adversarial:λ` | Learned sanitizer `x' = x + G(x)` (with a global branch so it can cancel static profiles). Alternating min-max: activity head succeeds, identity & height adversaries pushed to chance; `β·‖x'−x‖²` limits distortion. |

Methods chain: `static_removal+adversarial:1` etc.

## Results of the earlier obfuscation methods (single seed, CPU, ~55 min for the sweep)

Full table: `past_methods/results/dataset2_har/summary.md`, plot: `past_methods/results/dataset2_har/tradeoff.png`.
Method E's results are in `results/dataset2_anon/` (`summary.md`, and `seeds/summary_seeds.md` for repeat runs).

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
* **The static multipath profile carries most of the PII.** Removing it takes ID close
  to chance and height to the mean-baseline, but full removal also erases posture
  (stand ↔ seated) and motion intensity (jump → walk).
* **`static_coarse:60`** (drop the per-subcarrier static fingerprint, keep one overall
  static level and the motion energy) keeps 80 % activity accuracy while halving
  cross-activity ID and removing height information.
* **The adversarial sanitizer gives a false sense of privacy**: its own adversary and
  a naive attacker drop to chance (~16 %), but a *fresh attacker retrained on
  sanitized data* still gets 65 %+. Always evaluate with retrained attackers.
  Fixes worth trying: multiple / periodically re-initialised adversaries, more
  adversary steps, `static_coarse:60+adversarial:λ`.

## Notes on the earlier notebook (`ENUMAN.ipynb`)

* `WINDOW_SIZE = 25` packets ≈ **25 ms** at ~1 kHz — fine for static traits like
  height, far too short for activities (a jump/sit cycle is ~1–3 s). Here windows
  are 2 s after resampling to 100 Hz.
* The GRL model in cell 12 has **no utility objective** — only reconstruction. A
  reconstruction-optimal latent keeps *everything* including height, so the
  adversary fights the decoder. Replace reconstruction with (or add) an activity
  head, as in `AdversarialSanitizer`.
* Its latent `Z` is not CSI, so a standard HAR model can't consume it. Sanitizing in
  the **CSI domain** keeps a "before vs after" comparison with the same models
  meaningful.
* The privacy test there (fresh Ridge/MLP attackers on frozen Z) is the right idea —
  kept here, with CNN attackers that are stronger.
* `TimeStamp` contains rare corrupt values (e.g. −1.6e9) — filtered in
  `prepare_har_data.py`.

## Suggested next steps

1. Report results across ≥ 3 seeds (variance is noticeable with 7 people).
2. Leave-one-person-out activity recognition (does utility generalise to new people?).
3. Cross-configuration test: fit sanitizer on MC1-05, evaluate on MC1-06.
4. Add phase (sanitised) as a second channel and check whether it leaks more identity.
5. Other PII the dataset supports: people counting / presence (`PC` task in MC1/MC3).
