"""
Mean +/- std across seeds for the Method E repeat-seed runs.

Reads results.json from the main sweep (seed 42, results/dataset2_anon/) and
from results/dataset2_anon/seeds/seed*/, keeps methods present in every seed,
and writes results/dataset2_anon/seeds/summary_seeds.md (+ .csv).

    python src/aggregate_seeds.py
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "dataset2_anon"

METRICS = [
    ("act_acc", "activity acc"),
    ("id_acc_best", "worst-case ID acc"),
    ("id_acc_xact", "ID acc (cross-act)"),
    ("id_acc_walk", "gait ID (walk only)"),
    ("gait_xsession_acc", "gait ID (cross-session)"),
    ("id_acc_xsession", "ID (cross-session)"),
    ("height_mae_best_cm", "worst-case height MAE cm"),
]


def load(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["results"]
    return {r["method"]: r for r in rows}


def main():
    runs = {42: load(BASE / "results.json")}
    for d in sorted((BASE / "seeds").glob("seed*")):
        if (d / "results.json").exists():
            runs[int(d.name[4:])] = load(d / "results.json")
    seeds = sorted(runs)
    methods = [m for m in runs[seeds[-1]] if all(m in runs[s] for s in seeds)]

    stats = {}
    for m in methods:
        for key, _ in METRICS:
            v = np.array([runs[s][m][key] for s in seeds], dtype=float)
            stats[m, key] = (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)

    chance_xs = runs[seeds[0]][methods[0]]["xsession_chance"]
    lines = [
        "# Method E: repeat-seed results\n",
        f"Seeds: {', '.join(map(str, seeds))} (seed only changes model init / training order; "
        "the chronological data split is fixed). Mean ± sample std.\n",
        f"Chance: identity 0.143, cross-session identity {chance_xs:.3f}; "
        "height predict-the-mean baseline 7.0 cm.\n",
        "| method | " + " | ".join(label for _, label in METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(
            f"{stats[m, k][0]:.3f} ± {stats[m, k][1]:.3f}" if not k.endswith("_cm")
            else f"{stats[m, k][0]:.1f} ± {stats[m, k][1]:.1f}" for k, _ in METRICS) + " |")
    lines += ["", "Per-seed values:", "",
              "| method | seed | " + " | ".join(label for _, label in METRICS) + " |",
              "|---|---|" + "---|" * len(METRICS)]
    for m in methods:
        for s in seeds:
            lines.append(f"| {m} | {s} | " + " | ".join(
                f"{runs[s][m][k]:.3f}" for k, _ in METRICS) + " |")

    out = BASE / "seeds"
    (out / "summary_seeds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "summary_seeds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_seeds"] + [f"{k}_{s}" for k, _ in METRICS for s in ("mean", "std")])
        for m in methods:
            w.writerow([m, len(seeds)] + [f"{x:.4f}" for k, _ in METRICS for x in stats[m, k]])
    print("\n".join(lines[:5 + len(methods)]))
    print(f"\nWrote {out / 'summary_seeds.md'}")


if __name__ == "__main__":
    main()
