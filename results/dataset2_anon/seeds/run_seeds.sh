#!/usr/bin/env bash
# Repeat-seed runs for Method E vs baselines (seed 42 = the main sweep in results/dataset2_anon/).
cd "$(dirname "$0")/../../.."
for seed in 43 44; do
  TF_CPP_MIN_LOG_LEVEL=2 python3 src/privacy_har.py --seed $seed \
    --methods "none,static_removal,static_coarse:15,anon:1.0" \
    --out results/dataset2_anon/seeds/seed$seed > results/dataset2_anon/seeds/seed$seed.log 2>&1
  echo "seed $seed exit $?"
done
