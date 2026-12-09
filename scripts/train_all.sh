#!/bin/bash
# Train every RL agent used in the study (parallel; ~6 min each on one core).
cd "$(dirname "$0")/.."
run() { python scripts/train_variants.py --variant $1 --seed $2 > results/logs/variant_$1_s$2.txt 2>&1 & }
for s in 0 1 2 3 4; do run full $s; done
for v in no_classifier no_predictor no_hysteresis; do for s in 0 1; do run $v $s; done; done
wait
for v in price0.25 price0.5; do run $v 0; done
wait
echo ALL_DONE
