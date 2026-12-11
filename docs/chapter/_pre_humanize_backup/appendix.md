All code, trained models, raw result tables, recorded traces and figure scripts are in the accompanying repository (directory `ism-el1`). Public datasets used: CIFAR-10 and CIFAR-100 (Krizhevsky, 2009), Fashion-MNIST (Xiao et al., 2017), the CloudPhysics vSCSI sample and the Twitter cluster-52 sample as distributed with the libCacheSim project (the latter from Yang et al., 2020). Total download size is about 0.4 GB.

**Table A1. Hyper-parameters.**

| Component | Setting |
|---|---|
| Control interval | 25 ticks; scenarios of 1,500 ticks |
| Classifier | XGBoost, 200 trees, depth 4, learning rate 0.1, subsample 0.9, 6 classes; trained on 60 scenarios (seeds 2000–2059) |
| Predictor | XGBoost regressor, 250 trees, depth 5, learning rate 0.08, target log(1+reads); out-of-fold class probabilities (4 folds grouped by scenario) |
| Q-learning | 6,804 states × 3 actions; γ = 0.6; learning-rate floor 0.15; ε-greedy 0.35 → 0.03; 600 episodes drawn from 100 scenarios (seeds 1000–1099) |
| Economic density buckets | 0.025, 0.12, 0.4, 1.0, 3.0 s/GB/epoch |
| Hysteresis | minimum dwell 2 epochs; minimum Q-advantage 0.05 |
| Capacity arbitration | eviction ratio 1.5 |
| Migration gate (PredGreedy, FreqTier-Gated) | dwell ≥ 2 epochs; saving ≥ 2 × migration stall; demotion only if forecast ≤ 0.5 reads/epoch |
| FreqTier | EWMA α = 0.5, minimum heat 0.25 |
| Warm-start adaptation | first 40% of the trace; predictor refit; 60 Q-learning episodes, ε 0.2 → 0.03 |
| Evaluation seeds | E1: 3000–3029; E2: 0–9; E3: first ten of E1; E5: 5000–5019 |

**Reproducing the results** (Python 3.10 or later; numpy, pandas, scikit-learn, xgboost, matplotlib, torch, torchvision):

1. `python scripts/fetch_data.py` and the two trace files from the libCacheSim repository into `data/raw/`.
2. `bash scripts/train_all.sh` trains the 11 RL agents; `python scripts/train.py` trains the XGBoost models.
3. `python scripts/run_experiments.py` runs E1, E2, E3 and the model-quality part of E5.
4. `python scripts/collect_ml_trace.py --seed {0,1,2}` records the PyTorch traces.
5. `python scripts/run_real.py --source {vscsi,twitter,mlpipe,shift}`, then `python scripts/analyze_real.py` and `python scripts/make_chapter_figures.py`.
6. `python scripts/build_chapter.py` assembles this chapter.
