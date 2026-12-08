# TODO / status

- [x] Storage simulator (3 tiers, capacity, latency, bandwidth, migration cost, stall model)
- [x] Heterogeneous workload generator (7 kinds, 6 patterns, checkpoints, phase change, rollback, late arrivals)
- [x] Online feature extractor (causal; tested)
- [x] XGBoost behaviour classifier + next-epoch access predictor (held-out evaluation vs naive predictors)
- [x] RL agent (tabular Q-learning) + hysteresis + capacity arbitration
- [x] Baselines: Static (first-fit), Static-TypeRule, LRU, LFU, FIFO, generic frequency tiering, Oracle
- [x] Experiments: held-out random scenarios (E1), scripted demo (E2), sensitivity (E3), ablations, extra RL seeds
- [x] Live dashboard (Flask, `dashboard/server.py`)
- [x] Automated tests (`pytest tests`)
- [x] Real host measurements kept separate (`scripts/measure_host.py`)
- [ ] Real CIFAR-10 / ImageNet-subset / HF traces replayed through the simulator (needs data download; not done)
- [ ] Real tiered-storage hardware validation of simulator parameters
- [ ] Function approximation (DQN) instead of tabular Q for larger state spaces
- [ ] Multi-job / multi-GPU contention model
