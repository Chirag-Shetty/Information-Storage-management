# Experimental methodology

## What is measured vs simulated
| item | status |
|---|---|
| Tier latency / bandwidth / capacity / price | **simulation parameters** (`g13/config.py`), device-class values, not measurements of any product |
| Workload traces | **synthetic**, generated from seeds (`g13/workload.py`). No real CIFAR-10/ImageNet/HF trace is replayed (see Limitations) |
| Training throughput, loading latency, GPU idle, migration volume, hit rate | **simulator outputs** under the stall model below |
| Classifier / predictor accuracy | **measured** on held-out synthetic scenarios (seeds disjoint from training) |
| Host disk throughput and PyTorch CPU step time | **actual measurements** (`scripts/measure_host.py`, `results/tables/host_measurements.json`); not fed into the simulator |

## Timing model
One tick = one training step. A step issues the reads in the trace; each read of `access_bytes` from a unit in tier *t*
costs `lat_t + bytes / bw_t`. Data-loading time = Σ read costs / `n_workers`. Step time = `max(compute_time, load_time)`
(prefetch overlap) + stalls. GPU idle = step time − compute time. Stalls: synchronous checkpoint writes (full write
time), plus a fraction (`migration_interference`, default 0.15) of every migration / asynchronous ingest duration
(background copy contending with foreground I/O). Training throughput = steps × batch / total time.
Defaults (`compute_time = 0.05 s`, 2 workers) deliberately select a *data-loading-bound* regime, the regime tiering targets;
Section E3 varies compute time (0.02–0.12 s; the measured CPU step on this host is 0.088 s), interference, hot capacity and cold bandwidth.

## Workloads
Datasets: image, text, audio, time-series, tabular/JSON, model-checkpoint series, model metadata. Patterns:
sequential, random, repeated (hot working set), bursty, infrequent, idle, with segment changes (sudden rate/pattern
changes, train→validation transitions, late dataset arrival, checkpoint creation / decay / rollback). Patterns are drawn
independently of type. Unit = shard (placement granularity); request size differs by dataset kind.
* `random_scenario(seed)`: 7–11 datasets, random kinds/sizes/arrival/segments (training: seeds 1000–1099 for RL, 2000–2059 for XGBoost; **held-out evaluation: 3000+**).
* `demo_scenario(seed)`: scripted 1500-tick experiment with the required events (see `workload.demo_scenario`); seed only jitters timings/rates ±10 %.

Capacities: HOT = 20 %, WARM = 30 % of the scenario's total bytes (COLD unbounded) – a capacity sweep is in E3.

## Learned components
* **Classifier** (XGBoost, 6 classes) on 18 dataset-level behaviour features; labels = generator pattern of the epoch.
* **Predictor** (XGBoost regressor, log1p target) of each unit's reads in the next epoch. Class probabilities are fed in as *out-of-fold* stacked features to avoid optimistic in-sample probabilities.
* **RL** tabular Q-learning, 5832 discretised states × 3 actions (target tier), ε-greedy (0.35→0.03), γ = 0.6, α floor 0.15. Reward per unit-epoch =
  −(read time incurred + migration stall + residency price × GB). 600 episodes over random training scenarios, no evaluation scenario seen.
* **Hysteresis**: ≥ 2 epochs dwell and Q-advantage ≥ 0.05 required for a move. **Capacity arbitration**: demotions first; promotions ordered by Q-advantage; a promotion may evict residents only if their predicted read-density × 1.5 < the candidate's.

## Baselines (identical trace, identical cost model, identical capacities)
Static (first-fit on arrival, never migrates); Static-TypeRule (fixed type→tier map; the approach the task forbids us to rely on); LRU / LFU / FIFO
(exclusive hierarchy, promote-to-HOT on access, victims cascade down; LFU counts persist without decay); FreqTier (epoch EWMA heat ranking, no ML, no
hysteresis); Oracle (hindsight greedy placement from true next-epoch reads, ignores migration cost, **not** a bound on training time).

## Decision accuracy
After each epoch boundary the placement is compared with the hindsight-ideal tiering of the *next* epoch (greedy knapsack by gain density using
true future reads). Reported: exact tier agreement over all units (`decision_acc_all`), over units that are read next epoch (`decision_acc_active`),
and F1 of the HOT set. The ideal ignores migration cost and is approximate (greedy), so scores < 1 are expected even for good online policies.

## Statistics and reproducibility
Every random source is seeded; `results/logs/experiment_config.json` stores versions, configs, seeds. Comparisons are paired by scenario;
`E1_paired.csv` gives mean difference, bootstrap 95 % CI (4000 resamples) and win rate. Re-run: `python scripts/train.py`,
`python scripts/train_variants.py --variant ... --seed ...`, `python scripts/run_experiments.py`, `python scripts/make_figures.py`.

## Limitations (honest list)
1. Synthetic traces only; real dataset traces (CIFAR-10 epochs, ImageNet subsets, Hugging Face streaming) are **not** replayed yet.
2. Tier parameters and the stall/interference model are assumptions; absolute numbers are not predictions for real hardware.
3. The classifier is trained on labels from the same generator family it is tested on; held-out *seeds*, not held-out *generators*. Accuracy on real workloads is unknown.
4. The agent is trained at the default simulator configuration; E3 evaluates it unchanged at other configurations, so E3 measures robustness, not re-tuned performance.
5. Tabular Q-learning with hand-designed discretisation; reward uses a price term (`price_hot`, `price_warm`) that is a design parameter.
6. Content profiling is rule-based and evaluated only on payloads from our own synthesizer; it is a demonstration of type inference, not a benchmark.
7. Migrations are modelled as instantaneous at epoch boundaries with proportional stall; no partial migrations or read-during-migration effects.
8. `agent_full_s0` was trained by `scripts/train.py` (cyclic scenario order); seeds 1–2 and ablations by `train_variants.py` (random scenario draw).
