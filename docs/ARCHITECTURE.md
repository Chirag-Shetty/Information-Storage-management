# Architecture – G13 Context-Aware Tiering for AI Datasets

```
 workload generator ──► trace (open-loop, placement-independent)
 (7 data kinds × 6 patterns,           │
  checkpoints, phase changes)          ▼
                              ┌──────────────────┐  reads/creations   ┌────────────────────────────┐
 content profiler ──────────► │  LockstepRunner  │ ─────────────────► │ StorageSimulator (per policy)│
 (bytes → detected type)      │  (same trace for │                    │ HOT / WARM / COLD:          │
                              │   every policy)  │ ◄───────────────── │ capacity, latency, bandwidth,│
                              └───────┬──────────┘   placement,       │ migration cost, stall model  │
                                      │ per epoch    latency, stalls   └────────────────────────────┘
                                      ▼
                           FeatureExtractor (online, causal, label-free)
                              dataset features (18) + unit features (14)
                                      │
            ┌─────────────────────────┴─────────────────────────┐
            ▼                                                   ▼
 XGBoost classifier → behaviour class probs          XGBoost regressor → next-epoch reads / unit
 (sequential, random, repeated, bursty,              (uses class probs as extra inputs)
  infrequent, idle)                                              │
            └───────────────────────┬────────────────────────────┘
                                    ▼
                    state = (current tier, predicted read-density bucket, trend,
                             behaviour class, size bucket, HOT pressure, is-new)
                                    ▼
                  tabular Q-learning agent  (reward = −[read time + migration stall + tier price·GB])
                                    ▼
          hysteresis (min dwell + min Q-advantage) → capacity arbitration (value-density eviction)
                                    ▼
                         migrations + human-readable decision events ──► dashboard / logs
```

## Modules (`g13/`)
| module | role |
|---|---|
| `config.py` | tier specs, simulator parameters, policy hyper-parameters |
| `storage.py` | logical tier simulator: capacity enforcement, read/write/migration cost, stall accounting, move log, oscillation counter |
| `workload.py` | dataset specs, pattern emitters, checkpoint series (creation/reuse/rollback), `demo_scenario`, `random_scenario` |
| `content.py` | payload synthesis + byte-level type inference (magic numbers, entropy, JSON/CSV parse, float smoothness) |
| `features.py` | online feature extraction (rate, EWMA, trend, sequentiality, concentration, burstiness, gaps, scan look-ahead, …) |
| `models.py` | XGBoost classifier / regressor, out-of-fold stacking, held-out evaluation vs naive predictors |
| `rl.py` | state discretisation + tabular Q-learning |
| `policies.py` | ContextAwarePolicy (ours), Static, Static-TypeRule, LRU, LFU, FIFO, FreqTier, Oracle |
| `metrics.py` | hindsight-ideal placement, metric aggregation |
| `runner.py` | lock-step replay, per-epoch rows, decision-accuracy scoring |
| `training.py` | RL training loop on random scenarios |

## Design decisions that matter for the research claims
* **No dataset category, tier, frequency, phase or importance is supplied.** The policy sees only
  `(tick, unit)` read events, creation events, unit size and observed request size. The detected type is a
  *display* attribute; a unit test asserts `ContextAwarePolicy` never reads `unit.kind`.
* **Pattern ⟂ type.** The generator assigns access patterns independently of data type, so a mapping such as
  image→HOT cannot work. `Static-TypeRule` implements exactly that strawman as a baseline.
* **Open-loop traces.** Access sequences do not depend on placement (data loading is prefetched/overlapped);
  only timing does. Every policy therefore replays an identical request stream: comparisons are paired.
* **Learning signal.** Reward is *measured* by the simulator (read time actually incurred at the executed
  tier + migration stall + residency price), not read from the generator. Labels are used only to train/evaluate the XGBoost classifier.
* **Hindsight oracle** is used for (i) the `Oracle` reference and (ii) the "decision accuracy" metric, never
  by the learned policy.
* **Anti-thrash:** `min_dwell_epochs`, `hysteresis_margin` on Q-advantage, migration cost inside the reward,
  and value-density-ratio admission when evicting under capacity pressure.
