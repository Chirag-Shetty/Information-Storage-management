# G13 – Context-Aware Tiering for AI Datasets

Simulation-based research prototype: heterogeneous AI-style workloads are profiled automatically, classified with XGBoost,
their next-epoch access is predicted, and a Q-learning agent places data across simulated HOT / WARM / COLD tiers under
capacity and migration-cost constraints, with hysteresis. Compared against Static, Static-TypeRule, LRU, LFU, FIFO,
generic frequency tiering and a hindsight Oracle.

**Read first:** `docs/RESULTS.md` (measured results *and* where the approach does not win), `docs/METHODOLOGY.md`
(measured-vs-simulated, limitations), `docs/ARCHITECTURE.md`.

## Quick start (Python 3.10+; numpy, pandas, scikit-learn, xgboost, flask, matplotlib, tabulate, pytest; torch only for `measure_host.py`)
```bash
python scripts/train.py                      # XGBoost models + main RL agent  -> models/
for v in "full 1" "full 2" "no_classifier 0" "no_predictor 0" "no_hysteresis 0"; do set -- $v; python scripts/train_variants.py --variant $1 --seed $2; done
cp models/qagent.npz models/agent_full_s0.npz
python scripts/run_experiments.py            # E1/E2/E3 -> results/tables, results/logs
python scripts/make_figures.py               # -> results/figures
python scripts/select_price.py               # validation-seed selection of the RL price scale
python scripts/count_round_trips.py
python scripts/measure_host.py               # ACTUAL host measurements (separate from simulation)
python -m pytest tests -q                    # 25 tests
python dashboard/server.py                   # live dashboard at http://127.0.0.1:8765
```
Pre-trained models used for the reported results are in `models/` (the `validation/` and `prelim/` subfolders hold the price-scale candidates and the first run, kept for transparency).

## Live dashboard
`python dashboard/server.py`, open http://127.0.0.1:8765, press Play. A sidebar splits it into pages:
**Overview** (scoreboard vs best classic policy), **Datasets** (byte-inferred type + XGBoost-inferred behaviour), **Placement** (tier capacity, placement map, COLD→HOT→COLD tracker),
**Performance** (throughput, loading delay, GPU idle, migration volume), **Comparison** (live table vs LRU/LFU/FIFO/Static/FreqTier/Oracle),
**Decisions** (event log of every placement decision + click-to-explain), **Results** (saved experiment outputs).
Scenario, seed and fast-tier size are selectable. Page screenshots: `results/figures/ui_*.png`.

## Status / honesty notes
* All workloads are synthetic; real CIFAR-10/ImageNet/HF traces are not replayed yet (see `docs/TODO.md`).
* Tier parameters are simulation assumptions; the data-loading-bound compute regime is a choice (sensitivity in `docs/RESULTS.md`).
* No claim is made that the approach beats fixed type rules in all regimes: it does not (see RESULTS §3, §5, §9).


## Update (v2): real-trace evaluation and book chapter
* New: economic state encoding, baselines `PredGreedy` / `FreqTier-Gated`, second workload generator (`g13/workload_shift.py`), real-trace adapters (`g13/realtrace.py`), warm-start adaptation (`g13/adapt.py`).
* Real data: `scripts/fetch_data.py`, `scripts/collect_ml_trace.py` (real PyTorch run), `scripts/run_real.py`, `scripts/analyze_real.py`; tables in `results/tables/E4_*`, `E5_*`.
* Chapter: `docs/chapter/` (build with `python scripts/build_chapter.py`); see `docs/SUBMISSION_NOTES.md`. `docs/RESULTS.md` is the superseded first iteration (kept in `archive_v1/`).
