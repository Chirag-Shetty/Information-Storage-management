"""E4: evaluation on REAL traces (nothing here is produced by our synthetic generators).

    python scripts/run_real.py --source vscsi|twitter|mlpipe [--tag ...]

Protocol per trace: split in time (first 40 % = adaptation window, last 60 % = evaluation window). All policies are
evaluated on the evaluation window only. Learned policies are reported twice:
  zero-shot : trained on synthetic scenarios only, untouched
  adapted   : predictor refit + Q-learning continued on the adaptation window only (no access to the evaluation window)
Heuristic baselines have no trainable parameters and use the same fixed settings everywhere.
"""
import argparse, json, os, pickle, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.adapt import adapt_predictor, finetune_agent, split_trace
from g13.config import PolicyConfig, SimConfig
from g13.models import WorkloadModels
from g13.policies import (CachePolicy, ContextAwarePolicy, FreqTierGated, FreqTiering, Oracle, PredGreedy,
                          StaticFirstFit, StaticTypeRule)
from g13.realtrace import ml_pipeline_trace, twitter_trace, vscsi_trace
from g13.rl import QAgent
from g13.runner import LockstepRunner

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--frac", type=float, default=0.4)
ap.add_argument("--adapt-episodes", type=int, default=60)
ap.add_argument("--agent-seeds", type=int, default=3)
a = ap.parse_args()
os.makedirs("results/real", exist_ok=True)
base = WorkloadModels.load("models/models.pkl")
AG = [QAgent.load(f"models/agent_full_s{s}.npz") for s in range(a.agent_seeds)]


def traces_for(src):
    out = []
    if src == "vscsi":
        for i, w in enumerate([(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0)]):
            out.append((f"vscsi_w{i}", vscsi_trace("data/raw/cloudPhysicsIO.csv", window=w, T=1500), SimConfig()))
    elif src == "twitter":
        for i in range(3):
            out.append((f"twitter_w{i}", twitter_trace("data/raw/twitter_cluster52.csv", skip=i * 300000), SimConfig()))
    elif src == "shift":
        from g13.workload_shift import shifted_scenario
        out = [(f"shift{5000 + i}", shifted_scenario(5000 + i), SimConfig()) for i in range(20)]
    elif src == "mlpipe":
        for f in sorted(os.listdir("results/real")):
            if f.startswith("ml_pipeline_log") and "fast" not in f and f.endswith(".json"):
                host = json.load(open(f"results/real/{f}"))["host"]
                tr = ml_pipeline_trace(f"results/real/{f}", name=f[:-5])
                out.append((f[:-5] + "_cpu", tr, SimConfig(compute_time=0.088)))
                out.append((f[:-5] + "_accel", tr, SimConfig(compute_time=0.01)))
                # what-if: ImageNet-resolution samples carry ~49x the bytes of 32x32 CIFAR samples. Same access sequence,
                # every non-checkpoint unit and request is 49x larger (clearly a scaled variant of a real trace).
                import copy
                big = copy.deepcopy(tr)
                for u in big.units:
                    if u.kind != "checkpoint":
                        u.size *= 49; u.access_bytes *= 49
                out.append((f[:-5] + "_x49accel", big, SimConfig(compute_time=0.01)))
    return out


def epoch_times(run, E):
    st = np.array(run.step_time)
    return st[: len(st) // E * E].reshape(-1, E).sum(1)


rows, per_epoch = [], {}
for name, tr, cfg in traces_for(a.source):
    t0 = time.time()
    pre, test = split_trace(tr, a.frac)
    print(f"[{name}] T={tr.T} units={len(tr.units)} total={tr.total_bytes / 2 ** 30:.2f}GB "
          f"reads={sum(map(len, tr.reads))} | adaptation window {pre.T} ticks, eval window {test.T}", flush=True)
    adapted_models = adapt_predictor(base, [pre])
    adapted = [finetune_agent(adapted_models, AG[s], [pre], PolicyConfig(), a.adapt_episodes, cfg, seed=s) for s in range(len(AG))]
    P = [ContextAwarePolicy(base, AG[0], name="Ours-zeroshot")]
    P += [ContextAwarePolicy(adapted_models, adapted[s], name="Ours" if s == 0 else f"Ours-adapted-s{s}") for s in range(len(AG))]
    P += [StaticFirstFit(), StaticTypeRule(), CachePolicy("lru"), CachePolicy("lfu"), CachePolicy("fifo"), FreqTiering(),
          FreqTierGated(), PredGreedy(base), Oracle()]
    P[-2].name = "PredGreedy-zeroshot"
    P.insert(-1, PredGreedy(adapted_models)); P[-2].name = "PredGreedy"
    R = LockstepRunner(test, P, cfg, base).run_all()          # every policy carries its own model object
    summaries = {r.name: s_ for r, s_ in zip(R.runs, R.summaries())}
    runs = {r.name: r for r in R.runs}
    E = test.epoch_ticks
    ref = epoch_times(runs["Ours"], E)
    rng = np.random.default_rng(0)
    for nm, s in summaries.items():
        et = epoch_times(runs[nm], E)
        d = et - ref                                       # >0 : Ours faster
        nb = len(d) // 4
        bs = [np.mean(np.concatenate([d[i * 4:(i + 1) * 4] for i in rng.integers(0, nb, nb)])) for _ in range(2000)] if nb > 1 else [np.nan]
        s.update(trace=name, source=a.source, diff_vs_ours_s_per_epoch=float(d.mean()),
                 ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                 ours_epoch_win=float((d > 0).mean()))
        rows.append(s)
        per_epoch[(name, nm)] = et
    print(f"   done in {time.time() - t0:.0f}s", flush=True)
    for nm in ("Ours-zeroshot", "Ours", "PredGreedy", "FreqTier-Gated", "FreqTier", "LRU", "Static", "Oracle"):
        s = summaries[nm]
        print(f"   {nm:22s} time {s['train_time_s']:9.1f}  lat {s['load_lat_mean_ms']:8.1f}ms  mig {s['migrated_GB']:8.1f}GB  hot {s['hot_hit_rate']:.2f}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(f"results/real/E4_{a.source}_raw.csv", index=False)
pickle.dump(per_epoch, open(f"results/real/E4_{a.source}_epochs.pkl", "wb"))
print("saved")
