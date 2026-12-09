"""Run all experiments. Everything is seeded; outputs go to results/ (tables, logs, raw pickles)."""
import argparse, itertools, json, os, pickle, platform, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import xgboost, sklearn
from g13.config import SimConfig, PolicyConfig, GB, TIER_NAMES
from g13.models import WorkloadModels
from g13.policies import *
from g13.workload_shift import shifted_scenario
from g13.rl import QAgent
from g13.runner import LockstepRunner
from g13.workload import demo_scenario, random_scenario

ap = argparse.ArgumentParser()
ap.add_argument("--n-heldout", type=int, default=30)
ap.add_argument("--n-demo", type=int, default=10)
ap.add_argument("--n-sens", type=int, default=10)
a = ap.parse_args()
os.makedirs("results/tables", exist_ok=True); os.makedirs("results/logs", exist_ok=True)
models = WorkloadModels.load("models/models.pkl")
VAR = {"full": PolicyConfig(), "no_classifier": PolicyConfig(use_classifier=False),
       "no_predictor": PolicyConfig(use_predictor=False, use_classifier=False),
       "no_hysteresis": PolicyConfig(use_hysteresis=False)}


def load_agent(v, s):
    p = f"models/agent_{v}_s{s}.npz"
    return QAgent.load(p) if os.path.exists(p) else None


AGENTS = {}
for v, ss in (("full", range(5)), ("no_classifier", range(2)), ("no_predictor", range(2)), ("no_hysteresis", range(2))):
    for sd in ss:
        ag = load_agent(v, sd)
        if ag is not None:
            AGENTS[(v, sd)] = ag
MAIN = "Ours"


def make_policies(include_ablation=True, include_oracle=True, seeds_extra=True):
    P = [ContextAwarePolicy(models, AGENTS[("full", 0)], VAR["full"], name=MAIN)]
    if seeds_extra:
        for s in range(1, 5):
            if ("full", s) in AGENTS:
                P.append(ContextAwarePolicy(models, AGENTS[("full", s)], VAR["full"], name=f"Ours-seed{s}"))
    if include_ablation:
        for v in ("no_classifier", "no_predictor", "no_hysteresis"):
            for sd in range(2):
                if (v, sd) in AGENTS:
                    P.append(ContextAwarePolicy(models, AGENTS[(v, sd)], VAR[v], name=f"Ours-{v}" + ("" if sd == 0 else f"-s{sd}")))
    P += [StaticFirstFit(), StaticTypeRule(), CachePolicy("lru"), CachePolicy("lfu"), CachePolicy("fifo"), FreqTiering(),
          FreqTierGated(), PredGreedy(models)]
    if include_oracle:
        P.append(Oracle())
    return P


def add_avg(df):
    """Seed-averaged rows: Ours-avg (5 RL seeds) and Ours-no_X-avg (2 RL seeds) -- the primary reference in the paired tests."""
    num = df.select_dtypes("number").columns.difference(["seed"])
    out = [df]
    groups = {"Ours-avg": ["Ours"] + [f"Ours-seed{s}" for s in range(1, 5)]}
    for v in ("no_classifier", "no_predictor", "no_hysteresis"):
        groups[f"Ours-{v}-avg"] = [f"Ours-{v}", f"Ours-{v}-s1"]
    for nm, members in groups.items():
        sub = df[df.policy.isin(members)]
        if sub.empty:
            continue
        g = sub.groupby(["trace", "seed", "tag"], as_index=False)[list(num)].mean()
        g["policy"] = nm
        out.append(g)
    return pd.concat(out, ignore_index=True)


def run_set(traces, cfg, tag, **kw):
    rows = []
    for tr in traces:
        R = LockstepRunner(tr, make_policies(**kw), cfg, models).run_all()
        for s in R.summaries():
            s.update(trace=tr.name, seed=tr.seed, tag=tag)
            rows.append(s)
        print(f"  [{tag}] {tr.name} done", flush=True)
    return add_avg(pd.DataFrame(rows))


def paired_stats(df, metric, ref="Ours-avg", n_boot=4000, seed=0, lower_better=True):
    rng = np.random.default_rng(seed)
    piv = df.pivot(index="seed", columns="policy", values=metric)
    out = []
    for p in piv.columns:
        if p == ref:
            continue
        d = (piv[p] - piv[ref]).values        # positive => ours lower (better when lower_better)
        if not lower_better:
            d = -d
        bs = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
        out.append({"baseline": p, "metric": metric, "mean_diff(baseline-ours)": d.mean(),
                    "ci95_lo": np.percentile(bs, 2.5), "ci95_hi": np.percentile(bs, 97.5),
                    "ours_win_rate": float((d > 0).mean()), "rel_improve_%": 100 * d.mean() / piv[p].mean()})
    return pd.DataFrame(out)


def agg(df, cols):
    g = df.groupby("policy")[cols]
    m, s = g.mean(), g.std()
    out = pd.DataFrame({c: [f"{m.loc[p, c]:.3f} ± {s.loc[p, c]:.3f}" for p in m.index] for c in cols}, index=m.index)
    return out, m, s


t0 = time.time()
cfg = SimConfig()
COLS = ["train_time_s", "throughput_samples_s", "load_lat_mean_ms", "load_lat_p95_ms", "load_lat_p99_ms", "gpu_idle_frac",
        "hot_hit_rate", "hot_warm_hit_rate", "migrated_GB", "n_migrations", "oscillations", "decision_acc_all",
        "decision_acc_active", "hot_set_f1", "hot_util_mean", "warm_util_mean"]
meta = {"python": platform.python_version(), "numpy": np.__version__, "xgboost": xgboost.__version__,
        "sklearn": sklearn.__version__, "pandas": pd.__version__, "sim_config": cfg.__dict__,
        "policy_config": PolicyConfig().__dict__, "seeds": {"model_train": "2000-2059", "rl_train": "1000-1099",
        "heldout_eval": f"3000-{3000 + a.n_heldout - 1}", "demo": f"0-{a.n_demo - 1}"}}

# ---- E1: held-out random heterogeneous scenarios
print("E1 held-out random scenarios")
E1 = run_set([random_scenario(3000 + i) for i in range(a.n_heldout)], cfg, "E1")
E1.to_csv("results/tables/E1_raw.csv", index=False)
txt, m, s = agg(E1, COLS)
txt.to_csv("results/tables/E1_summary.csv"); open("results/tables/E1_summary.md", "w").write(txt.to_markdown())
st = pd.concat([paired_stats(E1, "train_time_s"), paired_stats(E1, "load_lat_mean_ms"),
                paired_stats(E1, "gpu_idle_frac"), paired_stats(E1, "migrated_GB"),
                paired_stats(E1, "hot_hit_rate", lower_better=False)])
st.to_csv("results/tables/E1_paired.csv", index=False); open("results/tables/E1_paired.md", "w").write(st.round(4).to_markdown(index=False))

# ---- E2: scripted demo scenario (10 jitter seeds) + one fully recorded run
print("E2 demo scenario")
E2 = run_set([demo_scenario(i) for i in range(a.n_demo)], cfg, "E2")
E2.to_csv("results/tables/E2_raw.csv", index=False)
txt, _, _ = agg(E2, COLS)
txt.to_csv("results/tables/E2_summary.csv"); open("results/tables/E2_summary.md", "w").write(txt.to_markdown())
st = pd.concat([paired_stats(E2, "train_time_s"), paired_stats(E2, "load_lat_mean_ms")])
st.to_csv("results/tables/E2_paired.csv", index=False)
tr0 = demo_scenario(0)
R = LockstepRunner(tr0, make_policies(include_ablation=False, seeds_extra=False), cfg, models, record_placement=True).run_all()
rec = {"trace": tr0, "events": R.events, "rows": {r.name: r.epoch_rows for r in R.runs},
       "placement": {r.name: r.placement_hist for r in R.runs},
       "moves": {r.name: [m.__dict__ for m in r.sim.moves] for r in R.runs},
       "step_time": {r.name: r.step_time for r in R.runs}, "load_time": {r.name: r.load_time for r in R.runs},
       "summaries": R.summaries(), "tiers": [t.__dict__ for t in R.tiers]}
pickle.dump(rec, open("results/logs/demo_run.pkl", "wb"))
json.dump([{"epoch": e, "policy": p, **{k: v for k, v in ev.items()}} for e, p, ev in R.events if p == MAIN],
          open("results/logs/demo_decision_log.json", "w"), indent=0, default=str)

# ---- E3: sensitivity (no retraining: the agent is trained at the default config only)
print("E3 sensitivity")
sens_traces = [random_scenario(3000 + i) for i in range(a.n_sens)]
rows = []
grid = [("hot_frac", v) for v in (0.05, 0.10, 0.20, 0.30)] + [("compute_time", v) for v in (0.02, 0.05, 0.09, 0.12)] + \
       [("migration_interference", v) for v in (0.05, 0.15, 0.50)] + [("cold_read_bw", v) for v in (60e6 * 1.048576, 120 * 1048576, 400 * 1048576)]
for k, v in grid:
    df = run_set(sens_traces, cfg.with_(**{k: v}), f"{k}={v}", include_ablation=False, seeds_extra=False)
    df["param"], df["value"] = k, v
    rows.append(df)
E3 = pd.concat(rows); E3.to_csv("results/tables/E3_sensitivity_raw.csv", index=False)
piv = E3.groupby(["param", "value", "policy"])[["train_time_s", "load_lat_mean_ms", "migrated_GB"]].mean().round(3)
piv.to_csv("results/tables/E3_sensitivity.csv"); open("results/tables/E3_sensitivity.md", "w").write(piv.to_markdown())

# ---- E5a: learned-component quality under generator shift (second, structurally different workload generator)
print("E5a model quality, in-distribution vs shifted generator")
from g13.models import evaluate_models
q = {"in_distribution": evaluate_models(models, [random_scenario(3000 + i) for i in range(a.n_heldout)]),
     "shifted_generator": evaluate_models(models, [shifted_scenario(5000 + i) for i in range(20)])}
json.dump(q, open("results/tables/E5_model_quality.json", "w"), indent=1)
for k, v in q.items():
    print(k, "acc %.3f f1 %.3f maj %.3f | MAE xgb %.3f ewma %.3f last %.3f | AUC xgb %.3f ewma %.3f" % (
        v["classifier_accuracy"], v["classifier_macro_f1"], v["majority_baseline_accuracy"], v["predictor"]["xgb"]["mae"],
        v["predictor"]["ewma"]["mae"], v["predictor"]["last_epoch"]["mae"], v["predictor"]["xgb"]["auc_active"], v["predictor"]["ewma"]["auc_active"]))

meta["runtime_s"] = time.time() - t0
json.dump(meta, open("results/logs/experiment_config.json", "w"), indent=1, default=str)
print("all done", time.time() - t0)
