"""Pick the RL reward price scale on VALIDATION scenarios (seeds 1100-1119; disjoint from RL-train 1000-1099 and test 3000+)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.config import SimConfig, PolicyConfig
from g13.models import WorkloadModels
from g13.policies import ContextAwarePolicy
from g13.rl import QAgent
from g13.runner import LockstepRunner
from g13.workload import random_scenario

models = WorkloadModels.load("models/models.pkl")
cands = {"price1.0": ("full", PolicyConfig()), "price0.5": ("price0.5", PolicyConfig(price_scale=0.5)),
         "price0.25": ("price0.25", PolicyConfig(price_scale=0.25))}
rows = []
for name, (v, pc) in cands.items():
    ag = QAgent.load(f"models/agent_{v}_s0.npz")
    for sd in range(1100, 1120):
        s = LockstepRunner(random_scenario(sd), [ContextAwarePolicy(models, ag, pc)], SimConfig(), models, score_accuracy=False).run_all().summaries()[0]
        rows.append({"cand": name, "seed": sd, "train_time_s": s["train_time_s"], "load_lat_mean_ms": s["load_lat_mean_ms"],
                     "migrated_GB": s["migrated_GB"], "hot_hit_rate": s["hot_hit_rate"]})
d = pd.DataFrame(rows); d.to_csv("results/tables/price_selection_raw.csv", index=False)
g = d.groupby("cand")[["train_time_s", "load_lat_mean_ms", "migrated_GB", "hot_hit_rate"]].mean().round(3)
g.to_csv("results/tables/price_selection.csv"); print(g)
