"""Count units that go COLD->HOT->COLD (and COLD->WARM->COLD) under the learned policy, per demo seed."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.config import SimConfig, PolicyConfig, COLD, HOT, WARM
from g13.models import WorkloadModels
from g13.policies import ContextAwarePolicy
from g13.rl import QAgent
from g13.runner import LockstepRunner
from g13.workload import demo_scenario

m = WorkloadModels.load("models/models.pkl"); a = QAgent.load("models/agent_full_s0.npz")
rows = []
for sd in range(10):
    tr = demo_scenario(sd)
    r = LockstepRunner(tr, [ContextAwarePolicy(m, a, PolicyConfig())], SimConfig(), m, record_placement=True, score_accuracy=False).run_all().runs[0]
    c_hot = c_warm = any_up_down = 0; ds_hot = set()
    for u in range(len(tr.units)):
        seq = [h[u] for h in r.placement_hist if u in h]
        comp = [t for i, t in enumerate(seq) if i == 0 or t != seq[i - 1]]
        ch = any(comp[i:i + 3] == [COLD, HOT, COLD] for i in range(len(comp) - 2))
        cw = any(comp[i:i + 3] == [COLD, WARM, COLD] for i in range(len(comp) - 2))
        c_hot += ch; c_warm += cw
        if ch: ds_hot.add(tr.units[u].dataset)
    rows.append({"seed": sd, "units_COLD_HOT_COLD": c_hot, "units_COLD_WARM_COLD": c_warm, "datasets_with_COLD_HOT_COLD": ",".join(sorted(ds_hot))})
d = pd.DataFrame(rows); d.to_csv("results/tables/demo_round_trips_by_seed.csv", index=False); print(d.to_string())
