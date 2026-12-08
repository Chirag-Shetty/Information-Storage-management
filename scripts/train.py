"""Train XGBoost models + RL agent. Seeds: models 2000.., RL 1000.., held-out evaluation 3000.. (disjoint)."""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.config import SimConfig, PolicyConfig
from g13.models import WorkloadModels, evaluate_models
from g13.policies import ContextAwarePolicy
from g13.rl import QAgent
from g13.runner import LockstepRunner
from g13.workload import random_scenario

ap = argparse.ArgumentParser()
ap.add_argument("--model-traces", type=int, default=60)
ap.add_argument("--rl-episodes", type=int, default=400)
ap.add_argument("--rl-traces", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="models")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); os.makedirs("results/logs", exist_ok=True); os.makedirs("results/tables", exist_ok=True)
log = {"args": vars(a)}
t0 = time.time()
tr = [random_scenario(2000 + i) for i in range(a.model_traces)]
te = [random_scenario(3000 + i) for i in range(12)]
models = WorkloadModels().fit(tr)
ev = evaluate_models(models, te)
log["model_eval"] = ev
print("classifier acc %.3f  macro-F1 %.3f (majority %.3f)" % (ev["classifier_accuracy"], ev["classifier_macro_f1"], ev["majority_baseline_accuracy"]))
print(json.dumps(ev["predictor"], indent=1))
models.save(f"{a.out}/models.pkl")
json.dump(ev, open("results/tables/model_eval.json", "w"), indent=1)
print("models done %.0fs" % (time.time() - t0))

cfg, pc = SimConfig(), PolicyConfig()
agent = QAgent(pc.alpha, pc.gamma, seed=a.seed)
hist = []
for ep in range(a.rl_episodes):
    eps = max(0.03, 0.35 * (1 - ep / (0.8 * a.rl_episodes)))
    trace = random_scenario(1000 + ep % a.rl_traces)
    pol = ContextAwarePolicy(models, agent, pc, train=True, eps=eps)
    R = LockstepRunner(trace, [pol], cfg, models, score_accuracy=False).run_all()
    s = R.summaries()[0]
    hist.append({"ep": ep, "eps": eps, "train_time": s["train_time_s"], "migGB": s["migrated_GB"], "hot_hit": s["hot_hit_rate"]})
    if ep % 25 == 0 or ep == a.rl_episodes - 1:
        print(f"ep {ep:4d} eps {eps:.2f} time {s['train_time_s']:.0f}s migGB {s['migrated_GB']:.1f} hot_hit {s['hot_hit_rate']:.2f} visited {(agent.N.sum(1) > 0).sum()}  [{time.time() - t0:.0f}s]")
agent.save(f"{a.out}/qagent.npz")
log["rl_history"] = hist
json.dump(log, open("results/logs/train_log.json", "w"), indent=1)
print("done %.0fs" % (time.time() - t0))
