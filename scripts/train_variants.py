"""Train RL agent variants (ablations / extra seeds) with the same budget as the main agent."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.config import PolicyConfig
from g13.models import WorkloadModels
from g13.training import train_agent

VARIANTS = {
    "full": PolicyConfig(),
    "no_classifier": PolicyConfig(use_classifier=False),
    "no_predictor": PolicyConfig(use_predictor=False, use_classifier=False),
    "no_hysteresis": PolicyConfig(use_hysteresis=False),
    "price0.25": PolicyConfig(price_scale=0.25),
    "price0.5": PolicyConfig(price_scale=0.5),
}
ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(VARIANTS))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--episodes", type=int, default=600)
a = ap.parse_args()
t0 = time.time()
models = WorkloadModels.load("models/models.pkl")
agent, hist = train_agent(models, VARIANTS[a.variant], a.episodes, seed=a.seed)
agent.save(f"models/agent_{a.variant}_s{a.seed}.npz")
json.dump(hist, open(f"results/logs/rl_hist_{a.variant}_s{a.seed}.json", "w"))
print("done", time.time() - t0)
