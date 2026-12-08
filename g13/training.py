"""RL training loop shared by the main script and the ablation script."""
from __future__ import annotations

import numpy as np

from .config import PolicyConfig, SimConfig
from .policies import ContextAwarePolicy
from .rl import QAgent
from .runner import LockstepRunner
from .workload import random_scenario


def train_agent(models, pcfg: PolicyConfig, episodes=600, n_traces=100, seed=0, cfg: SimConfig = SimConfig(),
                log=print, trace_seed_base=1000):
    agent = QAgent(pcfg.alpha, pcfg.gamma, seed=seed)
    rng = np.random.default_rng(seed)
    hist = []
    for ep in range(episodes):
        eps = max(0.03, 0.35 * (1 - ep / (0.8 * episodes)))
        trace = random_scenario(trace_seed_base + int(rng.integers(n_traces)))
        pol = ContextAwarePolicy(models, agent, pcfg, train=True, eps=eps)
        R = LockstepRunner(trace, [pol], cfg, models, score_accuracy=False).run_all()
        s = R.summaries()[0]
        hist.append({"ep": ep, "eps": eps, "train_time": s["train_time_s"], "migGB": s["migrated_GB"],
                     "hot_hit": s["hot_hit_rate"]})
        if ep % 50 == 0 or ep == episodes - 1:
            log(f"ep {ep:4d} eps {eps:.2f} time {s['train_time_s']:.0f}s migGB {s['migrated_GB']:.1f} "
                f"hot_hit {s['hot_hit_rate']:.2f} visited {(agent.N.sum(1) > 0).sum()}")
    return agent, hist
