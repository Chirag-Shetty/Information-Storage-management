"""Tabular Q-learning agent over discretised, explainable workload states."""
from __future__ import annotations

import numpy as np

from .config import N_CLASSES, N_TIERS

DENS_EDGES = np.array([0.025, 0.12, 0.4, 1.0, 3.0])   # expected read-time saving HOT-vs-COLD, seconds per GB per epoch
N_DENS = len(DENS_EDGES) + 1
N_TREND = 3
N_CLS = N_CLASSES + 1          # + "unknown"
N_SIZE = 3
N_PRESS = 3
SHAPE = (N_TIERS, N_DENS, N_TREND, N_CLS, N_SIZE, N_PRESS, 2)
N_STATES = int(np.prod(SHAPE))


def encode(cur_tier, density, trend_ratio, cls, size_mb, hot_used_frac, is_new) -> int:
    d = int(np.searchsorted(DENS_EDGES, density, side="right"))
    tr = 2 if trend_ratio > 1.6 else (0 if trend_ratio < 0.6 else 1)
    sz = 0 if size_mb < 40 else (1 if size_mb < 150 else 2)
    pr = 0 if hot_used_frac < 0.7 else (1 if hot_used_frac < 0.95 else 2)
    return int(np.ravel_multi_index((cur_tier, d, tr, cls, sz, pr, int(is_new)), SHAPE))


def describe(state: int) -> dict:
    cur, d, tr, cls, sz, pr, new = np.unravel_index(state, SHAPE)
    return dict(cur_tier=int(cur), density_bucket=int(d), trend=int(tr), cls=int(cls), size=int(sz),
                pressure=int(pr), is_new=int(new))


class QAgent:
    def __init__(self, alpha=0.15, gamma=0.6, seed=0):
        self.Q = np.zeros((N_STATES, N_TIERS))
        self.N = np.zeros((N_STATES, N_TIERS), dtype=np.int64)
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    def act(self, s: int, eps: float = 0.0) -> int:
        if eps > 0 and self.rng.random() < eps:
            return int(self.rng.integers(N_TIERS))
        q = self.Q[s]
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(best))

    def update(self, s, a, r, s2):
        self.N[s, a] += 1
        alpha = max(self.alpha, 1.0 / (1 + self.N[s, a]) ** 0.7)    # fast start, then constant
        target = r + self.gamma * self.Q[s2].max()
        self.Q[s, a] += alpha * (target - self.Q[s, a])

    def save(self, path):
        np.savez_compressed(path, Q=self.Q, N=self.N)

    @staticmethod
    def load(path, **kw) -> "QAgent":
        d = np.load(path)
        a = QAgent(**kw)
        a.Q, a.N = d["Q"], d["N"]
        return a
