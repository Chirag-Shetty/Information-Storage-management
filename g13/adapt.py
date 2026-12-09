"""Deployment-time adaptation: warm-start the learned components on an early window of a system's own history, then
evaluate on the later, unseen window. All baselines are evaluated on exactly the same later window.

Why this is legitimate: the predictor's target (reads in the next epoch) is observable in any deployment without human
labels, and the RL reward is computed from observed read times and migration stalls. No label of the held-out window is used.
"""
from __future__ import annotations

import copy

import numpy as np

from .config import N_CLASSES, PolicyConfig, SimConfig
from .features import featurize
from .models import WorkloadModels, _reg
from .policies import ContextAwarePolicy
from .rl import QAgent
from .runner import LockstepRunner
from .storage import Unit
from .workload import Trace


def split_trace(tr: Trace, frac: float):
    """(prefix, suffix) with tick re-indexing. Units alive at the cut become tick-0 units of the suffix."""
    E = tr.epoch_ticks
    cut = int(tr.T * frac) // E * E
    pre_units = [u for u in tr.units if u.created_tick < cut]

    def build(name, units_keep, t0, t1):
        remap = {u.uid: i for i, u in enumerate(units_keep)}
        units = [Unit(i, u.dataset, u.idx, u.size, u.kind, u.access_bytes, max(0, u.created_tick - t0))
                 for i, u in enumerate(units_keep)]
        creations = {}
        for u in units:
            creations.setdefault(u.created_tick, []).append(u.uid)
        reads = [[remap[x] for x in tr.reads[t] if x in remap] for t in range(t0, t1)]
        labels = {d: [-1] * ((t1 - t0) // E) for d in {u.dataset for u in units}}
        return Trace(name, tr.seed, t1 - t0, E, units, creations, reads, labels, {}, [])

    suf_units = [u for u in tr.units if u.created_tick < tr.T]
    return build(tr.name + "_pre", pre_units, 0, cut), build(tr.name + "_test", suf_units, cut, tr.T)


def adapt_predictor(base: WorkloadModels, traces) -> WorkloadModels:
    """Refit the next-epoch access regressor on observed history. The classifier is NOT touched (no labels exist)."""
    m = copy.copy(base)
    Xb, Xn, y = [], [], []
    for tr in traces:
        snaps = featurize(tr)
        for e in range(len(snaps) - 1):
            s = snaps[e]
            nxt = tr.next_epoch_reads(e + 1)
            probs = base.class_probs(s)
            ub = np.hstack([s.unit_X, s.ds_X[s.unit_ds]])
            Xb.append(np.hstack([ub, probs[s.unit_ds]])); Xn.append(ub)
            y.append([nxt.get(int(u), 0) for u in s.uids])
    Xb, Xn, y = np.vstack(Xb), np.vstack(Xn), np.concatenate(y).astype(float)
    m.reg = _reg().fit(Xb, np.log1p(y))
    m.reg_noprob = _reg().fit(Xn, np.log1p(y))
    return m


def finetune_agent(models, base_agent: QAgent, traces, pcfg=PolicyConfig(), episodes=60, cfg=SimConfig(), seed=0,
                   eps0=0.2, log=None):
    """Continue Q-learning from a pre-trained agent on the adaptation window(s) only."""
    ag = QAgent(pcfg.alpha, pcfg.gamma, seed=seed)
    ag.Q, ag.N = base_agent.Q.copy(), base_agent.N.copy()
    rng = np.random.default_rng(seed)
    for ep in range(episodes):
        eps = max(0.03, eps0 * (1 - ep / (0.8 * episodes)))
        tr = traces[int(rng.integers(len(traces)))]
        pol = ContextAwarePolicy(models, ag, pcfg, train=True, eps=eps)
        R = LockstepRunner(tr, [pol], cfg, models, score_accuracy=False).run_all()
        if log and ep % 20 == 0:
            s = R.summaries()[0]
            log(f"  adapt ep {ep} time {s['train_time_s']:.0f}s mig {s['migrated_GB']:.1f}GB")
    return ag
