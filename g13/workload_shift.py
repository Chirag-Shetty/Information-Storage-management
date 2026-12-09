"""A SECOND, structurally different workload generator used to test distribution shift (E5).

`random_scenario` (the training generator) draws accesses from six hand-written pattern emitters. This module draws
them from different mechanisms and different size ranges, so a model trained on the first generator is evaluated on
data it has never seen the *process* of, not just new seeds:

  zipf      popularity-skewed access, ranking drifts over time (random swaps)       -> nearest class "repeated"
  scan      strided sweeps with random restarts, stride 1-3                         -> "sequential"
  uniform   uniform random reads, diurnal (sinusoidal) rate modulation              -> "random"
  session   two-state Markov-modulated ON/OFF sessions, geometric dwell times       -> "bursty"
  trickle   Poisson background reads at very low rate                               -> "infrequent"
  quiet     nothing                                                                 -> "idle"

Unit sizes (2-400 MB), shard counts (3-40), request sizes and data-type names (log / embedding / video / parquet /
feature_store ...) are also different. Class labels for evaluating the classifier come from the generating mechanism.
"""
from __future__ import annotations

import numpy as np

from .config import CLASSES, MB
from .storage import Unit
from .workload import Trace

LABEL = {"zipf": "repeated", "scan": "sequential", "uniform": "random", "session": "bursty",
         "trickle": "infrequent", "quiet": "idle"}
KINDS2 = {"log": (3, 20, 4, 80, 6.0), "embedding": (8, 40, 20, 400, 24.0), "video": (4, 14, 150, 400, 48.0),
          "parquet": (5, 30, 8, 160, 8.0), "feature_store": (6, 36, 2, 40, 1.0), "image": (6, 24, 20, 120, 12.0),
          "text": (6, 24, 10, 90, 3.0)}


def shifted_scenario(seed: int, T: int = 1500, epoch_ticks: int = 25) -> Trace:
    rng = np.random.default_rng([seed, 4242])
    n_ep = T // epoch_ticks
    n_ds = int(rng.integers(7, 12))
    units, creations, reads = [], {}, [[] for _ in range(T)]
    labels = {}
    for d in range(n_ds):
        kind = str(rng.choice(list(KINDS2)))
        nlo, nhi, slo, shi, acc = KINDS2[kind]
        n = int(rng.integers(nlo, nhi + 1))
        size = int(rng.integers(slo, shi + 1)) * MB
        arrival = 0 if rng.random() < .65 else int(rng.integers(40, int(T * .6)))
        name = f"{kind}_{d}"
        base = len(units)
        for i in range(n):
            units.append(Unit(len(units), name, i, size, kind, int(acc * MB * rng.uniform(.6, 1.4)), arrival))
            creations.setdefault(arrival, []).append(base + i)
        tick_lab = [-1] * T
        t = arrival
        rank = rng.permutation(n)                       # popularity ranking (zipf)
        zipf_s = float(rng.uniform(0.9, 1.6))
        cursor = int(rng.integers(n))
        on = False
        while t < T:
            mech = str(rng.choice(list(LABEL), p=[.22, .18, .16, .16, .16, .12]))
            dur = int(rng.integers(120, 480))
            p = float(rng.uniform(.25, .8))
            stride = int(rng.integers(1, 4))
            period = float(rng.uniform(150, 400))
            w = 1.0 / (np.arange(1, n + 1) ** zipf_s); w /= w.sum()
            for tt in range(t, min(T, t + dur)):
                tick_lab[tt] = CLASSES.index(LABEL[mech])
                if mech == "zipf":
                    if rng.random() < 0.02:
                        i, j = rng.integers(n, size=2); rank[i], rank[j] = rank[j], rank[i]
                    if rng.random() < p:
                        reads[tt].append(base + int(rank[rng.choice(n, p=w)]))
                elif mech == "scan":
                    if rng.random() < p:
                        reads[tt].append(base + cursor); cursor = (cursor + stride) % n
                    if rng.random() < 0.01:
                        cursor = int(rng.integers(n))
                elif mech == "uniform":
                    rate = p * (0.55 + 0.45 * np.sin(2 * np.pi * tt / period))
                    if rng.random() < max(rate, 0):
                        reads[tt].append(base + int(rng.integers(n)))
                elif mech == "session":
                    if on and rng.random() < 1 / rng.uniform(8, 20):
                        on = False
                    elif (not on) and rng.random() < 1 / rng.uniform(40, 120):
                        on = True
                    if on and rng.random() < .85:
                        reads[tt].append(base + int(rng.integers(n)))
                elif mech == "trickle":
                    if rng.random() < float(rng.uniform(.004, .03)):
                        reads[tt].append(base + int(rng.integers(n)))
            t += dur
        lab = []
        for e in range(n_ep):
            seg = [x for x in tick_lab[e * epoch_ticks:(e + 1) * epoch_ticks] if x >= 0]
            lab.append(-1 if not seg else int(np.bincount(seg).argmax()))
        labels[name] = lab
    # a checkpoint series and a small metadata object, as in real jobs (different sizes than the training generator)
    if rng.random() < .9:
        every, first = int(rng.integers(120, 400)), int(rng.integers(60, 300))
        sz = int(rng.integers(60, 500)) * MB
        base_ck = []
        for tk in range(first, T, every):
            u = Unit(len(units), "ckpt", len(base_ck), sz, "checkpoint", sz, tk)
            units.append(u); creations.setdefault(tk, []).append(u.uid); base_ck.append((u.uid, tk))
        tl = [-1] * T
        for t in range(T):
            made = [(u, c) for u, c in base_ck if c <= t]
            if not made:
                tl[t] = CLASSES.index("infrequent"); continue
            uid, ct = made[-1]
            pe = 0.3 * np.exp(-(t - ct) / 45.0)
            if rng.random() < pe:
                reads[t].append(uid)
            if len(made) > 1 and rng.random() < .004:
                reads[t].append(made[int(rng.integers(len(made) - 1))][0])
            tl[t] = CLASSES.index("repeated") if pe >= .05 else CLASSES.index("infrequent")
        labels["ckpt"] = [(-1 if not [x for x in tl[e * epoch_ticks:(e + 1) * epoch_ticks] if x >= 0] else
                           int(np.bincount([x for x in tl[e * epoch_ticks:(e + 1) * epoch_ticks] if x >= 0]).argmax()))
                          for e in range(n_ep)]
    r2 = np.random.default_rng([seed, 99])
    for t in range(T):
        if len(reads[t]) > 1:
            r2.shuffle(reads[t])
    return Trace(f"shift{seed}", seed, T, epoch_ticks, units, creations, reads, labels, {}, [])
