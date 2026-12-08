"""Hindsight-ideal placement (for the oracle baseline and the decision-accuracy metric)."""
from __future__ import annotations

import numpy as np

from .config import COLD, HOT, WARM, N_TIERS, GB


def ideal_tiers(units, reads_next: dict, tiers, ) -> dict:
    """Greedy hindsight placement for the next epoch using TRUE future read counts.

    gain_t(u) = reads * (cost_cold - cost_t) - price_t * size_GB ; units are packed into HOT then WARM in
    decreasing gain density. This ignores migration cost, so it is an (approximate) upper bound on what any
    online policy could aim for, not a certified optimum (knapsack is solved greedily)."""
    def rc(t, nb):
        s = tiers[t]
        return s.read_latency + nb / s.read_bw

    out = {u.uid: COLD for u in units}
    cap = [tiers[HOT].capacity, tiers[WARM].capacity]
    for t in (HOT, WARM):
        cand = []
        for u in units:
            if out[u.uid] != COLD:
                continue
            r = reads_next.get(u.uid, 0)
            if r <= 0:
                continue
            gain = r * (rc(COLD, u.access_bytes) - rc(t, u.access_bytes)) - tiers[t].cost_per_gb_epoch * u.size / GB
            if gain > 0:
                cand.append((gain / u.size, u))
        cand.sort(key=lambda x: -x[0])
        free = cap[t]
        for _, u in cand:
            if u.size <= free:
                out[u.uid] = t
                free -= u.size
    return out


def summarize(run) -> dict:
    """Aggregate a PolicyRun into scalar metrics."""
    s = run.sim
    steps = np.array(run.step_time)
    load = np.array(run.load_time)
    has_read = np.array(run.has_read, dtype=bool)
    ll = load[has_read] if has_read.any() else np.zeros(1)
    total = float(steps.sum())
    idle = float(np.array(run.idle).sum())
    n_reads = sum(s.read_tier_counts)
    cfg = run.cfg
    T = len(steps)
    util = np.array(run.util_hist)  # (epochs, 2)
    acc = run.accuracy
    return {
        "policy": run.name,
        "train_time_s": total,
        "throughput_samples_s": T * cfg.batch_size / total,
        "load_lat_mean_ms": float(ll.mean() * 1e3),
        "load_lat_p50_ms": float(np.percentile(ll, 50) * 1e3),
        "load_lat_p95_ms": float(np.percentile(ll, 95) * 1e3),
        "load_lat_p99_ms": float(np.percentile(ll, 99) * 1e3),
        "gpu_idle_frac": idle / total,
        "gpu_idle_s": idle,
        "hot_hit_rate": s.read_tier_counts[HOT] / max(1, n_reads),
        "hot_warm_hit_rate": (s.read_tier_counts[HOT] + s.read_tier_counts[WARM]) / max(1, n_reads),
        "cold_read_frac": s.read_tier_counts[COLD] / max(1, n_reads),
        "migrated_GB": s.migrated_bytes / GB,
        "n_migrations": s.n_migrations,
        "oscillations": s.oscillations(3),
        "ingest_GB": s.ingest_bytes / GB,
        "hot_util_mean": float(util[:, 0].mean()) if len(util) else 0.0,
        "warm_util_mean": float(util[:, 1].mean()) if len(util) else 0.0,
        "decision_acc_all": float(np.mean(acc["all"])) if acc["all"] else float("nan"),
        "decision_acc_active": float(np.mean(acc["active"])) if acc["active"] else float("nan"),
        "hot_set_f1": float(np.mean(acc["hot_f1"])) if acc["hot_f1"] else float("nan"),
        "n_reads": n_reads,
    }
