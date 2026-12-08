"""Lock-step replay of one trace through several policies (identical workload for all)."""
from __future__ import annotations

import numpy as np

from .config import COLD, GB, HOT, WARM, SimConfig
from .features import FeatureExtractor
from .metrics import ideal_tiers, summarize
from .policies import Context, Policy
from .storage import StorageSimulator


class PolicyRun:
    def __init__(self, policy: Policy, cfg: SimConfig, tiers):
        self.policy, self.cfg, self.name = policy, cfg, policy.name
        self.sim = StorageSimulator(cfg, tiers)
        policy.attach(self.sim)
        self.step_time, self.load_time, self.idle, self.has_read = [], [], [], []
        self.util_hist, self.epoch_rows = [], []
        self.accuracy = {"all": [], "active": [], "hot_f1": []}
        self.placement_hist = []     # per epoch: {uid: tier} (only when record_placement)


class LockstepRunner:
    def __init__(self, trace, policies, cfg: SimConfig = SimConfig(), models=None, score_accuracy=True,
                 record_placement=False):
        self.record_placement = record_placement
        self.trace, self.cfg, self.models = trace, cfg, models
        self.tiers = cfg.tiers(trace.total_bytes)
        self.runs = [PolicyRun(p, cfg, self.tiers) for p in policies]
        self.fx = FeatureExtractor(trace.epoch_ticks)
        self.ctx = Context(trace, self.fx, models)
        self.tick = 0
        self.snapshots = []
        self.score_accuracy = score_accuracy
        self.events = []        # (epoch, policy, event dict)
        self._ep_load = {r.name: [] for r in self.runs}

    @property
    def done(self):
        return self.tick >= self.trace.T

    def run_all(self):
        while not self.done:
            self.step_epoch()
        return self

    def step_epoch(self):
        tr, E, cfg = self.trace, self.trace.epoch_ticks, self.cfg
        end = min(self.tick + E, tr.T)
        last_epoch_idx = {}
        for t in range(self.tick, end):
            created = tr.creations.get(t, ())
            for uid in created:
                u = tr.units[uid]
                self.fx.register_unit(uid, u.dataset, u.idx, u.size)
            for r in self.runs:
                for uid in created:
                    u = tr.units[uid]
                    tier = r.policy.choose_ingest_tier(u, t, self.ctx)
                    r.sim.ingest(u, tier, sync_write=(u.kind == "checkpoint" and cfg.ckpt_sync and t > 0))
                    if t == 0:
                        r.sim.pending_stall = 0.0       # initial datasets are pre-loaded, not training-time writes
                lat = 0.0
                for uid in tr.reads[t]:
                    _, c = r.sim.read(uid)
                    lat += c
                    r.policy.on_read(uid, t, self.ctx)
                load = lat / cfg.n_workers
                stall = r.sim.pop_stall()
                st = max(cfg.compute_time, load) + stall
                r.step_time.append(st)
                r.load_time.append(load)
                r.idle.append(st - cfg.compute_time)
                r.has_read.append(bool(tr.reads[t]))
            for uid in tr.reads[t]:
                self.fx.observe_read(t % E, uid, tr.units[uid].access_bytes)
        self.tick = end
        if end % E == 0:
            self._epoch_boundary(end // E - 1)
        return self.tick

    def _epoch_boundary(self, e):
        tr = self.trace
        snap = self.fx.end_epoch()
        self.snapshots.append(snap)
        self.ctx.epoch = e
        nxt = tr.next_epoch_reads(e + 1) if e + 1 < tr.n_epochs else None
        for r in self.runs:
            rt, rc = r.sim.pop_epoch_stats()
            r.sim.epoch = e
            n_log0 = len(r.policy.log)
            r.policy.on_epoch_end(snap, self.ctx, rt)
            r.sim.epoch = e + 1
            stall = r.sim.pop_stall()
            if stall:
                r.step_time[-1] += stall
                r.idle[-1] += stall
            for ev in r.policy.log[n_log0:]:
                self.events.append((e, r.name, ev))
            r.util_hist.append(r.sim.utilization()[:2])
            if self.record_placement:
                r.placement_hist.append(dict(r.sim.tier_of))
            if nxt is not None and self.score_accuracy:
                self._score(r, nxt)
            r.epoch_rows.append(self._epoch_row(r, e))
        # moves made by non-logging baselines are available through sim.moves

    def _score(self, r, nxt):
        units = list(r.sim.units.values())
        ideal = ideal_tiers(units, nxt, self.tiers)
        match = [r.sim.tier_of[u.uid] == ideal[u.uid] for u in units]
        act = [r.sim.tier_of[u.uid] == ideal[u.uid] for u in units if nxt.get(u.uid, 0) > 0]
        r.accuracy["all"].append(float(np.mean(match)))
        if act:
            r.accuracy["active"].append(float(np.mean(act)))
        ih = {u.uid for u in units if ideal[u.uid] == HOT}
        ph = {u.uid for u in units if r.sim.tier_of[u.uid] == HOT}
        if ih or ph:
            tp = len(ih & ph)
            f1 = 2 * tp / max(1, len(ih) + len(ph))
            r.accuracy["hot_f1"].append(f1)

    def _epoch_row(self, r, e):
        E = self.trace.epoch_ticks
        sl = slice(e * E, (e + 1) * E)
        st = np.array(r.step_time[sl]); ld = np.array(r.load_time[sl]); hr = np.array(r.has_read[sl])
        s = r.sim
        return {
            "epoch": e,
            "throughput": float(len(st) * self.cfg.batch_size / st.sum()),
            "load_ms": float(ld[hr].mean() * 1e3) if hr.any() else 0.0,
            "idle_frac": float(np.array(r.idle[sl]).sum() / st.sum()),
            "migrated_GB_cum": s.migrated_bytes / GB,
            "util": s.utilization()[:2],
            "used_GB": [u / GB for u in s.used],
            "hot_hit_cum": s.read_tier_counts[HOT] / max(1, sum(s.read_tier_counts)),
            "n_mig_cum": s.n_migrations,
        }

    def summaries(self):
        return [summarize(r) for r in self.runs]
