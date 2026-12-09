"""Tiering policies: context-aware (XGBoost + RL) and conventional baselines.

Interface (called by runner.LockstepRunner):
    choose_ingest_tier(unit, tick, ctx) -> tier
    on_read(uid, tick, ctx)                      (event-driven policies)
    on_epoch_end(snap, ctx, ep_read_time)        (epoch-driven policies)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import rl
from .config import (CLASSES, COLD, GB, HOT, MB, N_CLASSES, N_TIERS, TIER_NAMES, WARM, PolicyConfig)
from .features import peek_unit
from .metrics import ideal_tiers
from .storage import StorageSimulator


@dataclass
class Context:
    trace: object
    fx: object
    models: object = None
    epoch: int = 0


class Policy:
    name = "base"
    sim: StorageSimulator
    log: list

    def attach(self, sim: StorageSimulator):
        self.sim = sim
        self.log = []          # human-readable decision events (dicts)

    def choose_ingest_tier(self, unit, tick, ctx) -> int:
        return COLD

    def on_read(self, uid, tick, ctx):
        pass

    def on_epoch_end(self, snap, ctx, ep_read_time):
        pass

    def _emit(self, **kw):
        self.log.append(kw)


# --------------------------------------------------------------------------- static
class StaticFirstFit(Policy):
    """Place on arrival in the fastest tier with free space; never migrate."""
    name = "Static"

    def choose_ingest_tier(self, unit, tick, ctx):
        for t in (HOT, WARM):
            if self.sim.fits(t, unit.size):
                return t
        return COLD


class StaticTypeRule(Policy):
    """Naive fixed type->tier mapping (the strawman our system must NOT rely on)."""
    name = "Static-TypeRule"
    MAP = {"checkpoint": HOT, "metadata": HOT, "image": WARM, "audio": WARM,
           "text": COLD, "timeseries": COLD, "tabular_json": COLD}

    def choose_ingest_tier(self, unit, tick, ctx):
        t = self.MAP.get(unit.kind, COLD)
        while t < COLD and not self.sim.fits(t, unit.size):
            t += 1
        return t


# --------------------------------------------------------------------------- caches
class CachePolicy(Policy):
    """Exclusive 3-level hierarchy; promote-to-HOT on access, demote victims one level down."""

    def __init__(self, order: str):
        assert order in ("lru", "lfu", "fifo")
        self.order = order
        self.name = order.upper()

    def attach(self, sim):
        super().attach(sim)
        self.last = {}
        self.freq = {}
        self.ins_seq = {}
        self.clock = 0

    def _touch_in(self, uid):
        self.clock += 1
        self.ins_seq[uid] = self.clock

    def _victim(self, tier, protect):
        best, bk = None, None
        for u, t in self.sim.tier_of.items():
            if t != tier or u == protect:
                continue
            if self.order == "lru":
                k = (self.last.get(u, -1),)
            elif self.order == "lfu":
                k = (self.freq.get(u, 0), self.last.get(u, -1))
            else:
                k = (self.ins_seq.get(u, 0),)
            if bk is None or k < bk:
                best, bk = u, k
        return best

    def _make_room(self, tier, nbytes, protect, tick):
        if tier == COLD:
            return True
        if nbytes > self.sim.tiers[tier].capacity:
            return False
        while not self.sim.fits(tier, nbytes):
            v = self._victim(tier, protect)
            if v is None:
                return False
            vs = self.sim.units[v].size
            if not self._make_room(tier + 1, vs, v, tick):
                return False
            self.sim.migrate(v, tier + 1, tick, f"{self.name}: evicted to make room")
            self._touch_in(v)
        return True

    def choose_ingest_tier(self, unit, tick, ctx):
        self.last[unit.uid] = self.clock
        self.freq[unit.uid] = 0
        self._touch_in(unit.uid)
        if self._make_room(HOT, unit.size, unit.uid, tick):
            return HOT
        return WARM if self._make_room(WARM, unit.size, unit.uid, tick) else COLD

    def on_read(self, uid, tick, ctx):
        self.clock += 1
        self.last[uid] = self.clock
        self.freq[uid] = self.freq.get(uid, 0) + 1
        if self.sim.tier_of[uid] == HOT:
            return
        sz = self.sim.units[uid].size
        if self._make_room(HOT, sz, uid, tick):
            self.sim.migrate(uid, HOT, tick, f"{self.name}: promote on access")
            self._touch_in(uid)


# --------------------------------------------------------------------------- generic frequency tiering
class FreqTiering(Policy):
    """Generic heat-based tiering: rank units by EWMA access count, fill HOT then WARM. No ML, no hysteresis."""
    name = "FreqTier"

    def __init__(self, min_heat: float = 0.25, alpha: float = 0.5):
        self.min_heat, self.alpha = min_heat, alpha

    def attach(self, sim):
        super().attach(sim)
        self.heat = {}

    def choose_ingest_tier(self, unit, tick, ctx):
        return WARM if self.sim.fits(WARM, unit.size) else COLD

    def on_epoch_end(self, snap, ctx, ep_read_time):
        sim = self.sim
        for uid in sim.units:
            self.heat[uid] = self.alpha * snap.u_reads.get(uid, 0) + (1 - self.alpha) * self.heat.get(uid, 0.0)
        order = sorted(sim.units, key=lambda u: -self.heat[u])
        target = {}
        free = [sim.tiers[HOT].capacity, sim.tiers[WARM].capacity]
        for u in order:
            sz = sim.units[u].size
            if self.heat[u] < self.min_heat:
                target[u] = COLD
                continue
            for t in (HOT, WARM):
                if sz <= free[t]:
                    target[u] = t
                    free[t] -= sz
                    break
            else:
                target[u] = COLD
        _apply_targets(sim, target, snap.epoch, "FreqTier: heat ranking")


def _apply_targets(sim, target, epoch, reason):
    """Execute moves: demotions first (to free space), then promotions. Best-effort under capacity."""
    moves = [(u, t) for u, t in target.items() if sim.tier_of[u] != t]
    for u, t in sorted(moves, key=lambda m: -m[1]):            # slower destinations first
        if t > sim.tier_of[u]:
            sim.migrate(u, t, (epoch + 1) * sim_epoch_ticks(sim) - 1, reason)
    for u, t in sorted(moves, key=lambda m: m[1]):
        if t < sim.tier_of[u]:
            sim.migrate(u, t, (epoch + 1) * sim_epoch_ticks(sim) - 1, reason)


def sim_epoch_ticks(sim):
    return sim.cfg.epoch_ticks


# --------------------------------------------------------------------------- oracle
class Oracle(Policy):
    """Hindsight upper-reference: sees the TRUE next-epoch reads. Not realisable; ignores migration cost."""
    name = "Oracle"

    def choose_ingest_tier(self, unit, tick, ctx):
        tr, E = ctx.trace, ctx.trace.epoch_ticks
        reads = {}
        for t in range(tick, min(tick + E, tr.T)):
            for u in tr.reads[t]:
                reads[u] = reads.get(u, 0) + 1
        ideal = ideal_tiers([unit], reads, self.sim.tiers)
        t = ideal[unit.uid]
        while t < COLD and not self.sim.fits(t, unit.size):
            t += 1
        return t

    def on_epoch_end(self, snap, ctx, ep_read_time):
        e = snap.epoch
        if e + 1 >= ctx.trace.n_epochs:
            return
        units = list(self.sim.units.values())
        target = ideal_tiers(units, ctx.trace.next_epoch_reads(e + 1), self.sim.tiers)
        _apply_targets(self.sim, target, e, "Oracle: hindsight")


# --------------------------------------------------------------------------- ours
class ContextAwarePolicy(Policy):
    """XGBoost workload classifier + XGBoost access predictor + tabular-RL tier selection,
    with migration-cost-aware rewards, capacity arbitration and hysteresis."""

    def __init__(self, models, agent: rl.QAgent, pcfg: PolicyConfig = PolicyConfig(), train=False,
                 eps=0.0, name="ContextRL"):
        self.models, self.agent, self.pcfg = models, agent, pcfg
        self.train, self.eps = train, eps
        self.name = name

    def attach(self, sim):
        super().attach(sim)
        self.pending = {}        # uid -> (state, executed_action, migration_cost_s)
        self.info = {}           # uid -> latest explanation record
        self.price = [t.cost_per_gb_epoch * self.pcfg.price_scale for t in sim.tiers]
        self.last_pr = {}

    # ---- state construction ------------------------------------------------
    def _state(self, u, tier, pr, ds_X_row, u_row, cls_idx, is_new):
        acc_mb = float(u_row[-1])      # observed mean request size of the unit's dataset (MB)
        size_mb = u.size / MB
        # economic density: expected read-time saved per GB per epoch if the unit lived in HOT instead of COLD
        # (seconds / GB / epoch). Hardware-aware and independent of request size or request rate.
        acc_b = max(acc_mb * MB, 1.0)
        saving = self.sim.read_cost(COLD, acc_b) - self.sim.read_cost(HOT, acc_b)
        density = pr * saving / (u.size / GB)
        slow = u_row[12]
        trend = (pr + 0.1) / (slow + 0.1)
        hot_used = self.sim.used[HOT] / self.sim.tiers[HOT].capacity
        return rl.encode(tier, density, trend, cls_idx, size_mb, hot_used, is_new), density, trend

    # ---- ingest ----------------------------------------------------------------
    def choose_ingest_tier(self, unit, tick, ctx):
        urow, dsrow, known = peek_unit(ctx.fx, unit.uid)
        if self.pcfg.use_predictor:
            probs = self.models.clf.predict_proba(dsrow[None])[0] if known else np.full(N_CLASSES, 1 / N_CLASSES)
            base = np.hstack([urow, dsrow])
            if self.pcfg.use_classifier:
                pr = float(np.expm1(self.models.reg.predict(np.hstack([base, probs])[None])[0]))
            else:
                pr = float(np.expm1(self.models.reg_noprob.predict(base[None])[0]))
            pr = max(pr, 0.0)
        else:
            probs, pr = np.full(N_CLASSES, 1 / N_CLASSES), 0.0
        cls = int(np.argmax(probs)) if (known and self.pcfg.use_classifier) else N_CLASSES
        # Tier-agnostic state: cur_tier slot holds COLD ("not yet placed"), so ingest has its own entries.
        s, dens, trend = self._state(unit, COLD, pr, dsrow, urow, cls, True)
        a = self.agent.act(s, self.eps if self.train else 0.0)
        tier = a
        while tier < COLD and not self.sim.fits(tier, unit.size):
            tier += 1
        self.pending[unit.uid] = (s, tier, 0.0)
        self._emit(kind="ingest", tick=tick, uid=unit.uid, dataset=unit.dataset, shard=unit.idx,
                   src=None, dst=tier, text=(f"new unit {unit.dataset}[{unit.idx}] {unit.size // MB}MB: "
                   f"predicted {pr:.2f} reads/epoch (density {dens:.3f}), class={'unknown' if cls == N_CLASSES else CLASSES[cls]}, "
                   f"Q={np.round(self.agent.Q[s], 2).tolist()} -> {TIER_NAMES[tier]}"))
        return tier

    # ---- epoch boundary ----------------------------------------------------
    def on_epoch_end(self, snap, ctx, ep_read_time):
        sim, pc, agent = self.sim, self.pcfg, self.agent
        e = snap.epoch
        tick = (e + 1) * sim.cfg.epoch_ticks - 1
        probs = self.models.class_probs(snap)
        pr_all = (self.models.predict_rates(snap, probs, pc.use_classifier) if pc.use_predictor
                  else snap.unit_X[:, 2].copy())
        uids = snap.uids
        n = len(uids)
        # --- learning update for the epoch that just finished
        states = np.zeros(n, dtype=np.int64)
        dens_a = np.zeros(n); trend_a = np.zeros(n); cls_a = np.zeros(n, dtype=int)
        for k in range(n):
            uid = int(uids[k])
            ds_i = snap.unit_ds[k]
            cls = int(np.argmax(probs[ds_i])) if pc.use_classifier else N_CLASSES
            cls_a[k] = cls
            states[k], dens_a[k], trend_a[k] = self._state(sim.units[uid], sim.tier_of[uid], pr_all[k], snap.ds_X[ds_i],
                                                           snap.unit_X[k], cls, snap.unit_X[k][7] > 0)
        # reward for previous decisions
        # NOTE: tier "held during the epoch" = executed tier recorded at decision time
        for k in range(n):
            uid = int(uids[k])
            p = self.pending.pop(uid, None)
            if p is None or not self.train:
                continue
            s_prev, a_exec, mig = p
            size_gb = sim.units[uid].size / GB
            r = -(ep_read_time.get(uid, 0.0) + mig + self.price[a_exec] * size_gb)
            agent.update(s_prev, a_exec, r, int(states[k]))
        # --- decisions
        want = {}
        adv = {}
        for k in range(n):
            uid = int(uids[k])
            cur = sim.tier_of[uid]
            q = agent.Q[states[k]]
            a = agent.act(int(states[k]), self.eps if self.train else 0.0)
            reason = None
            if a != cur and pc.use_hysteresis:
                dwell = e - sim.last_move_epoch.get(uid, -99)
                if dwell < pc.min_dwell_epochs:
                    reason = f"hysteresis: dwell {dwell}<{pc.min_dwell_epochs}"
                    a = cur
                elif q[a] - q[cur] < pc.hysteresis_margin:
                    reason = f"hysteresis: gain {q[a] - q[cur]:.3f}<{pc.hysteresis_margin}"
                    a = cur
            want[uid] = a
            adv[uid] = float(q[a] - q[cur])
            self.info[uid] = dict(uid=uid, tier=cur, pr=float(pr_all[k]), density=float(dens_a[k]),
                                  trend=float(trend_a[k]), cls=int(cls_a[k]),
                                  conf=float(probs[snap.unit_ds[k]].max()) if pc.use_classifier else 0.0,
                                  q=[float(x) for x in q], want=int(a), note=reason)
        # --- arbitration under capacity: demotions first
        mig_cost = {}
        def do_move(uid, dst, why):
            src = sim.tier_of[uid]
            t_m = sim.migration_time(src, dst, sim.units[uid].size) * sim.cfg.migration_interference
            if sim.migrate(uid, dst, tick, why):
                mig_cost[uid] = mig_cost.get(uid, 0.0) + t_m
                u = sim.units[uid]
                inf = self.info.get(uid, {})
                self._emit(kind="move", tick=tick, epoch=e, uid=uid, dataset=u.dataset, shard=u.idx, src=src, dst=dst,
                           text=self._explain(u, src, dst, inf, why))
                return True
            return False

        order_dem = [u for u in want if want[u] > sim.tier_of[u]]
        for uid in sorted(order_dem, key=lambda u: self.info[u]["pr"]):
            dst = want[uid]
            while dst < COLD and not sim.fits(dst, sim.units[uid].size):
                dst += 1
            do_move(uid, dst, "policy demotion")
        order_pro = [u for u in want if want[u] < sim.tier_of[u]]
        for uid in sorted(order_pro, key=lambda u: -adv[u]):
            size = sim.units[uid].size
            dst = want[uid]
            cur = sim.tier_of[uid]
            placed = False
            while dst < cur:
                if sim.fits(dst, size) or self._evict_for(uid, dst, size, tick, e, do_move):
                    placed = do_move(uid, dst, "policy promotion")
                    if placed:
                        break
                dst += 1
            if not placed and want[uid] < cur:
                self.info[uid]["note"] = "denied: capacity"
        # --- remember (state, executed action) for next reward
        for k in range(n):
            uid = int(uids[k])
            self.pending[uid] = (int(states[k]), sim.tier_of[uid], mig_cost.get(uid, 0.0))

    def _evict_for(self, cand, tier, need, tick, e, do_move) -> bool:
        """Free `need` bytes in `tier` by demoting residents whose predicted value density is clearly lower."""
        sim = self.sim
        cd = self._value(cand)
        residents = [u for u, t in sim.tier_of.items() if t == tier and u != cand]
        residents.sort(key=self._value)
        freed, victims = sim.free(tier), []
        for v in residents:
            if freed >= need:
                break
            if self._value(v) * self.pcfg.evict_ratio >= cd:
                return False
            victims.append(v)
            freed += sim.units[v].size
        if freed < need:
            return False
        for v in victims:
            dst = tier + 1
            while dst < COLD and not sim.fits(dst, sim.units[v].size):
                dst += 1
            do_move(v, dst, f"evicted to admit higher-value unit {cand}")
        return sim.fits(tier, need)

    def _value(self, uid):
        inf = self.info.get(uid)
        if inf is None:
            return 0.0
        return inf["density"] + 1e-6 * inf["pr"]

    def _explain(self, u, src, dst, inf, why):
        if not inf:
            return f"{u.dataset}[{u.idx}] {TIER_NAMES[src]}->{TIER_NAMES[dst]} ({why})"
        cls = "unknown" if inf["cls"] == N_CLASSES else CLASSES[inf["cls"]]
        q = inf["q"]
        trend = "rising" if inf["trend"] > 1.6 else ("falling" if inf["trend"] < 0.6 else "steady")
        return (f"{u.dataset}[{u.idx}] {TIER_NAMES[src]}->{TIER_NAMES[dst]}: behaviour={cls} ({inf['conf']:.0%}), "
                f"predicted {inf['pr']:.2f} reads/epoch, density {inf['density']:.3f}, trend {trend}; "
                f"Q[H/W/C]=[{q[0]:.2f},{q[1]:.2f},{q[2]:.2f}]; {why}")


# --------------------------------------------------------------------------- extra baselines (isolate ML / RL contributions)
def _gated_targets(sim, rates: dict, last_move_epoch: dict, epoch: int, min_dwell=2, gate=2.0):
    """Knapsack placement from per-unit expected reads, filtered by an explicit migration-economics gate.

    A unit moves only if (a) it has dwelled >= min_dwell epochs and (b) the expected one-epoch read-time saving of the move
    exceeds `gate` x the foreground stall the migration will cause (interference x copy time). This is the same economic
    reasoning the RL agent learns implicitly, but written down by hand."""
    units = list(sim.units.values())
    ideal = ideal_tiers(units, rates, sim.tiers)
    target = {}
    for u in units:
        cur, tgt = sim.tier_of[u.uid], ideal[u.uid]
        if tgt == cur:
            continue
        if epoch - last_move_epoch.get(u.uid, -99) < min_dwell:
            continue
        r = rates.get(u.uid, 0.0)
        saving = r * (sim.read_cost(cur, u.access_bytes) - sim.read_cost(tgt, u.access_bytes))
        stall = sim.migration_time(cur, tgt, u.size) * sim.cfg.migration_interference
        if tgt > cur:                     # demotion frees fast capacity: allowed when the unit is (almost) unused
            if r > 0.5:
                continue
        elif saving < gate * stall:
            continue
        target[u.uid] = tgt
    return target


class PredGreedy(Policy):
    """XGBoost next-epoch predictor + greedy knapsack + migration-economics gate. No RL, no classifier-driven state."""
    name = "PredGreedy"

    def __init__(self, models, use_classifier=True):
        self.models, self.use_classifier = models, use_classifier

    def attach(self, sim):
        super().attach(sim)

    def choose_ingest_tier(self, unit, tick, ctx):
        return WARM if self.sim.fits(WARM, unit.size) else COLD

    def on_epoch_end(self, snap, ctx, ep_read_time):
        sim = self.sim
        probs = self.models.class_probs(snap)
        pr = self.models.predict_rates(snap, probs, self.use_classifier)
        rates = {int(u): float(p) for u, p in zip(snap.uids, pr)}
        tg = _gated_targets(sim, rates, sim.last_move_epoch, snap.epoch)
        cur = dict(sim.tier_of)
        cur.update(tg)
        _apply_targets(sim, {u: t for u, t in cur.items() if sim.tier_of[u] != t}, snap.epoch, "PredGreedy")


class FreqTierGated(FreqTiering):
    """FreqTier heat ranking with the same dwell + economics gate as PredGreedy (isolates the value of ML prediction)."""
    name = "FreqTier-Gated"

    def on_epoch_end(self, snap, ctx, ep_read_time):
        sim = self.sim
        for uid in sim.units:
            self.heat[uid] = self.alpha * snap.u_reads.get(uid, 0) + (1 - self.alpha) * self.heat.get(uid, 0.0)
        tg = _gated_targets(sim, dict(self.heat), sim.last_move_epoch, snap.epoch)
        _apply_targets(sim, tg, snap.epoch, "FreqTier-Gated")
