"""Logical multi-tier storage simulator (no physical storage involved)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import COLD, HOT, N_TIERS, TIER_NAMES, SimConfig, TierSpec


@dataclass
class Unit:
    uid: int
    dataset: str
    idx: int                 # shard index inside dataset
    size: int                # bytes (placement granularity)
    kind: str                # data type label (for reporting only)
    access_bytes: int        # bytes transferred per read request
    created_tick: int = 0


@dataclass
class Move:
    epoch: int
    tick: int
    uid: int
    src: int
    dst: int
    nbytes: int
    reason: str = ""


class StorageSimulator:
    """Tracks placement metadata, capacity, latency/bandwidth cost and migration volume."""

    def __init__(self, cfg: SimConfig, tiers: tuple[TierSpec, ...]):
        self.cfg = cfg
        self.tiers = tiers
        self.units: dict[int, Unit] = {}
        self.tier_of: dict[int, int] = {}
        self.used = [0] * N_TIERS
        self.moves: list[Move] = []
        self.last_move_epoch: dict[int, int] = {}
        self.migrated_bytes = 0
        self.n_migrations = 0
        self.pending_stall = 0.0          # seconds of foreground stall not yet charged
        self.total_stall = 0.0
        self.ingest_bytes = 0
        # per-epoch accumulators (reset by pop_epoch_stats)
        self.ep_read_time: dict[int, float] = {}
        self.ep_reads: dict[int, int] = {}
        self.read_tier_counts = [0] * N_TIERS
        self.read_tier_bytes = [0] * N_TIERS
        self.epoch = 0

    # ---- capacity -------------------------------------------------------
    def free(self, t: int) -> int:
        return self.tiers[t].capacity - self.used[t]

    def fits(self, t: int, nbytes: int) -> bool:
        return self.free(t) >= nbytes

    def utilization(self) -> list[float]:
        return [self.used[t] / self.tiers[t].capacity if t != COLD else 0.0 for t in range(N_TIERS)]

    def units_in(self, t: int) -> list[int]:
        return [u for u, tt in self.tier_of.items() if tt == t]

    # ---- cost model -----------------------------------------------------
    def read_cost(self, t: int, nbytes: int) -> float:
        s = self.tiers[t]
        return s.read_latency + nbytes / s.read_bw

    def write_cost(self, t: int, nbytes: int) -> float:
        s = self.tiers[t]
        return s.write_latency + nbytes / s.write_bw

    def migration_time(self, src: int, dst: int, nbytes: int) -> float:
        a, b = self.tiers[src], self.tiers[dst]
        return a.read_latency + b.write_latency + nbytes / min(a.read_bw, b.write_bw)

    # ---- operations -----------------------------------------------------
    def ingest(self, unit: Unit, tier: int, sync_write: bool) -> tuple[int, float]:
        """Register a new unit at `tier` (falls back to slower tiers when full).

        Returns (actual_tier, stall_seconds)."""
        t = tier
        while t < COLD and not self.fits(t, unit.size):
            t += 1
        self.units[unit.uid] = unit
        self.tier_of[unit.uid] = t
        self.used[t] += unit.size
        self.ingest_bytes += unit.size
        w = self.write_cost(t, unit.size)
        stall = w if sync_write else w * self.cfg.ingest_interference
        self.pending_stall += stall
        return t, stall

    def read(self, uid: int) -> tuple[int, float]:
        u = self.units[uid]
        t = self.tier_of[uid]
        c = self.read_cost(t, u.access_bytes)
        self.ep_read_time[uid] = self.ep_read_time.get(uid, 0.0) + c
        self.ep_reads[uid] = self.ep_reads.get(uid, 0) + 1
        self.read_tier_counts[t] += 1
        self.read_tier_bytes[t] += u.access_bytes
        return t, c

    def migrate(self, uid: int, dst: int, tick: int = 0, reason: str = "") -> bool:
        src = self.tier_of[uid]
        if src == dst:
            return False
        u = self.units[uid]
        if not self.fits(dst, u.size):
            return False
        self.used[src] -= u.size
        self.used[dst] += u.size
        self.tier_of[uid] = dst
        self.migrated_bytes += u.size
        self.n_migrations += 1
        stall = self.migration_time(src, dst, u.size) * self.cfg.migration_interference
        self.pending_stall += stall
        self.moves.append(Move(self.epoch, tick, uid, src, dst, u.size, reason))
        self.last_move_epoch[uid] = self.epoch
        return True

    def pop_stall(self) -> float:
        s, self.pending_stall = self.pending_stall, 0.0
        self.total_stall += s
        return s

    def pop_epoch_stats(self):
        rt, rc = self.ep_read_time, self.ep_reads
        self.ep_read_time, self.ep_reads = {}, {}
        return rt, rc

    def oscillations(self, window: int = 3) -> int:
        """Count A->B followed by B->A of the same unit within `window` epochs."""
        last: dict[int, Move] = {}
        n = 0
        for m in self.moves:
            p = last.get(m.uid)
            if p is not None and p.dst == m.src and p.src == m.dst and m.epoch - p.epoch <= window:
                n += 1
            last[m.uid] = m
        return n

    def snapshot(self) -> dict:
        return {
            "used": list(self.used),
            "capacity": [t.capacity for t in self.tiers[:2]],
            "placement": dict(self.tier_of),
        }
