"""Configurable heterogeneous workload generator.

Access *patterns* are assigned to datasets independently of their *data type*:
two datasets of the same type routinely get different patterns (and so should
receive different placements). The generator produces an open-loop trace
(placement-independent), which every policy replays identically.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from .config import CLASSES, MB
from .storage import Unit

PATTERNS = CLASSES  # sequential, random, repeated, bursty, infrequent, idle
KINDS = ("image", "text", "audio", "timeseries", "tabular_json")

# (n_shards range, shard MB range, access MB) per kind -- sizes only, no placement semantics.
KIND_PROFILE = {
    "image":        ((6, 10), (96, 160), 16.0),
    "text":         ((8, 14), (24, 48), 4.0),
    "audio":        ((4, 8), (64, 128), 12.0),
    "timeseries":   ((6, 12), (16, 32), 2.0),
    "tabular_json": ((5, 9), (8, 24), 1.0),
}


@dataclass
class Segment:
    start: int
    pattern: str
    p: float = 0.5               # per-tick read probability (or burst-on probability)
    burst_on: tuple = (8, 20)
    burst_off: tuple = (60, 150)
    burst_seq: bool = False
    hot_frac: float = 0.2


@dataclass
class DatasetSpec:
    name: str
    kind: str                    # image|text|audio|timeseries|tabular_json|checkpoint|metadata
    n_shards: int
    shard_bytes: int
    access_bytes: int
    arrival: int = 0
    segments: list = field(default_factory=list)
    # checkpoint series only
    ckpt_every: int = 0
    ckpt_first: int = 0
    ckpt_reuse_p: float = 0.25
    ckpt_tau: float = 40.0
    rollbacks: list = field(default_factory=list)   # [(tick, ckpt_index, duration)]


@dataclass
class Trace:
    name: str
    seed: int
    T: int
    epoch_ticks: int
    units: list                       # list[Unit], index == uid
    creations: dict                   # tick -> [uid]
    reads: list                       # per tick: list[uid]
    labels: dict                      # dataset -> list[int] per epoch (-1 = not present)
    datasets: dict                    # name -> DatasetSpec
    annotations: list                 # (tick, text) scenario script narration (ground truth, display only)

    @property
    def n_epochs(self) -> int:
        return self.T // self.epoch_ticks

    @property
    def total_bytes(self) -> int:
        return sum(u.size for u in self.units)

    def next_epoch_reads(self, e: int) -> dict[int, int]:
        """True reads per unit in epoch e (used ONLY by the oracle / accuracy metric)."""
        out: dict[int, int] = {}
        lo, hi = e * self.epoch_ticks, min((e + 1) * self.epoch_ticks, self.T)
        for t in range(lo, hi):
            for u in self.reads[t]:
                out[u] = out.get(u, 0) + 1
        return out


class _Emitter:
    def __init__(self, spec: DatasetSpec, rng: np.random.Generator):
        self.spec, self.rng = spec, rng
        self.cursor = 0
        self.hot_set: list[int] = [0]
        self.burst_on_left = 0
        self.burst_off_left = int(rng.integers(5, 60))
        self.seg: Segment | None = None

    def set_segment(self, seg: Segment):
        self.seg = seg
        n = self.spec.n_shards
        k = max(1, int(round(seg.hot_frac * n)))
        self.hot_set = list(self.rng.choice(n, size=k, replace=False))
        self.burst_on_left = 0
        self.burst_off_left = int(self.rng.integers(*seg.burst_off) // 3)

    def emit(self) -> list[int]:
        seg, n, rng = self.seg, self.spec.n_shards, self.rng
        if seg is None or seg.pattern == "idle":
            return []
        pat = seg.pattern
        if pat == "sequential":
            if rng.random() < seg.p:
                i = self.cursor
                self.cursor = (self.cursor + 1) % n
                return [i]
            return []
        if pat == "random" or pat == "infrequent":
            return [int(rng.integers(n))] if rng.random() < seg.p else []
        if pat == "repeated":
            if rng.random() < seg.p:
                if rng.random() < 0.9:
                    return [int(self.hot_set[int(rng.integers(len(self.hot_set)))])]
                return [int(rng.integers(n))]
            return []
        if pat == "bursty":
            if self.burst_on_left > 0:
                self.burst_on_left -= 1
                if rng.random() < max(seg.p, 0.85):
                    if seg.burst_seq:
                        i = self.cursor
                        self.cursor = (self.cursor + 1) % n
                        return [i]
                    return [int(rng.integers(n))]
                return []
            self.burst_off_left -= 1
            if self.burst_off_left <= 0:
                self.burst_on_left = int(rng.integers(*seg.burst_on))
                self.burst_off_left = int(rng.integers(*seg.burst_off))
            return []
        raise ValueError(pat)


def build_trace(specs: list[DatasetSpec], seed: int, T: int = 1500, epoch_ticks: int = 25,
                name: str = "scenario", annotations: list | None = None) -> Trace:
    n_ep = T // epoch_ticks
    units: list[Unit] = []
    creations: dict[int, list[int]] = {}
    reads: list[list[int]] = [[] for _ in range(T)]
    labels: dict[str, list[int]] = {}
    ds_units: dict[str, list[int]] = {}

    def new_unit(ds: DatasetSpec, idx: int, tick: int) -> int:
        uid = len(units)
        acc = ds.access_bytes if ds.kind != "checkpoint" else ds.shard_bytes
        units.append(Unit(uid, ds.name, idx, ds.shard_bytes, ds.kind, acc, tick))
        creations.setdefault(tick, []).append(uid)
        ds_units.setdefault(ds.name, []).append(uid)
        return uid

    for spec in specs:
        rng = np.random.default_rng([seed, zlib.crc32(spec.name.encode())])
        tick_label = [-1] * T
        if spec.kind == "checkpoint":
            _gen_ckpt(spec, rng, T, new_unit, reads, tick_label, ds_units)
        else:
            for i in range(spec.n_shards):
                new_unit(spec, i, spec.arrival)
            em = _Emitter(spec, rng)
            segs = sorted(spec.segments, key=lambda s: s.start)
            si = -1
            for t in range(spec.arrival, T):
                while si + 1 < len(segs) and segs[si + 1].start <= t:
                    si += 1
                    em.set_segment(segs[si])
                if si < 0:
                    tick_label[t] = PATTERNS.index("idle")
                    continue
                tick_label[t] = PATTERNS.index(segs[si].pattern)
                base = ds_units[spec.name][0]
                for i in em.emit():
                    reads[t].append(base + i)
        # per-epoch label = majority over ticks present
        lab = []
        for e in range(n_ep):
            seg = [x for x in tick_label[e * epoch_ticks:(e + 1) * epoch_ticks] if x >= 0]
            lab.append(-1 if not seg else int(np.bincount(seg).argmax()))
        labels[spec.name] = lab

    # deterministic order inside a tick (shuffle so datasets interleave, seeded)
    rng = np.random.default_rng([seed, 99])
    for t in range(T):
        if len(reads[t]) > 1:
            rng.shuffle(reads[t])
    return Trace(name, seed, T, epoch_ticks, units, creations, reads, labels,
                 {s.name: s for s in specs}, annotations or [])


def _gen_ckpt(spec, rng, T, new_unit, reads, tick_label, ds_units):
    rep, inf = PATTERNS.index("repeated"), PATTERNS.index("infrequent")
    created: list[tuple[int, int]] = []  # (uid, tick)
    k = 0
    t_next = spec.ckpt_first
    for t in range(spec.arrival, T):
        if spec.ckpt_every and t == t_next:
            uid = new_unit(spec, k, t)
            created.append((uid, t))
            k += 1
            t_next += spec.ckpt_every
        if not created:
            tick_label[t] = inf
            continue
        active = False
        # reuse of the latest checkpoint (restore / evaluation), decaying with age
        uid, ct = created[-1]
        pe = spec.ckpt_reuse_p * float(np.exp(-(t - ct) / spec.ckpt_tau))
        if rng.random() < pe:
            reads[t].append(uid)
        active = pe >= 0.05
        # rollbacks: unexpected bursts on an old checkpoint
        for (rt, ci, dur) in spec.rollbacks:
            if rt <= t < rt + dur and ci < len(created):
                if rng.random() < 0.5:
                    reads[t].append(created[ci][0])
                active = True
        # background infrequent reads of a random old checkpoint
        if len(created) > 1 and rng.random() < 0.004:
            reads[t].append(created[int(rng.integers(len(created) - 1))][0])
        tick_label[t] = rep if active else inf


def _mk(name, kind, rng, arrival=0, segments=None, n_shards=None, shard_mb=None) -> DatasetSpec:
    (nlo, nhi), (slo, shi), acc = KIND_PROFILE[kind]
    n = n_shards or int(rng.integers(nlo, nhi + 1))
    s = shard_mb or int(rng.integers(slo, shi + 1))
    return DatasetSpec(name, kind, n, s * MB, int(acc * MB), arrival, segments or [])


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------
def demo_scenario(seed: int = 0, T: int = 1500) -> Trace:
    """Scripted multi-dataset experiment: phase changes, hot->cold->hot, new checkpoints, surprises.

    The script defines only the *workload*. Nothing here refers to storage tiers."""
    rng = np.random.default_rng([seed, 7])
    j = lambda x: int(x + rng.integers(-30, 31))          # timing jitter
    r = lambda x: float(x * rng.uniform(0.9, 1.1))        # rate jitter
    S = Segment
    specs = []
    d = _mk("imgnet_train", "image", rng, n_shards=8, shard_mb=128,
            segments=[S(0, "sequential", r(.7)), S(j(500), "idle"), S(j(1250), "sequential", r(.7))])
    specs.append(d)
    d = _mk("imgnet_val", "image", rng, n_shards=6, shard_mb=128,
            segments=[S(0, "infrequent", .01), S(j(500), "sequential", r(.75)), S(j(760), "idle")])
    specs.append(d)
    d = _mk("wiki_text", "text", rng, n_shards=12, shard_mb=32,
            segments=[S(0, "random", r(.30)), S(j(600), "sequential", r(.5)), S(j(1000), "infrequent", .02)])
    specs.append(d)
    d = _mk("chat_text", "text", rng, n_shards=10, shard_mb=32,
            segments=[S(0, "repeated", r(.45)), S(j(300), "idle"), S(j(1100), "infrequent", .02)])
    specs.append(d)
    d = _mk("speech_audio", "audio", rng, n_shards=6, shard_mb=96,
            segments=[S(0, "infrequent", .02), S(j(1000), "repeated", r(.45), hot_frac=.35), S(j(1250), "infrequent", .015)])
    specs.append(d)
    d = _mk("sensor_ts", "timeseries", rng, n_shards=10, shard_mb=24,
            segments=[S(0, "repeated", r(.35)), S(j(650), "infrequent", .02)])
    specs.append(d)
    d = _mk("sensor_ts_b", "timeseries", rng, arrival=j(700), n_shards=8, shard_mb=24,
            segments=[S(j(700), "random", r(.4)), S(j(1150), "bursty", .85, burst_on=(10, 18), burst_off=(40, 90))])
    specs.append(d)
    d = _mk("events_json", "tabular_json", rng, n_shards=8, shard_mb=16,
            segments=[S(0, "bursty", .85, burst_on=(8, 18), burst_off=(50, 110), burst_seq=True)])
    specs.append(d)
    d = _mk("orders_tab", "tabular_json", rng, arrival=j(900), n_shards=6, shard_mb=16,
            segments=[S(j(900), "sequential", r(.5)), S(j(1300), "infrequent", .01)])
    specs.append(d)
    specs.append(_mk("model_meta", "tabular_json", rng, n_shards=1, shard_mb=8,
                     segments=[S(0, "repeated", r(.5))]))
    specs[-1].kind = "metadata"
    specs[-1].access_bytes = int(0.1 * MB)
    ck = DatasetSpec("checkpoints", "checkpoint", 1, 256 * MB, 256 * MB, 0, [],
                     ckpt_every=250, ckpt_first=200, ckpt_reuse_p=0.3, ckpt_tau=45,
                     rollbacks=[(j(1100), 1, 40)])
    specs.append(ck)
    notes = [(0, "initial heterogeneous datasets ingested"),
             (500, "training -> validation: imgnet_train goes idle, imgnet_val becomes sequential"),
             (650, "sensor_ts stops being reused"),
             (700, "new dataset sensor_ts_b arrives"),
             (1000, "speech_audio suddenly becomes repeatedly accessed"),
             (1100, "rollback: old checkpoint #1 suddenly re-read"),
             (1250, "validation -> training again: imgnet_train active, speech_audio quiet"),
             (200, "first checkpoint created; further checkpoints every 250 ticks")]
    return build_trace(specs, seed, T, 25, f"demo{seed}", sorted(notes))


def random_scenario(seed: int, T: int = 1500) -> Trace:
    """Randomly generated heterogeneous scenario (used for training and held-out evaluation)."""
    rng = np.random.default_rng([seed, 1234])
    S = Segment
    n_ds = int(rng.integers(7, 12))
    specs = []

    def rand_segments(start: int) -> list[Segment]:
        segs, t = [], start
        while t < T - 100:
            pat = str(rng.choice(PATTERNS, p=[.22, .18, .20, .12, .16, .12]))
            seg = S(t, pat)
            if pat == "sequential":
                seg.p = float(rng.uniform(.3, .9))
            elif pat == "random":
                seg.p = float(rng.uniform(.1, .6))
            elif pat == "repeated":
                seg.p = float(rng.uniform(.2, .7)); seg.hot_frac = float(rng.uniform(.1, .4))
            elif pat == "bursty":
                seg.p = .85; seg.burst_on = (int(rng.integers(6, 12)), int(rng.integers(14, 26)))
                seg.burst_off = (int(rng.integers(30, 60)), int(rng.integers(80, 160)))
                seg.burst_seq = bool(rng.random() < .5)
            elif pat == "infrequent":
                seg.p = float(rng.uniform(.005, .03))
            segs.append(seg)
            t += int(rng.integers(150, 550))
        return segs

    for i in range(n_ds):
        kind = str(rng.choice(KINDS))
        arrival = 0 if rng.random() < .7 else int(rng.integers(50, int(T * .6)))
        d = _mk(f"ds{i}_{kind}", kind, rng, arrival=arrival)
        d.segments = rand_segments(arrival)
        specs.append(d)
    if rng.random() < .7:
        m = _mk("meta", "tabular_json", rng, n_shards=1, shard_mb=8)
        m.kind, m.access_bytes = "metadata", int(.1 * MB)
        m.segments = [S(0, "repeated", float(rng.uniform(.2, .6)))]
        specs.append(m)
    if rng.random() < .85:
        every = int(rng.integers(150, 350))
        rb = [(int(rng.integers(600, T - 100)), int(rng.integers(0, 2)), int(rng.integers(20, 60)))] if rng.random() < .6 else []
        specs.append(DatasetSpec("ckpt", "checkpoint", 1, int(rng.integers(128, 320)) * MB, 0, 0, [],
                                 ckpt_every=every, ckpt_first=int(rng.integers(80, 250)),
                                 ckpt_reuse_p=float(rng.uniform(.15, .4)), ckpt_tau=float(rng.uniform(25, 70)),
                                 rollbacks=rb))
        specs[-1].access_bytes = specs[-1].shard_bytes
    return build_trace(specs, seed, T, 25, f"random{seed}")
