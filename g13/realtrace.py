"""Adapters that turn *real* access logs into the simulator's Trace format.

The simulator replays a placement-independent list of (tick -> unit reads). Real logs differ from the synthetic
generator in what a "unit" means, so each adapter documents its mapping:

* block traces (VMware vSCSI, CloudPhysics)  : unit = fixed-size LBA extent, dataset = contiguous extent group
* key-value trace (Twitter cache cluster 52) : unit = hash shard of the key space, dataset = shard group
* ML pipeline log (this repo, real PyTorch)  : unit = shard file / checkpoint file, dataset = logical dataset

None of the adapters labels anything: the classifier/predictor see only the (tick, unit) events, as before.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .config import MB
from .storage import Unit
from .workload import Trace


def _finish(name, T, epoch_ticks, units, creations, reads, kinds_by_ds, seed=0, notes=None) -> Trace:
    n_ep = T // epoch_ticks
    labels = {d: [-1] * n_ep for d in kinds_by_ds}          # no ground-truth behaviour labels for real data
    return Trace(name, seed, n_ep * epoch_ticks, epoch_ticks, units, creations, reads[: n_ep * epoch_ticks], labels,
                 {}, notes or [])


def trace_from_events(name, events, unit_meta, T, epoch_ticks=25, creations_at=None, seed=0, notes=None):
    """events: iterable of (tick, uid). unit_meta: list of dict(dataset, idx, size, kind, access_bytes, created)."""
    units, creations = [], {}
    for uid, m in enumerate(unit_meta):
        units.append(Unit(uid, m["dataset"], m["idx"], int(m["size"]), m["kind"], int(m["access_bytes"]),
                          int(m.get("created", 0))))
        creations.setdefault(int(m.get("created", 0)), []).append(uid)
    reads = [[] for _ in range(T)]
    for t, u in events:
        if 0 <= t < T:
            reads[t].append(int(u))
    return _finish(name, T, epoch_ticks, units, creations, reads, {u.dataset for u in units}, seed, notes)


# ---------------------------------------------------------------------------------------------- block trace
def vscsi_trace(path, extent_mb=256, n_groups=8, req_per_tick=None, T=1500, epoch_ticks=25, name="vscsi",
                window=None, only_reads=False) -> Trace:
    """CloudPhysics VMware vSCSI block trace (real enterprise VM I/O). Columns: version,time,op,size,lbn.

    op 28 = READ(10), 2a = WRITE(10) in SCSI; both are *accesses* to the extent (a tiering layer must serve either),
    unless only_reads. The request stream is cut into ticks of equal request count (so tick != wall-clock)."""
    df = pd.read_csv(path)
    df["op"] = df["op"].astype(str)
    if only_reads:
        df = df[df["op"] == "28"]
    lbn = df["lbn"].to_numpy(dtype=np.int64)
    sectors_per_ext = extent_mb * MB // 512
    ext = lbn // sectors_per_ext
    uniq = np.unique(ext)
    remap = {int(e): i for i, e in enumerate(uniq)}
    uid_of = np.array([remap[int(e)] for e in ext])
    n = len(df)
    if window is not None:
        a, b = int(window[0] * n), int(window[1] * n)
        uid_of, df = uid_of[a:b], df.iloc[a:b]
        n = len(df)
    rpt = req_per_tick or max(1, n // T)
    tick = np.arange(n) // rpt
    mean_req = int(df["size"].mean())
    groups = np.array_split(np.arange(len(uniq)), n_groups)
    grp_of = {int(u): g for g, arr in enumerate(groups) for u in arr}
    first_idx = {}
    meta = []
    for i in range(len(uniq)):
        meta.append(dict(dataset=f"lba_grp{grp_of[i]}", idx=i, size=extent_mb * MB, kind="blockdev",
                         access_bytes=mean_req, created=0))
    ev = zip(tick.tolist(), uid_of.tolist())
    return trace_from_events(name, ev, meta, min(T, int(tick.max()) + 1), epoch_ticks)


# ---------------------------------------------------------------------------------------------- kv trace
def twitter_trace(path, n_shards=256, n_groups=8, req_per_tick=200, T=1500, epoch_ticks=25, shard_mb=64,
                  skip=0, name="twitter") -> Trace:
    """Twitter in-memory cache cluster trace (Yang et al., OSDI'20 release). Columns: time, object, size, next_vtime.

    Objects are hashed into shards (SSTable/segment-like units); every request is an access of one page (4 KiB)
    of its shard. This models a persistent KV store whose segments are tiered, with the cache trace as its
    request stream."""
    n = req_per_tick * T
    df = pd.read_csv(path, comment="#", header=None, names=["time", "obj", "size", "nv"], skiprows=1 + skip,
                     nrows=n, dtype={"obj": np.uint64})
    obj = df["obj"].to_numpy(dtype=np.uint64)
    shard = (obj * np.uint64(11400714819323198485) >> np.uint64(40)) % np.uint64(n_shards)
    shard = shard.astype(np.int64)
    tick = np.arange(len(shard)) // req_per_tick
    per_grp = n_shards // n_groups
    meta = [dict(dataset=f"kv_grp{i // per_grp}", idx=i, size=shard_mb * MB, kind="kv_segment",
                 access_bytes=4096 * 4, created=0) for i in range(n_shards)]
    return trace_from_events(name, zip(tick.tolist(), shard.tolist()), meta, min(T, int(tick.max()) + 1), epoch_ticks)


# ---------------------------------------------------------------------------------------------- ML pipeline log
def ml_pipeline_trace(path, epoch_ticks=25, name="mlpipe") -> Trace:
    """Trace recorded by scripts/collect_ml_trace.py from a real PyTorch run (see that script for the format)."""
    with open(path) as f:
        log = json.load(f)
    meta = log["units"]
    ev = [(e[0], e[1]) for e in log["reads"]]
    T = log["T"]
    return trace_from_events(name, ev, meta, T, epoch_ticks, notes=[tuple(x) for x in log.get("notes", [])])
