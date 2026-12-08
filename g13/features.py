"""Automatic, online feature extraction from observed accesses.

The extractor only sees (tick, unit) read events and unit creation events.
It never sees dataset type, the generating pattern, or any label.
Features are computed per dataset (behaviour classification) and per unit
(access prediction / placement), updated every epoch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DS_FEATURES = ["rate", "rate_ewma", "trend", "seq_ratio", "top1_share", "norm_entropy", "active_frac",
               "subwin_cv", "iat_cv", "max_gap_frac", "idle_epochs", "reads_per_shard", "log_n_shards",
               "unique_frac", "prev_rate", "rate_slow", "zero_frac6", "n_pairs"]
UNIT_FEATURES = ["u_reads", "u_prev", "u_ewma", "since_last", "u_share", "log_size_mb", "age_epochs",
                 "is_new", "ahead_dist", "is_latest", "ds_n_units", "ds_recent_creations", "u_ewma_slow", "ds_acc_mb"]
N_DS_F, N_UNIT_F = len(DS_FEATURES), len(UNIT_FEATURES)
SUBWIN = 5


@dataclass
class Snapshot:
    epoch: int
    ds_names: list
    ds_X: np.ndarray            # (n_ds, N_DS_F)
    uids: np.ndarray            # alive units
    unit_X: np.ndarray          # (n_units, N_UNIT_F)
    unit_ds: np.ndarray         # dataset index of each alive unit
    u_reads: dict               # uid -> reads in the epoch just ended


class FeatureExtractor:
    def __init__(self, epoch_ticks: int = 25):
        self.E = epoch_ticks
        self.units: dict[int, tuple] = {}          # uid -> (dataset, idx, size, created_epoch)
        self.ds_units: dict[str, list[int]] = {}
        self.ds_order: list[str] = []
        self.epoch = 0
        self.tick0 = 0
        self._reset_epoch()
        self.u_prev: dict[int, int] = {}
        self.u_ewma: dict[int, float] = {}
        self.u_slow: dict[int, float] = {}
        self.u_last_epoch: dict[int, int] = {}
        self.ds_prev_rate: dict[str, float] = {}
        self.ds_ewma: dict[str, float] = {}
        self.ds_slow: dict[str, float] = {}
        self.ds_idle: dict[str, int] = {}
        self.ds_hist: dict[str, list[int]] = {}
        self.ds_last_idx: dict[str, int] = {}
        self.ds_last_idx_epoch: dict[str, int] = {}
        self.creations_log: dict[str, list[int]] = {}
        self.ds_acc_sum: dict[str, float] = {}
        self.ds_acc_n: dict[str, int] = {}
        self.last_snap = None

    def _reset_epoch(self):
        self.ep_u: dict[int, int] = {}
        self.ep_ds_seq: dict[str, list[int]] = {}
        self.ep_ds_ticks: dict[str, list[int]] = {}

    # ---- observation ----------------------------------------------------
    def register_unit(self, uid: int, dataset: str, idx: int, size: int):
        self.units[uid] = (dataset, idx, size, self.epoch)
        if dataset not in self.ds_units:
            self.ds_units[dataset] = []
            self.ds_order.append(dataset)
            self.ds_hist[dataset] = []
            self.creations_log[dataset] = []
        self.ds_units[dataset].append(uid)
        self.creations_log[dataset].append(self.epoch)

    def observe_read(self, tick_in_epoch: int, uid: int, nbytes: int = 0):
        ds, idx, _, _ = self.units[uid]
        self.ds_acc_sum[ds] = self.ds_acc_sum.get(ds, 0.0) + nbytes / 2 ** 20
        self.ds_acc_n[ds] = self.ds_acc_n.get(ds, 0) + 1
        self.ep_u[uid] = self.ep_u.get(uid, 0) + 1
        self.ep_ds_seq.setdefault(ds, []).append(idx)
        self.ep_ds_ticks.setdefault(ds, []).append(tick_in_epoch)

    # ---- epoch boundary -------------------------------------------------
    def end_epoch(self) -> Snapshot:
        E, e = self.E, self.epoch
        ds_names = list(self.ds_order)
        ds_X = np.zeros((len(ds_names), N_DS_F))
        ds_reads = {}
        for i, ds in enumerate(ds_names):
            seq = self.ep_ds_seq.get(ds, [])
            ticks = self.ep_ds_ticks.get(ds, [])
            n_units = len(self.ds_units[ds])
            n_sh = max(n_units, 1)
            reads = len(seq)
            ds_reads[ds] = reads
            rate = reads / E
            prev_rate = self.ds_prev_rate.get(ds, 0.0)
            ew_prev = self.ds_ewma.get(ds, 0.0)
            ewma = 0.4 * rate + 0.6 * ew_prev
            slow = 0.1 * rate + 0.9 * self.ds_slow.get(ds, 0.0)
            hist = self.ds_hist[ds]
            # sequentiality (with cross-epoch continuity if previous read was recent)
            pairs = hits = 0
            prev = self.ds_last_idx.get(ds) if e - self.ds_last_idx_epoch.get(ds, -99) <= 3 else None
            for x in seq:
                if prev is not None:
                    pairs += 1
                    hits += int(x == (prev + 1) % n_sh)
                prev = x
            seq_ratio = hits / pairs if pairs else -1.0
            if reads:
                cnt = np.bincount(seq, minlength=n_sh).astype(float)
                p = cnt[cnt > 0] / cnt.sum()
                top1 = float(cnt.max() / cnt.sum())
                nent = float(-(p * np.log(p)).sum() / np.log(n_sh)) if n_sh > 1 else 0.0
                uniq = float((cnt > 0).sum() / n_sh)
                tk = np.array(sorted(ticks))
                active = len(set(ticks)) / E
                sw = np.bincount((tk * SUBWIN // E).clip(0, SUBWIN - 1), minlength=SUBWIN).astype(float)
                swcv = float(sw.std() / (sw.mean() + 1e-9))
                gaps = np.diff(np.concatenate([[0], tk, [E]]))
                iat = np.diff(tk)
                iatcv = float(iat.std() / (iat.mean() + 1e-9)) if len(iat) > 1 else 0.0
                maxgap = float(gaps.max() / E)
            else:
                top1 = nent = uniq = active = 0.0
                swcv = iatcv = 0.0
                maxgap = 1.0
            idle_ep = 0 if reads else self.ds_idle.get(ds, 0) + 1
            zero6 = float(np.mean([h == 0 for h in (hist + [reads])[-6:]]))
            ds_X[i] = [rate, ewma, rate / (ew_prev + 0.02), seq_ratio, top1, nent, active, swcv, iatcv, maxgap,
                       idle_ep, rate / n_sh, np.log(n_sh), uniq, prev_rate, slow, zero6, pairs]
            # state updates
            self.ds_prev_rate[ds] = rate
            self.ds_ewma[ds] = ewma
            self.ds_slow[ds] = slow
            self.ds_idle[ds] = idle_ep
            hist.append(reads)
            if seq:
                self.ds_last_idx[ds] = seq[-1]
                self.ds_last_idx_epoch[ds] = e
        # units
        uids = np.array(sorted(self.units), dtype=int)
        unit_X = np.zeros((len(uids), N_UNIT_F))
        unit_ds = np.zeros(len(uids), dtype=int)
        ds_index = {d: i for i, d in enumerate(ds_names)}
        for k, uid in enumerate(uids):
            ds, idx, size, ce = self.units[uid]
            r = self.ep_u.get(uid, 0)
            prev = self.u_prev.get(uid, 0)
            ew = 0.4 * r + 0.6 * self.u_ewma.get(uid, 0.0)
            sl = 0.1 * r + 0.9 * self.u_slow.get(uid, 0.0)
            if r:
                self.u_last_epoch[uid] = e
            since = min(30, e - self.u_last_epoch.get(uid, ce - 1))
            n_units = len(self.ds_units[ds])
            dsr = ds_reads[ds]
            li = self.ds_last_idx.get(ds)
            ahead = ((idx - li) % max(n_units, 1)) / max(n_units, 1) if li is not None else 0.5
            rec = sum(1 for c in self.creations_log[ds] if e - c <= 8)
            unit_X[k] = [r, prev, ew, since, r / dsr if dsr else 0.0, np.log2(size / 2 ** 20), min(60, e - ce),
                         float(e - ce <= 0), ahead, float(idx == n_units - 1), n_units, rec, sl,
                         self.ds_acc_sum.get(ds, 0.0) / max(1, self.ds_acc_n.get(ds, 0))]
            unit_ds[k] = ds_index[ds]
            self.u_prev[uid] = r
            self.u_ewma[uid] = ew
            self.u_slow[uid] = sl
        snap = Snapshot(e, ds_names, ds_X, uids, unit_X, unit_ds, dict(self.ep_u))
        self.last_snap = snap
        self.epoch += 1
        self._reset_epoch()
        return snap


def featurize(trace) -> list[Snapshot]:
    """Run the online extractor over a whole trace (placement-independent)."""
    fx = FeatureExtractor(trace.epoch_ticks)
    snaps = []
    E = trace.epoch_ticks
    for t in range(trace.T):
        for uid in trace.creations.get(t, ()):
            u = trace.units[uid]
            fx.register_unit(uid, u.dataset, u.idx, u.size)
        for uid in trace.reads[t]:
            fx.observe_read(t % E, uid, trace.units[uid].access_bytes)
        if (t + 1) % E == 0:
            snaps.append(fx.end_epoch())
    return snaps


def peek_unit(fx: FeatureExtractor, uid: int):
    """On-demand feature rows for a unit (e.g. just ingested) from the last completed epoch.

    Returns (unit_row, ds_row, ds_known). No future information is used."""
    ds, idx, size, ce = fx.units[uid]
    snap = fx.last_snap
    n_units = len(fx.ds_units[ds])
    acc = fx.ds_acc_sum.get(ds, 0.0) / max(1, fx.ds_acc_n.get(ds, 0))
    rec = sum(1 for c in fx.creations_log[ds] if fx.epoch - c <= 8)
    urow = np.array([0, 0, 0, 1, 0, np.log2(size / 2 ** 20), 0, 1.0, 0.5, float(idx == n_units - 1),
                     n_units, rec, 0, acc], dtype=float)
    if snap is not None and ds in snap.ds_names:
        return urow, snap.ds_X[snap.ds_names.index(ds)], True
    return urow, np.zeros(N_DS_F), False
