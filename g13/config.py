"""Configuration for the G13 context-aware tiering simulator.

All tier numbers are *simulation parameters* representative of device classes
(NVMe SSD / SATA SSD / HDD-or-object store). They are NOT measurements of any
specific hardware; see docs/METHODOLOGY.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

MB = 1024 ** 2
GB = 1024 ** 3

HOT, WARM, COLD = 0, 1, 2
TIER_NAMES = ("HOT", "WARM", "COLD")
N_TIERS = 3

# Workload behaviour classes inferred by the XGBoost classifier.
CLASSES = ("sequential", "random", "repeated", "bursty", "infrequent", "idle")
N_CLASSES = len(CLASSES)


@dataclass(frozen=True)
class TierSpec:
    name: str
    capacity: int            # bytes
    read_latency: float      # seconds, per request
    write_latency: float     # seconds, per request
    read_bw: float           # bytes / second
    write_bw: float          # bytes / second
    cost_per_gb_epoch: float  # residency price, in "seconds-equivalent" per GB per epoch


@dataclass(frozen=True)
class SimConfig:
    epoch_ticks: int = 25            # one tick == one training step slot
    compute_time: float = 0.05       # GPU compute time per step (s); data-loading-bound regime
    n_workers: int = 2               # parallel data-loader workers
    batch_size: int = 128            # samples / step (for throughput)
    migration_interference: float = 0.15   # fraction of a migration's duration that stalls foreground
    ingest_interference: float = 0.15      # same for async dataset ingestion writes
    ckpt_sync: bool = True           # checkpoint writes stall the GPU for the full write time
    hot_frac: float = 0.20           # hot capacity as fraction of total scenario bytes
    warm_frac: float = 0.30
    # device parameters
    hot_read_lat: float = 0.00008
    hot_read_bw: float = 3000 * MB
    hot_write_bw: float = 2000 * MB
    warm_read_lat: float = 0.0002
    warm_read_bw: float = 500 * MB
    warm_write_bw: float = 450 * MB
    cold_read_lat: float = 0.020
    cold_read_bw: float = 120 * MB
    cold_write_bw: float = 100 * MB
    price_hot: float = 0.6
    price_warm: float = 0.15
    price_cold: float = 0.0

    def tiers(self, total_bytes: int) -> tuple[TierSpec, TierSpec, TierSpec]:
        return (
            TierSpec("HOT", int(total_bytes * self.hot_frac), self.hot_read_lat, self.hot_read_lat / 2,
                     self.hot_read_bw, self.hot_write_bw, self.price_hot),
            TierSpec("WARM", int(total_bytes * self.warm_frac), self.warm_read_lat, self.warm_read_lat,
                     self.warm_read_bw, self.warm_write_bw, self.price_warm),
            TierSpec("COLD", 10 ** 15, self.cold_read_lat, self.cold_read_lat,
                     self.cold_read_bw, self.cold_write_bw, self.price_cold),
        )

    def with_(self, **kw) -> "SimConfig":
        return replace(self, **kw)


@dataclass(frozen=True)
class PolicyConfig:
    """Hyper-parameters of the context-aware policy."""
    hysteresis_margin: float = 0.05   # min Q-advantage (reward units) required to move a unit
    min_dwell_epochs: int = 2         # min epochs between consecutive moves of the same unit
    use_classifier: bool = True
    use_predictor: bool = True
    use_hysteresis: bool = True
    evict_ratio: float = 1.5          # candidate density must exceed victim density by this factor
    price_scale: float = 1.0          # scales residency prices inside the RL reward only (shaping hyper-parameter)
    gamma: float = 0.6
    alpha: float = 0.15
