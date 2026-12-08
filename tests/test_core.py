import inspect, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.config import COLD, HOT, WARM, GB, MB, SimConfig, PolicyConfig
from g13.storage import StorageSimulator, Unit
from g13.workload import demo_scenario, random_scenario, build_trace, DatasetSpec, Segment
from g13.features import FeatureExtractor, featurize
from g13.policies import (CachePolicy, StaticFirstFit, FreqTiering, ContextAwarePolicy, Oracle, StaticTypeRule)
from g13.runner import LockstepRunner
from g13.metrics import ideal_tiers
from g13.content import profile_payload, synth_payload

CFG = SimConfig()


def mk_sim(total=1000 * MB):
    return StorageSimulator(CFG, CFG.tiers(total))


def unit(uid, size=100 * MB, acc=10 * MB, kind="image"):
    return Unit(uid, "d", uid, size, kind, acc)


# ---------------- storage simulator
def test_capacity_never_exceeded_and_fallback():
    sim = mk_sim(1000 * MB)          # hot=200MB warm=300MB
    for i in range(8):
        sim.ingest(unit(i), HOT, False)
    assert sim.used[HOT] <= sim.tiers[HOT].capacity and sim.used[WARM] <= sim.tiers[WARM].capacity
    assert sim.used[HOT] == 200 * MB and sim.used[WARM] == 300 * MB and sim.used[COLD] == 300 * MB


def test_migration_accounting_and_capacity_refusal():
    sim = mk_sim(1000 * MB)
    for i in range(3):
        sim.ingest(unit(i), COLD, False)
    assert sim.migrate(0, HOT) and sim.migrate(1, HOT)
    assert not sim.migrate(2, HOT)               # hot full (200MB)
    assert sim.migrated_bytes == 200 * MB and sim.n_migrations == 2
    assert sim.pending_stall > 0


def test_read_cost_ordering():
    sim = mk_sim()
    c = [sim.read_cost(t, 16 * MB) for t in (HOT, WARM, COLD)]
    assert c[0] < c[1] < c[2]


def test_oscillation_counter():
    sim = mk_sim(10000 * MB)
    sim.ingest(unit(0), COLD, False)
    sim.epoch = 1; sim.migrate(0, HOT)
    sim.epoch = 2; sim.migrate(0, COLD)
    assert sim.oscillations(3) == 1


# ---------------- workload
def test_trace_deterministic():
    a, b = random_scenario(7), random_scenario(7)
    assert a.reads == b.reads and [u.size for u in a.units] == [u.size for u in b.units]
    assert random_scenario(8).reads != a.reads


def test_all_patterns_and_types_present_across_scenarios():
    kinds, pats = set(), set()
    for s in range(10):
        tr = random_scenario(s)
        kinds |= {d.kind for d in tr.datasets.values()}
        for lab in tr.labels.values():
            pats |= {x for x in lab if x >= 0}
    assert {"image", "text", "audio", "timeseries", "tabular_json", "checkpoint"} <= kinds
    assert len(pats) == 6


def test_same_type_different_patterns():
    """Pattern assignment is independent of data type: same-type datasets get different behaviour."""
    tr = demo_scenario(0)
    imgs = [d for d in tr.datasets.values() if d.kind == "image"]
    assert len(imgs) >= 2
    labs = [tuple(tr.labels[d.name]) for d in imgs]
    assert labs[0] != labs[1]


def test_checkpoints_created_over_time():
    tr = demo_scenario(0)
    cks = [u for u in tr.units if u.kind == "checkpoint"]
    assert len(cks) >= 4 and len({u.created_tick for u in cks}) == len(cks)


# ---------------- features
def test_features_are_causal():
    tr = random_scenario(11)
    full = featurize(tr)
    # truncate the trace after epoch 20: features of epochs <= 20 must be identical
    E = tr.epoch_ticks
    cut = 21 * E
    tr2 = type(tr)(tr.name, tr.seed, cut, E, tr.units, {k: v for k, v in tr.creations.items() if k < cut},
                   tr.reads[:cut], tr.labels, tr.datasets, [])
    part = featurize(tr2)
    assert len(part) == 21
    for a, b in zip(full[:21], part):
        assert a.ds_X.shape == b.ds_X.shape and np.allclose(a.ds_X, b.ds_X)
        assert np.allclose(a.unit_X, b.unit_X)


def test_sequentiality_detected():
    fx = FeatureExtractor(25)
    for i in range(6):
        fx.register_unit(i, "ds", i, 100 * MB)
    for t in range(12):
        fx.observe_read(t, t % 6, MB)
    s = fx.end_epoch()
    assert s.ds_X[0][3] == pytest.approx(1.0)        # seq_ratio
    fx2 = FeatureExtractor(25)
    for i in range(6):
        fx2.register_unit(i, "ds", i, 100 * MB)
    rng = np.random.default_rng(0)
    for t in range(20):
        fx2.observe_read(t, int(rng.integers(6)), MB)
    assert fx2.end_epoch().ds_X[0][3] < 0.5


def test_extractor_has_no_type_or_label_inputs():
    sig = inspect.signature(FeatureExtractor.register_unit)
    assert list(sig.parameters) == ["self", "uid", "dataset", "idx", "size"]


# ---------------- policies
def test_lru_evicts_least_recent():
    sim = mk_sim(1000 * MB)       # hot fits 2 x 100MB
    p = CachePolicy("lru"); p.attach(sim)
    for i in range(3):
        u = unit(i); t = p.choose_ingest_tier(u, 0, None); sim.ingest(u, t, False)
    # unit 0 was least recently used -> now in WARM
    assert sim.tier_of[0] == WARM and sim.tier_of[2] == HOT and sim.tier_of[1] == HOT
    p.on_read(1, 1, None)
    u = unit(3); t = p.choose_ingest_tier(u, 2, None); sim.ingest(u, t, False)
    assert sim.tier_of[1] == HOT and sim.tier_of[2] == WARM


def test_static_never_migrates():
    tr = demo_scenario(0)
    R = LockstepRunner(tr, [StaticFirstFit(), StaticTypeRule()], CFG).run_all()
    assert all(r.sim.n_migrations == 0 for r in R.runs)


def test_all_policies_see_same_workload_and_respect_capacity():
    tr = random_scenario(5)
    R = LockstepRunner(tr, [StaticFirstFit(), CachePolicy("lru"), CachePolicy("lfu"), CachePolicy("fifo"),
                            FreqTiering(), Oracle()], CFG).run_all()
    n = {sum(r.sim.read_tier_counts) for r in R.runs}
    assert n == {sum(len(x) for x in tr.reads)}
    for r in R.runs:
        for t in (HOT, WARM):
            assert r.sim.used[t] <= r.sim.tiers[t].capacity
        assert sum(r.sim.used) == tr.total_bytes


def test_ideal_tiers_respects_capacity():
    tr = random_scenario(3)
    tiers = CFG.tiers(tr.total_bytes)
    ideal = ideal_tiers(tr.units, tr.next_epoch_reads(10), tiers)
    for t in (HOT, WARM):
        assert sum(u.size for u in tr.units if ideal[u.uid] == t) <= tiers[t].capacity


def test_context_policy_does_not_use_data_type():
    src = inspect.getsource(ContextAwarePolicy)
    assert ".kind" not in src, "decision policy must not read the dataset type"


# ---------------- content profiler
@pytest.mark.parametrize("kind", ["image", "text", "audio", "timeseries", "tabular_json", "checkpoint", "metadata"])
def test_profiler(kind):
    assert profile_payload(synth_payload(kind, 3))["detected_type"] == kind


# ---------------- learned components (skipped when artefacts are absent)
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
needs_models = pytest.mark.skipif(not os.path.exists(os.path.join(MODELS, "agent_full_s0.npz")), reason="train first")


@needs_models
def test_context_policy_end_to_end_adaptive_and_deterministic():
    from g13.models import WorkloadModels
    from g13.rl import QAgent
    m = WorkloadModels.load(os.path.join(MODELS, "models.pkl"))
    a = QAgent.load(os.path.join(MODELS, "agent_full_s0.npz"))
    outs = []
    for _ in range(2):
        tr = demo_scenario(0)
        R = LockstepRunner(tr, [ContextAwarePolicy(m, a, PolicyConfig())], CFG, m, record_placement=True).run_all()
        outs.append(R.runs[0])
    assert outs[0].sim.migrated_bytes == outs[1].sim.migrated_bytes
    assert outs[0].placement_hist == outs[1].placement_hist
    r = outs[0]
    assert r.sim.n_migrations > 0
    for t in (HOT, WARM):
        assert r.sim.used[t] <= r.sim.tiers[t].capacity
    # same-type datasets end up with different placements at some point (no type->tier mapping)
    tr = demo_scenario(0)
    imgs = [d for d, s in tr.datasets.items() if s.kind == "image"]
    ids = {d: [u.uid for u in tr.units if u.dataset == d] for d in imgs}
    differ = 0
    for h in r.placement_hist:
        a_ = np.mean([h[u] for u in ids[imgs[0]] if u in h]); b_ = np.mean([h[u] for u in ids[imgs[1]] if u in h])
        differ += abs(a_ - b_) > 0.5
    assert differ >= 3
    # at least one unit makes a COLD -> HOT -> COLD round trip
    trips = 0
    for u in range(len(tr.units)):
        seq = [h[u] for h in r.placement_hist if u in h]
        comp = [t for i, t in enumerate(seq) if i == 0 or t != seq[i - 1]]
        trips += any(comp[i:i + 3] == [COLD, HOT, COLD] for i in range(len(comp)))
    assert trips >= 1


@needs_models
def test_hysteresis_reduces_moves():
    from g13.models import WorkloadModels
    from g13.rl import QAgent
    m = WorkloadModels.load(os.path.join(MODELS, "models.pkl"))
    a = QAgent.load(os.path.join(MODELS, "agent_full_s0.npz"))
    tr = random_scenario(3001)
    on = LockstepRunner(tr, [ContextAwarePolicy(m, a, PolicyConfig())], CFG, m).run_all().runs[0].sim.n_migrations
    off = LockstepRunner(tr, [ContextAwarePolicy(m, a, PolicyConfig(use_hysteresis=False))], CFG, m).run_all().runs[0].sim.n_migrations
    assert on <= off
