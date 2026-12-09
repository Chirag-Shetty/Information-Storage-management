"""Run a REAL multi-stage PyTorch training job on this host and record every storage access it makes.

Pipeline (a continual-learning style workflow, typical of fine-tuning / transfer pipelines):
  A  pre-train a small CNN on CIFAR-10          (shard-shuffled streaming, validation after every epoch, checkpoint per epoch)
  B  fine-tune on CIFAR-100 with 25 % CIFAR-10 replay; rollback test: reload the stage-A epoch-2 checkpoint and
     re-evaluate on CIFAR-10 test
  C  out-of-domain evaluation + linear fine-tune on FashionMNIST

Data live on disk as real shard files (.npz, 1000-2000 samples each), written by this script. The loader reads whole
shard files with np.load (a genuine file read, timed) in a shuffled shard order each epoch (WebDataset-style),
checkpoints are written with torch.save (model + Adam state; real file sizes). Every shard that contributes samples
to a step, every manifest read and every checkpoint read is logged as (tick, unit). tick == one optimisation or
evaluation step. The model really trains (accuracy is printed and stored) but the *trace* depends only on the data
loader and the job schedule.

Output: results/real/ml_pipeline_log.json
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, SH, OUT = (os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "shards"),
                os.path.join(ROOT, "results", "real"))
os.makedirs(SH, exist_ok=True); os.makedirs(OUT, exist_ok=True)

SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
torch.manual_seed(SEED); np.random.seed(SEED)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
BATCH = 128
FAST = "--fast" in sys.argv                        # smoke test: few steps per epoch
SPE = 40 if FAST else None                         # steps-per-epoch cap


class Recorder:
    def __init__(self):
        self.units, self.reads, self.notes, self.tick = [], [], [], 0
        self.uid = {}
        self.load_times = []

    def add_unit(self, key, dataset, idx, size, kind, access_bytes, created=None):
        self.uid[key] = len(self.units)
        self.units.append(dict(dataset=dataset, idx=idx, size=int(size), kind=kind, access_bytes=int(access_bytes),
                               created=int(self.tick if created is None else created), key=key))

    def read(self, key):
        self.reads.append([self.tick, self.uid[key]])

    def note(self, text):
        self.notes.append([self.tick, text])


REC = Recorder()


def write_shards(name, x, y, per, kind="image"):
    d = os.path.join(SH, name); os.makedirs(d, exist_ok=True)
    n = (len(x) + per - 1) // per
    for i in range(n):
        p = os.path.join(d, f"{i:03d}.npz")
        if not os.path.exists(p):
            np.savez(p, x=x[i * per:(i + 1) * per], y=y[i * per:(i + 1) * per])
        sz = os.path.getsize(p)
        samp = int(np.prod(x.shape[1:]))
        REC.add_unit(f"{name}/{i}", name, i, sz, kind, BATCH * samp, created=0)
    mp = os.path.join(d, "manifest.json")
    json.dump({"n": int(len(x)), "shards": n}, open(mp, "w"))
    REC.add_unit(f"{name}/manifest", name + "_manifest", 0, os.path.getsize(mp), "metadata", os.path.getsize(mp), created=0)
    return n


def load_ds(cls, train):
    ds = cls(RAW, train=train, download=False)
    x = np.asarray(ds.data, dtype=np.uint8)
    if x.ndim == 3:
        x = x[..., None]
    return x, np.asarray(ds.targets, dtype=np.int64)


print("preparing shards ...", flush=True)
DATA = {}
for nm, cls, per, train in [("c10_train", torchvision.datasets.CIFAR10, 1000, True), ("c10_test", torchvision.datasets.CIFAR10, 1000, False),
                            ("c100_train", torchvision.datasets.CIFAR100, 1000, True), ("c100_test", torchvision.datasets.CIFAR100, 1000, False),
                            ("fm_train", torchvision.datasets.FashionMNIST, 2000, True), ("fm_test", torchvision.datasets.FashionMNIST, 2000, False)]:
    x, y = load_ds(cls, train)
    if nm.startswith("fm"):                       # pad 28x28x1 -> 32x32x3 so one CNN serves all datasets
        x = np.pad(np.repeat(x, 3, axis=3), ((0, 0), (2, 2), (2, 2), (0, 0)))
    DATA[nm] = write_shards(nm, x, y, per)
    DATA[nm + "_per"] = per
print({k: v for k, v in DATA.items() if not k.endswith("_per")}, flush=True)


def shard_stream(name, shuffle, rng):
    """Yield (x, y, key) per shard file in (shuffled) order; a real np.load of the file, timed."""
    order = np.arange(DATA[name])
    if shuffle:
        rng.shuffle(order)
    for i in order:
        t0 = time.perf_counter()
        with np.load(os.path.join(SH, name, f"{i:03d}.npz")) as z:
            x, y = z["x"], z["y"]
        REC.load_times.append(time.perf_counter() - t0)
        yield x, y, f"{name}/{i}"


def batches(streams, sizes):
    """Assemble batches by drawing sizes[k] samples from stream k; log which shards contribute to each batch."""
    bufs = [dict(x=None, y=None, pos=0, it=iter(s)) for s in streams]
    while True:
        xs, ys, touched = [], [], set()
        for b, need in zip(bufs, sizes):
            got = 0
            while got < need:
                if b["x"] is None or b["pos"] >= len(b["x"]):
                    try:
                        b["x"], b["y"], b["key"] = next(b["it"])
                    except StopIteration:
                        b["x"] = None
                        break
                    b["pos"] = 0
                take = min(need - got, len(b["x"]) - b["pos"])
                xs.append(b["x"][b["pos"]:b["pos"] + take]); ys.append(b["y"][b["pos"]:b["pos"] + take])
                b["pos"] += take; got += take; touched.add(b["key"])
            if b["x"] is None and got == 0:
                return
        if not xs:
            return
        yield np.concatenate(xs), np.concatenate(ys), touched


class Net(nn.Module):
    def __init__(self, ncls=100):
        super().__init__()
        c = [32, 64, 128, 192]
        self.f = nn.Sequential(
            nn.Conv2d(3, c[0], 3, padding=1), nn.BatchNorm2d(c[0]), nn.ReLU(),
            nn.Conv2d(c[0], c[1], 3, padding=1), nn.BatchNorm2d(c[1]), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c[1], c[2], 3, padding=1), nn.BatchNorm2d(c[2]), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c[2], c[3], 3, padding=1), nn.BatchNorm2d(c[3]), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Linear(c[3], ncls)

    def forward(self, x):
        return self.h(self.f(x).flatten(1))


MEAN = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)


def prep(x):
    return (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / 0.25


model = Net(100)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
step_times = []
ck_n = {"A": 0, "B": 0, "C": 0}
ck_paths = {}


def train_epoch(tag, mix, rng, nclasses_mask=None, key_manifest=None):
    for m in key_manifest or []:
        REC.read(m)
    streams = [shard_stream(n, True, rng) for n, _ in mix]
    sizes = [s for _, s in mix]
    model.train()
    losses, n = [], 0
    for x, y, touched in batches(streams, sizes):
        t0 = time.perf_counter()
        xb, yb = prep(x), torch.from_numpy(y)
        out = model(xb)
        if nclasses_mask is not None:
            out = out[:, :nclasses_mask]
        loss = F.cross_entropy(out, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        step_times.append(time.perf_counter() - t0)
        losses.append(float(loss))
        for k in touched:
            REC.read(k)
        REC.tick += 1
        n += 1
        if SPE and n >= SPE:
            break
    return float(np.mean(losses[-50:]))


@torch.no_grad()
def evaluate(name, rng, nclasses_mask=None, manifest=None):
    if manifest:
        REC.read(manifest)
    model.eval()
    correct = tot = 0
    n = 0
    for x, y, touched in batches([shard_stream(name, False, rng)], [BATCH]):
        out = model(prep(x))
        if nclasses_mask is not None:
            out = out[:, :nclasses_mask]
        correct += int((out.argmax(1).numpy() == y).sum()); tot += len(y)
        for k in touched:
            REC.read(k)
        REC.tick += 1
        n += 1
        if SPE and n >= SPE:
            break
    return correct / max(1, tot)


def checkpoint(stage):
    ck_n[stage] += 1
    key = f"ckpt_{stage}{ck_n[stage]}"
    os.makedirs(os.path.join(OUT, f"ckpt_s{SEED}"), exist_ok=True)
    p = os.path.join(OUT, f"ckpt_s{SEED}", key + ".pt")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, p)
    REC.add_unit(key, "checkpoints", len(ck_paths), os.path.getsize(p), "checkpoint", os.path.getsize(p))
    ck_paths[key] = p
    REC.note(f"checkpoint {key} written ({os.path.getsize(p) / 1e6:.1f} MB)")
    return key


def restore(key):
    REC.read(key)
    st = torch.load(ck_paths[key])
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])


rng = np.random.default_rng(SEED)
hist = []
EP = 1 if FAST else 3
# ---------------- stage A
REC.note("stage A: pre-train on CIFAR-10")
for e in range(EP):
    loss = train_epoch("A", [("c10_train", BATCH)], rng, nclasses_mask=10, key_manifest=["c10_train/manifest"])
    acc = evaluate("c10_test", rng, nclasses_mask=10, manifest="c10_test/manifest")
    k = checkpoint("A")
    hist.append(dict(stage="A", epoch=e, loss=loss, val_acc=acc, tick=REC.tick)); print(hist[-1], flush=True)
# ---------------- stage B
REC.note("stage B: fine-tune on CIFAR-100 with CIFAR-10 replay")
restore(f"ckpt_A{ck_n['A']}")
for e in range(EP):
    loss = train_epoch("B", [("c100_train", 96), ("c10_train", 32)], rng, key_manifest=["c100_train/manifest", "c10_train/manifest"])
    acc = evaluate("c100_test", rng, manifest="c100_test/manifest")
    k = checkpoint("B")
    hist.append(dict(stage="B", epoch=e, loss=loss, val_acc=acc, tick=REC.tick)); print(hist[-1], flush=True)
    if e == min(1, EP - 1):
        REC.note("rollback test: restore stage-A epoch-2 checkpoint and re-evaluate on CIFAR-10 test")
        cur = {"model": {k_: v.clone() for k_, v in model.state_dict().items()}}
        restore(f"ckpt_A{min(2, ck_n['A'])}")
        acc10 = evaluate("c10_test", rng, nclasses_mask=10, manifest="c10_test/manifest")
        hist.append(dict(stage="B-rollback", c10_acc=acc10, tick=REC.tick)); print(hist[-1], flush=True)
        model.load_state_dict(cur["model"])
# ---------------- stage C
REC.note("stage C: OOD evaluation and linear fine-tune on FashionMNIST")
acc0 = evaluate("fm_test", rng, nclasses_mask=10, manifest="fm_test/manifest")
hist.append(dict(stage="C-zero-shot", val_acc=acc0, tick=REC.tick)); print(hist[-1], flush=True)
loss = train_epoch("C", [("fm_train", BATCH)], rng, nclasses_mask=10, key_manifest=["fm_train/manifest"])
acc = evaluate("fm_test", rng, nclasses_mask=10, manifest="fm_test/manifest")
checkpoint("C")
hist.append(dict(stage="C", loss=loss, val_acc=acc, tick=REC.tick)); print(hist[-1], flush=True)

st = np.array(step_times)
log = dict(T=REC.tick, units=REC.units, reads=REC.reads, notes=REC.notes, history=hist,
           host=dict(train_step_p50_s=float(np.percentile(st, 50)), train_step_mean_s=float(st.mean()),
                     shard_load_p50_ms=float(np.percentile(REC.load_times, 50) * 1e3),
                     shard_load_p95_ms=float(np.percentile(REC.load_times, 95) * 1e3), n_train_steps=len(st),
                     torch=torch.__version__, threads=torch.get_num_threads()))
name = "ml_pipeline_log_fast.json" if FAST else f"ml_pipeline_log_s{SEED}.json"
json.dump(log, open(os.path.join(OUT, name), "w"))
print("T", REC.tick, "units", len(REC.units), "reads", len(REC.reads), "step p50 %.3fs" % log["host"]["train_step_p50_s"])
