"""ACTUAL measurements on this host (kept separate from simulated results).

1. Sequential/random file read throughput + latency of the local disk (page-cache effects noted).
2. PyTorch CPU training step time on a CIFAR-10-shaped (32x32x3) synthetic batch with a small CNN.
These numbers are NOT fed into the simulator; they only sanity-check the order of magnitude of the
simulated compute_time / device parameters (see docs/METHODOLOGY.md)."""
import json, os, platform, tempfile, time
import numpy as np

out = {"host": {"platform": platform.platform(), "cpu_count": os.cpu_count()}}
d = tempfile.mkdtemp(prefix="g13_io_")
path = os.path.join(d, "blob.bin")
size = 256 * 1024 * 1024
blk = os.urandom(8 * 1024 * 1024)
t = time.perf_counter()
with open(path, "wb") as f:
    for _ in range(size // len(blk)):
        f.write(blk)
    f.flush(); os.fsync(f.fileno())
out["write_MBps_fsync"] = size / 2**20 / (time.perf_counter() - t)
t = time.perf_counter()
with open(path, "rb") as f:
    while f.read(8 * 1024 * 1024):
        pass
out["seq_read_MBps_(page-cache-warm, upper bound)"] = size / 2**20 / (time.perf_counter() - t)
rng = np.random.default_rng(0)
lat = []
with open(path, "rb", buffering=0) as f:
    for _ in range(300):
        f.seek(int(rng.integers(0, size - 4096)))
        t = time.perf_counter(); f.read(4096); lat.append(time.perf_counter() - t)
out["rand_read_4KiB_latency_ms_(warm cache)"] = {"p50": float(np.percentile(lat, 50) * 1e3), "p99": float(np.percentile(lat, 99) * 1e3)}
os.remove(path); os.rmdir(d)

try:
    import torch, torch.nn as nn
    torch.manual_seed(0); torch.set_num_threads(4)
    net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 8 * 8, 10))
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    x, y = torch.randn(128, 3, 32, 32), torch.randint(0, 10, (128,))
    for _ in range(3):
        opt.zero_grad(); nn.functional.cross_entropy(net(x), y).backward(); opt.step()
    ts = []
    for _ in range(20):
        t = time.perf_counter(); opt.zero_grad(); nn.functional.cross_entropy(net(x), y).backward(); opt.step(); ts.append(time.perf_counter() - t)
    out["torch_cpu_train_step_s_batch128_cifar_shaped_synthetic"] = {"p50": float(np.median(ts)), "mean": float(np.mean(ts))}
    out["torch"] = torch.__version__
except Exception as e:
    out["torch_error"] = str(e)
os.makedirs("results/tables", exist_ok=True)
json.dump(out, open("results/tables/host_measurements.json", "w"), indent=1)
print(json.dumps(out, indent=1))
