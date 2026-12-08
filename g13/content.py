"""Content profiling of incoming data.

`synth_payload` fabricates a small byte sample that looks like each data type
(real file headers + typical statistics). `profile_payload` then *infers* the
type from bytes alone (magic numbers, entropy, printable ratio, parseability),
so the system is never told the dataset category. The inferred type is used
for reporting and as a descriptive profile only; placement does not map
type -> tier (see policies.ContextAwarePolicy: type is not a decision feature).
"""
from __future__ import annotations

import io
import json
import math
import struct
import zlib

import numpy as np


def synth_payload(kind: str, seed: int = 0, n: int = 4096) -> bytes:
    rng = np.random.default_rng([seed, zlib.crc32(kind.encode())])
    if kind == "image":
        # PNG signature + IHDR + high-entropy (compressed) body
        return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + rng.bytes(n)
    if kind == "text":
        words = ["the", "model", "learns", "from", "data", "storage", "tier", "language", "and", "training", "of", "a"]
        return (" ".join(rng.choice(words, size=n // 4)) + ".\n").encode()[:n]
    if kind == "audio":
        pcm = (np.sin(np.arange(n // 2) * 0.05) * 12000 + rng.normal(0, 300, n // 2)).astype("<i2").tobytes()
        return b"RIFF" + struct.pack("<I", len(pcm) + 36) + b"WAVEfmt " + pcm
    if kind == "timeseries":
        x = np.cumsum(rng.normal(0, 1, n // 8)).astype("<f8")
        return x.tobytes()
    if kind == "tabular_json":
        if rng.random() < 0.5:
            rows = [{"id": int(i), "v": float(rng.random()), "tag": "x%d" % (i % 7)} for i in range(n // 40)]
            return json.dumps(rows).encode()
        lines = ["id,value,label"] + ["%d,%.4f,%d" % (i, rng.random(), i % 3) for i in range(n // 18)]
        return "\n".join(lines).encode()
    if kind == "checkpoint":
        return b"PK\x03\x04" + b"archive/data.pkl" + rng.standard_normal(n // 4).astype("<f4").tobytes()
    if kind == "metadata":
        return json.dumps({"epoch": 3, "lr": 0.001, "arch": "resnet", "params": 11_000_000}).encode()
    return rng.bytes(n)


def _entropy(b: bytes) -> float:
    if not b:
        return 0.0
    c = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def profile_payload(b: bytes) -> dict:
    """Return detected format + descriptive statistics from raw bytes only."""
    ent = _entropy(b)
    arr = np.frombuffer(b, dtype=np.uint8)
    printable = float(((arr >= 32) & (arr < 127) | (arr == 10) | (arr == 13) | (arr == 9)).mean()) if len(arr) else 0.0
    comp = len(zlib.compress(b, 1)) / max(1, len(b))
    det, conf = "binary/unknown", 0.3
    if b.startswith(b"\x89PNG") or b.startswith(b"\xff\xd8"):
        det, conf = "image", 0.99
    elif b.startswith(b"RIFF") and b[8:12] == b"WAVE":
        det, conf = "audio", 0.99
    elif b.startswith(b"PK\x03\x04") or b.startswith(b"\x80\x02") or b.startswith(b"\x80\x04"):
        det, conf = "checkpoint", 0.9
    elif printable > 0.95:
        txt = b.decode("utf-8", "ignore")
        try:
            obj = json.loads(txt)
            det, conf = ("metadata", 0.85) if isinstance(obj, dict) and len(txt) < 400 else ("tabular_json", 0.95)
        except Exception:
            lines = txt.splitlines()
            if len(lines) > 3 and len({l.count(",") for l in lines[:20]}) == 1 and lines[0].count(",") >= 1:
                det, conf = "tabular_json", 0.9
            else:
                det, conf = "text", 0.9
    else:
        # float64 smoothness test -> time series
        if len(b) >= 64:
            x = np.frombuffer(b[: len(b) // 8 * 8], dtype="<f8")
            if np.all(np.isfinite(x)) and np.abs(x).max() < 1e6:
                d = np.abs(np.diff(x))
                if d.size and d.mean() < 3 * (np.abs(x).std() + 1e-9):
                    det, conf = "timeseries", 0.8
    return {"detected_type": det, "confidence": conf, "entropy_bits": round(ent, 3),
            "printable_ratio": round(printable, 3), "compress_ratio": round(comp, 3)}
