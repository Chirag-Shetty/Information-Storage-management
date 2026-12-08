"""Live dashboard server: steps the real simulator + policies epoch by epoch and serves JSON state.

Nothing in the displayed decisions is scripted: placements come from ContextAwarePolicy (XGBoost + Q-table);
baselines run on exactly the same trace in lock-step.
"""
import os, sys, threading, time
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g13.config import CLASSES, GB, MB, TIER_NAMES, SimConfig, PolicyConfig, COLD
from g13.content import profile_payload, synth_payload
from g13.metrics import summarize
from g13.models import WorkloadModels
from g13.policies import *
from g13.rl import QAgent
from g13.runner import LockstepRunner
from g13.workload import demo_scenario, random_scenario

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "static"))
MODELS = WorkloadModels.load(os.path.join(ROOT, "models", "models.pkl"))
AGENT = QAgent.load(os.path.join(ROOT, "models", "agent_full_s0.npz"))
OURS = "Ours"


class Live:
    def __init__(self):
        self.lock = threading.RLock()
        self.speed = 1.0            # epochs per second
        self.playing = False
        self.scenario, self.seed, self.hot_frac = "demo", 0, 0.20
        self.reset()
        threading.Thread(target=self._loop, daemon=True).start()

    def reset(self):
        with self.lock:
            tr = demo_scenario(self.seed) if self.scenario == "demo" else random_scenario(self.seed)
            cfg = SimConfig(hot_frac=self.hot_frac)
            pols = [ContextAwarePolicy(MODELS, AGENT, PolicyConfig(), name=OURS), CachePolicy("lru"), CachePolicy("lfu"),
                    CachePolicy("fifo"), StaticFirstFit(), StaticTypeRule(), FreqTiering(), Oracle()]
            self.runner = LockstepRunner(tr, pols, cfg, MODELS, record_placement=True)
            self.trace = tr
            self.profiles = {}
            for name, d in tr.datasets.items():
                self.profiles[name] = profile_payload(synth_payload(d.kind, tr.seed))
            self.playing = False

    def _loop(self):
        while True:
            time.sleep(0.05)
            if not self.playing:
                continue
            t = time.time()
            with self.lock:
                if self.runner.done:
                    self.playing = False
                    continue
                self.runner.step_epoch()
            time.sleep(max(0.0, 1.0 / self.speed - (time.time() - t)))

    # ------------------------------------------------------------------
    def state(self):
        with self.lock:
            R, tr = self.runner, self.trace
            ours = R.runs[0]
            e = len(R.snapshots)           # completed epochs
            snap = R.snapshots[-1] if R.snapshots else None
            probs = MODELS.class_probs(snap) if snap is not None else None
            sim = ours.sim
            arrived = {u.dataset for u in tr.units if u.created_tick < R.tick}
            ds = []
            for name, spec in tr.datasets.items():
                if name not in arrived:
                    continue
                uids = [u.uid for u in tr.units if u.dataset == name and u.created_tick < R.tick]
                tiers = [0, 0, 0]
                for u in uids:
                    tiers[sim.tier_of[u]] += tr.units[u].size / MB
                row = {"name": name, "n_units": len(uids), "size_mb": sum(tr.units[u].size for u in uids) / MB,
                       "tier_mb": tiers, "profile": self.profiles[name], "rate": 0, "trend": 1, "inferred": None,
                       "probs": None, "truth": None}
                if snap is not None and name in snap.ds_names:
                    i = snap.ds_names.index(name)
                    p = probs[i]
                    row.update(rate=float(snap.ds_X[i][0]), trend=float(snap.ds_X[i][2]),
                               inferred=CLASSES[int(p.argmax())], conf=float(p.max()), probs=[float(x) for x in p])
                    lab = tr.labels[name][e - 1] if e - 1 < len(tr.labels[name]) else -1
                    row["truth"] = CLASSES[lab] if lab >= 0 else None
                ds.append(row)
            units = []
            for u in tr.units:
                if u.created_tick >= R.tick:
                    continue
                inf = ours.policy.info.get(u.uid)
                units.append({"uid": u.uid, "ds": u.dataset, "idx": u.idx, "size_mb": u.size / MB,
                              "tier": sim.tier_of[u.uid], "pr": inf["pr"] if inf else None})
            series = {}
            for r in R.runs:
                series[r.name] = {k: [row[k] for row in r.epoch_rows] for k in
                                  ("throughput", "load_ms", "idle_frac", "migrated_GB_cum", "hot_hit_cum", "n_mig_cum")}
                series[r.name]["util_hot"] = [row["util"][0] for row in r.epoch_rows]
                series[r.name]["util_warm"] = [row["util"][1] for row in r.epoch_rows]
            ev = [{"epoch": ep, "policy": p, **{k: v for k, v in x.items()}} for ep, p, x in R.events if p == OURS][-250:]
            # cold->hot->cold round trips of the same unit (ours)
            trips = []
            hist = ours.placement_hist
            for u in range(len(tr.units)):
                seq = [h.get(u) for h in hist if u in h]
                tiers_seen = [t for i, t in enumerate(seq) if i == 0 or t != seq[i - 1]]
                for i in range(len(tiers_seen) - 2):
                    if tiers_seen[i] == COLD and tiers_seen[i + 1] == 0 and tiers_seen[i + 2] == COLD:
                        trips.append({"uid": u, "ds": tr.units[u].dataset, "idx": tr.units[u].idx, "path": [TIER_NAMES[t] for t in tiers_seen]})
                        break
            summ = []
            for r in R.runs:
                if len(r.step_time) >= 25:
                    s = summarize(r)
                    summ.append({k: s[k] for k in ("policy", "train_time_s", "throughput_samples_s", "load_lat_mean_ms",
                                 "load_lat_p95_ms", "gpu_idle_frac", "hot_hit_rate", "migrated_GB", "n_migrations", "oscillations",
                                 "decision_acc_all")})
            tiers = [{"name": t.name, "capacity_gb": (t.capacity / GB if t.name != "COLD" else None)} for t in R.tiers]
            return {"epoch": e, "n_epochs": tr.n_epochs, "tick": R.tick, "T": tr.T, "playing": self.playing,
                    "done": R.done, "speed": self.speed, "scenario": self.scenario, "seed": self.seed,
                    "hot_frac": self.hot_frac, "tiers": tiers, "used_gb": [u / GB for u in sim.used],
                    "datasets": ds, "units": units, "series": series, "events": ev, "round_trips": trips,
                    "summary": summ, "notes": [n for n in tr.annotations if n[0] < R.tick],
                    "ours_name": OURS, "classes": list(CLASSES)}

    def unit(self, uid):
        with self.lock:
            inf = self.runner.runs[0].policy.info.get(uid)
            u = self.trace.units[uid]
            if not inf:
                return {"uid": uid, "dataset": u.dataset, "idx": u.idx, "info": None}
            return {"uid": uid, "dataset": u.dataset, "idx": u.idx, "size_mb": u.size / MB, "info": inf,
                    "class": CLASSES[inf["cls"]] if inf["cls"] < len(CLASSES) else "unknown",
                    "tiers": TIER_NAMES}


LIVE = Live()


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/state")
def api_state():
    return jsonify(LIVE.state())


@app.route("/api/unit/<int:uid>")
def api_unit(uid):
    return jsonify(LIVE.unit(uid))


@app.route("/api/results")
def api_results():
    """Pre-computed experiment results (measured simulation outputs) for the Results page."""
    import json as _j
    import pandas as pd
    T = os.path.join(ROOT, "results", "tables")
    out = {}
    try:
        for tag in ("E1", "E2"):
            d = pd.read_csv(os.path.join(T, f"{tag}_raw.csv"))
            cols = ["train_time_s", "load_lat_mean_ms", "gpu_idle_frac", "hot_hit_rate", "migrated_GB", "oscillations"]
            g = d.groupby("policy")[cols]
            m, sd = g.mean(), g.std()
            out[tag] = {"n": int(d.seed.nunique()), "rows": [{"policy": p, **{c: [float(m.loc[p, c]), float(sd.loc[p, c])] for c in cols}} for p in m.index]}
            pr = pd.read_csv(os.path.join(T, f"{tag}_paired.csv"))
            pr = pr[pr.metric == "train_time_s"]
            out[tag]["paired"] = pr.to_dict("records")
        out["models"] = _j.load(open(os.path.join(T, "model_eval.json")))
        s = pd.read_csv(os.path.join(T, "E3_sensitivity_raw.csv"))
        pv = s.groupby(["param", "value", "policy"]).train_time_s.mean().unstack().round(1)
        out["sens"] = [{"param": a, "value": float(b), **{k: float(v) for k, v in r.items()}} for (a, b), r in pv.iterrows()]
    except Exception as e:
        out["error"] = str(e)
    return jsonify(out)


@app.route("/api/control", methods=["POST"])
def api_control():
    j = request.get_json(force=True)
    a = j.get("action")
    with LIVE.lock:
        if a == "play":
            LIVE.playing = True
        elif a == "pause":
            LIVE.playing = False
        elif a == "step":
            if not LIVE.runner.done:
                LIVE.runner.step_epoch()
        elif a == "speed":
            LIVE.speed = float(np.clip(j["value"], 0.2, 30))
        elif a == "reset":
            LIVE.scenario = j.get("scenario", LIVE.scenario)
            LIVE.seed = int(j.get("seed", LIVE.seed))
            LIVE.hot_frac = float(j.get("hot_frac", LIVE.hot_frac))
            LIVE.reset()
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    print(f"G13 dashboard on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, threaded=True)
