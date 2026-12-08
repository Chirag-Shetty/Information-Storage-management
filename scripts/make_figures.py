"""Generate figures + auxiliary tables from results/ (measured simulation outputs only)."""
import json, os, pickle, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g13.config import CLASSES, TIER_NAMES, COLD, HOT, WARM

os.makedirs("results/figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
TC = ["#e4572e", "#f0a202", "#3a86c8"]
ORDER = ["Ours", "Static", "Static-TypeRule", "LRU", "LFU", "FIFO", "FreqTier", "Oracle"]
COL = {"Ours": "#1b9e4b", "Static": "#718096", "Static-TypeRule": "#2b9ea0", "LRU": "#8e63ce", "LFU": "#d6609a",
       "FIFO": "#a0a0a0", "FreqTier": "#c9a400", "Oracle": "#222222"}

# ---------- E1 bars
E1 = pd.read_csv("results/tables/E1_raw.csv")
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
for a, (m, t) in zip(ax, [("train_time_s", "Overall training time (s)"), ("load_lat_mean_ms", "Mean data-loading latency (ms)"),
                          ("gpu_idle_frac", "GPU idle fraction"), ("migrated_GB", "Migration volume (GB, log)"),
                          ("hot_hit_rate", "HOT hit rate")]):
    g = E1[E1.policy.isin(ORDER)].groupby("policy")[m]
    mu, sd = g.mean().reindex(ORDER), g.std().reindex(ORDER)
    a.bar(range(len(ORDER)), mu, yerr=sd, color=[COL[p] for p in ORDER], capsize=2)
    a.set_xticks(range(len(ORDER))); a.set_xticklabels(ORDER, rotation=60, ha="right"); a.set_title(t, fontsize=9)
    if m == "migrated_GB":
        a.set_yscale("symlog")
fig.suptitle(f"Held-out random heterogeneous scenarios (n={E1.trace.nunique()}, mean ± std)", y=1.02)
fig.tight_layout(); fig.savefig("results/figures/fig_E1_comparison.png", bbox_inches="tight"); plt.close(fig)

# ---------- ablation
ab = ["Ours", "Ours-no_classifier", "Ours-no_predictor", "Ours-no_hysteresis", "Ours-seed1", "Ours-seed2"]
ab = [p for p in ab if p in set(E1.policy)]
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for a, (m, t) in zip(ax, [("train_time_s", "Training time (s)"), ("migrated_GB", "Migration volume (GB)"), ("oscillations", "Oscillations")]):
    g = E1[E1.policy.isin(ab)].groupby("policy")[m]
    a.bar(range(len(ab)), g.mean().reindex(ab), yerr=g.std().reindex(ab), capsize=2,
          color=["#1b9e4b"] + ["#9ad0a8"] * (len(ab) - 1))
    a.set_xticks(range(len(ab))); a.set_xticklabels(ab, rotation=45, ha="right"); a.set_title(t)
fig.tight_layout(); fig.savefig("results/figures/fig_ablation.png", bbox_inches="tight"); plt.close(fig)

# ---------- demo run
D = pickle.load(open("results/logs/demo_run.pkl", "rb"))
tr = D["trace"]; E = tr.n_epochs
names = ["Ours", "LRU", "LFU", "FIFO", "Static", "FreqTier", "Oracle"]
fig, ax = plt.subplots(2, 3, figsize=(14, 6.5))
for p in names:
    rows = D["rows"][p]
    kw = dict(color=COL[p], lw=2.4 if p == "Ours" else 1.0, ls="--" if p == "Oracle" else "-", label=p)
    ax[0, 0].plot([r["throughput"] for r in rows], **kw)
    ax[0, 1].plot([r["load_ms"] for r in rows], **kw)
    ax[0, 2].plot([r["migrated_GB_cum"] for r in rows], **kw)
    ax[1, 0].plot([r["idle_frac"] for r in rows], **kw)
ax[0, 0].set_title("Training throughput (samples/s)"); ax[0, 1].set_title("Mean data-loading latency (ms)")
ax[0, 2].set_title("Cumulative migration volume (GB)"); ax[1, 0].set_title("GPU idle fraction"); ax[0, 0].legend(fontsize=7)
ours = D["rows"]["Ours"]
ax[1, 1].plot([r["util"][0] * 100 for r in ours], color=TC[0], label="HOT"); ax[1, 1].plot([r["util"][1] * 100 for r in ours], color=TC[1], label="WARM")
ax[1, 1].set_title("Ours: tier capacity utilisation (%)"); ax[1, 1].legend()
for t, txt in tr.annotations:
    for a in (ax[0, 0], ax[1, 1]):
        a.axvline(t / tr.epoch_ticks, color="#bbb", lw=0.6, ls=":")
ax[1, 2].axis("off")
ax[1, 2].text(0, 1, "Dotted verticals: workload-script events\n(500: train→validation, 700: new dataset,\n1000: audio surprise, 1100: ckpt rollback,\n1250: validation→train)", va="top", fontsize=8)
for a in ax.flat[:5]:
    a.set_xlabel("epoch (25 steps)")
fig.tight_layout(); fig.savefig("results/figures/fig_demo_timeseries.png", bbox_inches="tight"); plt.close(fig)

# ---------- placement heat-map per policy (ours + 2 baselines)
def heat(policy, ax):
    hist = D["placement"][policy]
    U = len(tr.units)
    M = np.full((U, E), np.nan)
    for e, h in enumerate(hist):
        for u, t in h.items():
            M[u, e] = t
    order = sorted(range(U), key=lambda u: (tr.units[u].dataset, tr.units[u].idx))
    ax.imshow(M[order], aspect="auto", interpolation="nearest", cmap=ListedColormap(TC), vmin=-.5, vmax=2.5)
    ds = [tr.units[u].dataset for u in order]
    ticks = [i for i in range(U) if i == 0 or ds[i] != ds[i - 1]]
    ax.set_yticks([t + 0.0 for t in ticks]); ax.set_yticklabels([ds[t] for t in ticks], fontsize=6)
    ax.set_title(policy); ax.set_xlabel("epoch")
fig, ax = plt.subplots(1, 3, figsize=(16, 6.5))
for a, p in zip(ax, ["Ours", "LRU", "FreqTier"]):
    heat(p, a)
fig.suptitle("Unit placement over time (red=HOT, amber=WARM, blue=COLD; white=not yet ingested)")
fig.tight_layout(); fig.savefig("results/figures/fig_demo_placement_heatmap.png", bbox_inches="tight"); plt.close(fig)

# ---------- same-unit trajectories (COLD -> HOT -> COLD)
hist = D["placement"]["Ours"]
reads_ep = {}
for t, rl in enumerate(tr.reads):
    for u in rl:
        reads_ep[(u, t // tr.epoch_ticks)] = reads_ep.get((u, t // tr.epoch_ticks), 0) + 1
trips = []
for u in range(len(tr.units)):
    seq = [h[u] for h in hist if u in h]
    comp = [t for i, t in enumerate(seq) if i == 0 or t != seq[i - 1]]
    if any(comp[i:i + 3] == [COLD, HOT, COLD] for i in range(len(comp) - 2)):
        trips.append(u)
json.dump({"n_units_cold_hot_cold": len(trips), "units": [f"{tr.units[u].dataset}[{tr.units[u].idx}]" for u in trips]},
          open("results/tables/demo_round_trips.json", "w"), indent=1)
pick = trips[:4]
if pick:
    fig, ax = plt.subplots(len(pick), 1, figsize=(9, 1.9 * len(pick)), sharex=True)
    ax = np.atleast_1d(ax)
    for a, u in zip(ax, pick):
        seq = [h.get(u, np.nan) for h in hist]
        a.step(range(E), seq, where="mid", color="k"); a.set_yticks([0, 1, 2]); a.set_yticklabels(TIER_NAMES); a.invert_yaxis()
        a2 = a.twinx(); a2.bar(range(E), [reads_ep.get((u, e), 0) for e in range(E)], color="#bbb", alpha=.7)
        a2.set_ylabel("reads", fontsize=7); a.set_title(f"{tr.units[u].dataset}[{tr.units[u].idx}]", fontsize=8, loc="left")
    ax[-1].set_xlabel("epoch")
    fig.suptitle("Same unit, COLD → HOT → COLD as its workload changes (grey = actual reads/epoch)")
    fig.tight_layout(); fig.savefig("results/figures/fig_demo_unit_trajectories.png", bbox_inches="tight"); plt.close(fig)

# ---------- same type, different placement (time-in-tier by dataset)
rows = []
for d, spec in tr.datasets.items():
    us = [u.uid for u in tr.units if u.dataset == d]
    tot = np.zeros(3)
    for h in hist:
        for u in us:
            if u in h:
                tot[h[u]] += tr.units[u].size
    tot = tot / tot.sum() * 100
    rows.append({"dataset": d, "type": spec.kind, "%bytes-epochs HOT": tot[0], "WARM": tot[1], "COLD": tot[2]})
T = pd.DataFrame(rows).sort_values("type")
T.round(1).to_csv("results/tables/demo_type_vs_placement.csv", index=False)
open("results/tables/demo_type_vs_placement.md", "w").write(T.round(1).to_markdown(index=False))

# ---------- model quality
ev = json.load(open("results/tables/model_eval.json"))
cm = np.array(ev["confusion_matrix"], float); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        ax[0].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if cmn[i, j] > .5 else "k")
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(CLASSES, rotation=45); ax[0].set_yticks(range(6)); ax[0].set_yticklabels(CLASSES)
ax[0].set_title(f"XGBoost behaviour classifier (held-out)\nacc={ev['classifier_accuracy']:.3f}, macro-F1={ev['classifier_macro_f1']:.3f}")
ax[0].set_xlabel("predicted"); ax[0].set_ylabel("generator label")
pr = ev["predictor"]; ks = ["xgb", "xgb_no_class_probs", "ewma", "last_epoch", "zero"]
ax[1].bar(range(len(ks)), [pr[k]["mae"] for k in ks], color=["#1b9e4b", "#9ad0a8", "#888", "#aaa", "#ccc"])
ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(ks, rotation=30); ax[1].set_title("Next-epoch read-count prediction, MAE (held-out)")
fig.tight_layout(); fig.savefig("results/figures/fig_model_quality.png", bbox_inches="tight"); plt.close(fig)

# ---------- RL learning curve
try:
    h = json.load(open("results/logs/train_log.json"))["rl_history"]
    x = pd.DataFrame(h); fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(x.train_time.rolling(25).mean()); ax.set_xlabel("training episode"); ax.set_ylabel("episode training time (s), 25-ep mean")
    ax.set_title("RL training curve (random training scenarios)"); fig.tight_layout()
    fig.savefig("results/figures/fig_rl_curve.png"); plt.close(fig)
except Exception as e:
    print("rl curve skipped", e)

# ---------- sensitivity
S = pd.read_csv("results/tables/E3_sensitivity_raw.csv")
params = S.param.unique()
fig, ax = plt.subplots(1, len(params), figsize=(4 * len(params), 3.2))
for a, p in zip(np.atleast_1d(ax), params):
    d = S[S.param == p].groupby(["value", "policy"]).train_time_s.mean().unstack()
    for pol in [c for c in ORDER if c in d.columns]:
        a.plot(d.index, d[pol], marker="o", color=COL[pol], lw=2.4 if pol == "Ours" else 1, label=pol)
    a.set_title(p); a.set_xlabel(p); a.set_ylabel("training time (s)")
np.atleast_1d(ax)[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig("results/figures/fig_sensitivity.png", bbox_inches="tight"); plt.close(fig)
print("figures written:", os.listdir("results/figures"))
