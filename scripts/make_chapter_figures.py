"""Figures for the book chapter (print-friendly: greyscale-distinguishable markers, 300 dpi)."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = "results/figures/chapter"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
C = {"Ours": "#1b7f4c", "PredGreedy": "#2a6fb0", "FreqTier-Gated": "#6aa6d8", "Static-TypeRule": "#c58a1a", "Static": "#8a8f98",
     "LRU": "#8e63ce", "LFU": "#c4558f", "FIFO": "#b7799b", "FreqTier": "#d9822b", "Oracle": "#333333",
     "Ours-zeroshot": "#9bd2b1"}
ORDER = ["Ours", "PredGreedy", "FreqTier-Gated", "Static-TypeRule", "Static", "FreqTier", "LRU", "LFU", "FIFO", "Oracle"]


def boot_ci(x, B=4000, seed=0):
    r = np.random.default_rng(seed)
    b = [r.choice(x, len(x)).mean() for _ in range(B)]
    return np.percentile(b, [2.5, 97.5])


# ------------------------------------------------------------------ Fig 1 architecture
def fig_arch():
    fig, ax = plt.subplots(figsize=(7.2, 4.0)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 60)

    def box(x, y, w, h, t, fc="#eef3f8", ec="#35506b"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6)

    def arr(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#35506b", lw=1))
    G, Y = ("#e8f5ee", "#1b7f4c"), ("#fff6e5", "#c58a1a")
    box(1, 42, 17, 13, "Access log\n(tick, unit),\ncreations, sizes")
    box(23, 42, 24, 13, "Online feature extractor\n18 dataset + 14 unit\nfeatures (causal)")
    box(53, 49, 21, 9, "XGBoost classifier\n6 behaviour classes", *G)
    box(53, 36, 21, 9, "XGBoost predictor\nnext-epoch reads", *G)
    box(79, 38, 20, 15, "Economic state:\ndensity (s/GB/epoch),\ntrend, class, size,\nHOT pressure", *Y)
    box(4, 19, 28, 11, "Tabular Q-learning\nreward = -(read time +\nmigration stall + rent)", *G)
    box(37, 19, 27, 11, "Hysteresis (dwell, margin)\n+ capacity arbitration\n(value-density eviction)", *Y)
    box(70, 19, 29, 11, "Migrations +\nexplained decision log")
    box(14, 2, 72, 9, "Tiers: HOT (NVMe-class)   WARM (SATA-SSD-class)   COLD (HDD / object-class)", "#f3f3f3", "#555")
    arr(18.5, 48.5, 22.5, 48.5); arr(47.5, 51, 52.5, 53); arr(47.5, 46, 52.5, 41)
    arr(74.5, 53.5, 78.5, 49); arr(74.5, 40.5, 78.5, 43)
    arr(88, 37.5, 22, 30.5); arr(32.5, 24.5, 36.5, 24.5); arr(64.5, 24.5, 69.5, 24.5); arr(84, 18.5, 70, 11.5)
    fig.savefig(f"{OUT}/fig1_architecture.png", bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ Fig 2/3 E1
def fig_e1():
    d = pd.read_csv("results/tables/E1_raw.csv")
    pols = [p for p in ORDER if p in set(d.policy) or p == "Ours"]
    d.loc[d.policy == "Ours-avg", "policy"] = "Ours*"
    d = d[d.policy != "Ours"].replace({"Ours*": "Ours"})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
    m = [d[d.policy == p].train_time_s.mean() for p in pols]
    ci = [boot_ci(d[d.policy == p].train_time_s.values) for p in pols]
    y = np.arange(len(pols))[::-1]
    ax[0].barh(y, m, color=[C[p] for p in pols], xerr=[[a - c[0] for a, c in zip(m, ci)], [c[1] - a for a, c in zip(m, ci)]],
               error_kw=dict(lw=0.8, capsize=2))
    ax[0].set_yticks(y); ax[0].set_yticklabels(pols); ax[0].set_xlabel("Job time, s (mean, 95% CI; 30 held-out scenarios)")
    for yy, v, c in zip(y, m, ci):
        ax[0].text(c[1] + 5, yy, f"{v:.0f}", va="center", fontsize=7)
    for p in pols:
        s = d[d.policy == p]
        ax[1].scatter(s.migrated_GB.mean(), s.train_time_s.mean(), s=55, color=C[p], marker="o" if p == "Ours" else "s", ec="k", lw=0.5, zorder=3)
        off = {"PredGreedy": (-12, -11), "Ours": (6, -10), "FreqTier": (-30, 5), "Oracle": (5, 4), "FreqTier-Gated": (5, 5)}.get(p, (4, 3))
        ax[1].annotate(p, (s.migrated_GB.mean(), s.train_time_s.mean()), xytext=off, textcoords="offset points", fontsize=7)
    ax[1].set_xscale("symlog", linthresh=5); ax[1].set_xlim(-0.5, 800); ax[1].set_xlabel("Data migrated, GB (log scale)"); ax[1].set_ylabel("Job time, s")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_e1_comparison.png"); plt.close(fig)


# ------------------------------------------------------------------ Fig 4 ablation
def fig_ablation():
    out = []
    for tag, f in (("E1: 30 held-out scenarios", "E1_raw"), ("E2: scripted demo, 10 seeds", "E2_raw")):
        d = pd.read_csv(f"results/tables/{f}.csv")
        piv = d.pivot_table(index="seed", columns="policy", values="train_time_s")
        ref = piv["Ours-avg"]
        rows = []
        for lab, col in (("no classifier", "Ours-no_classifier-avg"), ("no predictor", "Ours-no_predictor-avg"),
                         ("no hysteresis", "Ours-no_hysteresis-avg")):
            rel = 100 * (piv[col] - ref) / ref
            lo, hi = boot_ci(rel.values)
            rows.append((lab, rel.mean(), lo, hi))
        out.append((tag, rows))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    for a, (tag, rows) in zip(ax, out):
        y = np.arange(len(rows))[::-1]
        a.barh(y, [r[1] for r in rows], color="#6aa6d8", xerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]],
               error_kw=dict(lw=0.8, capsize=2))
        a.axvline(0, color="k", lw=0.7); a.set_yticks(y); a.set_yticklabels([r[0] for r in rows]); a.set_title(tag, fontsize=8)
        a.set_xlabel("Job-time increase vs full system, %")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_ablation.png"); plt.close(fig)


# ------------------------------------------------------------------ Fig 5 sensitivity
def fig_sens():
    s = pd.read_csv("results/tables/E3_sensitivity.csv")
    pols = ["Ours", "Static-TypeRule", "PredGreedy", "FreqTier-Gated", "FreqTier", "LRU"]
    params = [("hot_frac", "HOT capacity (fraction of data)", 1), ("compute_time", "Compute time per step, s", 1),
              ("migration_interference", "Migration interference", 1), ("cold_read_bw", "COLD read bandwidth, MB/s", 1 / 1048576)]
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.5), sharey=False)
    for a, (p, lab, k) in zip(ax, params):
        sub = s[s.param == p]
        for pol in pols:
            t = sub[sub.policy == pol].sort_values("value")
            a.plot(t.value * k, t.train_time_s, marker="o" if pol == "Ours" else "s", ms=3.5, lw=2 if pol == "Ours" else 1,
                   color=C[pol], label=pol)
        a.set_xlabel(lab, fontsize=7.5)
        if p in ("migration_interference", "hot_frac"):
            a.set_yscale("log")
    ax[0].set_ylabel("Job time, s")
    ax[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_sensitivity.png"); plt.close(fig)


# ------------------------------------------------------------------ Fig 6 shift
def fig_shift():
    q = json.load(open("results/tables/E5_model_quality.json"))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    k = ["in_distribution", "shifted_generator"]; lab = ["Generator A\n(held-out\nseeds)", "Generator B\n(unseen\nmechanisms)"]
    cols = ["#1b7f4c", "#c58a1a"]
    v = [q[x]["classifier_accuracy"] for x in k]; mj = [q[x]["majority_baseline_accuracy"] for x in k]
    ax[0].bar([0, 1], v, color=cols); ax[0].plot([-.4, .4], [mj[0]] * 2, "k--", lw=.8); ax[0].plot([.6, 1.4], [mj[1]] * 2, "k--", lw=.8)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(lab, fontsize=7); ax[0].set_title("Classifier accuracy\n(dashed: majority class)", fontsize=8)
    for i, x in enumerate(v):
        ax[0].text(i, x + .01, f"{x:.2f}", ha="center", fontsize=7)
    for a, key, ttl in ((ax[1], "mae", "Predictor MAE (lower better)"), (ax[2], "auc_active", "AUC: read next epoch? (higher better)")):
        names = [("xgb", "XGBoost"), ("ewma", "EWMA"), ("last_epoch", "Last epoch")]
        w = .35
        for j, (kk, c) in enumerate(zip(k, cols)):
            vals = [q[kk]["predictor"][n][key] for n, _ in names]
            a.bar(np.arange(3) + (j - .5) * w, vals, w, color=c, label=lab[j].replace("\n", " "))
        a.set_xticks(range(3)); a.set_xticklabels([n for _, n in names], fontsize=7); a.set_title(ttl, fontsize=8)
        if key == "auc_active":
            a.set_ylim(.6, 1)
    ax[1].set_ylim(0, 0.8); ax[1].legend(fontsize=6, frameon=False, loc="upper right", ncol=1)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_shift_models.png"); plt.close(fig)


# ------------------------------------------------------------------ Fig 7 real traces
def fig_real():
    T = pd.read_csv("results/tables/E4_summary.csv")
    groups = [g for g in ["vscsi", "twitter", "mlpipe-cpu(0.088s)", "mlpipe-accel(0.01s)", "mlpipe-x49-accel(0.01s)"] if g in set(T.group)]
    pols = ["Ours-zeroshot", "Ours", "PredGreedy", "FreqTier-Gated", "FreqTier", "LRU", "Static", "Static-TypeRule", "Oracle"]
    fig, ax = plt.subplots(1, len(groups), figsize=(1.9 * len(groups) + 1.2, 3.2), sharey=False)
    ax = np.atleast_1d(ax)
    for a, g in zip(ax, groups):
        t = T[T.group == g].set_index("policy")
        base = t.loc["Static", "train_time_s"]
        vals = [t.loc[p, "train_time_s"] / base if p in t.index else np.nan for p in pols]
        y = np.arange(len(pols))[::-1]
        a.barh(y, np.minimum(vals, 3.0), color=[C.get(p, "#999") for p in pols])
        a.axvline(1, color="k", lw=.7, ls=":")
        a.set_yticks(y); a.set_yticklabels(pols if a is ax[0] else [], fontsize=7)
        a.set_title(g, fontsize=8); a.set_xlabel("Job time / Static", fontsize=7)
        for yy, v in zip(y, vals):
            if np.isfinite(v):
                a.text(min(v, 3.0) + .04, yy, f"{v:.2f}" + ("+" if v > 3 else ""), va="center", fontsize=6)
        a.set_xlim(0, 3.6)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_real_traces.png"); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["arch", "e1", "abl", "sens", "shift", "real"]
    for w, f in (("arch", fig_arch), ("e1", fig_e1), ("abl", fig_ablation), ("sens", fig_sens), ("shift", fig_shift), ("real", fig_real)):
        if w in which:
            try:
                f(); print("ok", w)
            except Exception as e:
                print("FAILED", w, repr(e))
