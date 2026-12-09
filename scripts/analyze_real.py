"""Aggregate E4 (real traces) and E5b (generator shift): tables + pooled moving-block-bootstrap comparisons.

'Ours' = mean over the independently adapted RL agents (seeds 0..2; shift: 1 agent); 'Ours-zeroshot' = unadapted.
"""
import glob, os, pickle, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs("results/tables", exist_ok=True)
rng = np.random.default_rng(0)
COLS = ["train_time_s", "load_lat_mean_ms", "load_lat_p95_ms", "migrated_GB", "hot_hit_rate", "gpu_idle_frac"]
ADAPT = re.compile(r"^Ours(-adapted-s\d)?$")
out_md, paired_rows, table_rows = [], [], []


def groups_for(src):
    raw = pd.read_csv(f"results/real/E4_{src}_raw.csv")
    ep = pickle.load(open(f"results/real/E4_{src}_epochs.pkl", "rb"))
    if src == "mlpipe":
        raw["group"] = raw.trace.str.extract(r"_(cpu|accel|x49accel)$")[0].map({"cpu": "mlpipe-cpu(0.088s)", "accel": "mlpipe-accel(0.01s)", "x49accel": "mlpipe-x49-accel(0.01s)"})
    else:
        raw["group"] = src
    return raw, ep


def block_boot(d, B=3000, blk=4):
    nb = max(1, len(d) // blk)
    bs = []
    for _ in range(B):
        idx = rng.integers(0, nb, nb)
        bs.append(np.concatenate([d[i * blk:(i + 1) * blk] for i in idx]).mean())
    return np.percentile(bs, [2.5, 97.5])


for src in ("vscsi", "twitter", "mlpipe", "shift"):
    if not os.path.exists(f"results/real/E4_{src}_raw.csv"):
        continue
    raw, ep = groups_for(src)
    for grp, sub in raw.groupby("group"):
        traces = sorted(sub.trace.unique())
        # aggregate: Ours := mean over adapted agents, per trace
        rows = []
        for tr in traces:
            s = sub[sub.trace == tr]
            ours = s[s.policy.str.match(ADAPT)][COLS].mean()
            rows.append({"trace": tr, "policy": "Ours", **ours.to_dict()})
            for _, r in s[~s.policy.str.match(ADAPT)].iterrows():
                rows.append({"trace": tr, "policy": r.policy, **{c: r[c] for c in COLS}})
        agg = pd.DataFrame(rows)
        tab = agg.groupby("policy")[COLS].mean()
        tab["rank_time"] = tab.train_time_s.rank()
        wins = agg.pivot(index="trace", columns="policy", values="train_time_s")
        tab["wins_vs_Ours(traces)"] = [int((wins[p] < wins["Ours"]).sum()) if p != "Ours" else np.nan for p in tab.index]
        tab = tab.sort_values("train_time_s")
        tab.insert(0, "n_traces", len(traces)); tab.insert(0, "group", grp)
        table_rows.append(tab.reset_index())
        # pooled block bootstrap on per-epoch time differences
        for pol in tab.index:
            if pol == "Ours":
                continue
            diffs = []
            for tr in traces:
                keys = [k for k in ep if k[0] == tr]
                ours_ep = np.mean([ep[(tr, k[1])] for k in keys if ADAPT.match(k[1])], axis=0)
                if (tr, pol) in ep:
                    diffs.append(ep[(tr, pol)] - ours_ep)
            if not diffs:
                continue
            d = np.concatenate(diffs)
            lo, hi = block_boot(d)
            paired_rows.append({"group": grp, "baseline": pol, "mean_diff_s_per_epoch(baseline-Ours)": d.mean(), "ci95_lo": lo,
                                "ci95_hi": hi, "share_epochs_ours_faster": float((d > 0).mean()),
                                "rel_job_time_%": 100 * d.sum() / sum(np.sum(ep[(tr, pol)]) for tr in traces)})

T = pd.concat(table_rows, ignore_index=True)
T.round(3).to_csv("results/tables/E4_summary.csv", index=False)
P = pd.DataFrame(paired_rows)
P.round(3).to_csv("results/tables/E4_paired.csv", index=False)
with open("results/tables/E4_summary.md", "w") as f:
    for g, t in T.groupby("group", sort=False):
        f.write(f"### {g}\n\n" + t.drop(columns="group").round(2).to_markdown(index=False) + "\n\n")
print(T.round(1).to_string())
print(P.round(2).to_string())
