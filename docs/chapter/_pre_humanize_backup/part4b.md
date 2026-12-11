## 6.4 Distribution shift: a structurally different generator (E5)

Everything so far evaluates on scenarios produced by the same generator that produced the training data. Generator B was written afterwards and shares none of its access mechanisms (Section 5.2). Two questions follow: do the learned components transfer, and does the policy?

*The classifier degrades sharply.* Its accuracy falls from 0.902 to 0.656 (macro-F1 from 0.888 to 0.635; the majority-class baseline is 0.237, so it is far from useless). Some of the loss is inherent in the evaluation: our mapping from generator B's mechanisms to the six class names is approximate (a Zipf-popular dataset is "repeated" in spirit, but the boundary with "random" is blurred), and we have no way of separating label noise from model error. We nevertheless read the drop as a real warning: a classifier trained on labels from one family of workloads should not be expected to carry its labels to another.

*The predictor transfers modestly.* On generator B, XGBoost has a mean absolute error of 0.385 reads against 0.391 for an EWMA and 0.396 for the last epoch (Table 2); its AUC for "will be read next epoch" is 0.816 against 0.776. The forecast is better than the naive ones, but the margin is thin, and on this generator it is not worth much more than a moving average.

*[Figure 5: learned-component quality on generator A (held-out seeds) and generator B (unseen mechanisms).]*

*The policy.* We evaluated every policy on the last 60% of each of 20 generator-B scenarios, in two modes (Section 5.4). Table 5 gives the job times.

**Table 5. E5b: 20 scenarios from generator B, evaluation on the last 60% of each (mean job time in s; "adapted" = warm-started on the first 40%).**

| Policy | Job time (s) | Mean load latency (ms) | Migrated (GB) |
|---|---|---|---|
| **PredGreedy, zero-shot** | **125.4** | 108 | 15.4 |
| FreqTier-Gated | 134.1 | 113 | 19.3 |
| PredGreedy, adapted | 141.7 | 122 | 19.8 |
| Static-TypeRule | 144.4 | 156 | 0 |
| Ours, zero-shot | 146.6 | 77 | 40.2 |
| Ours, adapted (one agent) | 159.0 | 82 | 47.9 |
| Static | 168.5 | 165 | 0 |
| FreqTier | 224.8 | 68 | 134.7 |
| Oracle | 232.8 | 15 | 134.9 |
| LRU / FIFO / LFU | 252.3 / 262.2 / 291.8 | 51 / 54 / 65 | 294 / 311 / 304 |

Three things follow. First, under shift the zero-shot RL policy (146.6 s) is no better than the fixed type rule (144.4 s; it wins in 8 of 20 scenarios), although it remains far ahead of LRU, FIFO, LFU, FreqTier and the oracle. Second, the forecast-plus-gate policy without RL is the most robust: 125.4 s, 13% below the type rule and 14.5% below the zero-shot RL policy (faster in 16 of 20 scenarios). Third — and this surprised us — *adaptation hurt*. Warm-starting on 600 ticks of history made the RL agent worse in 15 of 20 scenarios and the refitted predictor worse in 16. Twenty-four control epochs of a single scenario are too little data to refit a 250-tree regressor or to move a 6,804-entry Q-table without overfitting to the idiosyncrasies of that window. The refit is therefore not a free lunch: it pays when the scale shift is large (the real block and key-value traces of Section 6.5, where the zero-shot predictor is simply out of range) and it hurts when the shift is moderate and the history is short. A practical system would need a safeguard — for example, comparing the adapted and the original model on the most recent held-back epochs before switching — that we have not implemented.

## 6.5 Real traces (E4)

Section 5.2 introduced three real sources. Table 6 shows the results for the VMware and Twitter traces, averaged over their three windows; Section 6.6 reports the PyTorch trace; Figure 6 shows all real-trace results normalised to Static.

*[Figure 6: real-trace job times normalised to Static placement (bars are truncated at 3.0). Left to right: VMware vSCSI, Twitter cluster 52, recorded PyTorch job at CPU speed, at accelerator speed, and with ImageNet-scale sample sizes.]*

**Table 6. E4: real block and key-value traces (evaluation windows, mean over three windows each; job time in s).**

| Policy | VMware vSCSI | Twitter cluster 52 |
|---|---|---|
| Ours, zero-shot | 354.1 | 1,261.6 |
| **Ours, adapted (3 agents)** | **106.7** | 658.1 |
| PredGreedy, zero-shot | 230.7 | 1,746.9 |
| PredGreedy, adapted | 130.3 | 637.6 |
| FreqTier-Gated | 113.3 | **628.0** |
| FreqTier | 162.1 | 737.7 |
| Oracle | 164.6 | 722.6 |
| Static | 166.2 | 898.8 |
| Static-TypeRule (= all COLD here) | 228.3 | 1,811.7 |
| LRU | 231.1 | 11,031 |
| FIFO | 248.4 | 11,347 |
| LFU | 370.7 | 11,248 |

*Zero-shot transfer fails.* On both traces the policy trained purely on synthetic scenarios is among the worst, 3.3 times slower than the adapted one on VMware and 1.9 times on Twitter, and well behind Static. The reasons are plain: the real traces have request rates, request sizes and unit sizes that are far outside the training range, and the forecaster, which cannot extrapolate beyond the read counts it saw during training (tree ensembles predict a constant outside their range), under-predicts demand by a large factor, so the policy sees everything as cold. This is the finding that led to the economic state encoding of Section 4.4 (the first encoding was even less transferable), and to the adaptation protocol.

*After adaptation the picture is mixed.* On the VMware trace the adapted RL policy has the lowest average job time (106.7 s) but wins only one of the three windows: it is clearly fastest in the first (79 s against 90 s for LRU and 106 s for FreqTier-Gated), 3% behind Static in the second (115 s against 112 s), and 11% behind FreqTier-Gated in the third (126 s against 113 s). It is 5.8% ahead of FreqTier-Gated, but the block-bootstrap interval for that difference includes zero (−0.20 to +0.52 s per control epoch), so we treat it as a tie; it is 18% ahead of the adapted PredGreedy (CI +0.26 to +1.13 s per epoch) and roughly 35% ahead of FreqTier, the oracle and Static. The three adapted agents are not equally good: in the third window one of them needed 156 s where the other two needed 110 s and 112 s, so the single-trace result carries the same agent-to-agent variance that we saw on synthetic data. On the Twitter trace the ordering reverses. The two gated heuristics are the best (628 s for FreqTier-Gated, 638 s for PredGreedy-adapted) and the adapted RL policy is 4.8% slower than the former (block-bootstrap CI for the per-epoch difference −1.7 to −0.1 s) and 3.2% slower than the latter (a tie). Against every non-gated alternative — FreqTier, the oracle, Static, and above all LRU, LFU and FIFO — it is clearly ahead. The cache policies are catastrophic on this trace: each of them migrates 13 TB of data over the 900-tick evaluation window of a 16 GB dataset, because every request to a cold shard triggers a promotion of the whole 64 MB shard, and their job time is 17 times that of the best policy.

*What the real traces say, taken together.* (i) Recency and frequency caches, which are the default of many systems, are among the worst policies on the two traces with large units and small, scattered requests (VMware and Twitter), where promoting a whole unit on every touch is ruinous; they are, however, the *best* policies on the PyTorch trace once its samples are scaled to ImageNet size (Section 6.6), where accesses are strongly sequential and short-lived. (ii) The ranking among the policies is not stable across traces: the RL policy has the best average on the VMware trace, trails the gated heuristics by 3–5% on Twitter, and trails Static and LRU on the PyTorch trace (Section 6.6); it never wins by a margin that is large relative to its seed-to-seed spread. (iii) The simple recipe of a forecast plus an explicit migration-economics gate is never far from the best: FreqTier-Gated, which has no machine learning at all, is the fastest policy in all three Twitter windows and within 6% of the best average on the VMware trace.
