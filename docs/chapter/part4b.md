## 6.4 Distribution shift: a structurally different generator (E5)

Up to this point, every evaluation used scenarios from the same generator that produced the training data. Generator B was written later and shares none of its access mechanisms (Section 5.2). That raises two questions. Do the learned components transfer, and does the policy?

*The classifier degrades sharply.* Its accuracy drops from 0.902 to 0.656, and its macro-F1 from 0.888 to 0.635. The majority-class baseline is 0.237, so it is still far from useless. Part of the drop comes from the evaluation itself. Our mapping from generator B's mechanisms to the six class names is approximate. A Zipf-popular dataset is "repeated" in spirit, for instance, but its boundary with "random" is fuzzy. We have no way to separate label noise from model error. Even so, we take the drop as a real warning: a classifier trained on labels from one family of workloads should not be expected to carry those labels over to another.

*The predictor transfers modestly.* On generator B, XGBoost has a mean absolute error of 0.385 reads, compared with 0.391 for an EWMA and 0.396 for the last epoch (Table 2). Its AUC for "will be read next epoch" is 0.816, against 0.776. The forecast beats the naive alternatives, but only narrowly, and on this generator it is worth little more than a moving average.

*[Figure 5: learned-component quality on generator A (held-out seeds) and generator B (unseen mechanisms).]*

*The policy.* We evaluated every policy on the last 60% of each of 20 generator-B scenarios, in both modes (Section 5.4). Table 5 lists the job times.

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

Three points emerge. First, under shift the zero-shot RL policy (146.6 s) is no better than the fixed type rule (144.4 s), winning in only 8 of 20 scenarios. It does, however, stay well ahead of LRU, FIFO, LFU, FreqTier and the oracle. Second, the forecast-plus-gate policy without RL is the most robust. At 125.4 s it is 13% faster than the type rule and 14.5% faster than the zero-shot RL policy, and it wins in 16 of 20 scenarios. Third, and this surprised us, *adaptation hurt*. Warm-starting on 600 ticks of history made the RL agent worse in 15 of 20 scenarios and the refitted predictor worse in 16. Twenty-four control epochs from one scenario are simply not enough data to refit a 250-tree regressor or to shift a 6,804-entry Q-table without overfitting to the quirks of that window. Refitting is therefore not free. It pays off when the scale shift is large, as in the real block and key-value traces of Section 6.5, where the zero-shot predictor is simply out of range. It hurts when the shift is moderate and the history is short. A practical system would need a safeguard, such as comparing the adapted and original models on the most recent held-back epochs before switching. We have not implemented one.

## 6.5 Real traces (E4)

Section 5.2 introduced three real sources. Table 6 gives the results for the VMware and Twitter traces, averaged over their three windows. Section 6.6 covers the PyTorch trace, and Figure 6 shows all real-trace results normalised to Static.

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

*Zero-shot transfer fails.* On both traces, the policy trained purely on synthetic scenarios is among the worst. It is 3.3 times slower than the adapted version on VMware and 1.9 times slower on Twitter, and well behind Static. The reasons are clear. The real traces have request rates, request sizes and unit sizes far outside the training range. Tree ensembles predict a constant outside the range they were trained on, so the forecaster cannot extrapolate beyond the read counts it has seen. It under-predicts demand by a wide margin, and the policy sees everything as cold. This finding is what led us to the economic state encoding of Section 4.4 (the first encoding transferred even worse) and to the adaptation protocol.

*After adaptation, the picture is mixed.* On the VMware trace, the adapted RL policy has the lowest average job time (106.7 s), but it wins only one of the three windows. It is clearly fastest in the first window (79 s, against 90 s for LRU and 106 s for FreqTier-Gated). In the second it is 3% behind Static (115 s against 112 s), and in the third it is 11% behind FreqTier-Gated (126 s against 113 s). Overall it is 5.8% ahead of FreqTier-Gated, but the block-bootstrap interval for that difference includes zero (−0.20 to +0.52 s per control epoch), so we count it as a tie. It is 18% ahead of the adapted PredGreedy (CI +0.26 to +1.13 s per epoch) and about 35% ahead of FreqTier, the oracle and Static. The three adapted agents are not equally good. In the third window one of them needed 156 s, while the other two needed 110 s and 112 s, so the single-trace result carries the same agent-to-agent variance we saw on synthetic data.

The Twitter trace reverses the order. The two gated heuristics come out best: 628 s for FreqTier-Gated and 638 s for PredGreedy-adapted. The adapted RL policy is 4.8% slower than the former (block-bootstrap CI for the per-epoch difference −1.7 to −0.1 s) and 3.2% slower than the latter, which counts as a tie. Against every non-gated alternative it is clearly ahead. That includes FreqTier, the oracle and Static, and above all LRU, LFU and FIFO. The cache policies are disastrous on this trace. Over the 900-tick evaluation window of a 16 GB dataset, each of them migrates 13 TB of data, because every request to a cold shard triggers a promotion of the entire 64 MB shard. Their job time is 17 times that of the best policy.

*What the real traces tell us together.* (i) Recency and frequency caches, the default in many systems, are among the worst policies on the two traces with large units and small, scattered requests (VMware and Twitter), where promoting a whole unit on every touch is ruinous. Yet they are the *best* policies on the PyTorch trace once its samples are scaled to ImageNet size (Section 6.6), where accesses are strongly sequential and short-lived. (ii) The ranking of policies is not stable from one trace to the next. The RL policy has the best average on VMware, trails the gated heuristics by 3–5% on Twitter, and trails Static and LRU on the PyTorch trace (Section 6.6). It never wins by a margin that is large compared with its seed-to-seed spread. (iii) The simple recipe of a forecast plus an explicit migration-economics gate is never far from the best. FreqTier-Gated, which uses no machine learning at all, is the fastest policy in all three Twitter windows and comes within 6% of the best average on the VMware trace.
