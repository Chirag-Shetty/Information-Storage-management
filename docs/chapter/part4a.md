# 6. Results

All figures below are produced by the code in the repository from the stated seeds; "job time" is the simulated total time of a 1,500-tick job unless the real-trace section says otherwise. Standard deviations are across scenarios. Where we write "Ours" without qualification in synthetic experiments we mean the mean of five independently trained RL agents (Ours-avg); the spread across agents is reported separately.

## 6.1 Learned components on held-out scenarios

On 30 held-out scenarios from the training generator (17,730 dataset-epochs for the classifier and 123,745 unit-epochs for the predictor), the XGBoost behaviour classifier reaches an accuracy of 0.902 and a macro-F1 of 0.888, against 0.284 for always predicting the majority class. Its confusions are the ones one would expect: random versus repeated versus infrequent, and bursty versus infrequent versus idle — patterns that are genuinely hard to tell apart in a single 25-tick window.

The next-epoch predictor has a mean absolute error of 0.510 reads per unit per epoch, against 0.597 for an EWMA of past reads, 0.616 for simply repeating the last epoch and 1.004 for predicting zero (Table 2). In relative terms the model removes 15% of the EWMA's error and ranks units that will be read next epoch better (AUC 0.905 against 0.855). That is a useful improvement but not a dramatic one, and it is worth keeping in mind for the discussion: a good part of the signal is already in the recent history.

**Table 2. Learned components on held-out scenarios (generator A) and under generator shift (generator B).**

| | Generator A (held-out seeds) | Generator B (unseen mechanisms) |
|---|---|---|
| Classifier accuracy (majority baseline) | 0.902 (0.284) | 0.656 (0.237) |
| Classifier macro-F1 | 0.888 | 0.635 |
| Predictor MAE: XGBoost | 0.510 | 0.385 |
| Predictor MAE: XGBoost without class probabilities | 0.517 | 0.396 |
| Predictor MAE: EWMA | 0.597 | 0.391 |
| Predictor MAE: last epoch | 0.616 | 0.396 |
| Predictor MAE: predict zero | 1.004 | 0.405 |
| AUC for "read next epoch": XGBoost / EWMA | 0.905 / 0.855 | 0.816 / 0.776 |

## 6.2 Held-out synthetic scenarios (E1) and ablations

Table 3 and Figure 2 compare all policies on the 30 held-out scenarios. The context-aware policy has the lowest mean job time among the realisable policies, but the margin over the best hand-built baselines is small.

**Table 3. E1: 30 held-out heterogeneous scenarios (mean ± SD across scenarios).**

| Policy | Job time (s) | Mean load latency (ms) | p95 load latency (ms) | HOT hit rate | Migrated (GB) | Oscillations |
|---|---|---|---|---|---|---|
| **Ours (5 RL seeds)** | **131.2 ± 19.2** | 38.7 ± 11.2 | 101 ± 22 | 0.43 | 15.6 ± 4.7 | 17 ± 9 |
| PredGreedy (no RL) | 131.5 ± 21.4 | 58.3 ± 17.1 | 156 ± 43 | 0.43 | 9.5 ± 2.5 | 1.7 ± 1.5 |
| FreqTier-Gated (no ML) | 139.3 ± 22.8 | 62.5 ± 17.1 | 169 ± 52 | 0.45 | 11.8 ± 3.5 | 2.1 ± 1.9 |
| Static-TypeRule | 142.5 ± 25.0 | 84.1 ± 19.1 | 165 ± 38 | 0.13 | 0 | 0 |
| Static | 175.8 ± 47.3 | 91.9 ± 32.6 | 510 ± 423 | 0.33 | 0 | 0 |
| FreqTier | 176.0 ± 31.7 | 39.6 ± 12.7 | 121 ± 58 | 0.64 | 60.5 ± 19.7 | 406 ± 120 |
| Oracle (hindsight) | 178.4 ± 30.1 | 15.3 ± 6.5 | 50 ± 23 | 0.79 | 80.3 ± 23.7 | 687 ± 153 |
| LRU | 316.5 ± 99.9 | 37.9 ± 13.3 | 124 ± 48 | 0.47 | 358.9 ± 118.9 | 3,253 ± 1,157 |
| FIFO | 329.7 ± 105.6 | 39.0 ± 13.7 | 130 ± 51 | 0.43 | 378.1 ± 123.3 | 3,587 ± 1,171 |
| LFU | 383.5 ± 102.5 | 54.5 ± 18.0 | 164 ± 65 | 0.50 | 366.9 ± 113.5 | 2,379 ± 869 |

*[Figure 2: job time with 95% confidence intervals, and job time versus data migrated, for the E1 scenarios.]*

Four observations stand out.

**Migration economy, not hit rate, produces the advantage.** The recency- and frequency-based caches have hit rates (0.43–0.50) comparable to ours and similar loading latency (about 38–54 ms against our 38.7 ms), yet they take 2.4–2.9 times as long, because they migrate 359–378 GB where we migrate 16 GB — roughly 23-fold more — and each migration stalls the foreground. FreqTier achieves the highest hit rate of any online policy (0.64) and still loses 25% of job time to ours, for the same reason. The hindsight oracle has the best placement quality (hit rate 0.79, latency 15 ms) and is slower than ours by 27% because it ignores the cost of getting there. It follows that "decision accuracy" against the hindsight ideal (0.53 for ours, 0.65 for FreqTier) is a poor proxy for job time, and we do not use it as a headline metric.

**The advantage over the best hand-built baselines is small and the machine learning is what earns it.** Against FreqTier-Gated, which has the same economic reasoning but forecasts with a heat estimate instead of XGBoost, the context-aware policy is faster by 8.2 s (95% CI 5.2–11.3; 5.9%; faster in 87% of scenarios). Against the fixed type rule it is faster by 11.4 s (CI 4.9–18.1; 8.0%; faster in 67% of scenarios). Both intervals exclude zero. The type rule performs respectably because the generator happens to contain checkpoints and metadata that it pins to HOT; it would perform worse on a workload whose types behave differently, which is the point of generator B and of the real traces.

**Reinforcement learning adds nothing measurable here.** PredGreedy, which uses the same forecast and the same gate but no reinforcement learning, is statistically indistinguishable from the RL policy: 131.5 s against 131.2 s, a paired difference of 0.4 s (CI −3.1 to 3.8). This is the most important negative result of the chapter, and we return to it in Section 7. The two systems also differ in character. PredGreedy migrates 39% less data, oscillates 10 times less (1.7 against 17 oscillations per scenario) and has a lower HOT hit rate, whereas the RL policy has a lower mean and p95 loading latency (38.7 against 58.3 ms; 101 against 156 ms) because it is willing to hold more data in fast tiers.

**RL training variance is small compared with differences between policies, but not negligible.** The five independently trained agents have mean job times of 129.3, 129.7, 130.0, 132.6 and 134.3 s (SD 2.2 s). Any single-agent comparison with a margin below about 4 s would therefore be unreliable; this is why we average over agents.

**Table 4. Ablations (job time increase relative to the full system, paired over scenarios; 2 RL seeds per ablation, 5 for the full system).**

| Removed component | E1: mean increase (95% CI) | E2: mean increase (95% CI) |
|---|---|---|
| Classifier (predictor and policy keep working) | +0.7 s (−1.0, +2.4) — not distinguishable from zero | −2.6 s (−5.6, +0.1) — not distinguishable from zero |
| Predictor (policy falls back to the last observed rate) | +5.4 s (+3.1, +7.8); +4.0% | +2.2 s (+0.5, +3.9); +1.5% |
| Hysteresis | +6.2 s (+3.4, +8.8); +4.5%; oscillations 17 → 89 | −0.5 s (−6.1, +6.1) |

*[Figure 3: job-time increase when each component is removed, with 95% confidence intervals, experiments E1 and E2.]*

Hysteresis and the predictor each account for a clear and statistically supported part of the E1 result, and hysteresis multiplies oscillations by five. The classifier does not: its removal is within the noise in both experiments. The classifier's legibility value (an operator can read the behaviour class in the log) stands, but we cannot claim a measured performance benefit for it, and we flag this as a finding that a reader building a simpler system may want to act on.

## 6.3 Scripted scenario (E2) and sensitivity (E3)

A scripted scenario with a fixed narrative — a train→validation switch, a dataset arriving late, a sudden burst on a dormant audio dataset, a rollback to an old checkpoint, a return to training — was run with ten timing-jitter seeds. This is a scenario in which a fixed type rule is well matched: checkpoints and metadata, which the rule pins to HOT, dominate the stalls. The result is unfavourable to the learned policy and we report it as it is. The type rule finishes in 116.4 ± 4.4 s, PredGreedy in 117.3 ± 5.4 s, FreqTier-Gated in 122.4 ± 5.6 s and the oracle in 133.6 ± 3.4 s; the RL policy takes 142.4 ± 7.2 s, 22% longer than the type rule, although still faster than LRU (173 s), FIFO (177 s), LFU (300 s) and Static (199 s) and in line with FreqTier (140.6 s).

The sensitivity study (Figure 4) re-evaluates the agents, *without retraining*, on ten held-out scenarios while one parameter at a time is varied. Its message is that the relative standing of the policies depends on the operating regime:

*[Figure 4: job time of six policies as HOT capacity, compute time, migration interference and COLD bandwidth are varied one at a time (10 held-out scenarios; agents not retrained).]*


* *Compute time.* With a fast accelerator (0.02 s per step) the loading-bound advantage is largest: 103 s for ours against 122 s for the type rule and 108 s for PredGreedy. At 0.09 s and above, where compute starts to hide loading, the type rule (178 s, 214 s) and PredGreedy (175 s, 214 s) beat the RL policy (186 s, 229 s).
* *Migration interference.* If migrations stall the foreground only a little (ρ = 0.05), ours is nearly as good as the oracle (120 s against 117 s) and well ahead of the type rule (140 s). If the copy stalls half of its duration (ρ = 0.5), migration is so expensive that nothing that migrates beats a static placement: the type rule remains at 140 s, while ours rises to 186 s and PredGreedy to 170 s.
* *Fast-tier size.* The smaller the HOT tier, the larger the advantage of a policy that chooses carefully: at 5% of data in HOT, ours takes 165 s against 196 s for the type rule (but PredGreedy takes 154 s); at 30%, the type rule (125 s) is almost as good as ours (121 s).
* *Cold-tier bandwidth.* With a slow cold tier (60 MB/s) ours takes 186 s against 207 s for the type rule; with a fast one (400 MB/s) the type rule is better (97 s against 104 s).

In short, context-aware tiering pays when data loading is the bottleneck, the cold tier is slow, the fast tier is scarce and migrations are cheap. When any of these fails, a fixed rule or a static placement is at least as good, and a practitioner should check which regime they are in before investing in dynamic tiering. Across the sensitivity grid PredGreedy is at least as good as the RL policy in 10 of the 14 settings (usually by small margins) and clearly better in the compute-bound, small-HOT and high-interference ones — the regimes in which the agent, trained at default settings only, is being asked to extrapolate.
