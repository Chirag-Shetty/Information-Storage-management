## 6.6 A real PyTorch training job (E4, continued)

The third real source is the training job we ran and recorded ourselves (Section 5.2). The job genuinely trained. After the three stage-A epochs, CIFAR-10 validation accuracy reached 0.683, 0.645 and 0.656 in the three recorded runs. CIFAR-100 accuracy after fine-tuning was 0.37–0.40. The restored stage-A checkpoint recovered CIFAR-10 accuracies of 0.57–0.64, and final Fashion-MNIST accuracy was 0.86–0.89. The recorded traces contain 3,916 ticks, 168 units (0.57 GB) and 5,906 read events. One caveat about replication: the three runs differ in initialisation and shard order, but the dataset sizes and job schedule are fixed. Their event counts are therefore identical, and they are replicates of one workflow, not independent samples of many workflows. Table 7 gives the results in three regimes, averaged over the three runs and evaluated on the last 60% of each.

**Table 7. E4: recorded PyTorch job (mean job time in s over three runs, evaluation window; lower is better).**

| Policy | CPU step (0.088 s) | Accelerator step (0.01 s) | Accelerator, ×49 bytes per sample |
|---|---|---|---|
| Static | 207.0 | **26.5** | 149.6 |
| Static-TypeRule | **206.8** | 29.9 | 242.9 |
| LRU | 209.6 | 26.8 | **128.4** |
| FIFO | 209.7 | 26.8 | 129.5 |
| LFU | 211.8 | 29.0 | 250.8 |
| Oracle | 211.0 | 27.7 | 144.0 |
| FreqTier | 211.3 | 39.1 | 356.0 |
| FreqTier-Gated | 211.5 | 39.8 | 415.5 |
| PredGreedy, adapted | 212.7 | 35.2 | 294.9 |
| Ours, zero-shot | 213.0 | 35.1 | 347.3 |
| Ours, adapted (3 agents) | 210.6 | 29.2 | 241.3 |

*In the CPU-bound regime, nothing matters.* At the measured CPU step time of 0.088 s, compute hides almost all of the data loading, and all twelve policies finish within 3% of one another (206.8–213.0 s). Static placement does as well as anything. The dataset is only 0.57 GB, and the 20% HOT plus 30% WARM capacity already holds most of what gets read.

*With an accelerator-class step, the differences are small and the simplest policies win.* At 0.01 s per step, Static and LRU are fastest (26.5 and 26.8 s). The adapted RL policy is 10% slower than Static (29.2 s), and the block-bootstrap CI for the per-epoch difference excludes zero. The forecast-based and heat-based tiering policies are 33–50% slower (35–40 s).

*At ImageNet-resolution sample sizes, the ranking flips entirely.* To see what happens with more bytes per sample, we scaled every non-checkpoint unit and request by 49 (the ratio of a 224×224×3 image to a 32×32×3 one), keeping the real trace's access sequence. This is a labelled what-if, not a measurement. The dataset now takes up 26.7 GB. LRU and FIFO are the fastest policies (128 and 129 s), followed by Static at 150 s. The adapted RL policy needs 241 s, 88% longer than LRU, and the other learned and gated policies fall between 295 and 416 s.

The trace makes the reason plain, and it is instructive. The loader reads a shard for a median of nine consecutive steps and then leaves it alone until the next pass. (The median span of a "visit" to a CIFAR-10 training shard is 9 ticks, and the 90th percentile is 32.) This is short-lived, strongly sequential locality. An event-driven policy promotes a shard on its first read and serves the next eight reads from the fast tier. It captures that locality (HOT hit rate 0.93) at the cost of one copy per visit. The epoch-based policies, meaning all of ours along with the gated and FreqTier baselines, decide once per 25-tick control interval and use the previous interval's counts to forecast the next. By the time a shard looks hot, its visit is already over. A longer access lifetime or a shorter control interval would change the result. In control terms, *the controller's sampling interval must be short compared with the lifetime of the pattern it is trying to exploit*. This limits every epoch-based policy in this chapter, not just the RL one.
