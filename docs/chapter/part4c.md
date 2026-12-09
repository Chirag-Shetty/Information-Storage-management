## 6.6 A real PyTorch training job (E4, continued)

The third real source is the training job that we ran and recorded ourselves (Section 5.2). The job really trained: the CIFAR-10 validation accuracy after the three stage-A epochs was 0.683, 0.645 and 0.656 in the three recorded runs, the CIFAR-100 accuracy after fine-tuning was 0.37–0.40, the restored stage-A checkpoint recovered CIFAR-10 accuracies of 0.57–0.64, and the final Fashion-MNIST accuracy was 0.86–0.89. The recorded traces contain 3,916 ticks, 168 units (0.57 GB) and 5,906 read events. One caveat on replication: the three runs differ in initialisation and in shard order, but the dataset sizes and the job schedule are fixed, so their event counts are identical and they are replicates of one workflow, not independent samples of workflows. Table 7 gives the results in three regimes, averaged over the three runs and evaluated on the last 60% of each.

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

*In the CPU-bound regime nothing matters.* With the measured CPU step time of 0.088 s, data loading is almost entirely hidden behind compute and all twelve policies finish within 3% of each other (206.8–213.0 s). Static placement is as good as anything: the dataset is 0.57 GB, and the 20% HOT plus 30% WARM capacities already hold most of what is read.

*With an accelerator-class step the differences are small, and the simplest policies win.* At 0.01 s per step, Static and LRU are the fastest (26.5 and 26.8 s); the adapted RL policy is 10% slower than Static (29.2 s; block-bootstrap CI for the per-epoch difference excludes zero) and the forecast-based and heat-based tiering policies are 33–50% slower (35–40 s).

*At ImageNet-resolution sample sizes the ranking inverts completely.* To see what would happen with more bytes per sample we scaled every non-checkpoint unit and request by 49 (the ratio of a 224×224×3 image to a 32×32×3 one), keeping the access sequence of the real trace: a labelled what-if, not a measurement. The dataset then occupies 26.7 GB. LRU and FIFO are the fastest policies (128 and 129 s), Static is next at 150 s, and the adapted RL policy needs 241 s — 88% longer than LRU — with the other learned and gated policies between 295 and 416 s.

The reason is visible in the trace and is instructive. The loader reads one shard for a median of nine consecutive steps (the median span of a "visit" to a CIFAR-10 training shard is 9 ticks; the 90th percentile is 32) and does not touch it again until the next pass. That is a short-lived, strongly sequential locality, and an event-driven policy that promotes a shard on its first read, then serves the next eight reads from the fast tier, harvests it (HOT hit rate 0.93) at the price of one copy per visit. The epoch-based policies — all of ours, and the gated and FreqTier baselines — decide once per 25-tick control interval, using the previous interval's counts to forecast the next; by the time a shard looks hot, it is already finished. A longer access lifetime, or a shorter control interval, would change the verdict. In the language of control, the *sampling interval of the controller must be short compared with the lifetime of the pattern it tries to exploit*. This is a limitation of every epoch-based policy in this chapter, not only of the RL one.
