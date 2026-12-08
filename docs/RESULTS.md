# Results (all numbers produced by the code in this repository; simulated unless stated)

Seeds: XGBoost training 2000–2059, RL training 1000–1099, price-scale validation 1100–1119, **held-out evaluation 3000–3029 (E1)**, demo seeds 0–9 (E2).
Raw data: `results/tables/*_raw.csv`; configuration/versions: `results/logs/experiment_config.json`. Figures: `results/figures/`.
`Ours` = RL agent seed 0 (chosen a priori as the first trained agent, not by performance); `Ours-seed1/2` are independently trained agents (different RL seeds).
Training time = simulated wall time of 1500 steps (lower is better).

## 1. Learned components (held-out scenarios, measured)
* **XGBoost behaviour classifier**: accuracy **0.897**, macro-F1 0.887 (majority-class baseline 0.248); 6929 dataset-epochs. Confusions concentrate on random↔repeated↔infrequent and bursty↔infrequent↔idle (`fig_model_quality.png`).
* **Next-epoch access predictor** (MAE in reads/unit/epoch; 47133 rows): XGBoost **0.512**, XGBoost without class probabilities 0.518, EWMA 0.598, last-epoch 0.622, predict-zero 0.981.
  AUC for "unit is read next epoch": XGBoost 0.903 vs EWMA 0.851.

## 2. E1 – held-out random heterogeneous scenarios (30 scenarios, mean ± std)
|                 | train_time_s    | throughput_samples_s   | load_lat_mean_ms   | load_lat_p95_ms   | gpu_idle_frac   | hot_hit_rate   | migrated_GB     | oscillations      | decision_acc_all   |
|:----------------|:----------------|:-----------------------|:-------------------|:------------------|:----------------|:---------------|:----------------|:------------------|:-------------------|
| Ours            | 127.57 ± 17.52  | 1534.88 ± 229.84       | 41.08 ± 11.32      | 105.81 ± 21.71    | 0.40 ± 0.09     | 0.24 ± 0.05    | 15.13 ± 5.36    | 25.07 ± 18.51     | 0.51 ± 0.08        |
| Static          | 175.81 ± 47.26  | 1177.65 ± 351.41       | 91.93 ± 32.60      | 510.29 ± 422.53   | 0.54 ± 0.14     | 0.33 ± 0.15    | 0.00 ± 0.00     | 0.00 ± 0.00       | 0.34 ± 0.07        |
| Static-TypeRule | 142.53 ± 24.98  | 1388.99 ± 256.48       | 84.06 ± 19.10      | 164.87 ± 38.21    | 0.46 ± 0.10     | 0.13 ± 0.07    | 0.00 ± 0.00     | 0.00 ± 0.00       | 0.48 ± 0.07        |
| LRU             | 316.46 ± 99.94  | 672.47 ± 232.39        | 37.91 ± 13.33      | 124.44 ± 47.99    | 0.74 ± 0.09     | 0.47 ± 0.10    | 358.88 ± 118.91 | 3252.77 ± 1156.98 | 0.55 ± 0.05        |
| LFU             | 383.51 ± 102.48 | 547.30 ± 196.23        | 54.47 ± 18.00      | 164.34 ± 64.90    | 0.79 ± 0.08     | 0.50 ± 0.10    | 366.87 ± 113.53 | 2379.03 ± 869.04  | 0.50 ± 0.07        |
| FIFO            | 329.71 ± 105.64 | 647.82 ± 229.10        | 39.01 ± 13.67      | 130.49 ± 51.12    | 0.75 ± 0.09     | 0.43 ± 0.10    | 378.11 ± 123.33 | 3586.53 ± 1171.37 | 0.54 ± 0.05        |
| FreqTier        | 175.99 ± 31.69  | 1130.84 ± 239.44       | 39.58 ± 12.73      | 120.58 ± 57.84    | 0.56 ± 0.09     | 0.64 ± 0.06    | 60.45 ± 19.67   | 405.67 ± 119.57   | 0.65 ± 0.04        |
| Oracle          | 178.44 ± 30.13  | 1109.77 ± 212.68       | 15.29 ± 6.47       | 49.62 ± 22.73     | 0.57 ± 0.08     | 0.79 ± 0.05    | 80.30 ± 23.72   | 687.07 ± 152.93   | 0.99 ± 0.01        |

Paired comparison of overall training time, baseline − ours (s, positive = ours faster), bootstrap 95 % CI over scenarios:

| baseline           |   mean_diff(baseline-ours) |   ci95_lo |   ci95_hi |   ours_win_rate |   rel_improve_% |
|:-------------------|---------------------------:|----------:|----------:|----------------:|----------------:|
| FIFO               |                     202.14 |    168.77 |    238.11 |            1    |           61.31 |
| FreqTier           |                      48.43 |     41.51 |     55.21 |            1    |           27.52 |
| LFU                |                     255.94 |    224.47 |    287.85 |            1    |           66.74 |
| LRU                |                     188.89 |    157.73 |    221.59 |            1    |           59.69 |
| Oracle             |                      50.87 |     44.2  |     57.27 |            1    |           28.51 |
| Ours-no_classifier |                       2.04 |     -2    |      6.21 |            0.6  |            1.57 |
| Ours-no_hysteresis |                      13.3  |      9.65 |     16.87 |            0.9  |            9.44 |
| Ours-no_predictor  |                       5.7  |      1.48 |      9.8  |            0.73 |            4.27 |
| Ours-seed1         |                       0.11 |     -3.03 |      3.04 |            0.57 |            0.09 |
| Ours-seed2         |                       2.06 |     -2.4  |      6.6  |            0.53 |            1.59 |
| Static             |                      48.24 |     36.05 |     61.32 |            0.97 |           27.44 |
| Static-TypeRule    |                      14.96 |      9.12 |     20.72 |            0.73 |           10.5  |

## 3. E2 – scripted demo scenario (10 timing/rate jitter seeds)
|                 | train_time_s   | throughput_samples_s   | load_lat_mean_ms   | load_lat_p95_ms   | gpu_idle_frac   | hot_hit_rate   | migrated_GB    | oscillations     | decision_acc_all   |
|:----------------|:---------------|:-----------------------|:-------------------|:------------------|:----------------|:---------------|:---------------|:-----------------|:-------------------|
| Ours            | 117.97 ± 11.67 | 1641.43 ± 155.88       | 36.15 ± 8.70       | 80.16 ± 4.62      | 0.36 ± 0.06     | 0.10 ± 0.05    | 9.58 ± 1.07    | 1.80 ± 1.03      | 0.58 ± 0.01        |
| Static          | 199.23 ± 8.36  | 965.23 ± 40.39         | 96.98 ± 5.74       | 1083.23 ± 4.01    | 0.62 ± 0.02     | 0.18 ± 0.01    | 0.00 ± 0.00    | 0.00 ± 0.00      | 0.40 ± 0.01        |
| Static-TypeRule | 116.41 ± 4.41  | 1651.37 ± 60.67        | 57.27 ± 3.06       | 103.89 ± 2.02     | 0.35 ± 0.02     | 0.27 ± 0.01    | 0.00 ± 0.00    | 0.00 ± 0.00      | 0.60 ± 0.00        |
| LRU             | 173.41 ± 5.45  | 1108.21 ± 35.33        | 20.52 ± 1.42       | 61.07 ± 1.66      | 0.57 ± 0.01     | 0.59 ± 0.02    | 212.06 ± 11.62 | 2166.70 ± 113.05 | 0.55 ± 0.01        |
| LFU             | 299.74 ± 9.95  | 641.17 ± 20.79         | 45.92 ± 2.62       | 263.25 ± 5.42     | 0.75 ± 0.01     | 0.40 ± 0.02    | 327.00 ± 9.36  | 2328.40 ± 73.69  | 0.50 ± 0.01        |
| FIFO            | 177.05 ± 5.02  | 1085.22 ± 31.24        | 21.49 ± 1.28       | 63.34 ± 4.70      | 0.58 ± 0.01     | 0.54 ± 0.02    | 219.47 ± 10.57 | 2500.40 ± 116.73 | 0.54 ± 0.02        |
| FreqTier        | 140.57 ± 5.28  | 1367.63 ± 51.40        | 28.32 ± 3.54       | 84.50 ± 8.00      | 0.47 ± 0.02     | 0.72 ± 0.01    | 40.47 ± 1.22   | 362.30 ± 20.41   | 0.68 ± 0.01        |
| Oracle          | 133.64 ± 3.43  | 1437.59 ± 36.96        | 10.83 ± 0.93       | 43.69 ± 0.60      | 0.44 ± 0.01     | 0.87 ± 0.01    | 44.81 ± 2.06   | 561.70 ± 28.02   | 1.00 ± 0.00        |

| baseline           |   mean_diff(baseline-ours) |   ci95_lo |   ci95_hi |   ours_win_rate |   rel_improve_% |
|:-------------------|---------------------------:|----------:|----------:|----------------:|----------------:|
| FIFO               |                      59.09 |     52.15 |     65.28 |             1   |           33.37 |
| FreqTier           |                      22.6  |     15.78 |     28.92 |             1   |           16.08 |
| LFU                |                     181.78 |    173.25 |    190.84 |             1   |           60.64 |
| LRU                |                      55.44 |     48.68 |     61.47 |             1   |           31.97 |
| Oracle             |                      15.67 |      8.88 |     21.82 |             0.8 |           11.73 |
| Ours-no_classifier |                      21.9  |     15.02 |     29.39 |             1   |           15.66 |
| Ours-no_hysteresis |                      35.08 |     30.19 |     40.38 |             1   |           22.92 |
| Ours-no_predictor  |                      32.88 |     24.89 |     40.81 |             1   |           21.8  |
| Ours-seed1         |                       8.16 |     -1.17 |     16.2  |             0.8 |            6.47 |
| Ours-seed2         |                      19.62 |     16.36 |     22.61 |             1   |           14.26 |
| Static             |                      81.27 |     74.57 |     89.08 |             1   |           40.79 |
| Static-TypeRule    |                      -1.55 |     -8.75 |      5.85 |             0.5 |           -1.33 |

## 4. Ablations and RL-seed variance
E1:

|                    | train_time_s   | migrated_GB   | oscillations   | hot_hit_rate   |
|:-------------------|:---------------|:--------------|:---------------|:---------------|
| Ours               | 127.57 ± 17.52 | 15.13 ± 5.36  | 25.07 ± 18.51  | 0.24 ± 0.05    |
| Ours-seed1         | 127.68 ± 17.20 | 14.33 ± 4.70  | 18.60 ± 11.79  | 0.26 ± 0.10    |
| Ours-seed2         | 129.63 ± 21.12 | 14.41 ± 5.69  | 18.67 ± 14.53  | 0.28 ± 0.08    |
| Ours-no_classifier | 129.60 ± 20.31 | 13.88 ± 4.95  | 24.63 ± 18.24  | 0.24 ± 0.06    |
| Ours-no_predictor  | 133.26 ± 21.56 | 14.37 ± 4.76  | 25.40 ± 15.40  | 0.20 ± 0.07    |
| Ours-no_hysteresis | 140.87 ± 20.33 | 24.96 ± 7.96  | 131.47 ± 57.80 | 0.39 ± 0.09    |

E2:

|                    | train_time_s   | migrated_GB   | oscillations   | hot_hit_rate   |
|:-------------------|:---------------|:--------------|:---------------|:---------------|
| Ours               | 117.97 ± 11.67 | 9.58 ± 1.07   | 1.80 ± 1.03    | 0.10 ± 0.05    |
| Ours-seed1         | 126.13 ± 9.14  | 7.54 ± 0.83   | 0.60 ± 0.97    | 0.21 ± 0.04    |
| Ours-seed2         | 137.58 ± 10.34 | 8.38 ± 1.33   | 4.20 ± 4.94    | 0.22 ± 0.02    |
| Ours-no_classifier | 139.87 ± 8.52  | 9.95 ± 0.92   | 1.80 ± 1.40    | 0.20 ± 0.04    |
| Ours-no_predictor  | 150.85 ± 7.95  | 13.12 ± 1.16  | 4.30 ± 3.02    | 0.17 ± 0.02    |
| Ours-no_hysteresis | 153.05 ± 10.72 | 16.98 ± 1.68  | 34.50 ± 7.31   | 0.36 ± 0.06    |

## 5. Sensitivity (E3; 10 held-out scenarios; agent trained only at the default configuration; training time in s)
|                                  |   Ours |   Static-TypeRule |   FreqTier |   LRU |   Oracle |   Static | best baseline (excl. Oracle)   |
|:---------------------------------|-------:|------------------:|-----------:|------:|---------:|---------:|:-------------------------------|
| ('cold_read_bw', 62914560.0)     |    169 |               207 |        233 |   342 |      219 |      296 | Static-TypeRule                |
| ('cold_read_bw', 125829120.0)    |    130 |               140 |        177 |   279 |      177 |      188 | Static-TypeRule                |
| ('cold_read_bw', 419430400.0)    |    105 |                97 |        140 |   235 |      148 |      117 | Static-TypeRule                |
| ('compute_time', 0.02)           |    100 |               122 |        142 |   244 |      136 |      162 | Static-TypeRule                |
| ('compute_time', 0.05)           |    130 |               140 |        177 |   279 |      177 |      188 | Static-TypeRule                |
| ('compute_time', 0.09)           |    181 |               178 |        230 |   331 |      235 |      232 | Static-TypeRule                |
| ('compute_time', 0.12)           |    223 |               214 |        272 |   374 |      280 |      271 | Static-TypeRule                |
| ('hot_frac', 0.05)               |    158 |               196 |        202 |   483 |      195 |      216 | Static-TypeRule                |
| ('hot_frac', 0.1)                |    148 |               171 |        193 |   404 |      186 |      209 | Static-TypeRule                |
| ('hot_frac', 0.2)                |    130 |               140 |        177 |   279 |      177 |      188 | Static-TypeRule                |
| ('hot_frac', 0.3)                |    120 |               125 |        165 |   198 |      170 |      169 | Static-TypeRule                |
| ('migration_interference', 0.05) |    117 |               140 |        136 |   157 |      117 |      188 | FreqTier                       |
| ('migration_interference', 0.15) |    130 |               140 |        177 |   279 |      177 |      188 | Static-TypeRule                |
| ('migration_interference', 0.5)  |    175 |               140 |        321 |   702 |      386 |      188 | Static-TypeRule                |

## 6. Same data type, different placement (demo seed 0, share of byte-epochs per tier under Ours)
| dataset      | type         |   %bytes-epochs HOT |   WARM |   COLD |
|:-------------|:-------------|--------------------:|-------:|-------:|
| speech_audio | audio        |                 6.1 |   10.3 |   83.6 |
| checkpoints  | checkpoint   |                72.8 |   11.7 |   15.4 |
| imgnet_train | image        |                 0   |   70   |   30   |
| imgnet_val   | image        |                10   |   24.2 |   65.8 |
| model_meta   | metadata     |                 0   |  100   |    0   |
| events_json  | tabular_json |                 0   |    0   |  100   |
| orders_tab   | tabular_json |                 0   |   72.9 |   27.1 |
| wiki_text    | text         |                 0   |   84.2 |   15.8 |
| chat_text    | text         |                 0   |   12.3 |   87.7 |
| sensor_ts    | timeseries   |                 0   |   21.3 |   78.7 |
| sensor_ts_b  | timeseries   |                 0   |   28.9 |   71.1 |

COLD→HOT→COLD round trips of individual units under Ours (`demo_round_trips_by_seed.csv`):

|   seed |   units_COLD_HOT_COLD |   units_COLD_WARM_COLD | datasets_with_COLD_HOT_COLD         |
|-------:|----------------------:|-----------------------:|:------------------------------------|
|      0 |                     1 |                      9 | speech_audio                        |
|      1 |                     2 |                     15 | speech_audio                        |
|      2 |                     2 |                     19 | speech_audio                        |
|      3 |                     2 |                     13 | imgnet_val,speech_audio             |
|      4 |                     1 |                     17 | sensor_ts                           |
|      5 |                     2 |                     19 | imgnet_val,speech_audio             |
|      6 |                     1 |                     13 | speech_audio                        |
|      7 |                     9 |                      6 | imgnet_val,sensor_ts_b,speech_audio |
|      8 |                     2 |                     18 | sensor_ts_b,speech_audio            |
|      9 |                     4 |                     15 | imgnet_val,speech_audio             |

## 7. Reward price-scale selection (validation seeds 1100–1119, not test seeds)
|    | cand      |   train_time_s |   load_lat_mean_ms |   migrated_GB |   hot_hit_rate |
|---:|:----------|---------------:|-------------------:|--------------:|---------------:|
|  0 | price0.25 |        129.119 |             33.501 |        14.138 |          0.402 |
|  1 | price0.5  |        129.321 |             33.976 |        14.129 |          0.302 |
|  2 | price1.0  |        121.883 |             33.349 |        11.113 |          0.263 |

The unscaled price (1.0) was best on training time and was kept (no tuning on E1/E2).

## 8. Actual host measurements (not simulated, not used by the simulator)
Write throughput (fsync) 678 MB/s; warm-cache sequential read 1181 MB/s; PyTorch CPU step, small CNN, CIFAR-10-shaped batch of 128: 0.088 s (p50).

## 9. Interpretation – what the evidence does and does not support
1. **Supported:** on held-out heterogeneous scenarios, under the stated cost model, the context-aware policy gives the lowest overall training time of all compared policies
   (E1: 127.6 s vs 142.5 s Static-TypeRule, 176.0 s FreqTier, 316 s LRU; paired CIs exclude 0, win rate 73 % vs Static-TypeRule and 100 % vs LRU/LFU/FIFO/FreqTier) and ≈ 24–25× less migration traffic than LRU/LFU/FIFO (15 GB vs 359–378 GB).
   It even beats the migration-oblivious hindsight `Oracle` on training time, because the Oracle's frequent re-tiering costs more stall than it saves; the Oracle is not a bound on training time (it is a bound on placement quality: 79 % HOT hit rate, 15 ms loading latency).
2. **The advantage comes mainly from migration economy, not better placement.** Ours has a *lower* HOT hit rate (24 % vs 43–65 % for the cache/frequency policies) and a mean data-loading latency comparable to LRU/FreqTier (41.1 vs 37.9/39.6 ms in E1, not better), with a lower p95 (106 vs 121–124 ms) and a p99 between LRU's and FreqTier's. Its agreement with the hindsight-ideal tiering (51 %) is *lower* than FreqTier's (65 %).
   The gain therefore depends on the assumption that migrations stall the foreground (interference 0.15): at 0.05 the gap to LRU/FreqTier narrows but persists (117 s vs 157/136 s); at 0.5 it widens (175 s vs 702/321 s).
3. **Not supported / mixed:** on the scripted demo, Ours (seed 0: 118.0 s) is statistically tied with Static-TypeRule (116.4 s; CI includes 0, win rate 50 %), and the other two RL seeds are slower (126.1 s, 137.6 s), i.e. the three-seed mean (127.2 s) is ≈ 9 % *worse* than the fixed type rule on that one scenario. The type rule works there because checkpoints/metadata (which it pins HOT) dominate the stalls; this is a property of the generator, not evidence that type rules generalise (E1 shows ours ahead by 10 %).
   In the sensitivity study the type rule beats ours when compute time ≥ 0.09 s (compute-bound regime) and when cold storage is fast (400 MB/s).
4. **Ablations:** removing hysteresis costs +9.4 % (E1) / +22.9 % (E2) training time and multiplies oscillations ≈ 5× / 19× — the clearest ablation effect. Removing the predictor costs +4.3 % / +21.8 %. Removing the classifier is not distinguishable from RL-seed noise in E1 (+1.6 %, CI includes 0) and costs +15.7 % in E2, where RL-seed spread (118–138 s) is of the same size, so **we cannot claim a measured benefit of the XGBoost classifier beyond what the predictor already provides**.
5. **Same type → different placement and COLD→HOT→COLD** both occur without any rule: two image datasets, two text datasets and two tabular/JSON datasets each receive different placements (the two time-series datasets do not differ materially) (section 6), and units move COLD→HOT→COLD in every demo seed (1–9 units; mostly `speech_audio`, whose workload turns "repeated" at tick ≈ 1000 and back to "infrequent" at ≈ 1250). COLD→WARM→COLD is far more common (6–19 units). HOT is used sparingly by the learned policy.
6. Absolute numbers are properties of the simulator parameters and synthetic traces; they are **not** predictions for real hardware or real CIFAR-10/ImageNet/HF workloads.
