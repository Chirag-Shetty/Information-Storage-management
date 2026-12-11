# 4. The Context-Aware Tiering Framework

Figure 1 shows the overall structure. A trace of reads feeds an online feature extractor. Two XGBoost models turn those features into a behaviour class and a forecast of next-epoch accesses. The forecast, together with a few cheap facts about the unit, is discretised into a state, and a Q-learning agent picks a target tier from that state. Hysteresis and capacity arbitration then decide which of the requested moves actually happen. We walk through each stage below and then look at what it costs to run.

*[Figure 1: architecture of the framework — see results/figures/fig_architecture.png]*

## 4.1 Online, label-free feature extraction

At the end of each control epoch, the extractor summarises what it has seen. It produces two groups of features. Both are causal, using only past events, and neither needs a label.

*Dataset-level features* (18) capture how a dataset is being accessed as a whole. They include its read rate, a fast and a slow exponentially weighted rate, and the ratio of the current rate to the recent one (trend). They also cover the fraction of consecutive reads that land on the next shard (sequentiality), the share of reads that go to the single most-read shard, and the normalised entropy of reads across shards. The rest are the fraction of ticks that were active, the coefficient of variation of reads across five sub-windows (burstiness), the coefficient of variation of inter-arrival times, the longest idle gap, the number of idle epochs in a row, reads per shard, the number of shards, the fraction of distinct shards touched, and a few history terms.

*Unit-level features* (14) describe a single shard or file. They include its reads this epoch and last epoch, an EWMA at two time constants, the number of epochs since it was last read, and its share of its dataset's reads. We also record its size on a log scale, its age, whether it was just created and whether it is the newest unit in its dataset. The remaining features are its position relative to the dataset's scan cursor (a scan look-ahead), the size of its dataset, the number of recent creations in that dataset, and the observed mean request size.

None of these features refers to data type. The access log of an ordinary data loader is enough to drive the whole extractor.

## 4.2 Behaviour classifier

An XGBoost classifier (Chen & Guestrin, 2016) maps the dataset-level features to one of six behaviour classes: *sequential*, *random*, *repeated* (a small hot working set read again and again), *bursty*, *infrequent* and *idle*. It does two jobs. First, it makes the system's reasoning readable. An operator can see a line such as "this dataset is behaving as a repeated working set with 92% confidence" in the decision log. Second, its class probabilities feed into both the forecaster and the policy's state. It is trained on 35,470 dataset-epochs from 60 synthetic scenarios, with labels taken from the pattern that generated them. This is the only place in the framework that needs ground truth. As Section 6.4 shows, it is also where the framework depends most heavily on the generator it was trained on.

## 4.3 Next-epoch access predictor

A second XGBoost model predicts how many reads each unit will receive in the next epoch, on a log(1+x) scale. Its inputs are the unit's features, its dataset's features and the classifier's class probabilities. If the predictor were trained on in-sample probabilities, it would learn to trust probabilities that are unrealistically sharp. To avoid this, we generate its training probabilities out-of-fold, using four folds grouped by scenario, so that each scenario's probabilities come from a classifier that never saw it. This is a standard stacking precaution, and an easy one to forget.

## 4.4 Placement policy: tabular Q-learning with an economic state

For every unit and every epoch, the policy picks a target tier from {HOT, WARM, COLD}. The state is made up of seven discretised quantities. They are the unit's current tier (3 values), its *economic density* (6 buckets), the trend of its forecast relative to its slow average (3), the behaviour class (6 classes plus "unknown", so 7), a size bucket (3), the pressure on the HOT tier (3), and whether the unit is new (2). Together these give 6,804 states, few enough for a table.

The *economic density* is the one state variable whose definition changed the outcome of the study, so we explain it in some detail. Our first version used forecast read volume divided by stored volume. That ratio depends on request size and request rate, and those differ by orders of magnitude between, say, a training pipeline reading 400 KB chunks and a key-value store reading 16 KB pages. A policy trained with that encoding collapsed on real traces. Every unit looked "cold", because its byte ratio fell below the lowest bucket. The version used in this chapter instead defines density as the *expected read time saved per gigabyte per epoch if the unit lived in HOT rather than COLD*:

  ρ_u = r̂_u · (c_COLD(a_u) − c_HOT(a_u)) / s_u (in seconds per GB per epoch),

where r̂_u is the forecast number of reads and c_t(a) is the cost of one read of size *a* from tier *t*. This quantity has the same units as the tier prices, so its break-even points have a clear meaning: a unit is worth HOT rent once its density goes above about 0.6. It also builds in device latency automatically, and latency is what dominates small-request workloads. The bucket edges are 0.025, 0.12, 0.4, 1.0 and 3.0 s/GB/epoch.

The reward for a unit-epoch is the negative of what that unit cost. That cost is the read time incurred at the tier where the unit sat during the epoch, plus the stall from any migration that put it there, plus the residency price multiplied by its size. Q-values are updated with a learning rate that starts high and decays to a floor of 0.15, with a discount factor of 0.6. Exploration is ε-greedy, falling from 0.35 to 0.03 over 600 training episodes, and each episode is a scenario drawn at random from a pool of 100.

## 4.5 Hysteresis and capacity arbitration

Two controls stop the learned policy from making foolish or wasteful moves.

*Hysteresis.* A unit may move only if it has stayed put for at least two epochs since its last move, and only if the new tier's Q-advantage over the current one is at least 0.05 (in reward units, that is, seconds). This prevents flapping when two actions have nearly the same value. In the ablation study it turns out to be the single most effective component (Section 6.2).

*Capacity arbitration.* When several units compete for the same tier, demotions run first to free up space. Promotions are then handled in order of decreasing Q-advantage. A promotion that does not fit may evict residents of the tier, but only if the resident's value density, multiplied by an eviction ratio of 1.5, is lower than the candidate's. A unit therefore cannot push out something almost as valuable as itself for a marginal gain.

## 4.6 Content profiling

The type of data is not a placement feature, but an operator still wants to know what is being stored. A small byte-level profiler guesses a format from the first few kilobytes of a payload. It checks magic numbers (PNG, JPEG, WAV, ZIP/pickle) and the ratio of printable characters. It also tests whether the content parses as JSON or as consistent comma-separated rows, and looks at entropy, compressibility and a smoothness test for floating-point series. We evaluated it only on payloads from our own synthesiser, and we include it as a descriptive component rather than a benchmarked one.

## 4.7 Explanations and overhead

Each move is logged with a sentence such as "ds3_text[4] COLD→WARM: behaviour=repeated (88%), predicted 3.1 reads/epoch, density 0.74, trend rising; Q[H/W/C]=[−0.41, −0.19, −0.62]; policy promotion". A small dashboard shows the live placement map and the decision log, and offers a click-to-explain view. These explanations are essential. An operator who has to defend an RL-based controller's decisions will only accept it if those decisions can be explained.

The computational overhead is small. Feature extraction scales linearly with the number of events and units. The two XGBoost models are queried in batch once per control epoch (and once per newly ingested unit), and a Q-table lookup takes constant time. In our simulations, a full 1,500-tick scenario with about 100 units, with every policy replayed in lock-step, takes around ten seconds on a single core. With a control interval of seconds to minutes in a real system, the controller's load would be negligible.
