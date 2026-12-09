# 4. The Context-Aware Tiering Framework

Figure 1 shows the structure. A trace of reads flows into an online feature extractor; two XGBoost models turn the features into a behaviour class and a next-epoch access forecast; the forecast, together with a few cheap facts about the unit, is discretised into a state; and a Q-learning agent picks a target tier. Hysteresis and capacity arbitration then decide which of the wanted moves actually happen. We describe each stage and then the practical cost of running it.

*[Figure 1: architecture of the framework — see results/figures/fig_architecture.png]*

## 4.1 Online, label-free feature extraction

At the end of every control epoch the extractor summarises what it saw. It computes two groups of features, both causal (they use only past events) and neither requiring a label.

*Dataset-level features* (18) describe how a dataset as a whole is being accessed: its read rate, a fast and a slow exponentially weighted rate, the ratio of the current rate to the recent rate (trend), the fraction of consecutive reads that hit the next shard (sequentiality), the share of reads that go to the single most-read shard, the normalised entropy of the distribution of reads over shards, the fraction of ticks that were active, the coefficient of variation of reads across five sub-windows (burstiness), the coefficient of variation of inter-arrival times, the longest idle gap, the number of consecutive idle epochs, reads per shard, the number of shards, the fraction of distinct shards touched, and a few history terms.

*Unit-level features* (14) describe an individual shard or file: reads this epoch and last, an EWMA at two time constants, the number of epochs since its last read, its share of its dataset's reads, its size on a log scale, its age, whether it was just created, whether it is the newest unit of its dataset, its position relative to the dataset's scan cursor (a scan look-ahead), the size of its dataset, the number of recent creations in the dataset, and the observed mean request size.

None of these features mentions the data type. The entire extractor can be fed from the access log of an ordinary data loader.

## 4.2 Behaviour classifier

An XGBoost classifier (Chen & Guestrin, 2016) maps the dataset-level features to one of six behaviour classes: *sequential*, *random*, *repeated* (a small hot working set is reread), *bursty*, *infrequent*, and *idle*. The classifier serves two purposes. It makes the system's reasoning legible — an operator can read "this dataset is behaving as a repeated working set with 92% confidence" in the decision log — and its class probabilities are an input to the forecaster and to the state of the policy. It is trained on 35,470 dataset-epochs from 60 synthetic scenarios with labels taken from the generating pattern; its use of labels is the one place in the framework where a ground truth is needed, and it is also, as Section 6.4 shows, the place where the framework is most sensitive to the generator it was trained on.

## 4.3 Next-epoch access predictor

A second XGBoost model regresses the number of reads that each unit will receive in the next epoch, on a log(1+x) scale, from the unit's features, its dataset's features, and the classifier's class probabilities. To prevent the predictor from learning to trust in-sample probabilities that are unrealistically sharp, the probabilities it is trained on are produced out-of-fold: four folds grouped by scenario, so that a scenario's probabilities always come from a classifier that never saw it. This is a standard stacking precaution that is easy to forget.

## 4.4 Placement policy: tabular Q-learning with an economic state

For each unit and each epoch the policy chooses a target tier from {HOT, WARM, COLD}. The state combines seven discretised quantities: the unit's current tier (3 values); its *economic density* (6 buckets); the trend of its forecast relative to its slow average (3); the behaviour class (6 classes plus "unknown", 7); a size bucket (3); the pressure on the HOT tier (3); and whether the unit is new (2). The product is 6,804 states, small enough for a table.

The *economic density* deserves a note, because it is the one state variable whose definition changed the outcome of the study. Our first version used the forecast read volume divided by the stored volume. That quantity depends on request size and request rate, which differ by orders of magnitude between, say, a training pipeline reading 400 KB chunks and a key-value store reading 16 KB pages, and a policy trained with the first encoding collapsed on real traces: every unit looked "cold" because its byte ratio fell below the lowest bucket. The version used in this chapter instead defines density as the *expected read time saved per gigabyte per epoch if the unit lived in HOT rather than COLD*:

  ρ_u = r̂_u · (c_COLD(a_u) − c_HOT(a_u)) / s_u (in seconds per GB per epoch),

where r̂_u is the forecast number of reads, and c_t(a) is the cost of one read of size *a* from tier *t*. This number has the same units as the tier prices, so the break-even points are interpretable (a unit is worth paying HOT rent for when its density exceeds roughly 0.6), and it automatically incorporates device latency, which is what dominates small-request workloads. The bucket edges are 0.025, 0.12, 0.4, 1.0 and 3.0 s/GB/epoch.

The reward for a unit-epoch is the negative of what that unit cost: the read time incurred at the tier where it was held during the epoch, plus the stall caused by any migration that placed it there, plus the residency price times its size. Q-values are updated with a learning rate that starts high and decays to a floor of 0.15, a discount factor of 0.6, and ε-greedy exploration from 0.35 to 0.03 over 600 training episodes, each episode being a randomly drawn scenario from a pool of 100.

## 4.5 Hysteresis and capacity arbitration

Two controls keep the learned policy from doing foolish or wasteful things.

*Hysteresis.* A unit may move only if it has dwelled at least two epochs since its last move and the Q-advantage of the new tier over the current one is at least 0.05 (in reward units, i.e. seconds). This prevents flapping when two actions have nearly equal value, and it is the single most effective component in the ablation study (Section 6.2).

*Capacity arbitration.* When several units want the same tier, demotions are executed first to free space, and promotions are then processed in order of decreasing Q-advantage. A promotion that does not fit may evict residents of the tier, but only if the resident's value density, multiplied by an eviction ratio of 1.5, is below the candidate's. So a unit cannot displace something nearly as valuable as itself for a marginal gain.

## 4.6 Content profiling

Although the type of data is not a placement feature, an operator still wants to know what is stored. A small byte-level profiler infers a format from the first few kilobytes of a payload using magic numbers (PNG, JPEG, WAV, ZIP/pickle), the ratio of printable characters, whether the content parses as JSON or as consistent comma-separated rows, entropy, compressibility, and a smoothness test for floating-point series. It is evaluated only on payloads from our own synthesiser and is included as a descriptive component, not a benchmarked one.

## 4.7 Explanations and overhead

Every move is logged with a sentence such as "ds3_text[4] COLD→WARM: behaviour=repeated (88%), predicted 3.1 reads/epoch, density 0.74, trend rising; Q[H/W/C]=[−0.41, −0.19, −0.62]; policy promotion". A small dashboard exposes the live placement map, the decision log and a click-to-explain view. This is not decoration: it is what makes an RL-based controller acceptable to an operator who has to defend its decisions.

The computational overhead is modest. Feature extraction is linear in the number of events and units. The two XGBoost models are queried once per control epoch in batch (and once per ingested unit), the Q-table lookup is constant-time, and in our simulations a full 1,500-tick scenario of about 100 units with all policies replayed in lock-step takes on the order of ten seconds on a single core. At a control interval of seconds to minutes in a real system, the controller would be a negligible load.
