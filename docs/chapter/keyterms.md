**Context-aware tiering:** placing data across storage tiers based only on observed access behaviour, not on data-type labels or hand-set priorities.

**Data stall:** time an accelerator spends waiting for input data instead of computing.

**Economic density:** the read time a storage unit would save per gigabyte per epoch if it sat in the fastest tier rather than the slowest; a device-aware measure of how much a unit is worth in fast storage.

**Hysteresis:** a control rule that blocks a change of state unless the change has persisted long enough and promises a large enough gain. Here it means a minimum dwell time and a minimum Q-value advantage before a unit may move.

**Migration interference:** the fraction of a data copy's duration during which the foreground workload stalls, because the copy competes with it for the same devices.

**Migration-economics gate:** a hand-written rule that allows a move only if the forecast saving in read time exceeds a multiple of the stall the move would cause.

**Oracle (hindsight) policy:** a reference policy that knows the true accesses of the next epoch. It bounds placement quality but not job time, because it ignores migration cost.

**Tiered storage:** a hierarchy of storage devices (for example NVMe, SATA SSD, hard disk or object store) that trade capacity and cost against latency and bandwidth.

**Warm-start adaptation:** continuing to train a pre-trained model on the early history of the system it is deployed in, using only quantities that system can observe.

**Zero-shot transfer:** applying a model trained on one family of workloads to another without any further training.
