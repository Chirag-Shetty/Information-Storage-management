**Context-aware tiering:** placement of data across storage tiers using only observed access behaviour, rather than data type labels or hand-set priorities.

**Data stall:** time during which an accelerator waits for input data instead of computing.

**Economic density:** the expected read time saved per gigabyte per epoch if a storage unit resides in the fastest rather than the slowest tier; a device-aware measure of how much a unit is worth in fast storage.

**Hysteresis:** a control rule that suppresses a change of state unless it has persisted long enough and promises a large enough gain; here, a minimum dwell time and a minimum Q-value advantage before a unit may move.

**Migration interference:** the fraction of a data copy's duration during which the foreground workload is stalled because the copy competes for the same devices.

**Migration-economics gate:** a hand-written rule that permits a move only if the forecast read-time saving exceeds a multiple of the stall the move would cause.

**Oracle (hindsight) policy:** a reference policy that sees the true future accesses of the next epoch; it bounds placement quality but not job time, because it ignores migration cost.

**Tiered storage:** a hierarchy of storage devices (for example NVMe, SATA SSD, hard disk or object store) that trade capacity and cost against latency and bandwidth.

**Warm-start adaptation:** continuing the training of a pre-trained model on the early history of the system it is deployed on, using only quantities observable in that system.

**Zero-shot transfer:** applying a model trained on one family of workloads to another with no further training.
