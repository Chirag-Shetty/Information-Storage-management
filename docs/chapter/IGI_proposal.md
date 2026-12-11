# Chapter Proposal

**Book:** Expanding the Value Proposition of Applied AI (IGI Global; editor: Dr. Shalin Hai-Jew)

**Proposed chapter title:** What Does Learning Add to Data Tiering? Measuring the Value of AI in the Storage Layer of Machine-Learning Pipelines

**Authors:** Chirag S. Shetty (corresponding), Chetan M. Patil, G. C. Nikhil, Chaitanya Sadakshari, Rajashree Shettar
Department of Computer Science and Engineering, RV College of Engineering, Bengaluru, India
chiragsshetty.cs23@rvce.edu.in | rajashreeshettar@rvce.edu.in

**Fits the call's themes:** assessing AI value; justifying the cost of using AI; value proposition of operationalized AI; AI systems; AI in future predictions; case studies in applied AI; downsides and risks.

---

## 1. Mission of the chapter

The case for using AI is usually made by showing that a learned system beats a weak baseline. That shows a model *works*; it does not show it is *worth it*. A deployed model costs engineering time, training data, monitoring and re-training, and it is harder to explain and to debug than the rule it replaces. Its value is only the margin it gains over the *best simple alternative*, minus those costs. This chapter measures that margin carefully in one concrete, economically important setting and uses the result to show readers how to assess the value of applied AI in their own systems.

The setting is data placement for machine-learning pipelines. Training jobs read datasets, shards and checkpoints from storage tiers that differ greatly in speed and price: a small, expensive local NVMe tier and large, cheap network or object storage. When the accelerator waits for data, the most expensive resource in the pipeline sits idle. Deciding which data should sit on the fast tier is therefore a recurring decision with a direct cost, and it is a natural candidate for "add AI": forecast demand with a learned model and let a reinforcement-learning (RL) agent decide where each piece of data should live.

We built such a system and then asked, component by component, what the AI actually adds. The chapter is written for researchers, practitioners and students who must decide whether to put machine learning into an infrastructure decision, and it gives them both a worked answer and a method for obtaining their own.

## 2. What the chapter contains

**The system.** A context-aware tiering framework with four parts: (i) online, label-free features that describe how each dataset is being accessed; (ii) a gradient-boosted (XGBoost) classifier that labels each dataset's behaviour (sequential scan, hot working set, bursty, dormant and so on); (iii) an XGBoost forecaster of next-epoch reads for each storage unit; and (iv) a tabular Q-learning agent that chooses a tier for each unit. Its state is expressed in economic terms (expected read time saved per gigabyte), and hysteresis and capacity arbitration guard it. Every component is small enough to inspect, and every placement decision can be explained in a sentence.

**The value test.** Instead of comparing only against textbook caches, we built the strongest non-AI alternatives we could. These are a heat-ranking policy and a forecast-ranking policy, each with a hand-written "is this move worth its cost?" gate. The two isolate the contribution of each learned component. Ten policies are compared in total, including LRU, LFU, FIFO, static placement, a fixed type rule and a hindsight oracle.

**The evidence.** Evaluation covers 30 held-out synthetic scenarios; a second, structurally different workload generator that the system never saw during design (a distribution-shift test); a sensitivity study over compute speed, migration interference, fast-tier size and cold-tier bandwidth; and three real traces: VMware virtual-disk I/O, a production Twitter cache cluster, and a multi-stage PyTorch training job that we recorded ourselves. All code, traces and scripts are released for reproduction.

## 3. Main findings (the value proposition, stated honestly)

1. **Against weak baselines, AI looks transformative.** The framework completes jobs 59–66% faster than LRU, LFU and FIFO, moves about 23 times less data, and is 8% faster than a fixed type rule.
2. **Against a strong simple baseline, the margin nearly disappears.** The RL agent ties a learned forecast plus a hand-written migration-cost gate (131.2 s against 131.5 s). Under distribution shift, the gated forecast is 14.5% faster than the RL policy. The behaviour classifier helps explain decisions but gives no measurable job-time benefit.
3. **Most of the value comes from pricing the cost of moving data, not from learning itself.** Policies that move data on every access lose heavily when migrations stall the foreground. On the Twitter trace they move 13 TB to serve a 16 GB dataset. A few dozen lines of non-AI code that price each move capture most of the gain.
4. **Learned policies do not transfer for free.** Zero-shot transfer to real traces fails. Re-fitting on the system's own history rescues performance on one trace and hurts it on another, so the cost of re-training and monitoring is part of the real price of the AI option.
5. **Where learning does pay.** The forecaster is the component with clear value: it is the ingredient that makes the simple gate work. RL's one reproducible advantage is lower loading latency, which matters when tail latency, rather than total job time, is the objective.

## 4. Contribution to the book

The book asks how people justify the cost of AI and assess its value. Most chapters will do this at the level of organisations and users. This chapter does it at the level of a single engineering decision, quantitatively, and includes the cases where the AI does not earn its keep. It offers readers:

- **A reusable value-assessment protocol for applied AI.** Compare against the strongest simple alternative, not the weakest. Ablate each learned component. Test under distribution shift and on real data. Count the operating costs (re-training, monitoring, explanation) against the measured gain.
- **A concrete case study with negative as well as positive results**, which the applied-AI literature under-reports and practitioners need.
- **Practical recommendations** on when to deploy learned tiering, when a forecast with a cost gate is enough, and when static placement is the right answer.

## 5. Tentative outline

1. Introduction: the cost of data stalls and the "add AI" temptation
2. Background: data stalls in ML pipelines; caching and tiering policies; learned caching; RL in systems
3. Problem formulation: storage and timing model, objective, what the policy may observe
4. The context-aware tiering framework: features, classifier, forecaster, Q-learning policy, hysteresis, explanations and overhead
5. Methodology: simulator and what is and is not measured; workloads; policies; protocol for real traces; statistics; reproducibility
6. Results: held-out scenarios and ablations; sensitivity; distribution shift; real traces; a real PyTorch job
7. Discussion: what the evidence supports, why RL does not clearly win, when tiering is worth deploying at all, threats to validity
8. Solutions and recommendations: a value-assessment checklist for applied AI in infrastructure
9. Future research directions
10. Conclusion

Key terms and definitions, references and an appendix (reproduction instructions) follow the chapter. Planned length: about 12,000 words, with 6–7 figures and 9 tables.

## 6. Status

The experiments are complete and a full draft exists. The chapter can be delivered well before the 15 April 2027 deadline and adapted to the editor's guidance on emphasis.
