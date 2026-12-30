# Explainable-by-Construction, Rehearsal-Free Continual Fault Diagnosis in a Spiking Network (K-NABD on CWRU bearings)

**Author:** Khalid Khalid Alkhaldi (ORCID 0009-0001-7540-4048)
**Preregistration:** OSF — https://osf.io/pqw48 (registered 2026-12-29, before the confirmatory run)
**Status:** DRAFT (results filled). Numbers below are from the single confirmatory run on held-out seeds {100–109},
completed 2026-12-30, via `experiments/output/pdm_analysis_confirm.json`. This is a preprint, not peer-reviewed.

> **Honesty note (fixed before results):** we expect *relative* advantages, not absolute state-of-the-art accuracy;
> we report a trivial reference baseline, dataset dependence, and every null result in full; we never claim to be
> "first". The contribution is the *combination* — spiking + rehearsal-free (zero storage) + explainable by
> construction — demonstrated and measured, with neighbours cited.

---

## Abstract
Rotating-machinery diagnosis must learn new fault types over a machine's life without forgetting old ones, ideally
without storing past data and with explanations an engineer can trust. We test whether a brain-inspired spiking network
(K-NABD) — with offline "sleep" consolidation, protection-aware synaptic normalization, and capacity-gated growth — can
learn the four CWRU bearing classes one at a time while storing **zero raw samples**, read out by a nearest-class-mean
classifier shared identically across all method arms. Under a preregistration (OSF osf.io/pqw48) with held-out seeds
{100–109} and distribution-free sign-flip tests with Holm correction, **two of three** hypotheses are confirmed.
**H1 (rehearsal-free retention):** K-NABD reaches **76.5%** final accuracy, beating an adapted EWC baseline (65.3%,
+11.3 pp, 8/10 seeds, Holm p=0.016) and a replay baseline that stores 200 raw samples (52.2%, +24.3 pp, 10/10, p=0.008)
— while storing none. **H2 (protection needed):** removing protection-aware normalization costs **15.3 points** (10/10,
p=0.008). **H3 (by-construction faithfulness)** is only **partially** supported: units the model attributes to a class
carry far more class evidence than random units (deletion drops accuracy 78% vs 31%), but the strict preregistered
three-way criterion (beating random **and** other-class on ≥18/20 trials) was **not** met (16/40), because the drops
saturate at the accuracy floor. Absolute accuracy is modest and this is a demonstration-scale simulation on one dataset
family, not a safety-critical claim. We report every result, nulls included, and claim novelty only for the measured
*combination* (spiking + rehearsal-free + by-construction explanation), not priority.

## 1. Introduction
Rotating machinery is monitored by vibration; new fault types appear over a machine's life, and a diagnostic model
must learn each new fault **without forgetting** the ones it already knows. Standard deep models forget catastrophically
unless old data is stored and replayed — which is often impossible (privacy, storage, or the data simply no longer
exists). Two further properties matter in practice: the model should run cheaply at the edge, and its decisions should
be **explainable** to a maintenance engineer, not a black box rationalised after the fact.

We study whether a brain-inspired **spiking neural network (K-NABD)** can learn bearing-fault classes one after another
(class-incremental), **storing zero raw samples**, while (a) retaining earlier faults better than adapted baselines, and
(b) offering an explanation that is **faithful by construction** rather than post-hoc. We test this on the public CWRU
bearing dataset. We do **not** claim state-of-the-art accuracy; we test whether the *combination* of properties holds and
measure it honestly under a preregistered protocol.

**Contributions.** (1) A rehearsal-free, zero-storage continual fault-diagnosis method built on a spiking engine with
sleep consolidation, protection-aware synaptic normalization, and capacity-gated growth. (2) A preregistered evaluation
(OSF: osf.io/pqw48) with held-out confirmation seeds and distribution-free tests with Holm correction. (3) An
occlusion-based test of whether the units the model attributes to a class actually carry that class's evidence.

## 2. Related work
*(Neighbours from a focused search across English, Chinese and French literature and thesis repositories (theses.fr / HAL);
positioning, not an exhaustive survey. Full entries in §References; the prior-art search log is provided as supplementary material.)*

**Spiking networks for bearing-fault diagnosis and predictive maintenance.** SNNs have been applied to bearing faults with
local-mean-decomposition features and a tempotron rule on CWRU/MFPT [1], and in hybrid end-to-end pipelines aimed at varying
speed and load [2]. For predictive maintenance specifically, a recurrent SNN monitors industrial pumps at low power [3], an
earlier balanced SNN performs unsupervised vibration-anomaly detection on neuromorphic hardware [4], and edge-oriented
spiking frameworks target on-device low-power sensing [5]. A 2024 survey reviews brain-inspired SNNs for industrial fault
diagnosis and explicitly notes that SNN **interpretability** remains an open research direction [6].

**Rehearsal-free / exemplar-free continual fault diagnosis.** Recent methods learn new fault classes without replaying raw
samples by keeping compact per-class prototypes or statistics: a topology-guided prototype network (PTGPN) [7], an adaptive
prototype correction and separation network (APCSN) [8], and adaptive feature-consolidation approaches that *reduce* (not
eliminate) stored data [9]. These are **non-spiking**; like ours they avoid raw-sample replay, so we treat them as our
closest neighbours and are careful **not** to claim uniqueness on "zero storage" alone — our distinction is the spiking
substrate with biological consolidation plus by-construction explanation, not storage count per se.

**Continual learning in spiking networks (general).** Outside fault diagnosis, work shows spike coding alone does **not**
prevent catastrophic forgetting and that storing a few samples helps [10]; biologically motivated remedies include
metaplasticity with consolidation [11] and context gating combining local and global plasticity [12], surveyed for
Hebbian/STDP systems in [13]. This is direct evidence that rehearsal-free continual learning in a spiking substrate is
**technically hard**, which helps explain why the combination we test is uncommon rather than merely overlooked.

**Explainability for fault diagnosis.** Most explanations are **post-hoc** on trained (non-spiking) models — SHAP-based
pipelines [14], Grad-CAM-style attribution [15], and spectral features narrated by large language models [16]. Our contrast
is an explanation read directly from the model's own discriminative units and tested by occlusion.

**The gap.** Across these threads — and the separate surveys on explainable predictive maintenance [17] and continual
learning for predictive maintenance [18] — we did **not** find, in English, Chinese or French sources, a single system that
combines a spiking substrate, rehearsal-free (zero-raw-storage) class-incremental learning, and by-construction explanation,
evaluated under preregistration. We state this only as "to our knowledge", cite neighbours, and test the combination rather
than claim to be first.

## 3. Methods
### 3.1 The K-NABD engine (reused as-is)
A pure-NumPy/CPU spiking network: leaky integrate-and-fire neurons under Dale's law, STDP plasticity, synaptic
normalization, an offline "sleep" consolidation phase that protects important synapses, protection-aware normalization,
capacity-gated growth of new units, and a provenance/audit trail. The engine is **unchanged** for this study; we add only
the data pipeline, the task protocol, and the evaluation. Thalamus→sensory-cortex projection carries 196-feature input to
a 200-unit cortical population.

### 3.2 Data (CWRU, public)
Case Western Reserve University Bearing Data Center. Four 12 kHz Drive-End recordings at 0 HP load, 0.007" fault diameter:
file 97 (Normal, recorded at 48 kHz and **decimated by block-mean ×4 to an effective 12 kHz** so all classes share one
sampling rate), 105 (Inner-race), 130 (Outer-race @6 o'clock), 118 (Ball). Each recording is segmented into windows of
**1024 samples, hop 512 (50% overlap)**; windows per class are balanced to the minimum across files: **118 per class, 472
total**. No human subjects; segmentation/extraction code frozen before the confirmatory run.

### 3.3 Features (frozen)
Each 1024-sample window → magnitude of the real FFT → `log1p` → averaged into **196 frequency bins** → per-window min-max
to [0,1]. Identical for all method arms. Rate-encoded to spikes at 2000 Hz over a 100 ms presentation.

### 3.4 Task protocol
Class-incremental: tasks arrive in the fixed order Normal → Inner → Outer → Ball. Per held-out seed and class: **40 train
/ 10 calibration / 30 test** segments (disjoint, seed-controlled). After each task we record accuracy over all classes
seen so far (retention); at the end, accuracy over all four.

### 3.5 Readout (identical across arms)
Nearest-class-mean on cortical responses: each class's template = normalized mean cortical response on its calibration
set; a test sample is assigned the class of maximum cosine similarity. The **same** readout is used for every method, so
differences reflect what the network retained, not the classifier.

### 3.6 Method arms
- **ours (K-NABD):** sleep consolidation + protection-aware normalization + capacity-gated growth + important memories.
- **no_sleep:** ablation — no offline consolidation.
- **ewc:** adapted Elastic Weight Consolidation (a known regularisation baseline).
- **no_protect:** ours with protection-aware normalization **off** (the H2 ablation).
- **replay200:** stores up to **200 raw samples** and replays them (contrast: ours stores **0**).

### 3.7 Hypotheses and pre-set support criteria (from the preregistration)
- **H1 (retention, rehearsal-free):** ours > EWC **and** ours > replay200 on ≥8/10 seeds, Holm-adjusted sign-flip p<0.05,
  while ours stores 0 raw samples.
- **H2 (protection needed):** removing protection-aware normalization lowers mean retention by ≥2 percentage points,
  Holm-adjusted p<0.05.
- **H3 (faithful by construction):** silencing the units *attributed* to class C drops class-C accuracy more than silencing
  the same number of random **and** other-class units, same direction on ≥18 of ≥20 trials, sign-flip p<0.05.

### 3.8 H3 attribution and silencing probe (finalized on dev seeds; see the development-decisions log, supplementary)
"Units attributed to class C" = the top-20 cortical units by a **discriminative** score (mean response to C minus mean
response to the other classes), because the cosine readout normalises magnitude, so high-for-all (background) units are not
explanatory. Silencing is an **occlusion/deletion** test: those units' evidence is removed from the class's own test
samples only (templates kept intact), and the drop in that class's accuracy is compared against random units and against
units discriminative for other classes. This probe was finalized on dev seeds {0,5} **before** any confirmatory seed; it is
disclosed as a documented clarification of the (deliberately general) registered wording.

### 3.9 Statistics
Within-seed paired differences; distribution-free exact **sign-flip (permutation)** tests, not t-tests (small n, no
normality assumption); family-wise error across H1/H2/H3 controlled with **Holm** correction. Simulation is deterministic
given a seed; no iterative fitting, so no convergence criteria.

## 4. Experimental setup
Development/plumbing used only seeds {0,5}; **confirmation is pre-fixed to seeds {100–109}**, all ten run and analysed once
after completion. No seed added or dropped; no interim analysis used to stop. CPU-only, single-threaded NumPy. Code and the
exact pipeline, decision margins and seeds are in the author's repository.

## 5. Results
*(All numbers from `experiments/output/pdm_analysis_confirm.json`, 10 seeds {100–109}, not hand-edited.)*

**Table 1. Final retention over all four classes (mean over 10 seeds).**

| Method | Stores raw? | Mean final accuracy |
|---|---|---|
| **ours (K-NABD)** | **0 samples** | **76.5%** |
| no_sleep | 0 | 50.9% |
| ewc | 0 | 65.3% |
| no_protect | 0 | 61.3% |
| replay200 | up to 200 (160 used) | 52.2% |

- **H1 (retention, rehearsal-free): supported ✓** — ours > EWC on **8/10** seeds (mean +11.3 pp, Holm p=0.016), ours >
  replay200 on **10/10** seeds (mean +24.3 pp, Holm p=0.008); ours stored **0** raw samples vs replay's **160**.
- **H2 (protection needed): supported ✓** — removing protection-aware normalization lowers mean retention by **15.3 pp**
  (10/10 seeds, Holm p=0.008).
- **H3 (faithful by construction): not supported (strict) ✗** — attributed-unit deletion hurts most on only **16/40**
  trials (Holm p=1.0). **However**, deleting attributed units drops class accuracy **78.2%** on average, versus **31.1%**
  for random units and **47.3%** for other-class units: the attribution is clearly **faithful relative to random**, but the
  strict three-way ranking is not met because drops saturate at the floor (attributed vs other-class ties).

**Forgetting curves (exploratory; mean over 10 seeds — accuracy over all classes seen so far, after each task; the first
point is undefined with a single class).** The readout is a separate pass that advances network state, so the final point
can differ slightly from Table 1.

| Method | after Inner | after Outer | after Ball |
|---|---|---|---|
| ours | 89.5% | 79.4% | 76.5% |
| ewc | 87.7% | 76.4% | 62.6% |
| no_protect | 85.0% | 71.2% | 62.1% |
| no_sleep | 79.7% | 64.1% | 51.1% |
| replay200 | 78.8% | 63.8% | 51.7% |

Growth never triggered (0 new units for any arm), so K-NABD's retention came from consolidation and protection, not
capacity expansion.

## 6. Discussion
The two mechanism hypotheses hold clearly. K-NABD retains earlier bearing faults better than both an adapted EWC baseline
and a replay baseline, **while storing no raw data at all** — the central claim of a rehearsal-free continual diagnoser.
The protection ablation shows this is not incidental: protection-aware normalization contributes ~15 points, and the
readout is identical across arms, so the advantage reflects what the network *retained*, not a better classifier. Because
no new units were grown, the retention is a property of consolidation and protection rather than added capacity.

The explanation result is more nuanced, and we report it plainly. The units the model marks as a class's evidence are
clearly not arbitrary: deleting them collapses that class's accuracy far more than deleting random units (78% vs 31%). But
our preregistered, deliberately strict test also required attributed units to beat units discriminative for *other* classes
on almost every trial, and that was not met (16/40): once a class's evidence is deleted, its accuracy falls to the floor,
where it ties with other strong deletions, so the three-way ranking saturates. We therefore claim faithfulness **relative
to random** — a real, measurable by-construction signal — but **not** the stronger ranking we preregistered. This is a
limitation of the metric (saturation) and/or the attribution's specificity, and a clear target for future work (graded
rather than binary occlusion; per-sample attribution).

Absolute accuracy (76.5%) is modest and below what tuned supervised CNNs reach on CWRU with all classes available at once;
that is expected and is not our claim. The value here is **retention without storage** plus an explanation **wired into the
model**, demonstrated under preregistration. Whether it transfers beyond this controlled dataset — to field data with
noise, load drift and new sensors — is untested and is the main open question.

## 7. Limitations and planned work
Toy/demonstration scale and simulation only; absolute accuracy expected below a trivial reference; adapted (not
state-of-the-art) baselines; a single dataset family at first; gains likely dataset- and load-dependent. **No
safety-critical claim is made.**

**Planned follow-up — a direct CNN baseline.** The EWC and replay arms here already stand in for the two standard
continual-learning strategies (regularisation and rehearsal) as applied to conventional networks. A dedicated comparison
against a **1-D CNN architecture placed under the identical class-incremental, zero-storage protocol** (same features,
splits, seeds and nearest-class-mean readout) is left to a planned, separately preregistered follow-up (a "v2"). We
expect such a CNN to forget strongly without replay; including it as a fifth architecture would further strengthen the
case, but it is beyond this registered study and is not required for the present claims. We note explicitly that CNNs
trained on all classes at once with full data reach far higher absolute accuracy on CWRU — that is a *different, easier*
setting and not a fair comparison to rehearsal-free continual learning.

## 8. Honesty & AI-assistance disclosure
An AI assistant (Claude) helped design the study, proposed mechanisms (protection-aware normalization; the by-construction
attribution test) and wrote the code; the author makes all decisions and sets the honesty constraints. Disclosed here and
in the preregistration.

## 9. Reproducibility
Preregistration and all materials: OSF **osf.io/pqw48**. Code: the author's K-NABD repository (`experiments/pdm_cwru.py`,
`experiments/cwru_data.py`, `experiments/prep_cwru.py`). Confirmation seeds {100–109}; feature pipeline and decision
margins frozen before the run.

## References
*(Entries verified by identifier/URL during the prior-art search of 2026-12-30; author lists to be completed to the target
venue's style before submission. Each is a neighbour, not a same-combination precedent.)*

1. A spiking neural network-based approach to bearing fault diagnosis. *Biomedical Signal Processing and Control* / ScienceDirect, PII S0278612520301138. https://www.sciencedirect.com/science/article/abs/pii/S0278612520301138
2. Toward End-to-End Bearing Fault Diagnosis for Industrial Scenarios with Spiking Neural Networks. arXiv:2408.11067. https://arxiv.org/abs/2408.11067
3. Spiking Neural Networks for Low-Power Vibration-Based Predictive Maintenance. arXiv:2506.13416. https://arxiv.org/abs/2506.13416
4. Online Detection of Vibration Anomalies Using Balanced Spiking Neural Networks. arXiv:2106.00687. https://arxiv.org/abs/2106.00687
5. EdgeSpike: Spiking Neural Networks for Low-Power Autonomous Sensing in Edge IoT Architectures. arXiv:2604.27004. https://arxiv.org/abs/2604.27004
6. Brain-Inspired Spiking Neural Networks for Industrial Fault Diagnosis: A Survey, Challenges, and Opportunities. arXiv:2401.02429. https://arxiv.org/abs/2401.02429
7. A new prospective topology-guided prototype network for exemplar-free continual fault diagnosis of rolling bearing (PTGPN). *Science China Technological Sciences*, DOI 10.1007/s11431-025-3252-4. https://link.springer.com/article/10.1007/s11431-025-3252-4
8. Exemplar-free class-incremental learning for rotating machinery fault diagnosis via adaptive prototype correction and separation network (APCSN). ScienceDirect, PII S1474034625003131. https://www.sciencedirect.com/science/article/abs/pii/S1474034625003131
9. Adaptive incremental diagnosis model for intelligent fault diagnosis with dynamic weight correction. *Reliability Engineering & System Safety* / ScienceDirect, PII S0951832023006191. https://www.sciencedirect.com/science/article/abs/pii/S0951832023006191
10. Continuous learning of spiking networks trained with local rules. arXiv:2111.09553. https://arxiv.org/abs/2111.09553
11. TACOS: Task Agnostic Continual Learning in Spiking Neural Networks. arXiv:2409.00021. https://arxiv.org/abs/2409.00021
12. Context Gating in Spiking Neural Networks: Achieving Lifelong Learning through Integration of Local and Global Plasticity. arXiv:2406.01883. https://arxiv.org/abs/2406.01883
13. Continual Learning in Bio-plausible Spiking Neural Networks with Hebbian and Spike Timing Dependent Plasticity: A Survey and Perspective. arXiv:2407.17305. https://arxiv.org/abs/2407.17305
14. An Explainable AI-Based Fault Diagnosis Model for Bearings. *Sensors*, PMC8231543. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8231543/
15. An interpretable fault diagnosis method for rolling bearings (Grad-CAM++ on 1D-CNN-BiLSTM). Patent CN114372492A. https://patents.google.com/patent/CN114372492A/en
16. A Spectral Interpretable Bearing Fault Diagnosis Framework Powered by Large Language Models. PMC12197280. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12197280/
17. Explainable Predictive Maintenance: A Survey of Current Methods, Challenges and Opportunities. arXiv:2401.07871. https://arxiv.org/abs/2401.07871
18. Continual Learning for Predictive Maintenance: Overview and Challenges. arXiv:2301.12467. https://arxiv.org/abs/2301.12467

**Dataset.** Case Western Reserve University Bearing Data Center (public). https://engineering.case.edu/bearingdatacenter
