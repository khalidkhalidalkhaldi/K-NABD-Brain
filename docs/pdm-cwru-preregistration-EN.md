# Pre-registration — Explainable-by-Construction, Rehearsal-Free Continual Fault Diagnosis in a Spiking Network

**Status:** DRAFT for review, then to be registered on OSF *before any confirmatory run*.
**Author:** Khalid Khalid Alkhaldi — Computer Science and Data Analysis, Applied College, King Faisal University. ORCID: 0009-0001-7540-4048.
**AI-assistance disclosure:** An AI assistant (Claude) helped design the study, proposes mechanisms, and writes code; the author makes all decisions and sets the honesty constraints. This will be disclosed in the paper, as in the author's previous preprints.

---

## 1. Study information

**One-sentence summary.** We test whether a brain-inspired spiking neural network can learn to recognise machine-bearing fault types *one after another* (class-incremental) **without storing any past raw data**, retain the old fault types better than standard baselines, and **explain each decision from its own structure** (which neurons carry which fault), verifiably.

**Why it may matter.** In predictive maintenance, raw vibration data is costly to ship to the cloud (bandwidth, operational privacy), new fault types appear over a machine's life, and operators distrust black-box alarms. A method that is on-device, rehearsal-free, and explainable-*by construction* (not post-hoc) addresses all three at once.

**Honesty note (fixed before any result).** This is a **pre-print, not peer-reviewed**. We expect **relative** advantages (less forgetting, zero storage, faithful attribution), **not** state-of-the-art absolute accuracy. We will report a trivial reference baseline, dataset dependence, and all null results.

## 2. Hypotheses (confirmatory)

- **H1 (retention, rehearsal-free).** In class-incremental bearing-fault diagnosis, the K-NABD method retains higher average accuracy over previously learned fault classes than (a) an adapted EWC baseline and (b) a bounded-replay baseline, while storing **zero** raw samples.
- **H2 (mechanism necessity).** Disabling protection-aware synaptic normalization significantly reduces retention (i.e., it is a necessary component, not decoration).
- **H3 (faithful by-construction explanation — the novel claim).** Silencing the neurons the model attributes to fault class *C* reduces accuracy **on class *C* specifically** (and far more than silencing the same number of random or other-class neurons). This tests whether the model's self-reported "which neurons carry this fault" is faithful.

Exploratory (not confirmatory, will be labelled as such): forgetting/backward-transfer curves, energy/operation counts, robustness to task order and to operating load.

## 3. Design plan

- **Type:** computational experiment (simulation); no human subjects.
- **Substrate:** the author's existing K-NABD spiking network (LIF neurons, Dale's law, STDP, offline "sleep" consolidation, protection-aware normalization, capacity-gated growth), reused unchanged except for the input front-end.
- **Task protocol (class-incremental):** 4 sequential tasks introducing bearing conditions one at a time — Normal → Inner-race fault → Outer-race fault → Ball fault. After each task, no raw data from earlier tasks is kept.
- **Input front-end (frozen in code before confirmation):** each 1024-sample vibration window → magnitude of its real FFT → `log1p` → averaged into **196 frequency bins** → per-window min–max normalisation to [0,1] → rate spike-encoding into 196 thalamic inputs (presentation 100 ms at 2000 Hz), identical to the author's MNIST front-end. Implemented in `experiments/cwru_data.py` and `experiments/prep_cwru.py`.
- **Readout:** nearest-class-mean (cosine) on a small labelled calibration set, identical for all methods (as in prior K-NABD work; this label use is disclosed). Per class per seed: **40 train / 10 calibration / 30 test**, disjoint, seed-controlled.
- **Blinding:** design and plumbing use *dev* seeds **{0, 5}** only (used so far for synthetic and real-data pipeline checks, with **no accuracy computed**); confirmation uses **held-out seeds {100–109}, never used during design**.

## 4. Sampling plan

- **Data:** Case Western Reserve University (CWRU) Bearing Data Center (public), 12 kHz Drive-End, 0 HP load, fault diameter 0.007″. Files: **97** (Normal — recorded at 48 kHz, decimated ×4 by block-mean to 12 kHz so all classes share one effective rate), **105** (Inner-race), **130** (Outer-race @6:00), **118** (Ball). Windows of 1024 samples, hop 512 (50% overlap), balanced to **118 segments per class** (472 total). A second dataset (e.g., Paderborn) may be added as a labelled *replication*, reported separately.
- **Data status (honest, at registration time):** the four files above have been **downloaded and preprocessed into features**, and the segment/feature pipeline is **frozen in code**. **No** prediction-vs-label accuracy, **no** method comparison, and **no** H1/H2/H3 statistic has been computed on these data. Confirmation has not been run.
- **Seeds / stopping rule:** fixed held-out confirmation seeds **{100–109} (10 seeds)**, decided before running; no seed added or dropped after seeing results. Analysis is run **once** after all seeds complete.

## 5. Variables

- **Manipulated:** method arm {K-NABD, adapted EWC, bounded replay, no-sleep ablation, protection-off ablation}; for H3, the neuron set silenced {attributed-to-C, random, other-class}.
- **Measured:** average accuracy over seen classes; per-task retention; class-specific accuracy drop under silencing; (exploratory) operations/energy counter, forgetting measure.

## 6. Analysis plan

- Per-seed comparisons; significance via the author's own distribution-free tests (sign-flip / rank), with **Holm** correction across the confirmatory hypotheses.
- **Support criteria, fixed in advance (concrete):**
  - **H1** supported iff mean retention (accuracy over seen classes) of K-NABD exceeds **each** of adapted-EWC and bounded-replay on **≥ 8 of 10** held-out seeds, with Holm-adjusted sign-flip *p* < 0.05, while K-NABD stores **0** raw samples (true by construction).
  - **H2** supported iff removing protection-aware normalisation lowers mean retention by **≥ 2 percentage points** with Holm-adjusted *p* < 0.05.
  - **H3** supported iff silencing the neurons attributed to class *C* drops class-*C* accuracy more than silencing the same number of random **and** other-class neurons, with the drop in the same direction on **≥ 18 of ≥ 20** silencing trials and sign-flip *p* < 0.05.
- **Nulls:** any hypothesis that fails is reported in full, with numbers, in the paper (this is a feature, not a failure).

## 7. Related work to cite (so we never claim "first")

Class-incremental / continual fault diagnosis: UCILN; SCLIFD; RESNFT ("reserving embedding space for new fault types"); DGGN (few-shot class-incremental); cross-domain CL for rotating machinery. SNN fault diagnosis: MRA-SNN; SparrowSNN; intershaft-bearing ISNN. Rehearsal-free / source-free CL: GLCTN; adaptive-weight-modulation zero-forgetting; SRTFD. Explainable fault diagnosis (all post-hoc — our contrast): SHAP, Grad-CAM, Integrated Gradients, SHEP, CS-SHAP, Decker et al. ("does your model think like an engineer"). SNN continual-learning surveys: Minhas et al. (IEEE Access); EdgeSNN.

**Framing rule:** our difference is the *combination* — spiking + rehearsal-free + explainable **by construction** — demonstrated and measured, with every neighbour cited. Never a bare "first".

## 8. Limitations (stated up front)

Toy scale and simulation only; absolute accuracy expected below a trivial reference; adapted (not state-of-the-art) baselines; a single dataset family at first; gains likely dataset- and load-dependent. No safety-critical claim is made.
