# Predictive Maintenance with K-NABD — Rehearsal-Free, Explainable Continual Bearing-Fault Diagnosis

A preregistered study testing whether the K-NABD spiking engine can learn bearing-fault classes **one after another**
(class-incremental), **storing zero raw samples**, while (a) retaining earlier faults and (b) giving an explanation that is
**faithful by construction** (tested by occlusion), on the public CWRU bearing dataset.

- **Preregistration (locked before the run):** https://osf.io/pqw48
- **Preprint / DOI:** https://doi.org/10.5281/zenodo.25792702 &nbsp;(concept DOI for all versions: `10.5281/zenodo.25792701`)
- **Honesty:** we do **not** claim state-of-the-art accuracy or to be "first". We test and measure a *combination*
  (spiking + rehearsal-free + by-construction explanation) and report every result, including nulls. This is a
  demonstration-scale simulation, not a safety-critical claim. An AI assistant (Claude) helped design the study, proposed
  mechanisms and wrote code; the author makes all decisions (see the paper's disclosure).

## Headline results (confirmatory run, held-out seeds {100–109})
Two of three preregistered hypotheses are confirmed; all results, nulls included, are in the [paper](../paper/pdm-cwru-preprint-EN.md).
- **H1 (rehearsal-free retention) ✓** — K-NABD reaches **76.5%** final accuracy storing **zero** raw samples, beating adapted EWC (65.3%, +11.3 pp, 8/10 seeds, Holm p=0.016) and a 200-sample replay baseline (52.2%, +24.3 pp, 10/10, p=0.008).
- **H2 (protection needed) ✓** — removing protection-aware normalization costs **15.3 points** (10/10, p=0.008).
- **H3 (by-construction faithfulness) — partial** — attributed units carry far more class evidence than random (deletion drops accuracy 78% vs 31%), but the strict three-way criterion was not met (16/40, floor saturation).

## What's here
| File | Purpose |
|---|---|
| `experiments/prep_cwru.py` | Convert raw CWRU `.mat` files → `data/cwru/cwru_segments.npz` (NumPy + zlib only). |
| `experiments/cwru_data.py` | Load segments → 196 FFT features in [0,1]. |
| `experiments/pdm_cwru.py` | The experiment: 5 method arms, H1/H2/H3, sign-flip + Holm statistics. |
| `experiments/make_demo_bundle.py` | Generate `tools/demo_bundle.json` for the interactive demo. |
| `tools/live_pdm.html` | Live dashboard shown during the confirmatory run. |
| `tools/demo_pdm.html` | Interactive demo: diagnose → explain (occlusion) → learn without storage. |

## Reproduce
```bash
# 1) Python env (CPU-only; NumPy, no SciPy needed)
python -m venv .venv && . .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install numpy

# 2) Get the data (public): download these 12 kHz Drive-End files (0 HP, 0.007") from the
#    CWRU Bearing Data Center into data/cwru/raw/ :  97 (Normal), 105 (Inner), 130 (Outer@6), 118 (Ball)
#    https://engineering.case.edu/bearingdatacenter
python -m experiments.prep_cwru          # → data/cwru/cwru_segments.npz

# 3) Plumbing check (synthetic data = NOT a result)
python -m experiments.pdm_cwru --smoke

# 4) The single confirmatory run on the held-out seeds {100..109}
python -m experiments.pdm_cwru --run

# 5) Analyse once → output/pdm_analysis_confirm.json
python -m experiments.pdm_cwru --analyze --tag confirm

# 6) (optional) interactive demo bundle, then open tools/demo_pdm.html via a local server
python -m experiments.make_demo_bundle
```

## Method in one line
Rate-encode FFT features → K-NABD spiking cortex (LIF, Dale's law, STDP, sleep consolidation, protection-aware
normalization, capacity-gated growth) → nearest-class-mean cosine readout (identical across all arms). Arms:
`ours`, `no_sleep`, `ewc`, `no_protect`, `replay200`.

## License
Code: **MIT**. Paper & figures: **CC-BY 4.0**. CWRU data is the property of Case Western Reserve University (public, cited).
