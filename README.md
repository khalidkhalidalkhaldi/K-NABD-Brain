# K-NABD Brain — data-free continual learning in a spiking network

Code, pre-registrations and raw run logs for the paper
**“Data-Free Continual Learning in a Spiking Network via Targeted Sleep Consolidation and Protection-Aware Normalization: A Pre-registered Evaluation”**
by Khalid Khalid (King Faisal University). Preprint on Zenodo: **https://doi.org/10.5281/zenodo.23779408** (all versions; v1 is
10.5281/zenodo.23779409, CC BY 4.0). A copy of the paper is in [`paper/paper.pdf`](paper/paper.pdf).

**Want to learn from it, not just read it?** See [`LEARN.md`](LEARN.md) (Arabic + English): five short lessons in a notebook
([`learn/K-NABD_lessons.ipynb`](learn/K-NABD_lessons.ipynb)) that run in a few minutes, need no dataset, and end with the model explaining
why it knows what it knows. It is an educational simulator, not a product.

**How to cite**

> Khalid, K. (2026). *Data-Free Continual Learning in a Spiking Network via Targeted Sleep Consolidation and Protection-Aware Normalization:
> A Pre-registered Evaluation* [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.23779408

A small, biologically constrained spiking network (LIF neurons, Dale’s principle, triplet STDP) learns a sequence of lessons and stores **no training data**.
After each lesson, an offline “sleep” phase consolidates only the synapses leaving each stored memory’s input cells, and a **protection-aware synaptic
normalization** keeps the consolidated part of every synapse out of the competition for the neuron’s weight budget (`nabd/network.py`,
`normalize_incoming`).

**Honest scope.** This is a simulation in Python/NumPy. Absolute accuracy is low: a raw-pixel nearest-class-mean reference with no learning beats the
network. The claims concern the *relative* behaviour of sequential learners under identical constraints. Baselines (EWC, replay) are adapted to an
unsupervised spiking network. See the paper’s limitations section.

## Main results (all pre-registered, held-out seeds)
| Comparison (10 held-out seeds each) | Result |
|---|---|
| MNIST, ours vs EWC tuned on MNIST (seeds 241–250) | 54.7% vs 36.4% (+18.3 points, 10/10 seeds) |
| MNIST, random task orders (seeds 251–260) | 54.2% vs 37.1% (+17.1, 10/10) |
| Fashion-MNIST, ours vs EWC re-tuned (seeds 261–270) | 46.7% vs 42.2% (+4.5, 9/10) |
| Ablation: standard instead of protection-aware normalization (seeds 31–40) | 55.7% → 33.6% (−22.1, 10/10) |
| Label-free memory selection, Fashion-MNIST (secondary) | 51.6% (best method) |

## Repository layout
| Path | Contents |
|---|---|
| `nabd/` | The simulator: network, STDP, sleep, memory store, growth, provenance audit, sparse engine, statistics, dataset loaders |
| `experiments/` | One script per experimental phase (`phaseNN_*.py`) |
| `experiments/output/` | The original per-run logs (`*.jsonl`) and analysed results (`*_results.json`) of every run reported in the paper |
| `docs/PHASE*_PREREG.md` | Pre-registrations, written before each confirmatory run (in Arabic) |
| `docs/PHASE*_RESULTS.md` | Results as reported at the time (in Arabic), including null and negative results |
| `tests/` | 101 automated tests |
| `paper/` | The paper (HTML source and PDF) and `build_figures.py`, which draws the figures directly from the run logs |
| `legacy/K-NABD_v0.py` | The author’s original single-neuron prototype |
| `tools/` | Helpers: keep the PC awake during long runs, and a live progress page (`live.html`) |

The pre-registration and results notes are kept **verbatim** as research records. Some of them mention a patent strategy that the author later
dropped in favour of publication.

## Requirements
- Python 3.10 or newer (tested with Python 3.14) and NumPy (tested with 2.5). No other dependencies; the tests use the standard `unittest`.

## Data (not included)
Put the four original `.gz` files of each dataset in:
- `data/mnist/`: MNIST (LeCun, Cortes & Burges), the original idx files;
- `data/fashion-mnist/`: Fashion-MNIST (Zalando Research, MIT licence) from <https://github.com/zalandoresearch/fashion-mnist>.

Verify them against the official MD5 checksums stored in `nabd/datasets.py`:
```bash
python -c "from nabd.datasets import verify_files, FASHION_DIR, FASHION_MD5; print(verify_files()); print(verify_files(FASHION_DIR, FASHION_MD5))"
```

## Reproducing the paper
Every experiment script is resumable: it skips runs already present in its `experiments/output/*.jsonl` log. **To recompute from scratch, move the
existing log out of the way first**; otherwise the command only re-analyses the original runs. Each simulation is deterministic given its seed.
Full runs take hours, so use `--workers` to set the number of processes.
```bash
python -m experiments.phase18_fairness --tune                       # tune EWC on MNIST development seeds 5–7
python -m experiments.phase18_fairness --seeds 241 242 243 244 245 246 247 248 249 250
python -m experiments.phase19_order --seeds 251 252 253 254 255 256 257 258 259 260
python -m experiments.phase20_fashion --tune
python -m experiments.phase20_fashion --seeds 261 262 263 264 265 266 267 268 269 270
python -m experiments.phase16_label_free --seeds 221 222 223 224 225 226 227 228 229 230
python -m experiments.phase17_gap --seeds 231 232 233 234 235 236 237 238 239 240
python paper/build_figures.py                                        # figures from the logs
python -m unittest discover                                          # tests
```
Earlier phases have their own scripts in `experiments/`. Each pre-registration file states its seeds and design.

## Use of AI tools
The author used an AI research assistant (Claude, Anthropic) throughout this work. It searched the literature, proposed specific technical mechanisms
(including protection-aware normalization) in response to the author’s goals, wrote the code, designed and ran the experiments, and drafted the
manuscript. The author defined the research vision, set the questions, made all decisions, reviewed the results, and takes full responsibility for them.

## Licence
- **Code** (`nabd/`, `experiments/`, `tests/`, `tools/`, `learn/`, `legacy/`): MIT, see [`LICENSE`](LICENSE).
- **Paper and documents** (`paper/`, `docs/`, `LEARN.md`): CC BY 4.0, the same licence as the Zenodo preprint. Please cite the paper.
- Datasets are not included and keep their own licences (MNIST; Fashion-MNIST is MIT).

---

### بالعربي باختصار
هذا المستودع العام لمشروع «دماغ النبض الخالد»: شبكة عصبية نبضية تتعلّم دروساً متتالية دون أن تنسى القديم، **بلا تخزين أي بيانات تدريب**.
- الكود في `nabd/`، والتجارب في `experiments/`، وسجلات كل التشغيلات الأصلية في `experiments/output/`.
- التسجيلات المسبقة والنتائج بالعربي في `docs/`، والورقة في `paper/`.
- كل النتائج مسجّلة مسبقاً قبل التشغيل، ومجرّبة على بذور جديدة، والنتائج السلبية مكتوبة أيضاً.

المؤلف: خالد خالد، جامعة الملك فيصل.
