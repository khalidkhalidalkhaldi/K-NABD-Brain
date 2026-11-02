# تعلّم مع دماغ النبض الخالد · Learn with K-NABD Brain

> **بالعربي أولاً، وبعده English.**

## بالعربي

**وش هذا؟** محاكي صغير لشبكة عصبية نبضية (spiking network) مكتوب بـ Python وNumPy فقط، تتعلّم دروساً متتالية بدون أن تنسى القديم، **وبدون تخزين أي بيانات تدريب**. بُني لبحث علمي (الورقة منشورة على [Zenodo](https://doi.org/10.5281/zenodo.23779408))، وهذه الصفحة تحوّله إلى مادة تعلّم.

**لمن؟** طلاب علوم الحاسب وتحليل البيانات وأي فضولي يريد يفهم كيف تعمل الخلايا العصبية الاصطناعية النبضية، وكيف ينسى النموذج، وكيف يمكن أن «يشرح» ما تعلّمه.

**ما هو ليس:** ليس منتجاً جاهزاً للاستخدام، ولا «دماغاً يفكّر»، ولا يوفّر طاقة بهذا الشكل. مصنّف عادي يتفوّق عليه في الدقة المطلقة، والادعاء العلمي نسبي (انظر الورقة، قسم القيود).

### ثلاث طرق للتجربة

| الطريقة | الخطوات |
|---|---|
| **في المتصفح (Colab)** | افتح الدفتر من الرابط أدناه واضغط تشغيل على الخلايا بالترتيب. لا تثبيت. |
| **على جهازك** | Python 3.10+ و NumPy، ثم `git clone` للمستودع، ثم `python -m experiments.live_demo` (عرض سريع، نحو 40 ثانية) أو افتح `learn/K-NABD_lessons.ipynb` في Jupyter. |
| **للقراءة فقط** | اقرأ الدفتر على GitHub، وشاهد الكود والشرح بدون تشغيل. |

رابط Colab (يعمل بعد نشر المستودع):
`https://colab.research.google.com/github/ibrahim985/K-NABD-Brain/blob/main/learn/K-NABD_lessons.ipynb`

### الدروس الخمسة

| # | الموضوع | وش تتعلّم | الزمن التقريبي* |
|---|---|---|---|
| 1 | خلية عصبية واحدة | نموذج LIF: تجميع الشحنة، التسرّب، العتبة، النبضة | فوري |
| 2 | شبكة من 100 خلية | خلايا منشّطة ومثبّطة (مبدأ Dale)، رسم النشاط (raster) | أقل من ثانية |
| 3 | كيف تتعلّم الوصلات | STDP: التعلّم من توقيت النبضات | أقل من ثانية |
| 4 | هل ينسى؟ وكيف ينقذه النوم؟ | النسيان الكارثي، التثبيت، التقليم، التباين بين البذور | نحو 40 ثانية (+ نحو دقيقة ونصف اختيارية) |
| 5 | «ليش تعرف هذا؟» | السجل القابل للتدقيق: منشأ كل ذكرى وكل خلية | فوري |

\* قِسته على جهاز واحد (Windows، Python 3.14، NumPy 2.5). على Colab قد يختلف.

### مسار قراءة الكود بعد الدفتر
1. `legacy/K-NABD_v0.py`: خلية واحدة في 13 سطراً (البداية).
2. `nabd/network.py`: الشبكة وSTDP، وفيها `normalize_incoming` وهي الآلية التي تفسّر أكبر جزء من الفرق في الورقة.
3. `nabd/sleep.py` و`nabd/course.py`: النوم والدروس.
4. `nabd/audit.py`: الأسئلة الثلاثة (ليش أعرف؟ وش نسيت؟ ليش هذه الخلية؟).
5. `docs/PHASE*_PREREG.md`: التسجيلات المسبقة التي كُتبت قبل كل تشغيل، مع النتائج السلبية.

### صدق ما تقرأه
- أرقام الدفتر توضيحية. الأرقام المعتمدة هي التي في الورقة وسجلات `experiments/output/`.
- الكود كُتب بمساعدة Claude (Anthropic)، ومُفصَح عن ذلك في README والورقة.
- وجدت خطأً أو لم تفهم نقطة؟ افتح Issue على GitHub.

---

## English

**What is this?** A small spiking-neural-network simulator in pure Python/NumPy that learns lessons in sequence **without forgetting and without storing training data**. It was built for a pre-registered research paper ([Zenodo](https://doi.org/10.5281/zenodo.23779408)); this page turns it into learning material.

**Who is it for?** Computer-science and data-analysis students, and anyone curious about how spiking neurons work, why models forget, and how a model can explain what it has learned.

**What it is not:** a production tool, a "thinking brain", or an energy-saving system in this form. A plain classifier beats it on absolute accuracy; the paper's claims are relative (see its limitations section).

### Three ways to try it

| Way | Steps |
|---|---|
| **In the browser (Colab)** | Open the notebook from the link above and run the cells in order. No install. |
| **On your machine** | Python 3.10+ and NumPy, `git clone` the repo, then `python -m experiments.live_demo` (about 40 seconds) or open `learn/K-NABD_lessons.ipynb` in Jupyter. |
| **Read only** | Browse the notebook on GitHub. |

### The five lessons

| # | Topic | You learn | Approx. time* |
|---|---|---|---|
| 1 | A single neuron | Leaky integrate-and-fire: charge, leak, threshold, spike | instant |
| 2 | A 100-cell network | Excitatory and inhibitory cells (Dale's principle), raster plots | < 1 s |
| 3 | How synapses learn | STDP: learning from spike timing | < 1 s |
| 4 | Does it forget? How does sleep help? | Catastrophic forgetting, consolidation, pruning, seed-to-seed variance | ~40 s (+ ~1.5 min optional) |
| 5 | "Why do you know this?" | The auditable ledger: provenance of every memory and cell | instant |

\* Measured on one machine (Windows, Python 3.14, NumPy 2.5); Colab may differ.

### Reading the code afterwards
1. `legacy/K-NABD_v0.py`: one neuron in 13 lines.
2. `nabd/network.py`: the network and STDP, including `normalize_incoming`, the mechanism behind most of the paper's effect.
3. `nabd/sleep.py` and `nabd/course.py`: sleep and lessons.
4. `nabd/audit.py`: the three questions (why do I know this? what did I forget? why does this cell exist?).
5. `docs/PHASE*_PREREG.md`: pre-registrations written before each run, with the negative results kept.

### Honesty notes
- Numbers in the notebook are illustrations. The authoritative numbers are in the paper and in the raw logs under `experiments/output/`.
- The code was written with help from Claude (Anthropic); this is disclosed in the README and the paper.
- Found an error or something unclear? Open an issue on GitHub.

**Licence:** code MIT (`LICENSE`); this guide, `docs/` and the paper CC BY 4.0. Please cite the paper.
