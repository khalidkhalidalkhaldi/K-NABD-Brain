"""تجربة المرحلة 2: هل الدرس يقوّي مساره هو بالذات؟ وأي قاعدة تعلم تحقق هذا بدون انفجار؟

1. نقارن 5 قواعد تعلم على نفس الدماغ (7 مناطق، 700 خلية) وبنفس البذور.
2. القاعدة المختارة على 10 بذور.
3. عرض: خلايا جديدة بشهادة ميلاد، وخلية تشرح نفسها، ورسم النشاط.

المقياس: الانتقائية = (ارتفاع استجابة القشرة للنمط المتعلَّم A) − (ارتفاعها لنمط لم يُدرَّس B).
موجب = الدرس علّم الدماغ هذا النمط بالذات، وليس مجرد زيادة نشاط عامة.

التشغيل:  python -m experiments.phase2_demo   (حوالي 4 دقائق)
"""
import json
import math
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from nabd.brain import Brain
from nabd.course import Lesson, response, teach
from nabd.network import EXC
from nabd.stdp import STDPParams, TRIPLET_HOMEOSTATIC, TRIPLET_VISUAL_CORTEX
from nabd.viz import raster_svg

A, B = list(range(0, 20)), list(range(40, 60))
LESSON = Lesson("نمط A", "عرض نمط A على المهاد 20 مرة", {"A": A}, repeats=20)
OUT = Path(__file__).resolve().parent / "output"

RULES = {
    "pair": (STDPParams(), 0),
    "triplet": (TRIPLET_VISUAL_CORTEX, 0),
    "triplet+fast_threshold_1s": (TRIPLET_HOMEOSTATIC, 0),
    "triplet+slow_threshold_60s": (replace(TRIPLET_HOMEOSTATIC, tau_homeo=60000.0), 0),
    "triplet+normalization": (TRIPLET_VISUAL_CORTEX, 100),  # المختارة
}
CHOSEN = "triplet+normalization"


def trial(seed, stdp, normalize_every_ms):
    b = Brain(seed=seed, stdp=stdp, normalize_every_ms=normalize_every_ms)
    b.run(1000)
    a0, b0 = response(b, A), response(b, B)
    teach(b, LESSON)
    a1, b1 = response(b, A), response(b, B)
    times, ids = b.run(1000)
    rates = b.region_rates(times, ids, 1000)
    return {"seed": seed, "resp_A_before": a0, "resp_A_after": a1, "resp_B_before": b0, "resp_B_after": b1,
            "selectivity": (a1 - a0) - (b1 - b0), "max_region_rate_after_hz": max(rates.values()),
            "dale": b.net.dale_holds()}


def summary(trials):
    s = np.array([t["selectivity"] for t in trials])
    sd = float(s.std(ddof=1)) if s.size > 1 else 0.0
    return {"n": int(s.size), "selectivity_mean": round(float(s.mean()), 2), "selectivity_sd": round(sd, 2),
            "t_stat": round(float(s.mean() / (sd / math.sqrt(s.size))), 2) if sd else None,
            "positive_seeds": int((s > 0).sum()),
            "max_rate_after_hz": round(max(t["max_region_rate_after_hz"] for t in trials), 1),
            "dale_always": all(t["dale"] for t in trials)}


def growth_demo():
    b = Brain(seed=1)
    teach(b, LESSON)
    new = b.grow("hippocampus", 8, 2, lesson=LESSON.name, reason="عرض: نمو يدوي بعد الدرس",
                 purpose="تمثيل ذكرى نمط A (الربط الفعلي في المرحلة 3)")
    times, ids = b.run(1000)
    bands = [(b.regions[r].title, int(b.cells(r)[0]), int(b.cells(r)[0]) + 100) for r in b.regions]
    bands.append(("خلايا جديدة", int(new[0]), b.net.n))
    raster_svg(times - times.min(), ids, b.net.is_exc, 1000, OUT / "phase2_raster_seed1.svg",
               title="المرحلة 2: سبع مناطق + 10 خلايا جديدة في الحُصين (ثانية بعد الدرس)", bands=bands)
    return {"new_cell": b.describe(int(new[0])), "region": b.explain_region("hippocampus"),
            "lesson_log": b.lesson_log}


def main():
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    comparison = {}
    for name, (stdp, norm) in RULES.items():
        trials = [trial(seed, stdp, norm) for seed in range(1, 6)]
        comparison[name] = {"summary": summary(trials), "trials": trials}
        print(f"{name:28s} {comparison[name]['summary']}")
    chosen = [trial(seed, *RULES[CHOSEN]) for seed in range(1, 11)]
    print(f"\nالمختارة على 10 بذور: {summary(chosen)}")
    demo = growth_demo()
    print("\nخلية جديدة تقول:", demo["new_cell"])

    results = {
        "experiment": "phase2_lesson_selectivity",
        "lesson": asdict(LESSON), "untaught_pattern_B": B,
        "rule_comparison_seeds_1_5": comparison,
        "chosen_rule": CHOSEN, "chosen_rule_params": asdict(RULES[CHOSEN][0]),
        "chosen_seeds_1_10": {"summary": summary(chosen), "trials": chosen},
        "growth_demo": demo,
        "runtime_s": round(time.perf_counter() - started, 1),
        "python": platform.python_version(), "numpy": np.__version__,
    }
    (OUT / "phase2_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                        default=float), encoding="utf-8")
    print("النتائج في:", OUT)


if __name__ == "__main__":
    main()
