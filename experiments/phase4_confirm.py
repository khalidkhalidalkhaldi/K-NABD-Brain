"""تجربة التأكيد للمرحلة 4، كما في docs/PHASE4_PREREG.md بالضبط (بذور 11 إلى 20).

التشغيل:  python -m experiments.phase4_confirm   (بالتوازي على عدة أنوية، حوالي 10 دقائق)
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")  # كل عملية بخيط واحد، والتوازي بين العمليات

import copy
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.phase3_demo import CONDITIONS, IDLE_MS, capacity_trial, forgetting_trial
from nabd.brain import PROJECTIONS, Brain
from nabd.course import Lesson, response, teach
from nabd.network import EXC
from nabd.sleep import sleep
from nabd.stats import holm, paired_t_test, sign_flip_test

SEEDS = list(range(11, 21))
OUT = Path(__file__).resolve().parent / "output"
WORKERS = min(10, max(1, (os.cpu_count() or 2) - 2))

P5 = {k: list(range(20 * i, 20 * i + 20)) for i, k in enumerate("ABCNX")}
SAVINGS_PROJ = (("thalamus", "sensory_cortex", 0.16, EXC, False, 0.8),) + PROJECTIONS[1:]
RELEARN_REPEATS = 2


def savings_trial(seed, with_sleep):
    b = Brain(seed=seed, sizes={"thalamus": 125}, projections=SAVINGS_PROJ)
    sel = lambda brain, k: response(brain, P5[k]) - response(brain, P5["X"])
    b.run(1000)
    teach(b, Lesson("A", "نمط A", {"a": P5["A"]}, repeats=20))
    peak = sel(b, "A")
    for k in ("B", "C", None):
        sleep(b) if with_sleep else b.run(IDLE_MS)
        if k:
            teach(b, Lesson(k, f"نمط {k}", {k: P5[k]}, repeats=20))
    tier = b.memories.get("A:a").tier
    before_a, before_n = sel(b, "A"), sel(b, "N")
    relearn, novel = copy.deepcopy(b), copy.deepcopy(b)
    teach(relearn, Lesson("A", "إعادة تعلم", {"a": P5["A"]}, repeats=RELEARN_REPEATS))
    teach(novel, Lesson("N", "نمط جديد", {"n": P5["N"]}, repeats=RELEARN_REPEATS))
    return {"seed": seed, "peak_A": peak, "tier_A": tier, "before_A": before_a, "before_N": before_n,
            "relearned_A": sel(relearn, "A"), "learned_N": sel(novel, "N"),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}


def job(spec):
    kind, key, seed = spec
    if kind == "forgetting":
        sp, important = CONDITIONS[key]
        return spec, forgetting_trial(seed, sp, important)[0]
    if kind == "capacity":
        return spec, capacity_trial(seed, key == "growth")[0]
    return spec, savings_trial(seed, key == "sleep")


def collect(results, kind, key, field):
    rows = sorted((s[2], r) for s, r in results if s[0] == kind and s[1] == key)
    return [r[field] for _, r in rows]


def test_entry(a, b, expect_positive=True):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["direction_ok"] = (t["mean_diff"] > 0) == expect_positive
    t["a"], t["b"] = list(map(float, a)), list(map(float, b))
    return t


def main():
    OUT.mkdir(exist_ok=True)
    specs = ([("forgetting", c, s) for c in CONDITIONS for s in SEEDS]
             + [("capacity", g, s) for g in ("no_growth", "growth") for s in SEEDS]
             + [("savings", c, s) for c in ("no_sleep", "sleep") for s in SEEDS])
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, out in enumerate(pool.map(job, specs), 1):
            results.append(out)
            if i % 10 == 0 or i == len(specs):
                print(f"{i}/{len(specs)} ({time.perf_counter() - started:.0f}s)", flush=True)

    kept = lambda c: collect(results, "forgetting", c, "kept_AB")
    cap = lambda g, f: collect(results, "capacity", g, f)
    sav = lambda c, f: collect(results, "savings", c, f)

    primary = {
        "H1_important_sleep_vs_no_sleep": test_entry(kept("full_sleep+important"), kept("no_sleep")),
        "H2_consolidate_vs_no_sleep": test_entry(kept("consolidate_only"), kept("no_sleep")),
        "H3_growth_late_learning": test_entry(cap("growth", "late_peak_mean"), cap("no_growth", "late_peak_mean")),
        "H4_savings_with_sleep": test_entry(sav("sleep", "relearned_A"), sav("sleep", "learned_N")),
        "H5_protection_slows_new": test_entry(sav("no_sleep", "learned_N"), sav("sleep", "learned_N")),
    }
    adjusted = holm({k: v["p"] for k, v in primary.items()})
    for k, v in primary.items():
        v["p_holm"] = adjusted[k]
        v["confirmed"] = bool(v["p_holm"] < 0.05 and v["direction_ok"])

    e3 = test_entry(cap("growth", "final_mean"), cap("no_growth", "final_mean"))
    e3["no_meaningful_harm"] = bool(e3["ci95"][0] > -1.5)
    exploratory = {
        "E1_replay_vs_no_sleep": test_entry(kept("replay_only"), kept("no_sleep")),
        "E2_full_vs_consolidate": test_entry(kept("full_sleep"), kept("consolidate_only")),
        "E3_growth_final_memory": e3,
        "E4_savings_no_sleep": test_entry(sav("no_sleep", "relearned_A"), sav("no_sleep", "learned_N")),
    }
    descriptive = {
        **{f"kept_AB/{c}": kept(c) for c in CONDITIONS},
        **{f"retention_AB/{c}": collect(results, "forgetting", c, "retention_AB") for c in CONDITIONS},
        "max_rate_hz": round(max(r["max_rate_hz"] for _, r in results), 1),
        "dale_always": all(r["dale"] for _, r in results),
        "growth_events": cap("growth", "growth_events"),
        "savings_tier_A_sleep": sav("sleep", "tier_A"),
    }
    out = {"experiment": "phase4_confirmation", "prereg": "docs/PHASE4_PREREG.md", "seeds": SEEDS,
           "primary": primary, "exploratory": exploratory, "descriptive": descriptive,
           "trials": [{"kind": s[0], "condition": s[1], "seed": s[2], **r} for s, r in results],
           "runtime_s": round(time.perf_counter() - started, 1), "workers": WORKERS,
           "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase4_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    for k, v in {**primary, **exploratory}.items():
        tag = ("✅ تأكدت" if v["confirmed"] else "❌ لم تتأكد") if k in primary else "استكشافي"
        print(f"{k:34s} diff {v['mean_diff']:+7.2f} CI [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] "
              f"p {v['p']:.2g} holm {v.get('p_holm', float('nan')):.2g} flip {v['sign_flip_p']:.2g} {tag}")
    print("النتائج في:", OUT / "phase4_results.json")


if __name__ == "__main__":
    main()
