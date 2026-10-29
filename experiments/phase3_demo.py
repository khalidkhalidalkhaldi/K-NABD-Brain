"""تجربة المرحلة 3: هل النوم والتثبيت يقللان النسيان؟ وهل النمو المقيّد يرجّع القدرة على التعلم؟

الجزء 1 (النسيان): 3 دروس بالتتابع (A ثم B ثم C) وبين كل درس ليلة. نقارن 5 حالات على 5 بذور:
  بدون نوم / إعادة تشغيل فقط / تثبيت فقط / نوم كامل / نوم كامل + دروس مهمة (حماية قوية).
  المقياس: انتقائية A و B في النهاية (مقابل نمط D لم يُدرَّس)، ونسبتها لقمتها بعد تعلمها.
الجزء 2 (السعة): مهاد أكبر (200 خلية منشّطة = 10 أنماط) و 8 دروس مهمة، مع نمو وبدونه، 3 بذور.
  المقياس: قدرة التعلم في الدروس الأخيرة (5 إلى 8) والذاكرة النهائية لكل الدروس.

هذي بذور تطوير (1 إلى 5). التأكيد على بذور منفصلة (11 إلى 20) في المرحلة 4.
التشغيل:  python -m experiments.phase3_demo   (حوالي 15 دقيقة)
"""
import json
import math
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from nabd.brain import PROJECTIONS, Brain, GrowthPolicy
from nabd.course import Lesson, response, teach
from nabd.network import EXC
from nabd.sleep import SleepParams, sleep

OUT = Path(__file__).resolve().parent / "output"
FULL = SleepParams()
IDLE_MS = 1500  # ليلة «بدون نوم» = يقظة بنفس الطول تقريباً

P4 = {"A": list(range(0, 20)), "B": list(range(20, 40)), "C": list(range(40, 60)), "D": list(range(60, 80))}
CONDITIONS = {
    "no_sleep": (None, False),
    "replay_only": (replace(FULL, consolidate=False, prune=False), False),
    "consolidate_only": (replace(FULL, replay=False), False),
    "full_sleep": (FULL, False),
    "full_sleep+important": (FULL, True),
}

P10 = [list(range(20 * k, 20 * k + 20)) for k in range(10)]
CAPACITY_PROJ = (("thalamus", "sensory_cortex", 0.08, EXC, False, 0.8),) + PROJECTIONS[1:]


def stats(values):
    v = np.asarray(values, dtype=float)
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return {"mean": round(float(v.mean()), 3), "sd": round(sd, 3), "n": int(v.size)}


def paired_t(a, b):
    d = np.asarray(a) - np.asarray(b)
    sd = d.std(ddof=1)
    return round(float(d.mean() / (sd / math.sqrt(d.size))), 2) if sd > 0 else None


def forgetting_trial(seed, sleep_params, important, ewc_lambda=0.0):
    b = Brain(seed=seed, ewc_lambda=ewc_lambda)
    b.run(1000)
    peak = {}
    for name in "ABC":
        teach(b, Lesson(name, f"نمط {name}", {name: P4[name]}, repeats=20, important=important))
        peak[name] = response(b, P4[name]) - response(b, P4["D"])
        sleep(b, sleep_params) if sleep_params else b.run(IDLE_MS)
    d = response(b, P4["D"])
    final = {k: response(b, P4[k]) - d for k in "ABC"}
    return {"seed": seed, "peak": peak, "final": final,
            "kept_AB": float(np.mean([final["A"], final["B"]])),
            "retention_AB": float(np.mean([final["A"] / peak["A"], final["B"] / peak["B"]])),
            "committed_share": b.committed_share("sensory_cortex"),
            "pruned": sum(e["pruned_synapses"] for e in b.sleep_log),
            "tiers": {m.name: m.tier for m in b.memories.items},
            "total_spikes": int(b.net.spike_count.sum()), "sim_ms": int(b.net.t),
            "sops": int(b.net.sop_count), "input_events": int(b.net.input_events),
            "method_ops": int(b.energy_log["lesson_ops"] + b.energy_log["sleep_ops"]),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()),
            "dale": b.net.dale_holds()}, b


def capacity_trial(seed, growth, ewc_lambda=0.0, sleep_params=FULL):
    b = Brain(seed=seed, sizes={"thalamus": 250}, projections=CAPACITY_PROJ,
              growth=GrowthPolicy() if growth else None, ewc_lambda=ewc_lambda)
    b.run(1000)
    peaks, shares = [], []
    controls = lambda: float(np.mean([response(b, P10[8]), response(b, P10[9])]))
    for k in range(8):
        shares.append(b.committed_share("sensory_cortex"))
        teach(b, Lesson(f"L{k}", f"نمط {k}", {"p": P10[k]}, repeats=20, important=True))
        peaks.append(response(b, P10[k]) - controls())
        sleep(b, sleep_params) if sleep_params else b.run(IDLE_MS)
    c = controls()
    final = [response(b, P10[k]) - c for k in range(8)]
    return {"seed": seed, "peaks": peaks, "final": final, "share_before_lesson": shares,
            "late_peak_mean": float(np.mean(peaks[4:])), "final_mean": float(np.mean(final)),
            "cells": b.net.n, "growth_events": len(b.growth_log),
            "total_spikes": int(b.net.spike_count.sum()), "sim_ms": int(b.net.t),
            "sops": int(b.net.sop_count), "input_events": int(b.net.input_events),
            "method_ops": int(b.energy_log["lesson_ops"] + b.energy_log["sleep_ops"]),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}, b


def main():
    OUT.mkdir(exist_ok=True)
    started = time.perf_counter()
    part1, example_memories = {}, None
    for name, (sp, important) in CONDITIONS.items():
        trials = []
        for seed in range(1, 6):
            trial, brain = forgetting_trial(seed, sp, important)
            trials.append(trial)
            if name == "full_sleep+important" and seed == 1:
                example_memories = brain.memories.summary()
        part1[name] = {"kept_AB": stats([t["kept_AB"] for t in trials]),
                       "retention_AB": stats([t["retention_AB"] for t in trials]),
                       "peak_C": stats([t["peak"]["C"] for t in trials]),
                       "max_rate_hz": round(max(t["max_rate_hz"] for t in trials), 1),
                       "dale_always": all(t["dale"] for t in trials), "trials": trials}
        print(f"{name:22s} retention {part1[name]['retention_AB']} kept {part1[name]['kept_AB']} "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    base = [t["kept_AB"] for t in part1["no_sleep"]["trials"]]
    for name in CONDITIONS:
        part1[name]["paired_t_vs_no_sleep"] = paired_t([t["kept_AB"] for t in part1[name]["trials"]], base)

    part2, example_growth = {}, None
    for growth in (False, True):
        trials = []
        for seed in range(1, 4):
            trial, brain = capacity_trial(seed, growth)
            trials.append(trial)
            if growth and seed == 1:
                example_growth = {"growth_log": brain.growth_log,
                                  "certificate": brain.describe(brain.growth_log[0]["cells"][0])
                                  if brain.growth_log else None}
        key = "growth" if growth else "no_growth"
        part2[key] = {"late_peak": stats([t["late_peak_mean"] for t in trials]),
                      "final": stats([t["final_mean"] for t in trials]),
                      "cells": [t["cells"] for t in trials],
                      "growth_events": [t["growth_events"] for t in trials],
                      "max_rate_hz": round(max(t["max_rate_hz"] for t in trials), 1),
                      "dale_always": all(t["dale"] for t in trials), "trials": trials}
        print(f"{key:10s} late_peak {part2[key]['late_peak']} final {part2[key]['final']} "
              f"cells {part2[key]['cells']} ({time.perf_counter() - started:.0f}s)", flush=True)

    results = {"experiment": "phase3_sleep_consolidation_growth",
               "part1_forgetting": part1, "part2_capacity": part2,
               "example_memory_store": example_memories, "example_growth": example_growth,
               "sleep_params": asdict(FULL), "growth_policy": asdict(GrowthPolicy()),
               "idle_ms_for_no_sleep": IDLE_MS, "runtime_s": round(time.perf_counter() - started, 1),
               "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase3_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    print("النتائج في:", OUT)


if __name__ == "__main__":
    main()
