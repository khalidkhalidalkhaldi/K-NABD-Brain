"""مراحل التكبير (الطريقة الآمنة): هل الطريقة تعطي نفس النتائج على دماغ أكبر؟

لكل حجم: نفس الدماغ (7 مناطق) مضروب في scale، وعدد مدخلات كل خلية ثابت (حوالي 20).
- اختبار الدرس: هل الدرس يعلّم نمطه بالذات؟ (بروتوكول المرحلة 2)
- اختبار النسيان: 3 دروس مهمة بالتتابع (A ثم B ثم C)، مع النوم المختار وبدون نوم (بروتوكول المرحلة 3)

حفظ تلقائي: كل تشغيل يُكتب فوراً في ملف JSONL. لو انقطع التشغيل، نفس الأمر يكمل الباقي فقط.

أمثلة:
  python -m experiments.scaling --scale 10 --seeds 1 2 3 4 5
  python -m experiments.scaling --scale 1430 --seeds 1 --workers 2     (مليون خلية تقريباً)
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.phase3_demo import FULL
from nabd.brain import Brain
from nabd.course import Lesson, response, teach
from nabd.sleep import EFFICIENT_SLEEP, sleep

P = {"A": list(range(0, 20)), "B": list(range(20, 40)), "C": list(range(40, 60)), "D": list(range(60, 80))}
SLEEPS = {"efficient": EFFICIENT_SLEEP, "full": FULL}
IDLE_MS = 1500
OUT = Path(__file__).resolve().parent / "output"


def make_brain(scale, seed):
    dtype = np.float32 if scale >= 100 else np.float64   # الحجم الكبير بدقة أقل لتوفير الذاكرة
    return Brain(seed=seed, engine="sparse", scale=scale, dtype=dtype)


def lesson_trial(scale, seed):
    t0 = time.perf_counter()
    b = make_brain(scale, seed)
    build_s = time.perf_counter() - t0
    b.run(1000)
    a0, b0 = response(b, P["A"]), response(b, P["C"])
    teach(b, Lesson("A", "نمط A", {"a": P["A"]}, repeats=20))
    a1, b1 = response(b, P["A"]), response(b, P["C"])
    times, ids = b.run(500)
    return {"test": "lesson", "scale": scale, "seed": seed, "cells": int(b.net.n),
            "synapses": int(b.net.n_synapses), "memory_mb": round(b.net.memory_bytes() / 1e6, 1),
            "selectivity": (a1 - a0) - (b1 - b0), "resp_A_before": a0, "resp_A_after": a1,
            "max_rate_hz": max(b.region_rates(times, ids, 500).values()), "dale": b.net.dale_holds(),
            "build_s": round(build_s, 1), "wall_s": round(time.perf_counter() - t0, 1)}


def forgetting_trial(scale, seed, condition, sleep_name):
    t0 = time.perf_counter()
    b = make_brain(scale, seed)
    b.run(1000)
    peak = {}
    for name in "ABC":
        teach(b, Lesson(name, f"نمط {name}", {name: P[name]}, repeats=20, important=True))
        peak[name] = response(b, P[name]) - response(b, P["D"])
        sleep(b, SLEEPS[sleep_name]) if condition == "sleep" else b.run(IDLE_MS)
    d = response(b, P["D"])
    final = {k: response(b, P[k]) - d for k in "ABC"}
    times, ids = b.run(500)
    return {"test": "forgetting", "scale": scale, "seed": seed, "condition": condition, "sleep": sleep_name,
            "cells": int(b.net.n), "peak": peak, "final": final,
            "kept_AB": float(np.mean([final["A"], final["B"]])),
            "retention_AB": float(np.mean([final["A"] / peak["A"], final["B"] / peak["B"]])),
            "method_ops": int(b.energy_log["lesson_ops"] + b.energy_log["sleep_ops"]),
            "max_rate_hz": max(b.region_rates(times, ids, 500).values()), "dale": b.net.dale_holds(),
            "wall_s": round(time.perf_counter() - t0, 1)}


def job(spec):
    kind, scale, seed, condition, sleep_name = spec
    if kind == "lesson":
        return spec, lesson_trial(scale, seed)
    return spec, forgetting_trial(scale, seed, condition, sleep_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--sleep", choices=list(SLEEPS), default="efficient")
    ap.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / f"scaling_x{args.scale}.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add(tuple(r["spec"]))
    specs = [("lesson", args.scale, s, "", "") for s in args.seeds]
    specs += [("forgetting", args.scale, s, c, args.sleep) for s in args.seeds for c in ("no_sleep", "sleep")]
    todo = [s for s in specs if s not in done]
    print(f"الحجم ×{args.scale}: {len(specs)} تشغيل، المنجز سابقاً {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for spec, r in pool.map(job, todo):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            label = f"{r['test']}/{r.get('condition', '')}"
            value = r.get("selectivity", r.get("retention_AB"))
            print(f"  ✓ {label} بذرة {spec[2]}: {value:.3f}  ({r['wall_s']:.0f} ث، {r['cells']:,} خلية)", flush=True)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    summary = {"scale": args.scale, "sleep": args.sleep, "python": platform.python_version(), "numpy": np.__version__}
    lessons = [r for r in rows if r["test"] == "lesson"]
    if lessons:
        summary["cells"], summary["synapses"] = lessons[0]["cells"], lessons[0]["synapses"]
        summary["memory_mb"] = lessons[0]["memory_mb"]
        summary["selectivity"] = [r["selectivity"] for r in lessons]
    for cond in ("no_sleep", "sleep"):
        rs = [r for r in rows if r["test"] == "forgetting" and r["condition"] == cond]
        if rs:
            summary[f"retention_{cond}"] = [r["retention_AB"] for r in rs]
            summary[f"kept_{cond}"] = [r["kept_AB"] for r in rs]
    summary["max_rate_hz"] = max(r["max_rate_hz"] for r in rows)
    summary["dale_always"] = all(r["dale"] for r in rows)
    (OUT / f"scaling_x{args.scale}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"الوقت {time.perf_counter() - started:.0f} ث")


if __name__ == "__main__":
    main()
