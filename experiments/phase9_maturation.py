"""المرحلة 9: هل نافذة النضج تفيد أم تضر التعلّم المستمر؟ (prereg: docs/PHASE9_PREREG.md)

نقيس محورين بمقياس مطلق مستقر (انتقائية بالهرتز، لا نِسب):
  - plasticity = متوسط انتقائية الذروة لكل درس (سرعة/قوة تعلّم الجديد).
  - retention_early = متوسط الانتقائية النهائية لأول 4 دروس (الاحتفاظ بالقديم).
الشرطان: off (النضج مطفأ، افتراضي) مقابل on (مُفعّل). النمو ثابت ومتطابق (يوفّر خلايا صغيرة).

التشغيل: python -m experiments.phase9_maturation --seeds 111 112 113 114 115 116 117 118 119 120
حفظ قابل للاستئناف في experiments/output/phase9_maturation.jsonl
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.phase3_demo import CAPACITY_PROJ
from nabd.brain import Brain
from nabd.course import Lesson, response, teach
from nabd.sleep import SleepParams, sleep

OUT = Path(__file__).resolve().parent / "output"
N_LESSONS = 8
GROW_EXC, GROW_INH = 8, 2
P12 = [list(range(20 * k, 20 * k + 20)) for k in range(12)]   # 8 دروس + 4 أنماط ضابطة
CONTROLS = (P12[10], P12[11])
MAT_BOOST, MAT_TAU = 2.0, 10000.0
FULL = SleepParams()


def _controls(b):
    return float(np.mean([response(b, CONTROLS[0]), response(b, CONTROLS[1])]))


def trial(seed, maturation):
    b = Brain(seed=seed, sizes={"thalamus": 300}, projections=CAPACITY_PROJ, growth=None)
    if maturation:
        b.net.maturation = True
        b.net.mat_boost, b.net.mat_tau = MAT_BOOST, MAT_TAU
    b.run(1000)
    peak = {}
    for k in range(N_LESSONS):
        teach(b, Lesson(f"L{k}", f"نمط {k}", {"p": P12[k]}, repeats=20, important=False))
        peak[k] = response(b, P12[k]) - _controls(b)
        sleep(b, FULL)
        if k < N_LESSONS - 1:
            new = b.grow("sensory_cortex", GROW_EXC, GROW_INH, lesson=f"L{k}",
                         reason="جدول نمو ثابت (المرحلة 9)", purpose=f"خلايا بعد درس L{k}")
            b.growth_log.append({"step": b.net.t, "lesson": f"L{k}", "region": "sensory_cortex",
                                 "committed_share": round(b.committed_share("sensory_cortex"), 4),
                                 "cells": new.tolist()})
    c = _controls(b)
    final = {k: response(b, P12[k]) - c for k in range(N_LESSONS)}
    plasticity = float(np.mean([peak[k] for k in range(N_LESSONS)]))
    retention_early = float(np.mean([final[k] for k in range(4)]))
    return {
        "seed": seed, "condition": "on" if maturation else "off",
        "plasticity_mean_peak": plasticity,
        "retention_early_mean_final": retention_early,
        "mean_final_all": float(np.mean([final[k] for k in range(N_LESSONS)])),
        "peak": [round(peak[k], 3) for k in range(N_LESSONS)],
        "final": [round(final[k], 3) for k in range(N_LESSONS)],
        "cells_total": int(b.net.n), "dale": b.net.dale_holds(),
    }


def job(spec):
    condition, seed = spec
    return spec, trial(seed, condition == "on")


def main():
    from nabd.stats import holm, paired_t_test, sign_flip_test

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["off", "on"])
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / "phase9_maturation.jsonl"
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(c, s) for c in args.conditions for s in args.seeds]
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(done)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for spec, r in pool.map(job, todo):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ {spec[0]:3s} بذرة {spec[1]}: لدونة {r['plasticity_mean_peak']:.2f}  "
                  f"احتفاظ مبكر {r['retention_early_mean_final']:.2f}  ({time.perf_counter()-started:.0f}s)", flush=True)

    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    by = {c: {r["spec"][1]: r for r in rows if r["condition"] == c} for c in args.conditions}
    summary = {}
    for c in args.conditions:
        rs = list(by[c].values())
        if rs:
            pl = np.array([r["plasticity_mean_peak"] for r in rs])
            re = np.array([r["retention_early_mean_final"] for r in rs])
            summary[c] = {"plasticity_mean": float(pl.mean()), "plasticity_sd": float(pl.std(ddof=1)) if pl.size > 1 else 0.0,
                          "retention_early_mean": float(re.mean()), "retention_early_sd": float(re.std(ddof=1)) if re.size > 1 else 0.0,
                          "n": int(pl.size)}
            print(f"{c:3s}: لدونة {pl.mean():.2f}±{pl.std():.2f}  احتفاظ مبكر {re.mean():.2f}±{re.std():.2f}  (ن={pl.size})", flush=True)

    tests = {}
    if {"on", "off"} <= set(args.conditions):
        seeds = sorted(set(by["on"]) & set(by["off"]))
        if len(seeds) >= 2:
            for metric, key in (("plasticity_mean_peak", "H1_plasticity"),
                                ("retention_early_mean_final", "H2_retention_early")):
                on = [by["on"][s][metric] for s in seeds]
                off = [by["off"][s][metric] for s in seeds]
                t = paired_t_test(on, off)      # on − off
                t["sign_flip_p"] = sign_flip_test(on, off) if len(seeds) <= 16 else None
                tests[key] = t
            adj = holm({k: v["p"] for k, v in tests.items()})
            for k, v in tests.items():
                v["p_holm"] = adj[k]
            h1, h2 = tests["H1_plasticity"], tests["H2_retention_early"]
            helps_plasticity = h1["p_holm"] < 0.05 and h1["mean_diff"] > 0
            hurts_retention = h2["p_holm"] < 0.05 and h2["mean_diff"] < 0
            verdict = ("feature" if helps_plasticity and not hurts_retention else
                       "tradeoff" if helps_plasticity and hurts_retention else
                       "not_a_feature" if hurts_retention and not helps_plasticity else "null")
            tests["verdict"] = verdict
            print(f"\nلدونة on−off {h1['mean_diff']:+.2f} p(Holm)={h1['p_holm']:.3g} | "
                  f"احتفاظ on−off {h2['mean_diff']:+.2f} p(Holm)={h2['p_holm']:.3g} → الحكم: {verdict}", flush=True)

    result = {"experiment": "phase9_maturation_effect", "prereg": "docs/PHASE9_PREREG.md",
              "n_lessons": N_LESSONS, "mat_boost": MAT_BOOST, "mat_tau": MAT_TAU,
              "seeds": sorted({r["spec"][1] for r in rows}), "summary": summary, "tests": tests,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase9_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    print(f"الوقت {time.perf_counter()-started:.0f}s · النتائج في output/phase9_results.json")


if __name__ == "__main__":
    main()
