"""المرحلة 8: هل عمر الخلية يتنبّأ بفقدان الذكرى، **داخل الذكرى الواحدة**؟ (prereg: docs/PHASE8_PREREG.md)

يصحّح عيوب المرحلة 7: مقياس رُتبي مستقر (Spearman) بدل نسبة متفجّرة، وذكريات قابلة للنسيان
(important=False)، واختبار داخل الذكرى الواحدة يلغي أثر قِدم الذكرى.

لكل ذكرى: نحدّد engramها (أعلى 20 خلية استجابةً عند الذروة)، ونسجّل أعمارها، ثم نقيس حمل كل خلية
للذكرى في النهاية. نمركز داخل كل ذكرى (نطرح متوسطها) ونحسب ارتباط Spearman بين العمر والحمل.
الفرضية: الخلايا الأحدث (born_step أكبر) تحمل الذكرى أضعف (نافذة اللدونة العالية للخلايا الصغيرة).

التشغيل: python -m experiments.phase8_engram_age --seeds 101 102 103 104 105 106 107 108 109 110
حفظ قابل للاستئناف في experiments/output/phase8_engram_age.jsonl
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
from nabd.course import Lesson, pattern_input, teach
from nabd.network import EXC
from nabd.sleep import SleepParams, sleep

OUT = Path(__file__).resolve().parent / "output"
N_LESSONS = 12
GROW_EXC, GROW_INH = 8, 2
P14 = [list(range(20 * k, 20 * k + 20)) for k in range(14)]   # 12 درساً + نمطان ضابطان
ENGRAM_K, MIN_PEAK, MIN_CELLS = 20, 5, 6
PROBE_MS, RATE_HZ = 500, 2000.0
FULL = SleepParams()


def _cell_resp(b, pattern):
    """استجابة كل خلية (نبضات) لنمط، ناقص المدخل الفارغ، والتعلم مطفأ. قياس فقط."""
    before = b.net.spike_count.copy()
    b.run(PROBE_MS, pattern_input(b, pattern, RATE_HZ), learn=False)
    pat = b.net.spike_count - before
    before = b.net.spike_count.copy()
    b.run(PROBE_MS, learn=False)
    blank = b.net.spike_count - before
    return pat - blank


def _rank(x):
    """رُتب متوسطة (تعالج التعادل في born_step)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(1, len(x) + 1)
    uniq = np.unique(x)
    for u in uniq:
        m = x == u
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def _spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def trial(seed, protected):
    b = Brain(seed=seed, sizes={"thalamus": 300}, projections=CAPACITY_PROJ, growth=None)
    b.net.protection_aware_norm = bool(protected)
    b.run(1000)
    mems = []   # لكل ذكرى: engram + أعمار + حمل الذروة
    for k in range(N_LESSONS):
        teach(b, Lesson(f"L{k}", f"نمط {k}", {"p": P14[k]}, repeats=20, important=False))  # قابلة للنسيان
        r = _cell_resp(b, P14[k])
        sc = b.cells("sensory_cortex", EXC)
        ordered = sc[np.argsort(r[sc])[::-1]]
        engram = [int(c) for c in ordered[:ENGRAM_K] if r[c] >= MIN_PEAK]
        mems.append({"k": k, "engram": engram,
                     "ages": {c: int(b.net.cells[c]["born_step"]) for c in engram},
                     "peak": {c: float(r[c]) for c in engram}})
        sleep(b, FULL)
        if k < N_LESSONS - 1:
            new = b.grow("sensory_cortex", GROW_EXC, GROW_INH, lesson=f"L{k}",
                         reason="جدول نمو ثابت (تجربة المرحلة 8)", purpose=f"خلايا بعد درس L{k}")
            b.growth_log.append({"step": b.net.t, "lesson": f"L{k}", "region": "sensory_cortex",
                                 "committed_share": round(b.committed_share("sensory_cortex"), 4),
                                 "cells": new.tolist()})

    # الحمل النهائي لكل خلية engram لذكرتها
    per_mem_r, ages_spread, n_mem_used = [], [], 0
    for m in mems:
        if len(m["engram"]) < MIN_CELLS:
            continue
        r_end = _cell_resp(b, P14[m["k"]])
        ages = np.array([m["ages"][c] for c in m["engram"]], float)
        loads = np.array([float(r_end[c]) for c in m["engram"]], float)
        if np.unique(ages).size < 2 or loads.std() == 0:   # لا تنوّع أعمار = لا يُختبر
            continue
        rr = _spearman(ages, loads)   # داخل الذكرى: يلغي القِدم
        if rr is not None:
            per_mem_r.append(rr)
            ages_spread.append(int(np.unique(ages).size))
            n_mem_used += 1
    run_r = float(np.mean(per_mem_r)) if per_mem_r else None
    return {
        "seed": seed, "condition": "protected" if protected else "unprotected",
        "spearman_r_within_memory": run_r,
        "n_memories_used": n_mem_used,
        "mean_distinct_ages_per_engram": float(np.mean(ages_spread)) if ages_spread else 0.0,
        "per_memory_r": [round(x, 4) for x in per_mem_r],
        "cells_total": int(b.net.n), "growth_events": len(b.growth_log),
        "dale": b.net.dale_holds(),
    }


def job(spec):
    condition, seed = spec
    return spec, trial(seed, condition == "protected")


def main():
    from nabd.stats import holm, paired_t_test, sign_flip_test

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["protected", "unprotected"])
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / "phase8_engram_age.jsonl"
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
            print(f"  ✓ {spec[0]:11s} بذرة {spec[1]}: r={r['spearman_r_within_memory']}  "
                  f"ذكريات مستخدمة {r['n_memories_used']}  أعمار/engram {r['mean_distinct_ages_per_engram']:.1f}  "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)

    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    by = {c: {r["spec"][1]: r for r in rows if r["condition"] == c} for c in args.conditions}
    summary = {}
    for c in args.conditions:
        rs = [v["spearman_r_within_memory"] for v in by[c].values() if v["spearman_r_within_memory"] is not None]
        if rs:
            a = np.array(rs)
            summary[c] = {"mean_r": float(a.mean()), "sd_r": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                          "n": int(a.size), "all_r": [round(float(x), 4) for x in a]}
            print(f"{c:11s} متوسط Spearman r = {a.mean():+.3f}  (ن={a.size})", flush=True)

    tests = {}
    if "protected" in args.conditions:
        prot = [v["spearman_r_within_memory"] for v in by["protected"].values()
                if v["spearman_r_within_memory"] is not None]
        if len(prot) >= 2:
            h1 = paired_t_test(prot, [0.0] * len(prot))        # H1: r سلبي دالّ (protected)
            h1["sign_flip_p"] = sign_flip_test(prot, [0.0] * len(prot)) if len(prot) <= 16 else None
            tests["H1_protected_r_vs_0"] = h1
        if "unprotected" in args.conditions:
            seeds = sorted(set(by["protected"]) & set(by["unprotected"]))
            seeds = [s for s in seeds if by["protected"][s]["spearman_r_within_memory"] is not None
                     and by["unprotected"][s]["spearman_r_within_memory"] is not None]
            if len(seeds) >= 2:
                p = [by["protected"][s]["spearman_r_within_memory"] for s in seeds]
                u = [by["unprotected"][s]["spearman_r_within_memory"] for s in seeds]
                h2 = paired_t_test(p, u)                       # H2: r_protected > r_unprotected
                h2["sign_flip_p"] = sign_flip_test(p, u) if len(seeds) <= 16 else None
                tests["H2_protected_gt_unprotected"] = h2
        if tests:
            adj = holm({k: v["p"] for k, v in tests.items()})
            for k, v in tests.items():
                v["p_holm"] = adj[k]
            h1 = tests.get("H1_protected_r_vs_0", {})
            supported = bool(h1 and h1.get("p_holm", 1) < 0.05 and h1.get("mean_diff", 0) < 0)
            tests["claim_supported"] = supported
            print(f"\nH1 (r سلبي؟): فرق {h1.get('mean_diff'):+.3f}  p(Holm)={h1.get('p_holm'):.3g}  "
                  f"→ الادعاء {'مدعوم' if supported else 'غير مدعوم'}", flush=True)

    result = {"experiment": "phase8_engram_age_within_memory", "prereg": "docs/PHASE8_PREREG.md",
              "n_lessons": N_LESSONS, "seeds": sorted({r["spec"][1] for r in rows}),
              "summary": summary, "tests": tests,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase8_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    print(f"الوقت {time.perf_counter()-started:.0f}s · النتائج في output/phase8_results.json")


if __name__ == "__main__":
    main()
