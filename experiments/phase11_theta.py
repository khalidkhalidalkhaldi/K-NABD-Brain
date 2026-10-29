"""المرحلة 11: هل الفصل الزمني بإيقاع ثيتا يقلّل التداخل بين ذكريتين متداخلتين؟ (prereg: docs/PHASE11_PREREG.md)

نمطان متداخلان (A=0..25، B=15..40) يتعلّمان بنفس عدد مرات العرض لكل نمط، في شرطين:
  - phase_sep: كتل متناوبة (A ثم B ثم A…) — فصل زمني بإيقاع ثيتا (~80ms/كتلة).
  - simultaneous: كل كتلة تعرض A و B معاً (متداخلان زمنياً).
نقيس انتقائية الاثنين؛ الأساس min(sel_A, sel_B) (الأضعف لازم يصمد).

التشغيل: python -m experiments.phase11_theta --seeds 131 132 133 134 135 136 137 138 139 140
حفظ قابل للاستئناف في experiments/output/phase11_theta.jsonl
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

from nabd.brain import Brain
from nabd.course import pattern_input, response

OUT = Path(__file__).resolve().parent / "output"
A = list(range(0, 26))         # النمطان متداخلان في 15..25
B = list(range(15, 41))
CTRL = list(range(50, 70))     # نمط ضابط لم يُدرَّس
M = 30                         # عدد مرات عرض كل نمط (متساوٍ بين الشرطين)
BLOCK_MS = 80                  # نصف دورة ثيتا (~6 Hz)
RATE = 2000.0


def trial(seed, phase_sep):
    b = Brain(seed=seed)
    b.run(1000)
    prev, b.net.mod.acetylcholine = b.net.mod.acetylcholine, 2.0   # انتباه أثناء التعلم
    try:
        if phase_sep:
            for i in range(2 * M):                                 # A/B بالتناوب، M لكل منهما
                b.run(BLOCK_MS, pattern_input(b, A if i % 2 == 0 else B, RATE), learn=True)
        else:
            ab = sorted(set(A) | set(B))
            for _ in range(M):                                     # A و B معاً، M مرة لكل منهما
                b.run(BLOCK_MS, pattern_input(b, ab, RATE), learn=True)
    finally:
        b.net.mod.acetylcholine = prev
    c = response(b, CTRL)
    sel_a = response(b, A) - c
    sel_b = response(b, B) - c
    return {"seed": seed, "condition": "phase_sep" if phase_sep else "simultaneous",
            "sel_A": float(sel_a), "sel_B": float(sel_b),
            "min_sel": float(min(sel_a, sel_b)), "mean_sel": float((sel_a + sel_b) / 2),
            "dale": b.net.dale_holds()}


def job(spec):
    condition, seed = spec
    return spec, trial(seed, condition == "phase_sep")


def main():
    from nabd.stats import holm, paired_t_test, sign_flip_test

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["phase_sep", "simultaneous"])
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / "phase11_theta.jsonl"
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
            print(f"  ✓ {spec[0]:12s} بذرة {spec[1]}: sel_A {r['sel_A']:.1f}  sel_B {r['sel_B']:.1f}  "
                  f"min {r['min_sel']:.1f}  ({time.perf_counter()-started:.0f}s)", flush=True)

    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    by = {c: {r["spec"][1]: r for r in rows if r["condition"] == c} for c in args.conditions}
    summary = {}
    for c in args.conditions:
        rs = list(by[c].values())
        if rs:
            mn = np.array([r["min_sel"] for r in rs])
            me = np.array([r["mean_sel"] for r in rs])
            summary[c] = {"min_sel_mean": float(mn.mean()), "min_sel_sd": float(mn.std(ddof=1)) if mn.size > 1 else 0.0,
                          "mean_sel_mean": float(me.mean()), "n": int(mn.size)}
            print(f"{c:12s}: min_sel {mn.mean():.2f}±{mn.std():.2f}  mean_sel {me.mean():.2f}  (ن={mn.size})", flush=True)

    tests = {}
    if {"phase_sep", "simultaneous"} <= set(args.conditions):
        seeds = sorted(set(by["phase_sep"]) & set(by["simultaneous"]))
        if len(seeds) >= 2:
            for metric, key in (("min_sel", "H1_min_sel"), ("mean_sel", "H2_mean_sel")):
                p = [by["phase_sep"][s][metric] for s in seeds]
                u = [by["simultaneous"][s][metric] for s in seeds]
                t = paired_t_test(p, u)      # phase_sep − simultaneous
                t["sign_flip_p"] = sign_flip_test(p, u) if len(seeds) <= 16 else None
                tests[key] = t
            adj = holm({k: v["p"] for k, v in tests.items()})
            for k, v in tests.items():
                v["p_holm"] = adj[k]
            h1 = tests["H1_min_sel"]
            confirmed = h1["p_holm"] < 0.05 and h1["mean_diff"] > 0
            tests["theta_helps"] = bool(confirmed)
            print(f"\nH1 (min_sel: phase_sep − simultaneous) {h1['mean_diff']:+.2f}  dz={h1['dz']}  "
                  f"p(Holm)={h1['p_holm']:.3g} → {'يفيد' if confirmed else 'لا يفيد (أو null)'}", flush=True)

    result = {"experiment": "phase11_theta_phase_separation", "prereg": "docs/PHASE11_PREREG.md",
              "overlap": "A=0..25 B=15..40 (overlap 15..25)", "exposures_per_pattern": M, "block_ms": BLOCK_MS,
              "seeds": sorted({r["spec"][1] for r in rows}), "summary": summary, "tests": tests,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase11_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    print(f"الوقت {time.perf_counter()-started:.0f}s · النتائج في output/phase11_results.json")


if __name__ == "__main__":
    main()
