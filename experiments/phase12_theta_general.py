"""المرحلة 12: هل أثر الفصل الزمني بثيتا (المرحلة 11) يتعمّم، وهل هو فعلاً الفصل وليس الوقت الزائد؟
(prereg: docs/PHASE12_PREREG.md)

ست مهام (أنماط بحجم 20 خلية مهاد، كل نمط يبدأ بعد السابق بـ 20 − التداخل):
  ov0 / ov4 / ov8 / ov12 : نمطان، تداخل 0 / 4 / 8 / 12 خلية (0% / 20% / 40% / 60%)
  k3 / k4                : 3 أو 4 أنماط في سلسلة، تداخل 8 بين كل جارين
أربعة شروط، كل نمط يُعرض M كتلة (80ms) في كلها:
  phase_sep    : كتل متناوبة A ثم B ثم C… (فصل زمني بإيقاع ثيتا). الزمن الكلي K×M كتلة.
  simultaneous : كل الأنماط معاً في كل كتلة (تعريف المرحلة 11). الزمن الكلي M كتلة فقط.
  sim_rest     : كل الأنماط معاً، وبعد كل كتلة K−1 كتل راحة (التعلم شغّال) → نفس الزمن الكلي لـ phase_sep.
  blocked      : تتابعي كلاسيكي: كل كتل A ثم كل كتل B… → نفس الزمن والعرض، بمقياس زمن بطيء.
نقيس انتقائية كل نمط؛ الأساس min_sel (الأضعف لازم يصمد).

التشغيل: python -m experiments.phase12_theta_general --seeds 141 142 ... 160
حفظ قابل للاستئناف في experiments/output/phase12_theta.jsonl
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
P = 20                         # حجم النمط (خلايا مهاد)
CTRL = list(range(60, 80))     # نمط ضابط لم يُدرَّس، لا يلمس أي نمط في كل المهام
M = 30                         # عدد كتل عرض كل نمط (متساوٍ بين الشروط، مثل المرحلة 11)
BLOCK_MS = 80                  # نصف دورة ثيتا (~6 Hz)، مثل المرحلة 11
RATE = 2000.0
TASKS = {"ov0": (2, 0), "ov4": (2, 4), "ov8": (2, 8), "ov12": (2, 12), "k3": (3, 8), "k4": (4, 8)}
CONDITIONS = ("phase_sep", "simultaneous", "sim_rest", "blocked")


def patterns(k, overlap):
    step = P - overlap
    return [list(range(i * step, i * step + P)) for i in range(k)]


def trial(seed, task, condition):
    k, overlap = TASKS[task]
    pats = patterns(k, overlap)
    union = sorted(set().union(*pats))
    b = Brain(seed=seed)
    b.run(1000)
    t0, ops0 = b.net.t, b.ops()
    prev, b.net.mod.acetylcholine = b.net.mod.acetylcholine, 2.0   # انتباه أثناء التعلم
    try:
        if condition == "phase_sep":
            for _ in range(M):
                for pat in pats:
                    b.run(BLOCK_MS, pattern_input(b, pat, RATE), learn=True)
        elif condition == "simultaneous":
            for _ in range(M):
                b.run(BLOCK_MS, pattern_input(b, union, RATE), learn=True)
        elif condition == "sim_rest":
            for _ in range(M):
                b.run(BLOCK_MS, pattern_input(b, union, RATE), learn=True)
                b.run((k - 1) * BLOCK_MS, learn=True)                # راحة: نشاط خلفي فقط
        elif condition == "blocked":
            for pat in pats:
                for _ in range(M):
                    b.run(BLOCK_MS, pattern_input(b, pat, RATE), learn=True)
        else:
            raise ValueError(condition)
    finally:
        b.net.mod.acetylcholine = prev
    learn_steps, learn_ops = b.net.t - t0, b.ops() - ops0
    c = response(b, CTRL)
    sels = [response(b, pat) - c for pat in pats]
    return {"seed": seed, "task": task, "k": k, "overlap": overlap, "condition": condition,
            "sels": [float(s) for s in sels], "min_sel": float(min(sels)), "mean_sel": float(np.mean(sels)),
            "first_sel": float(sels[0]), "ctrl_hz": float(c), "learn_steps": int(learn_steps),
            "learn_ops": int(learn_ops), "dale": b.net.dale_holds()}


def job(spec):
    task, condition, seed = spec
    return spec, trial(seed, task, condition)


def seed_means(by, condition, tasks, metric, seeds):
    """لكل بذرة: متوسط المقياس عبر مجموعة مهام (التحليل المسجّل يجمع المهام قبل الاختبار)."""
    return [float(np.mean([by[(t, condition)][s][metric] for t in tasks])) for s in seeds]


def slope(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    xc = xs - xs.mean()
    return float((xc * (ys - ys.mean())).sum() / (xc * xc).sum())


def test(a, b):
    from nabd.stats import paired_t_test, sign_flip_test
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    return t


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault((r["task"], r["condition"]), {})[r["seed"]] = r
    seeds = sorted(set.intersection(*(set(v) for v in by.values()))) if by else []
    complete = len(by) == len(TASKS) * len(CONDITIONS)
    summary = {f"{t}/{c}": {"min_sel": float(np.mean([v["min_sel"] for v in by[(t, c)].values()])),
                            "min_sel_sd": float(np.std([v["min_sel"] for v in by[(t, c)].values()], ddof=1))
                            if len(by[(t, c)]) > 1 else 0.0,
                            "mean_sel": float(np.mean([v["mean_sel"] for v in by[(t, c)].values()])),
                            "n": len(by[(t, c)])}
               for (t, c) in sorted(by)}
    if not complete or len(seeds) < 2:
        return seeds, summary, {}, {}

    two = ["ov4", "ov8", "ov12"]
    many = ["k3", "k4"]
    overlapping = two + many
    m = lambda c, ts, metric="min_sel": seed_means(by, c, ts, metric, seeds)

    primary = {
        "P1_generalizes_overlap": test(m("phase_sep", two), m("simultaneous", two)),
        "P2_generalizes_more_memories": test(m("phase_sep", many), m("simultaneous", many)),
        "P3_not_time_artifact": test(m("phase_sep", overlapping), m("sim_rest", overlapping)),
    }
    ovs = [TASKS[t][1] for t in ("ov0", "ov4", "ov8", "ov12")]
    slopes = [slope(ovs, [by[(t, "phase_sep")][s]["min_sel"] - by[(t, "simultaneous")][s]["min_sel"]
                          for t in ("ov0", "ov4", "ov8", "ov12")]) for s in seeds]
    primary["P4_dose_response"] = test(slopes, [0.0] * len(slopes))
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v

    secondary = {f"S1_{t}": test([by[(t, "phase_sep")][s]["min_sel"] for s in seeds],
                                 [by[(t, "simultaneous")][s]["min_sel"] for s in seeds]) for t in TASKS}
    secondary["S2_vs_blocked"] = test(m("phase_sep", overlapping), m("blocked", overlapping))
    secondary["S3_P1_mean_sel"] = test(m("phase_sep", two, "mean_sel"), m("simultaneous", two, "mean_sel"))
    secondary["S3_P2_mean_sel"] = test(m("phase_sep", many, "mean_sel"), m("simultaneous", many, "mean_sel"))
    secondary["S3_P3_mean_sel"] = test(m("phase_sep", overlapping, "mean_sel"),
                                       m("sim_rest", overlapping, "mean_sel"))
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return seeds, summary, primary, secondary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--log", default="phase12_theta.jsonl")
    ap.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / args.log
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(t, c, s) for s in args.seeds for t in args.tasks for c in args.conditions]
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:5s} {spec[1]:12s} بذرة {spec[2]}: "
                  f"min {r['min_sel']:6.2f}  mean {r['mean_sel']:6.2f}  ({time.perf_counter()-started:.0f}s)",
                  flush=True)

    wanted = set(args.seeds)
    rows = [r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()) if r["seed"] in wanted]
    seeds, summary, primary, secondary = analyze(rows)
    for key, s in summary.items():
        print(f"{key:20s}: min_sel {s['min_sel']:6.2f}±{s['min_sel_sd']:.2f}  mean_sel {s['mean_sel']:6.2f}  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:30s} فرق {v['mean_diff']:+7.3f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")

    result = {"experiment": "phase12_theta_generalization", "prereg": "docs/PHASE12_PREREG.md",
              "pattern_size": P, "ctrl": [CTRL[0], CTRL[-1]], "tasks": TASKS, "conditions": list(CONDITIONS),
              "exposures_per_pattern": M, "block_ms": BLOCK_MS, "rate_hz": RATE, "seeds": seeds,
              "dale_all": all(r["dale"] for r in rows), "summary": summary,
              "primary": primary, "secondary": secondary, "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase12_results.json" if args.log == "phase12_theta.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
