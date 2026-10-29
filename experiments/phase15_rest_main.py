"""المرحلة 15: «راحة بلا STDP» على الخط الرئيسي، مع إعادة قياس الخطوط بنفس الوضع. (prereg: docs/PHASE15_PREREG.md)

الخيار: Brain(lesson_rest="no_stdp") — الراحة بين أمثلة الدرس كالمعتاد (آثار، تطبيع، EWC) بلا تغيير STDP للأوزان.
الافتراضي "learn" (تعلّم كامل) لم يتغيّر. النوم وفترة الخمول بين المهام لم يتغيّرا في الوضعين.

ذراعان، كل منهما بالبروتوكول الأصلي بالضبط (مستورد من كوده):
  (أ) الأنماط — بروتوكول المرحلة 10 (8 دروس، نوم، نمو بجدول): I-2 (protected/unprotected) × الراحة (learn/no_stdp)
  (ب) MNIST — بروتوكول المرحلة 6: ours / ewc (λ=0.01) / replay60 × الراحة (learn/no_stdp)

التشغيل: python -m experiments.phase15_rest_main --pattern-seeds 201 ... 220 --mnist-seeds 201 ... 210
حفظ قابل للاستئناف في experiments/output/phase15_rest_main.jsonl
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

from experiments.phase12_theta_general import test
from nabd.network import NO_STDP

OUT = Path(__file__).resolve().parent / "output"
RESTS = ("learn", NO_STDP)
PATTERN_CONDS = ("protected", "unprotected")
MNIST_METHODS = ("ours", "ewc", "replay60")
EWC_LAMBDA = 0.01                                   # نفس قيمة المرحلتين 4ب و 6


def job(spec):
    arm, cond, rest, seed = spec
    if arm == "pattern":
        from experiments.phase10_i2_isolation import trial
        r = trial(seed, cond == "protected", lesson_rest=rest)
    elif cond == "replay60":
        from experiments.phase6_replay import replay_trial
        r = replay_trial(seed, 60, lesson_rest=rest)
    else:
        from experiments.phase4b_mnist import mnist_trial
        r = mnist_trial(seed, cond, ewc_lambda=EWC_LAMBDA if cond == "ewc" else 0.0, lesson_rest=rest)
    r.update(arm=arm, cond=cond, rest=rest, seed=seed)
    return spec, r


def all_specs(pattern_seeds, mnist_seeds):
    # الأنماط أولاً (أسرع)، ثم MNIST
    return ([("pattern", c, r, s) for s in pattern_seeds for c in PATTERN_CONDS for r in RESTS]
            + [("mnist", m, r, s) for s in mnist_seeds for m in MNIST_METHODS for r in RESTS])


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["cond"], r["rest"]), {})[r["seed"]] = r
    summary = {}
    for (arm, cond, rest), d in sorted(by.items()):
        vs = list(d.values())
        keys = ("retention_early", "mean_final_all", "plasticity_mean_peak") if arm == "pattern" else ("acc_all_final", "max_rate_hz")
        summary[f"{arm}/{cond}/{rest}"] = {k: float(np.mean([v[k] for v in vs])) for k in keys} | {
            f"{keys[0]}_sd": float(np.std([v[keys[0]] for v in vs], ddof=1)) if len(vs) > 1 else 0.0, "n": len(vs)}

    groups_p = [("pattern", c, r) for c in PATTERN_CONDS for r in RESTS]
    groups_m = [("mnist", m, r) for m in MNIST_METHODS for r in RESTS]
    if any(g not in by for g in groups_p + groups_m):
        return summary, {}, {}
    seeds_p = sorted(set.intersection(*(set(by[g]) for g in groups_p)))
    seeds_m = sorted(set.intersection(*(set(by[g]) for g in groups_m)))
    if len(seeds_p) < 2 or len(seeds_m) < 2:
        return summary, {}, {}
    P = lambda c, r, k="retention_early": [by[("pattern", c, r)][s][k] for s in seeds_p]
    Mn = lambda m, r: [by[("mnist", m, r)][s]["acc_all_final"] for s in seeds_m]
    diff = lambda a, b: [x - y for x, y in zip(a, b)]

    primary = {
        "Q1_patterns_no_stdp_improves_ours": test(P("protected", NO_STDP), P("protected", "learn")),
        "Q2_mnist_no_stdp_improves_ours": test(Mn("ours", NO_STDP), Mn("ours", "learn")),
        "Q3_I2_holds_in_no_stdp": test(P("protected", NO_STDP), P("unprotected", NO_STDP)),
        "Q4_ours_beats_ewc_in_no_stdp": test(Mn("ours", NO_STDP), Mn("ewc", NO_STDP)),
        "Q5_ours_beats_replay_in_no_stdp": test(Mn("ours", NO_STDP), Mn("replay60", NO_STDP)),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v

    secondary = {
        "S1_no_stdp_effect_ewc": test(Mn("ewc", NO_STDP), Mn("ewc", "learn")),
        "S1_no_stdp_effect_replay60": test(Mn("replay60", NO_STDP), Mn("replay60", "learn")),
        "S1_no_stdp_effect_unprotected": test(P("unprotected", NO_STDP), P("unprotected", "learn")),
        "S2_advantage_vs_ewc_change": test(diff(Mn("ours", NO_STDP), Mn("ewc", NO_STDP)),
                                           diff(Mn("ours", "learn"), Mn("ewc", "learn"))),
        "S2_advantage_vs_replay_change": test(diff(Mn("ours", NO_STDP), Mn("replay60", NO_STDP)),
                                              diff(Mn("ours", "learn"), Mn("replay60", "learn"))),
        "S2_I2_effect_change": test(diff(P("protected", NO_STDP), P("unprotected", NO_STDP)),
                                    diff(P("protected", "learn"), P("unprotected", "learn"))),
        "S3_plasticity_ours": test(P("protected", NO_STDP, "plasticity_mean_peak"),
                                   P("protected", "learn", "plasticity_mean_peak")),
        "S3_mean_final_all_ours": test(P("protected", NO_STDP, "mean_final_all"),
                                       P("protected", "learn", "mean_final_all")),
        "S4_replicate_I2_learn": test(P("protected", "learn"), P("unprotected", "learn")),
        "S4_replicate_ours_vs_ewc_learn": test(Mn("ours", "learn"), Mn("ewc", "learn")),
        "S4_replicate_ours_vs_replay_learn": test(Mn("ours", "learn"), Mn("replay60", "learn")),
    }
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return summary, primary, secondary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--mnist-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--log", default="phase15_rest_main.jsonl")
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / args.log
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = all_specs(args.pattern_seeds, args.mnist_seeds)
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            val = (f"احتفاظ مبكر {r['retention_early']:6.2f}" if spec[0] == "pattern"
                   else f"دقة {r['acc_all_final'] * 100:5.1f}%")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:7s} {spec[1]:11s} {spec[2]:7s} بذرة {spec[3]}: {val}  "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)

    pattern_seeds, mnist_seeds = set(args.pattern_seeds), set(args.mnist_seeds)
    rows = [r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines())
            if r["seed"] in (pattern_seeds if r["arm"] == "pattern" else mnist_seeds)]
    summary, primary, secondary = analyze(rows)
    for key, s in summary.items():
        print(f"{key:30s}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "n") + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:36s} فرق {v['mean_diff']:+8.4f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")

    result = {"experiment": "phase15_rest_without_stdp_main_pipeline", "prereg": "docs/PHASE15_PREREG.md",
              "rests": RESTS, "pattern_protocol": "phase10 (8 lessons, sleep, scheduled growth)",
              "mnist_protocol": "phase6 (5 digit-pair tasks, NCM readout)", "ewc_lambda": EWC_LAMBDA,
              "pattern_seeds": sorted(pattern_seeds), "mnist_seeds": sorted(mnist_seeds),
              "dale_all": all(r["dale"] for r in rows), "summary": summary,
              "primary": primary, "secondary": secondary, "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase15_results.json" if args.log == "phase15_rest_main.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
