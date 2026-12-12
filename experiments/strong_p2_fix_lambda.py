"""تصحيح انحراف ضبط λ في strong_p2 — بالضبط كما في docs/STRONG_P2_PREREG.md (مُعلن قبل التشغيل في
docs/STRONG_P2_DEVIATION.md).

الانحراف: الخطة تقول «λ لـ EWC يُضبط على بذور التطوير 1–10 بالشبكة (1e-3, 1e-2, 1e-1, 1)». ما صار:
ملفا الضبط كُتبا يدوياً بـ λ=0.01 «مُعاد استخدامه» من المرحلتين 18/20 (اللتين ضبطتا على بذور 5–7 فقط)،
و MNIST نفسها اختارت 1.0 في المرحلة 18 لا 0.01.

التصحيح (لا يُعدَّل أي ملف قديم؛ كل شي بملفات جديدة):
  1. الضبط المسجّل حرفياً: EWC × شبكة λ × بذور 1–10 لكل قاعدة ← strong_p2_tune_{ds}_proper.jsonl/.json
     القاعدة المسجّلة: الأعلى متوسط دقّة، والتعادل → الأصغر.
  2. إذا اختلفت λ المختارة عن 0.01: نعيد EWC فقط على بذور التأكيد 301–320 بالقيمة الصحيحة
     ← strong_p2_h1_{ds}_ewc_proper.jsonl (بقية الطرق ما تتأثر: نفس اختيار الصور ونفس البذور).
  3. نعيد تحليل H1 بقواعد القرار المسجّلة نفسها مع EWC المصحّح ← strong_p2_h1_results_corrected.json

  python -m experiments.strong_p2_fix_lambda --workers 6
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import json
import platform

import numpy as np

from experiments.strong_p2 import (CONFIRM_SEEDS, DEV_SEEDS, H1_COMPARISONS, LAMBDA_GRID, METHODS, OUT,
                                   run_specs)

USED_LAMBDA = 0.01


def tune(dataset, workers):
    log = OUT / f"strong_p2_tune_{dataset}_proper.jsonl"
    specs = [(dataset, "ewc", s, lam) for s in DEV_SEEDS for lam in LAMBDA_GRID]
    rows = run_specs(specs, log, workers, label=lambda s: f"{s[0]}/ewc λ={s[3]:g} بذرة {s[2]}")
    means = {}
    for lam in LAMBDA_GRID:
        accs = [r["acc_all_final"] for r in rows if r["seed"] in DEV_SEEDS and abs(r["ewc_lambda"] - lam) < 1e-12]
        means[lam] = float(np.mean(accs))
    best = sorted(means, key=lambda l: (-means[l], l))[0]
    out = {"dataset": dataset, "dev_seeds": list(DEV_SEEDS), "grid": list(LAMBDA_GRID),
           "n_per_lambda": {f"{k:g}": sum(1 for r in rows if abs(r["ewc_lambda"] - k) < 1e-12) for k in LAMBDA_GRID},
           "means": {f"{k:g}": v for k, v in sorted(means.items())}, "best_lambda": best,
           "lambda_used_in_original_h1": USED_LAMBDA, "differs": bool(abs(best - USED_LAMBDA) > 1e-12)}
    (OUT / f"strong_p2_tune_{dataset}_proper.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                               encoding="utf-8")
    print(f"  λ الصحيحة ({dataset}) = {best:g}  المتوسطات {out['means']}", flush=True)
    return best


def analyze(lams):
    from nabd.stats import holm, paired_t_test, sign_flip_test
    res = {"experiment": "strong_p2_H1_corrected_lambda", "prereg": "docs/STRONG_P2_PREREG.md",
           "deviation_note": "docs/STRONG_P2_DEVIATION.md", "seeds": list(CONFIRM_SEEDS), "lambdas": lams,
           "datasets": {}, "python": platform.python_version(), "numpy": np.__version__}
    for ds in ("mnist", "fashion"):
        rows = [json.loads(l) for l in (OUT / f"strong_p2_h1_{ds}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        by = {m: {r["seed"]: r for r in rows if r["method"] == m} for m in METHODS}
        if abs(lams[ds] - USED_LAMBDA) > 1e-12:
            fix = OUT / f"strong_p2_h1_{ds}_ewc_proper.jsonl"
            by["ewc"] = {r["seed"]: r for r in (json.loads(l) for l in fix.read_text(encoding="utf-8").splitlines() if l.strip())}
        seeds = [s for s in CONFIRM_SEEDS if all(s in by[m] for m in METHODS)]
        acc = {m: np.array([by[m][s]["acc_all_final"] for s in seeds]) for m in METHODS}
        comps = {}
        for m in H1_COMPARISONS:                      # نفس منطق analyze_h1 حرفياً
            a, b = acc["ours"].tolist(), acc[m].tolist()
            t = paired_t_test(a, b)
            t["sign_flip_p"] = sign_flip_test(a, b)
            t["same_direction"] = int(sum(1 for x, y in zip(a, b) if x > y))
            t["n_seeds"] = len(seeds)
            comps[f"ours_vs_{m}"] = t
        adj = holm({k: v["p"] for k, v in comps.items()})
        for k, v in comps.items():
            v["p_holm"] = adj[k]
            v["confirmed_win"] = bool(v["mean_diff"] > 0 and v["p_holm"] < 0.05
                                      and v["same_direction"] >= 18 and v["n_seeds"] >= 20)
        res["datasets"][ds] = {"ewc_lambda": lams[ds], "n_seeds": len(seeds),
                               "mean_acc": {m: float(acc[m].mean()) for m in METHODS},
                               "pixel_ncm_mean": float(np.mean([by["ours"][s]["pixel_acc_all"] for s in seeds])),
                               "comparisons": comps}
        print(f"\n=== {ds} (λ={lams[ds]:g}) ===", flush=True)
        for k, v in comps.items():
            print(f"  {k:18s} فرق {v['mean_diff'] * 100:+5.1f}ن  {v['same_direction']}/{v['n_seeds']}  "
                  f"p(Holm)={v['p_holm']:.3g}  {'✔' if v['confirmed_win'] else '—'}", flush=True)
    (OUT / "strong_p2_h1_results_corrected.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float),
                                                             encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    lams = {}
    for ds in ("mnist", "fashion"):
        lams[ds] = tune(ds, args.workers)
    for ds in ("mnist", "fashion"):
        if abs(lams[ds] - USED_LAMBDA) > 1e-12:
            specs = [(ds, "ewc", s, lams[ds]) for s in CONFIRM_SEEDS]
            run_specs(specs, OUT / f"strong_p2_h1_{ds}_ewc_proper.jsonl", args.workers,
                      label=lambda sp: f"{sp[0]}/ewc λ={sp[3]:g} بذرة {sp[2]}")
    analyze(lams)


if __name__ == "__main__":
    main()
