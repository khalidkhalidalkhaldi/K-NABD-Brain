"""المرحلة 20: مجموعة بيانات ثانية — نفس المقارنات على Fashion-MNIST. (prereg: docs/PHASE20_PREREG.md)

السؤال: هل ميزتنا خاصة بـ MNIST؟ نفس بروتوكول المرحلة 6 حرفياً (5 أزواج أصناف بالترتيب الثابت، 40 صورة تدريب لكل صنف،
قارئ أقرب متوسط نفسه للجميع، نفس المعاملات بلا أي ضبط لطريقتنا)، لكن الصور من Fashion-MNIST (نفس الأبعاد والتصغير 14×14).
الطريقة: كل عامل يضع بيانات Fashion-MNIST في ذاكرة phase4b_mnist (_DATA) قبل التشغيل، فكل الكود الأصلي يقرأها بلا تعديل.

الطرق: ours / ewc (λ مضبوطة على Fashion-MNIST نفسها ببذور التطوير) / replay60 / no_sleep / label_free (= act_disc، المرحلة 17)
التشغيل:
  python -m experiments.phase20_fashion --tune                     (λ على بذور التطوير 5، 6، 7)
  python -m experiments.phase20_fashion --seeds 261 ... 270        (التأكيد)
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

OUT = Path(__file__).resolve().parent / "output"
DEV_SEEDS = (5, 6, 7)
LAMBDA_GRID = (1e-3, 1e-2, 1e-1, 1.0)          # منحنى MNIST كان مسطّحاً في هذا المدى (المرحلة 18)
LOW_EXTENSION = (1e-4, 3e-4)                    # مرة واحدة فقط إن كان الأفضل أصغر قيمة
METHODS = ("ours", "ewc", "replay60", "no_sleep", "label_free")
TUNE_RESULTS = OUT / "phase20_tune_results.json"
WORKERS = 6                                     # حدّ الحرارة بطلب صاحب المشروع


def use_fashion():
    """يجعل phase4b_mnist.data() يرجع Fashion-MNIST في هذا العامل (مرة واحدة لكل عملية)."""
    import experiments.phase4b_mnist as m4
    from nabd.datasets import load_fashion_mnist
    if m4._DATA.get("dataset") != "fashion":
        m4._DATA.clear()
        m4._DATA.update(train=load_fashion_mnist("train"), test=load_fashion_mnist("test"), dataset="fashion")


def label(spec):
    method, param, _ = spec
    return f"ewc λ={param:g}" if method == "ewc" else method


def job(spec):
    method, param, seed = spec
    use_fashion()
    import experiments.phase4b_mnist as m4
    if method in ("ours", "no_sleep"):
        r = m4.mnist_trial(seed, method)
    elif method == "ewc":
        r = m4.mnist_trial(seed, "ewc", ewc_lambda=param)
    elif method == "replay60":
        from experiments.phase6_replay import replay_trial
        r = replay_trial(seed, 60)
    elif method == "label_free":
        from experiments.phase17_gap import trial
        r = trial(seed, "act_disc")
    else:
        raise ValueError(method)
    r.update(method=method, param=param, seed=seed, dataset=m4._DATA["dataset"])
    return spec, r


def run_specs(specs, log, workers):
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {label(spec):15s} بذرة {spec[2]}: دقة {r['acc_all_final'] * 100:5.1f}%  "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)
    return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]


def tune(args):
    from experiments.phase18_fairness import select_lambda    # نفس القاعدة المسجّلة: الأعلى، والتعادل → الأصغر
    log = OUT / "phase20_tune.jsonl"
    rows = run_specs([("ewc", lam, s) for s in DEV_SEEDS for lam in LAMBDA_GRID], log, args.workers)
    best, means = select_lambda(rows)
    extended = best == min(LAMBDA_GRID)
    if extended:
        print("الأفضل أصغر قيمة → نضيف الامتداد الأدنى (مرة واحدة، مسجّل مسبقاً)", flush=True)
        rows = run_specs([("ewc", lam, s) for s in DEV_SEEDS for lam in LAMBDA_GRID + LOW_EXTENSION], log, args.workers)
        best, means = select_lambda(rows)
    for lam in sorted(means):
        print(f"  λ={lam:<8g} متوسط الدقة على بذور التطوير {means[lam] * 100:5.1f}%" + ("  ← المختارة" if lam == best else ""))
    TUNE_RESULTS.write_text(json.dumps({"dataset": "fashion-mnist", "dev_seeds": DEV_SEEDS, "grid": LAMBDA_GRID,
                                        "extended": extended, "means": {f"{k:g}": v for k, v in sorted(means.items())},
                                        "best_lambda": best}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nλ المختارة = {best:g} · النتائج في output/{TUNE_RESULTS.name}")


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault(r["method"], {})[r["seed"]] = r
    summary = {m: {"acc_all_final": float(np.mean([v["acc_all_final"] for v in d.values()])),
                   "sd": float(np.std([v["acc_all_final"] for v in d.values()], ddof=1)) if len(d) > 1 else 0.0,
                   "max_rate_hz": float(np.mean([v["max_rate_hz"] for v in d.values()])),
                   "pixel_acc_all": float(np.mean([v["pixel_acc_all"] for v in d.values()])),
                   "n": len(d)} for m, d in by.items()}
    if any(m not in by for m in METHODS):
        return summary, {}, {}
    seeds = sorted(set.intersection(*(set(by[m]) for m in METHODS)))
    if len(seeds) < 2:
        return summary, {}, {}
    A = lambda m, k="acc_all_final": [by[m][s][k] for s in seeds]
    primary = {
        "G1_ours_beats_tuned_ewc": test(A("ours"), A("ewc")),
        "G2_ours_beats_replay60": test(A("ours"), A("replay60")),
        "G3_ours_beats_no_sleep": test(A("ours"), A("no_sleep")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v
    secondary = {
        "S1_label_free_beats_tuned_ewc": test(A("label_free"), A("ewc")),
        "S2_labels_vs_label_free": test(A("ours"), A("label_free")),
        "S3_first_task_retention_ours_vs_ewc": test(A("ours", "acc_01_final"), A("ewc", "acc_01_final")),
    }
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return summary, primary, secondary


def confirm(args):
    lam = json.loads(TUNE_RESULTS.read_text(encoding="utf-8"))["best_lambda"] if args.ewc_lambda == "auto" \
        else float(args.ewc_lambda)
    print(f"λ لـ EWC = {lam:g}" + ("  (من ضبط Fashion-MNIST آلياً)" if args.ewc_lambda == "auto" else ""), flush=True)
    started = time.perf_counter()
    specs = [(m, lam if m == "ewc" else None, s) for s in args.seeds for m in METHODS]
    rows = [r for r in run_specs(specs, OUT / args.log, args.workers) if r["seed"] in set(args.seeds)]
    summary, primary, secondary = analyze(rows)
    for m, s in summary.items():
        print(f"{m:12s}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "n") + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:38s} فرق {v['mean_diff']:+8.4f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")
    result = {"experiment": "phase20_fashion_mnist", "prereg": "docs/PHASE20_PREREG.md", "dataset": "fashion-mnist",
              "ewc_lambda": lam, "methods": METHODS, "seeds": sorted(set(args.seeds)),
              "dale_all": all(r["dale"] for r in rows), "summary": summary, "primary": primary, "secondary": secondary,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase20_results.json" if args.log == "phase20_fashion.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--ewc-lambda", default="auto")
    ap.add_argument("--log", default="phase20_fashion.jsonl")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.tune:
        tune(args)
    elif args.seeds:
        confirm(args)
    else:
        ap.error("--tune أو --seeds")


if __name__ == "__main__":
    main()
