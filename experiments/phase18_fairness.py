"""المرحلة 18: العدالة مع الخطوط — EWC مضبوط على MNIST نفسها، ومنحنى تخزين إعادة العينات. (prereg: docs/PHASE18_PREREG.md)

لماذا: λ لـ EWC (0.01) ضُبطت في المرحلة 4ب على مهمة الأنماط الاصطناعية لا على MNIST (مذكور كتحفّظ في PHASE4B_RESULTS).
وإعادة العينات قيست بـ 20 و 60 صورة فقط. السؤالان:
  (1) هل نتفوّق على EWC بأفضل λ له على MNIST نفسها؟
  (2) كم صورة يحتاج خط إعادة العينات ليصل إلينا؟ (200، و 400 = كل صور التدريب)

الطريقتان كما هما (لا تعديل): ours = mnist_trial("ours")، ewc = mnist_trial("ewc", λ)، replayN = replay_trial(N).
طريقتنا لا تُضبط (معاملاتها من المرحلة 3) — عدالة محافظة.

التشغيل:
  python -m experiments.phase18_fairness --tune                      (ضبط λ على بذور التطوير 5، 6، 7)
  python -m experiments.phase18_fairness --seeds 241 ... 250         (التأكيد، λ = المختارة آلياً من الضبط)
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
LAMBDA_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0)   # الشد يتشبّع عند λ × الأهمية = 1، فلا معنى لأكبر من 1
LOW_EXTENSION = (3e-5, 1e-5)                                     # يُضاف مرة واحدة فقط إن كان الأفضل أصغر قيمة
REPLAY_BUDGETS = (60, 200, 400)                                  # 400 = كل صور التدريب (40 × 10)
TUNE_RESULTS = OUT / "phase18_tune_results.json"


def label(spec):
    method, param, _ = spec
    if method == "ewc":
        return f"ewc λ={param:g}"
    return "ours" if method == "ours" else f"replay{param}"


def job(spec):
    method, param, seed = spec
    if method == "ours":
        from experiments.phase4b_mnist import mnist_trial
        r = mnist_trial(seed, "ours")
    elif method == "ewc":
        from experiments.phase4b_mnist import mnist_trial
        r = mnist_trial(seed, "ewc", ewc_lambda=param)
    elif method == "replay":
        from experiments.phase6_replay import replay_trial
        r = replay_trial(seed, param)
    else:
        raise ValueError(method)
    r.update(method=method, param=param, seed=seed)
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


def select_lambda(rows):
    """القاعدة المسجّلة: أعلى متوسط acc_all_final على بذور التطوير؛ التعادل → λ الأصغر."""
    by = {}
    for r in rows:
        if r["method"] == "ewc" and r["seed"] in DEV_SEEDS:
            by.setdefault(r["param"], []).append(r["acc_all_final"])
    means = {lam: float(np.mean(v)) for lam, v in by.items() if len(v) == len(DEV_SEEDS)}
    best = max(means, key=lambda lam: (round(means[lam], 9), -lam))
    return best, means


def tune(args):
    log = OUT / "phase18_tune.jsonl"
    rows = run_specs([("ewc", lam, s) for s in DEV_SEEDS for lam in LAMBDA_GRID], log, args.workers)
    best, means = select_lambda(rows)
    extended = False
    if best == min(LAMBDA_GRID):
        extended = True
        print("الأفضل أصغر قيمة في الشبكة → نضيف الامتداد الأدنى (مرة واحدة، مسجّل مسبقاً)", flush=True)
        rows = run_specs([("ewc", lam, s) for s in DEV_SEEDS for lam in LAMBDA_GRID + LOW_EXTENSION], log, args.workers)
        best, means = select_lambda(rows)
    for lam in sorted(means):
        print(f"  λ={lam:<8g} متوسط الدقة على بذور التطوير {means[lam] * 100:5.1f}%" + ("  ← المختارة" if lam == best else ""))
    TUNE_RESULTS.write_text(json.dumps({"dev_seeds": DEV_SEEDS, "grid": LAMBDA_GRID, "extended": extended,
                                        "means": {f"{k:g}": v for k, v in sorted(means.items())},
                                        "best_lambda": best}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nλ المختارة = {best:g} · النتائج في output/{TUNE_RESULTS.name}")


def analyze(rows, lam):
    from nabd.stats import holm

    def key(r):
        return label((r["method"], r["param"], r["seed"]))
    by = {}
    for r in rows:
        by.setdefault(key(r), {})[r["seed"]] = r
    summary = {k: {"acc_all_final": float(np.mean([v["acc_all_final"] for v in d.values()])),
                   "sd": float(np.std([v["acc_all_final"] for v in d.values()], ddof=1)) if len(d) > 1 else 0.0,
                   "stored_raw_images": float(np.mean([v.get("stored_raw_images", 0) for v in d.values()])),
                   "n": len(d)} for k, d in by.items()}
    names = ["ours", f"ewc λ={lam:g}"] + [f"replay{b}" for b in REPLAY_BUDGETS]
    if any(n not in by for n in names):
        return summary, {}, {}
    seeds = sorted(set.intersection(*(set(by[n]) for n in names)))
    if len(seeds) < 2:
        return summary, {}, {}
    A = lambda n, k="acc_all_final": [by[n][s][k] for s in seeds]
    primary = {
        "F1_ours_beats_tuned_ewc": test(A("ours"), A(f"ewc λ={lam:g}")),
        "F2_ours_beats_replay200": test(A("ours"), A("replay200")),
        "F3_ours_beats_replay400_all_data": test(A("ours"), A("replay400")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v
    secondary = {
        "S1_replay_storage_curve_400_vs_60": test(A("replay400"), A("replay60")),
        "S1_replay_storage_curve_200_vs_60": test(A("replay200"), A("replay60")),
        "S2_replicate_ours_vs_replay60": test(A("ours"), A("replay60")),
        "S3_first_task_retention_ours_vs_tuned_ewc": test(A("ours", "acc_01_final"), A(f"ewc λ={lam:g}", "acc_01_final")),
    }
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return summary, primary, secondary


def confirm(args):
    lam = json.loads(TUNE_RESULTS.read_text(encoding="utf-8"))["best_lambda"] if args.ewc_lambda == "auto" \
        else float(args.ewc_lambda)
    print(f"λ لـ EWC = {lam:g}" + ("  (من الضبط آلياً)" if args.ewc_lambda == "auto" else ""), flush=True)
    log = OUT / args.log
    specs = []
    for s in args.seeds:
        specs += [("ours", None, s), ("ewc", lam, s)] + [("replay", b, s) for b in REPLAY_BUDGETS]
    started = time.perf_counter()
    rows = [r for r in run_specs(specs, log, args.workers) if r["seed"] in set(args.seeds)]
    summary, primary, secondary = analyze(rows, lam)
    for k, s in summary.items():
        print(f"{k:15s}: " + "  ".join(f"{kk} {v:.3f}" for kk, v in s.items() if kk != "n") + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:42s} فرق {v['mean_diff']:+8.4f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")
    result = {"experiment": "phase18_fairness", "prereg": "docs/PHASE18_PREREG.md", "ewc_lambda": lam,
              "replay_budgets": REPLAY_BUDGETS, "seeds": sorted(set(args.seeds)),
              "dale_all": all(r["dale"] for r in rows), "summary": summary, "primary": primary, "secondary": secondary,
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase18_results.json" if args.log == "phase18_fairness.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--ewc-lambda", default="auto")
    ap.add_argument("--log", default="phase18_fairness.jsonl")
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 2)))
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
