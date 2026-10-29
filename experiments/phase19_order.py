"""المرحلة 19: المتانة لترتيب المهام — أزواج أرقام عشوائية لكل بذرة. (prereg: docs/PHASE19_PREREG.md)

في كل المراحل السابقة الترتيب ثابت: (0،1) ثم (2،3) ثم (4،5) ثم (6،7) ثم (8،9). سؤال أي محكّم: هل الميزة خاصة بهذا الترتيب؟
هنا كل بذرة تأخذ ترتيباً عشوائياً مختلفاً للأرقام العشرة (يُقسَّم لخمسة أزواج)، ونفس الترتيب لكل الطرق داخل البذرة.

الطرق (كودها الأصلي بلا تعديل؛ يتغيّر TASKS فقط):
  ours (mnist_trial «ours») / ours_activity (بلا تسميات، المرحلة 16) / ewc بـ λ المضبوطة في المرحلة 18 / replay60
المقياس: acc_all_final (الأرقام العشرة، لا يعتمد على الترتيب). acc_01_* في النتائج تقيس الرقمين 0 و 1 أينما وقعا — لا تُحلَّل.

التشغيل: python -m experiments.phase19_order --seeds 251 ... 260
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
METHODS = ("ours", "ours_activity", "ewc", "replay60")
TUNE_RESULTS = OUT / "phase18_tune_results.json"


def task_order(seed):
    """ترتيب عشوائي للأرقام العشرة، مقسوم لخمسة أزواج. مستقل عن الدماغ وعن اختيار الصور."""
    perm = np.random.default_rng(7000 + seed).permutation(10)
    return [(int(perm[2 * i]), int(perm[2 * i + 1])) for i in range(5)]


def job(spec):
    method, lam, seed = spec
    import experiments.phase4b_mnist as m4
    import experiments.phase6_replay as m6
    tasks = task_order(seed)
    m4.TASKS = m6.TASKS = tasks          # كل عامل ينفّذ تشغيلاً واحداً في المرة، فالتعديل محلي له
    if method == "ours":
        r = m4.mnist_trial(seed, "ours")
    elif method == "ewc":
        r = m4.mnist_trial(seed, "ewc", ewc_lambda=lam)
    elif method == "replay60":
        r = m6.replay_trial(seed, 60)
    elif method == "ours_activity":
        from experiments.phase16_label_free import trial_activity
        r = trial_activity(seed)
    else:
        raise ValueError(method)
    r.update(method=method, param=lam, seed=seed, tasks=tasks)
    return spec, r


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault(r["method"], {})[r["seed"]] = r
    summary = {m: {"acc_all_final": float(np.mean([v["acc_all_final"] for v in d.values()])),
                   "sd": float(np.std([v["acc_all_final"] for v in d.values()], ddof=1)) if len(d) > 1 else 0.0,
                   "n": len(d)} for m, d in by.items()}
    if any(m not in by for m in METHODS):
        return summary, {}, {}
    seeds = sorted(set.intersection(*(set(by[m]) for m in METHODS)))
    if len(seeds) < 2:
        return summary, {}, {}
    A = lambda m: [by[m][s]["acc_all_final"] for s in seeds]
    primary = {
        "O1_ours_beats_tuned_ewc": test(A("ours"), A("ewc")),
        "O2_ours_beats_replay60": test(A("ours"), A("replay60")),
        "O3_label_free_beats_tuned_ewc": test(A("ours_activity"), A("ewc")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v
    secondary = {
        "S1_labels_vs_label_free": test(A("ours"), A("ours_activity")),
        "S2_label_free_beats_replay60": test(A("ours_activity"), A("replay60")),
    }
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return summary, primary, secondary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--ewc-lambda", default="auto")
    ap.add_argument("--log", default="phase19_order.jsonl")
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    lam = json.loads(TUNE_RESULTS.read_text(encoding="utf-8"))["best_lambda"] if args.ewc_lambda == "auto" \
        else float(args.ewc_lambda)
    print(f"λ لـ EWC = {lam:g}" + ("  (من ضبط المرحلة 18 آلياً)" if args.ewc_lambda == "auto" else ""), flush=True)
    log = OUT / args.log
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(m, lam if m == "ewc" else None, s) for s in args.seeds for m in METHODS]
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:14s} بذرة {spec[2]}: دقة {r['acc_all_final'] * 100:5.1f}%  "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)

    wanted = set(args.seeds)
    rows = [r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()) if r["seed"] in wanted]
    summary, primary, secondary = analyze(rows)
    for m, s in summary.items():
        print(f"{m:14s}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "n") + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:36s} فرق {v['mean_diff']:+8.4f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")
    result = {"experiment": "phase19_task_order", "prereg": "docs/PHASE19_PREREG.md", "ewc_lambda": lam,
              "orders": {s: task_order(s) for s in sorted(wanted)}, "seeds": sorted(wanted),
              "dale_all": all(r["dale"] for r in rows), "summary": summary, "primary": primary, "secondary": secondary,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase19_results.json" if args.log == "phase19_order.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
