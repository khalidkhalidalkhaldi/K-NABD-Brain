"""تشخيص صادق قبل أي ادعاء (strong_p3، استكشافي — بذور التطوير 1–10 فقط، لا تمسّ بذور التأكيد).

السؤال: وين نقف بالضبط؟ ثلاث ضوابط ناقصة من strong_p2:
  frozen        : نفس الشبكة بلا أي تعلّم إطلاقاً (أوزان عشوائية مجمّدة) ← هل التعلّم يفيد التمثيل أصلاً؟
  joint_ours    : نفس الصور كلها (10 أرقام) مخلوطة في درس واحد + نوم ← سقف هذي الشبكة (لا تعلّم متتابع)
  joint_nosleep : نفسه بلا نوم
القارئ نفسه (أقرب متوسط، 10 صور معايرة لكل رقم)، ونفس اختيار الصور لكل الطرق (rng = 1000 + بذرة).
هذي أرقام تطوير للتصميم فقط؛ أي ادعاء يحتاج تسجيلاً مسبقاً وبذور تأكيد جديدة.

  python -m experiments.strong_p3_diag --seeds 1 2 ... 10 --workers 6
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
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "output"
DIAG_METHODS = ("frozen", "joint_ours", "joint_nosleep", "seq_ours", "seq_nosleep")


def diag_trial(seed, method):
    """نسخة حرفية من mnist_trial مع تغيير واحد لكل ذراع (موثّق أعلاه). seq_* = mnist_trial نفسها بلا تعديل."""
    import experiments.phase4b_mnist as m4
    if method.startswith("seq_"):
        t = time.perf_counter()
        r = m4.mnist_trial(seed, "ours" if method == "seq_ours" else "no_sleep")
        r.update(method=method, wall_s=round(time.perf_counter() - t, 1))
        return r
    from nabd.brain import Brain, GrowthPolicy
    from nabd.sleep import sleep
    (Xtr, ytr), (Xte, yte) = m4.data()
    rng = np.random.default_rng(1000 + seed)            # نفس اختيار الصور في كل التجارب
    train = {d: m4.pick(Xtr, ytr, d, m4.TRAIN_PER_CLASS, rng) for d in range(10)}
    calib = {d: Xtr[m4.pick(Xtr, ytr, d, m4.CALIB_PER_CLASS, rng, exclude=train[d])] for d in range(10)}
    test = {d: Xte[m4.pick(Xte, yte, d, m4.TEST_PER_CLASS, rng)] for d in range(10)}
    ours = method == "joint_ours"
    b = Brain(seed=seed, sizes=m4.SIZES, projections=m4.PROJ, growth=GrowthPolicy() if ours else None)
    started = time.perf_counter()
    if method != "frozen":                               # frozen: لا تشغيل بتعلّم أبداً
        b.run(1000)
        digits = list(range(10))
        images = np.concatenate([Xtr[train[d]] for d in digits])
        protos = {d: list(np.argsort(Xtr[train[d]].mean(axis=0))[-20:]) for d in digits}
        m4.teach_images(b, "ALL", images, protos, important=ours)
        sleep(b) if ours else b.run(m4.IDLE_MS)
    digits = list(range(10))
    return {"seed": seed, "method": method,
            "acc_01_final": m4.ncm_accuracy(b, calib, test, [0, 1]),
            "acc_all_final": m4.ncm_accuracy(b, calib, test, digits),
            "pixel_acc_all": m4.pixel_accuracy(calib, test, digits),
            "cells": int(b.net.n), "growth_events": len(b.growth_log), "sim_ms": int(b.net.t),
            "wall_s": round(time.perf_counter() - started, 1)}


def job(spec):
    dataset, method, seed = spec
    from experiments.strong_p2 import set_dataset
    set_dataset(dataset)
    r = diag_trial(seed, method)
    r["dataset"] = dataset
    return spec, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--methods", nargs="+", default=list(DIAG_METHODS))
    ap.add_argument("--datasets", nargs="+", default=["mnist", "fashion"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if any(s > 100 for s in args.seeds):
        raise SystemExit("تشخيص = بذور تطوير فقط (≤100). بذور التأكيد محجوزة.")
    OUT.mkdir(exist_ok=True)
    log = OUT / "strong_p3_diag.jsonl"
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
    specs = [(d, m, s) for d in args.datasets for m in args.methods for s in args.seeds]
    todo = [s for s in specs if tuple(s) not in done]
    print(f"{len(specs)} تشغيل · باقٍ {len(todo)}", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]}/{spec[1]} بذرة {spec[2]}: "
                  f"{r['acc_all_final'] * 100:5.1f}%  (بكسل {r['pixel_acc_all'] * 100:4.1f}%, "
                  f"{r['wall_s']:.0f}s)  [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
