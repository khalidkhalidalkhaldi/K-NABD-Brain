"""المرحلة 5: اختبار الطريقة على بيانات أمن سيبراني حقيقية (UNSW-NB15) — كدليل، لا كمنتج.

التعلم المتتابع: الدماغ يتعلم أنواع الهجوم في مجموعات (مجموعتين كل مرة)، بدون أن يعرف الأصناف
مسبقاً وبلا معلم أثناء التعلم (STDP). بعد كل مجموعة ننام (طريقتنا) أو نبقى صاحين (بدون نوم) أو
نثبّت بـ EWC. القياس: أقرب متوسط موحد لتمثيل القشرة، على صور اختبار لم تُدرَّب.

المقاييس:
- acc_all_final: التمييز بين كل أنواع الهجوم بعد آخر مجموعة.
- acc_task0_final: تذكر أول مجموعة بعد تعلم كل الباقي (النسيان).
مرجع: نفس القارئ على الخصائص الخام (بدون دماغ).

هذا دليل على أن الطريقة تعمل على بيانات حقيقية، وليس نظام حماية جاهز للتشغيل.

التشغيل:  python -m experiments.phase5_unsw --seeds 1 2    (تجريبي)
حفظ تلقائي في experiments/output/phase5_unsw.jsonl، ونفس الأمر يكمل الباقي لو انقطع.
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nabd.brain import PROJECTIONS, Brain, GrowthPolicy
from nabd.course import image_input
from nabd.datasets import UNSW_CLASSES, load_unsw
from nabd.network import EXC
from nabd.sleep import sleep

# الأصناف المستخدمة: الثمانية الأكبر (نترك Worms 130 و Shellcode 1133 لقلة عددها)، مجموعتان لكل مهمة
CLASSES = [5, 6, 3, 4, 2, 7, 0, 1]  # Generic, Normal, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor
TASKS = [CLASSES[i:i + 2] for i in range(0, len(CLASSES), 2)]
TRAIN_PER_CLASS, CALIB_PER_CLASS, TEST_PER_CLASS = 40, 10, 40
PRESENT_MS, REST_MS, MEASURE_MS = 100, 50, 100
RATE_HZ, IDLE_MS = 2000.0, 1500
SIZES = {"thalamus": 60, "sensory_cortex": 120}   # 42 خاصية، 96 خلية قشرية منشّطة
PROJ = (("thalamus", "sensory_cortex", 0.3, EXC, False, 0.8),) + PROJECTIONS[1:]
EWC_LAMBDA = 0.01
OUT = Path(__file__).resolve().parent / "output"
LOG = OUT / "phase5_unsw.jsonl"
_DATA = {}


def data():
    if not _DATA:
        _DATA["tr"], _DATA["te"] = load_unsw("train"), load_unsw("test")
    return _DATA["tr"], _DATA["te"]


def pick(y, cls, count, rng, exclude=None):
    idx = np.flatnonzero(y == cls)
    if exclude is not None:
        idx = np.setdiff1d(idx, exclude)
    return rng.choice(idx, min(count, idx.size), replace=False)


def cortex_response(b, vec):
    _, ids = b.run(MEASURE_MS, image_input(b, vec, RATE_HZ), learn=False)
    cortex = b.cells("sensory_cortex", EXC)
    return np.bincount(ids, minlength=b.net.n)[cortex].astype(float)


def ncm(calib_r, test_r, classes):
    means = np.array([calib_r[c].mean(axis=0) for c in classes])
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-12
    hits = []
    for i, c in enumerate(classes):
        t = test_r[c] / (np.linalg.norm(test_r[c], axis=1, keepdims=True) + 1e-12)
        hits.extend(np.argmax(t @ means.T, axis=1) == i)
    return float(np.mean(hits))


def pixel_ncm(calib, test, classes):
    means = np.array([calib[c].mean(axis=0) for c in classes])
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-12
    hits = [np.argmax(means @ (x / (np.linalg.norm(x) + 1e-12))) == i
            for i, c in enumerate(classes) for x in test[c]]
    return float(np.mean(hits))


def teach_task(b, name, vectors, protos, method):
    net, mod = b.net, b.net.mod
    ops_start = b.ops()
    grown = b.maybe_grow(name)
    previous, mod.acetylcholine = mod.acetylcholine, 2.0
    track, omega, shown = method == "ewc", 0.0, 0
    order = net.rng.permutation(len(vectors))
    try:
        for i in order:
            _, ids = b.run(PRESENT_MS, image_input(b, vectors[i], RATE_HZ), learn=True)
            if track:
                r = np.bincount(ids, minlength=net.n) * (1000.0 / PRESENT_MS)
                omega, shown = omega + np.outer(r, r), shown + 1
            b.run(REST_MS, learn=True)
    finally:
        mod.acetylcholine = previous
    if track and shown:
        omega = np.where(net.mask_ee, omega / shown, 0.0)
        net.ewc_consolidate(omega / max(omega.max(), 1e-12))
    b.energy_log["lesson_ops"] += b.ops() - ops_start
    for c, proto in protos.items():
        b.memories.add(f"{name}:{c}", proto, name, net.t,
                       importance=1.0 if method == "ours" else 0.0, cells=grown.tolist())


def trial(seed, method):
    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(2000 + seed)
    train = {c: pick(ytr, c, TRAIN_PER_CLASS, rng) for c in CLASSES}
    calib = {c: Xtr[pick(ytr, c, CALIB_PER_CLASS, rng, exclude=train[c])] for c in CLASSES}
    test = {c: Xte[pick(yte, c, TEST_PER_CLASS, rng)] for c in CLASSES}

    b = Brain(seed=seed, sizes=SIZES, projections=PROJ,
              growth=GrowthPolicy() if method == "ours" else None,
              ewc_lambda=EWC_LAMBDA if method == "ewc" else 0.0)
    b.run(1000)
    for k, task in enumerate(TASKS):
        vectors = np.concatenate([Xtr[train[c]] for c in task])
        protos = {c: list(np.argsort(Xtr[train[c]].mean(axis=0))[-15:]) for c in task}
        teach_task(b, f"T{k}", vectors, protos, method)
        sleep(b) if method == "ours" else b.run(IDLE_MS)
    calib_r = {c: np.array([cortex_response(b, x) for x in calib[c]]) for c in CLASSES}
    test_r = {c: np.array([cortex_response(b, x) for x in test[c]]) for c in CLASSES}
    return {"seed": seed, "method": method,
            "acc_all_final": ncm(calib_r, test_r, CLASSES),
            "acc_task0_final": ncm(calib_r, test_r, TASKS[0]),
            "pixel_acc_all": pixel_ncm(calib, test, CLASSES),
            "cells": int(b.net.n), "growth_events": len(b.growth_log),
            "method_ops": int(b.energy_log["lesson_ops"] + b.energy_log["sleep_ops"]),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}


def job(spec):
    return spec, trial(spec[1], spec[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["no_sleep", "ours", "ewc"])
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    specs = [(m, s) for m in args.methods for s in args.seeds]
    done = set()
    if LOG.exists():
        done = {tuple(json.loads(l)["spec"]) for l in LOG.read_text(encoding="utf-8").splitlines()}
    todo = [s for s in specs if s not in done]
    print(f"الأصناف: {[UNSW_CLASSES[c] for c in CLASSES]}")
    print(f"{len(specs)} تشغيل، المنجز {len(done)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for spec, r in pool.map(job, todo):
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ {spec[0]:9s} بذرة {spec[1]}: all {r['acc_all_final']:.3f}  task0 {r['acc_task0_final']:.3f}  "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)
    rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines()]
    for m in args.methods:
        rs = [r for r in rows if r["method"] == m]
        if rs:
            a = np.array([r["acc_all_final"] for r in rs])
            t0 = np.array([r["acc_task0_final"] for r in rs])
            print(f"{m:9s} all {a.mean():.3f}±{a.std(ddof=1) if a.size>1 else 0:.3f}  "
                  f"task0 {t0.mean():.3f}  pixels {np.mean([r['pixel_acc_all'] for r in rs]):.3f}  "
                  f"max {max(r['max_rate_hz'] for r in rs):.1f}")
    print(f"الوقت {time.perf_counter()-started:.0f}s")


if __name__ == "__main__":
    main()
