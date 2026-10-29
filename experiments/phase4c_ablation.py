"""المرحلة 4ج: تفكيك طريقتنا على MNIST. أي جزء يصنع الميزة على EWC؟

نفس بروتوكول 4ب (أزواج الأرقام بالتتابع، نفس القارئ)، مع حالات تشيل جزءاً واحداً كل مرة:
- full:          الطريقة كاملة (نوم + إعادة تشغيل + تثبيت لوصلات نموذج كل رقم + تطبيع واعٍ بالحماية).
- no_replay:     بدون إعادة تشغيل (التثبيت باقٍ).
- no_prototype:  بدون إعادة تشغيل وبدون نماذج أرقام. التثبيت يشمل **كل وصلة موسومة**،
                 والسجل ما يعرف أي رقم في الدرس (ذكرى واحدة لكل درس بلا نمط). ما يستخدم الأرقام أبداً.
- no_aware_norm: الطريقة كاملة لكن التطبيع العادي يشمل الجزء المحمي (يختبر I-2).
- ewc:           EWC المكيّفة (λ = 0.01)، كما في 4ب.

القياس بعد آخر درس فقط، واستجابات القشرة لصور المعايرة والاختبار تُحسب مرة وحدة.
التشغيل:  python -m experiments.phase4c_ablation   (حوالي ساعتين على 10 أنوية)
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.phase4b_mnist import (CALIB_PER_CLASS, IDLE_MS, PROJ, SIZES, TASKS, TEST_PER_CLASS,
                                       TRAIN_PER_CLASS, cortex_response, data, pick, pixel_accuracy,
                                       teach_images)
from nabd.brain import Brain, GrowthPolicy
from nabd.sleep import EFFICIENT_SLEEP, LIGHT_SELECTIVE_SLEEP, LIGHT_SLEEP, SleepParams, sleep
from nabd.stats import holm, paired_t_test, sign_flip_test

SEEDS = list(range(31, 41))
METHODS = ("full", "no_replay", "no_prototype", "no_aware_norm", "ewc")
EWC_LAMBDA = 0.01
FULL = SleepParams()
SLEEP_OF = {
    "full": FULL,
    "no_replay": replace(FULL, replay=False),
    "no_prototype": replace(FULL, replay=False, consolidate_scope="all_tagged"),
    "no_aware_norm": FULL,
    "ewc": None,
    "efficient": EFFICIENT_SLEEP,  # المرحلة 4هـ: بدون إعادة تشغيل وبدون وقت نوم إضافي
    "light": LIGHT_SLEEP,                      # المرحلة 4و: فترة هادئة قصيرة ثابتة
    "light_selective": LIGHT_SELECTIVE_SLEEP,  # المرحلة 4و: + إنقاذ الذكريات الضعيفة فقط
}
OUT = Path(__file__).resolve().parent / "output"
WORKERS = min(10, max(1, (os.cpu_count() or 2) - 2))


def ncm(calib_r, test_r, digits):
    means = np.array([calib_r[d].mean(axis=0) for d in digits])
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-12
    hits = []
    for i, d in enumerate(digits):
        t = test_r[d] / (np.linalg.norm(test_r[d], axis=1, keepdims=True) + 1e-12)
        hits.extend(np.argmax(t @ means.T, axis=1) == i)
    return float(np.mean(hits))


def ablation_trial(seed, method, train_per_class=TRAIN_PER_CLASS, calib_per_class=CALIB_PER_CLASS,
                   test_per_class=TEST_PER_CLASS):
    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(1000 + seed)
    train = {d: pick(Xtr, ytr, d, train_per_class, rng) for d in range(10)}
    calib = {d: Xtr[pick(Xtr, ytr, d, calib_per_class, rng, exclude=train[d])] for d in range(10)}
    test = {d: Xte[pick(Xte, yte, d, test_per_class, rng)] for d in range(10)}

    b = Brain(seed=seed, sizes=SIZES, projections=PROJ,
              growth=GrowthPolicy() if method != "ewc" else None,
              ewc_lambda=EWC_LAMBDA if method == "ewc" else 0.0)
    b.net.protection_aware_norm = method != "no_aware_norm"
    sp = SLEEP_OF[method]
    b.run(1000)
    for k, task in enumerate(TASKS):
        images = np.concatenate([Xtr[train[d]] for d in task])
        if method == "no_prototype":
            protos = {"all": []}  # ذكرى واحدة للدرس، بلا نمط وبلا أرقام
        else:
            protos = {d: list(np.argsort(Xtr[train[d]].mean(axis=0))[-20:]) for d in task}
        teach_images(b, f"T{k}", images, protos, important=(method != "ewc"))
        sleep(b, sp) if sp else b.run(IDLE_MS)
    learning = {"learn_sops": int(b.net.sop_count), "learn_input_events": int(b.net.input_events),
                "learn_ms": int(b.net.t),  # كل شي قبل القياس
                "method_ops": int(b.energy_log["lesson_ops"] + b.energy_log["sleep_ops"]),
                "lesson_ops": int(b.energy_log["lesson_ops"]), "sleep_ops": int(b.energy_log["sleep_ops"]),
                "rescues": sum(len(e.get("rescued", [])) for e in b.sleep_log)}
    calib_r = {d: np.array([cortex_response(b, x) for x in calib[d]]) for d in range(10)}
    test_r = {d: np.array([cortex_response(b, x) for x in test[d]]) for d in range(10)}
    return {"seed": seed, "method": method,
            "acc_all_final": ncm(calib_r, test_r, list(range(10))),
            "acc_01_final": ncm(calib_r, test_r, [0, 1]),
            "pixel_acc_all": pixel_accuracy(calib, test, list(range(10))),
            "protected_share": b.committed_share("sensory_cortex"),
            "growth_events": len(b.growth_log), "cells": int(b.net.n),
            "total_spikes": int(b.net.spike_count.sum()), "sim_ms": int(b.net.t), **learning,
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}


def job(spec):
    return spec, ablation_trial(spec[1], spec[0])


def test_entry(a, b):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["a"], t["b"] = list(map(float, a)), list(map(float, b))
    return t


def main():
    OUT.mkdir(exist_ok=True)
    specs = [(m, s) for m in METHODS for s in SEEDS]
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, out in enumerate(pool.map(job, specs), 1):
            results.append(out)
            if i % 10 == 0 or i == len(specs):
                print(f"{i}/{len(specs)} ({time.perf_counter() - started:.0f}s)", flush=True)
    g = lambda m, f: [r[f] for s, r in sorted(results, key=lambda x: x[0][1]) if s[0] == m]

    primary = {
        "H12_replay_matters": test_entry(g("full", "acc_all_final"), g("no_replay", "acc_all_final")),
        "H13_label_free_vs_ewc": test_entry(g("no_prototype", "acc_all_final"), g("ewc", "acc_all_final")),
        "H14_aware_norm_matters": test_entry(g("full", "acc_all_final"), g("no_aware_norm", "acc_all_final")),
        "H15_prototypes_matter": test_entry(g("full", "acc_all_final"), g("no_prototype", "acc_all_final")),
    }
    adjusted = holm({k: v["p"] for k, v in primary.items()})
    for k, v in primary.items():
        v["p_holm"] = adjusted[k]
        v["verdict"] = ("first_better" if v["p_holm"] < 0.05 and v["mean_diff"] > 0 else
                        "second_better" if v["p_holm"] < 0.05 and v["mean_diff"] < 0 else "no_proven_difference")
    exploratory = {f"acc_01/{a}_vs_{b}": test_entry(g(a, "acc_01_final"), g(b, "acc_01_final"))
                   for a, b in (("full", "no_replay"), ("no_prototype", "ewc"),
                                ("full", "no_aware_norm"), ("full", "no_prototype"))}
    means = {f"{m}/{f}": float(np.mean(g(m, f))) for m in METHODS
             for f in ("acc_all_final", "acc_01_final", "protected_share", "growth_events")}
    means["pixels/acc_all"] = float(np.mean(g("full", "pixel_acc_all")))
    out = {"experiment": "phase4c_mnist_ablation", "prereg": "docs/PHASE4C_PREREG.md", "seeds": SEEDS,
           "primary": primary, "exploratory": exploratory, "means": means,
           "max_rate_hz": round(max(r["max_rate_hz"] for _, r in results), 1),
           "dale_always": all(r["dale"] for _, r in results),
           "trials": [{"method": s[0], "seed": s[1], **r} for s, r in results],
           "runtime_s": round(time.perf_counter() - started, 1), "workers": WORKERS,
           "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase4c_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                              encoding="utf-8")
    for k, v in means.items():
        print(f"{k:32s} {v:.3f}")
    for k, v in {**primary, **exploratory}.items():
        print(f"{k:28s} diff {v['mean_diff']:+.3f} CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] "
              f"p {v['p']:.2g} holm {v.get('p_holm', float('nan')):.2g} flip {v['sign_flip_p']:.2g} "
              f"{v.get('verdict', 'استكشافي')}")
    print("النتائج في:", OUT / "phase4c_results.json")


if __name__ == "__main__":
    main()
