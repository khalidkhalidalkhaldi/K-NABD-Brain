"""المرحلة 4ب: صور حقيقية (MNIST) بتعلم متتابع: الأرقام 0 و1، ثم 2 و3، ... ثم 8 و9.

الدماغ ما يعرف الأرقام مسبقاً، ولا فيه معلم يصحح أثناء التعلم (STDP بلا إشراف). بعد كل مرحلة
نقرأ تمثيل القشرة: متوسط استجابة القشرة لكل رقم من صور معايرة قليلة، ثم كل صورة اختبار
تُنسب للرقم الأقرب (أقرب متوسط، جيب التمام). القارئ نفسه لكل الطرق، فالفرق في التمثيل فقط.

المقاييس:
- acc_all_final: دقة التمييز بين الأرقام العشرة بعد آخر مرحلة.
- acc_01_after_1 و acc_01_final: دقة التمييز بين 0 و 1 بعد تعلمهما، وبعد تعلم كل الباقي (النسيان).
مرجع: نفس القارئ على البكسلات الخام مباشرة (بدون دماغ).

الذكرى لكل رقم: أقوى 20 بكسل في متوسط صوره (تُستخدم في إعادة التشغيل والتثبيت وقت النوم).
"""
import numpy as np

from nabd.brain import PROJECTIONS, Brain, GrowthPolicy
from nabd.course import image_input
from nabd.datasets import load_mnist
from nabd.network import EXC
from nabd.sleep import sleep

TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
TRAIN_PER_CLASS, CALIB_PER_CLASS, TEST_PER_CLASS = 40, 10, 30
PRESENT_MS, REST_MS, MEASURE_MS = 100, 50, 100
IMAGE_RATE_HZ = 2000.0
IDLE_MS = 1500
SIZES = {"thalamus": 245, "sensory_cortex": 250}   # 196 بكسل، 200 خلية قشرية منشّطة
PROJ = (("thalamus", "sensory_cortex", 0.08, EXC, False, 0.8),) + PROJECTIONS[1:]

_DATA = {}


def data():
    if not _DATA:
        _DATA["train"], _DATA["test"] = load_mnist("train"), load_mnist("test")
    return _DATA["train"], _DATA["test"]


def pick(images, labels, digit, count, rng, exclude=None):
    idx = np.flatnonzero(labels == digit)
    if exclude is not None:
        idx = np.setdiff1d(idx, exclude)
    return rng.choice(idx, count, replace=False)


def cortex_response(b, image):
    _, ids = b.run(MEASURE_MS, image_input(b, image, IMAGE_RATE_HZ), learn=False)
    cortex = b.cells("sensory_cortex", EXC)
    counts = np.bincount(ids, minlength=b.net.n)[cortex].astype(float)
    return counts


def ncm_accuracy(b, calib, test, digits):
    """أقرب متوسط (جيب التمام) بين الأرقام المعطاة فقط."""
    means = []
    for d in digits:
        m = np.mean([cortex_response(b, x) for x in calib[d]], axis=0)
        means.append(m / (np.linalg.norm(m) + 1e-12))
    means = np.array(means)
    correct = total = 0
    for i, d in enumerate(digits):
        for x in test[d]:
            r = cortex_response(b, x)
            correct += int(np.argmax(means @ (r / (np.linalg.norm(r) + 1e-12))) == i)
            total += 1
    return correct / total


def pixel_accuracy(calib, test, digits):
    means = np.array([np.mean(calib[d], axis=0) for d in digits])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    hits = [np.argmax(means @ (x / np.linalg.norm(x))) == i for i, d in enumerate(digits) for x in test[d]]
    return float(np.mean(hits))


def teach_images(b, name, images, memories, important):
    """درس صور: كل صورة 100 ms مع انتباه، ثم يسجل ذكرى لكل رقم. يجمع أهمية EWC لو مفعّل."""
    net, mod = b.net, b.net.mod
    start, ops_start = net.t, b.ops()
    grown = b.maybe_grow(name)
    previous, mod.acetylcholine = mod.acetylcholine, 2.0
    track, omega, shown = bool(net.ewc_lambda), 0.0, 0
    order = net.rng.permutation(len(images))
    try:
        for i in order:
            _, ids = b.run(PRESENT_MS, image_input(b, images[i], IMAGE_RATE_HZ), learn=True)
            if track:
                r = np.bincount(ids, minlength=net.n) * (1000.0 / PRESENT_MS)
                omega, shown = omega + np.outer(r, r), shown + 1
            b.run(REST_MS, learn=b.rest_learn())     # الافتراضي True (المرحلة 15: خيار بلا STDP)
    finally:
        mod.acetylcholine = previous
    if track and shown:
        omega = np.where(net.mask_ee, omega / shown, 0.0)
        net.ewc_consolidate(omega / max(omega.max(), 1e-12))
    b.energy_log["lesson_ops"] += b.ops() - ops_start
    for digit, proto in memories.items():
        b.memories.add(f"{name}:{digit}", proto, name, start,
                       importance=1.0 if important else 0.0, cells=grown.tolist())


def mnist_trial(seed, method, ewc_lambda=0.0, lesson_rest="learn"):
    """method: no_sleep / ours (نوم + مهم + نمو) / ewc. lesson_rest: وضع الراحة بين الصور (المرحلة 15)."""
    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(1000 + seed)  # اختيار الصور مستقل عن الدماغ ونفسه لكل الطرق
    train = {d: pick(Xtr, ytr, d, TRAIN_PER_CLASS, rng) for d in range(10)}
    calib = {d: Xtr[pick(Xtr, ytr, d, CALIB_PER_CLASS, rng, exclude=train[d])] for d in range(10)}
    test = {d: Xte[pick(Xte, yte, d, TEST_PER_CLASS, rng)] for d in range(10)}

    b = Brain(seed=seed, sizes=SIZES, projections=PROJ,
              growth=GrowthPolicy() if method == "ours" else None,
              ewc_lambda=ewc_lambda if method == "ewc" else 0.0, lesson_rest=lesson_rest)
    b.run(1000)
    acc_01_after_1 = None
    for k, task in enumerate(TASKS):
        images = np.concatenate([Xtr[train[d]] for d in task])
        protos = {d: list(np.argsort(Xtr[train[d]].mean(axis=0))[-20:]) for d in task}
        teach_images(b, f"T{k}", images, protos, important=(method == "ours"))
        if k == 0:
            acc_01_after_1 = ncm_accuracy(b, calib, test, [0, 1])
        sleep(b) if method == "ours" else b.run(IDLE_MS)
    digits = list(range(10))
    return {"seed": seed, "method": method,
            "acc_01_after_1": acc_01_after_1,
            "acc_01_final": ncm_accuracy(b, calib, test, [0, 1]),
            "acc_all_final": ncm_accuracy(b, calib, test, digits),
            "pixel_acc_all": pixel_accuracy(calib, test, digits),
            "pixel_acc_01": pixel_accuracy(calib, test, [0, 1]),
            "cells": int(b.net.n), "growth_events": len(b.growth_log),
            "total_spikes": int(b.net.spike_count.sum()), "sim_ms": int(b.net.t),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}
