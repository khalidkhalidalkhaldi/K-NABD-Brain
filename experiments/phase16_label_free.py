"""المرحلة 16 (مقترح 4د): التثبيت بلا تسميات على MNIST. (prereg: docs/PHASE16_PREREG.md)

في طريقتنا الحالية (المرحلة 6)، «ذكرى» كل رقم = أقوى 20 بكسل في متوسط صور ذلك الرقم → تحتاج معرفة الرقم (تسمية).
هنا `ours_activity`: نفس الطريقة بالضبط، لكن الذكرى تُحدَّد **من نشاط الدرس نفسه**: أنشط N خلية مهاد أثناء عرض صور الدرس
(بلا أي معرفة بالأرقام). ذكرى واحدة لكل درس (التقسيم لاثنتين يحتاج معرفة عدد الأرقام = تسمية مقنّعة).
حدود الدرس معروفة، كما يستخدمها EWC أيضاً (يثبّت بعد كل مهمة).

الطرق (بروتوكول المرحلة 6 نفسه، نفس اختيار الصور ونفس القارئ):
  ours_labels   : طريقتنا الحالية (ذكرى لكل رقم بالتسمية) — مرجع
  ours_activity : طريقتنا بلا تسميات (الجديد)
  ewc (λ=0.01) / replay60 / no_sleep : الخطوط
التسميات تُستخدم في ours_activity **للتشخيص فقط** (تشابه ذكرى النشاط مع ذكرى التسمية)، لا في الطريقة.

التشغيل: python -m experiments.phase16_label_free --seeds 221 ... 230 [--lesson-rest learn|no_stdp]
حفظ قابل للاستئناف في experiments/output/phase16_label_free.jsonl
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
METHODS = ("ours_labels", "ours_activity", "ewc", "replay60", "no_sleep")
N_CELLS = 40                  # = رقمان × 20 بكسل في نسخة التسميات (نفس عدد خلايا المدخل المحمية)
EWC_LAMBDA = 0.01
NONINF_MARGIN = 0.05          # حدّ عدم الدونية: 5 نقاط دقة


def teach_images_activity(b, name, images, n_cells, important):
    """مثل phase4b_mnist.teach_images حرفياً، لكن الذكرى = أنشط n_cells خلية مهاد أثناء الدرس (بلا تسميات)."""
    from experiments.phase4b_mnist import IMAGE_RATE_HZ, PRESENT_MS, REST_MS
    from nabd.course import image_input
    from nabd.network import EXC

    net, mod = b.net, b.net.mod
    start, ops_start = net.t, b.ops()
    grown = b.maybe_grow(name)
    previous, mod.acetylcholine = mod.acetylcholine, 2.0
    thal = b.cells("thalamus", EXC)
    counts = np.zeros(thal.size)
    order = net.rng.permutation(len(images))
    try:
        for i in order:
            _, ids = b.run(PRESENT_MS, image_input(b, images[i], IMAGE_RATE_HZ), learn=True)
            counts += np.bincount(ids, minlength=net.n)[thal]
            b.run(REST_MS, learn=b.rest_learn())
    finally:
        mod.acetylcholine = previous
    b.energy_log["lesson_ops"] += b.ops() - ops_start
    proto = sorted(int(i) for i in np.argsort(counts)[-n_cells:])   # فهارس المهاد = فهارس البكسل
    b.memories.add(f"{name}:activity", proto, name, start,
                   importance=1.0 if important else 0.0, cells=grown.tolist())
    return proto


def trial_activity(seed, lesson_rest="learn", n_cells=N_CELLS):
    """مثل phase4b_mnist.mnist_trial(method="ours") حرفياً، ما عدا تعريف الذكرى."""
    from experiments.phase4b_mnist import (CALIB_PER_CLASS, PROJ, SIZES, TASKS, TEST_PER_CLASS, TRAIN_PER_CLASS,
                                           data, ncm_accuracy, pick, pixel_accuracy)
    from nabd.brain import Brain, GrowthPolicy
    from nabd.sleep import sleep

    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(1000 + seed)
    train = {d: pick(Xtr, ytr, d, TRAIN_PER_CLASS, rng) for d in range(10)}
    calib = {d: Xtr[pick(Xtr, ytr, d, CALIB_PER_CLASS, rng, exclude=train[d])] for d in range(10)}
    test_set = {d: Xte[pick(Xte, yte, d, TEST_PER_CLASS, rng)] for d in range(10)}

    b = Brain(seed=seed, sizes=SIZES, projections=PROJ, growth=GrowthPolicy(), lesson_rest=lesson_rest)
    b.run(1000)
    acc_01_after_1, jaccard = None, []
    for k, task in enumerate(TASKS):
        images = np.concatenate([Xtr[train[d]] for d in task])
        proto = teach_images_activity(b, f"T{k}", images, n_cells, important=True)
        # تشخيص فقط (لا يدخل الطريقة): تشابه ذكرى النشاط مع اتحاد ذكريات التسمية للدرس نفسه
        labeled = set().union(*(set(np.argsort(Xtr[train[d]].mean(axis=0))[-20:].tolist()) for d in task))
        jaccard.append(len(set(proto) & labeled) / len(set(proto) | labeled))
        if k == 0:
            acc_01_after_1 = ncm_accuracy(b, calib, test_set, [0, 1])
        sleep(b)
    digits = list(range(10))
    return {"seed": seed, "method": "ours_activity",
            "acc_01_after_1": acc_01_after_1,
            "acc_01_final": ncm_accuracy(b, calib, test_set, [0, 1]),
            "acc_all_final": ncm_accuracy(b, calib, test_set, digits),
            "pixel_acc_all": pixel_accuracy(calib, test_set, digits),
            "jaccard_vs_labels": [round(j, 3) for j in jaccard],
            "cells": int(b.net.n), "growth_events": len(b.growth_log),
            "total_spikes": int(b.net.spike_count.sum()), "sim_ms": int(b.net.t),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}


def job(spec):
    method, rest, seed = spec
    if method == "ours_activity":
        r = trial_activity(seed, lesson_rest=rest)
    elif method == "replay60":
        from experiments.phase6_replay import replay_trial
        r = replay_trial(seed, 60, lesson_rest=rest)
    else:
        from experiments.phase4b_mnist import mnist_trial
        name = "ours" if method == "ours_labels" else method
        r = mnist_trial(seed, name, ewc_lambda=EWC_LAMBDA if method == "ewc" else 0.0, lesson_rest=rest)
    r.update(method=method, rest=rest, seed=seed)
    return spec, r


def analyze(rows, rest):
    from nabd.stats import holm

    by = {}
    for r in rows:
        if r["rest"] == rest:
            by.setdefault(r["method"], {})[r["seed"]] = r
    summary = {m: {"acc_all_final": float(np.mean([v["acc_all_final"] for v in d.values()])),
                   "sd": float(np.std([v["acc_all_final"] for v in d.values()], ddof=1)) if len(d) > 1 else 0.0,
                   # خط إعادة العينات (phase6) لا يسجّل acc_01_final → يُترك فارغاً له
                   "acc_01_final": (float(np.mean([v["acc_01_final"] for v in d.values()]))
                                    if all("acc_01_final" in v for v in d.values()) else None),
                   "n": len(d)} for m, d in by.items()}
    if "ours_activity" in by:
        summary["ours_activity"]["jaccard_vs_labels_mean"] = float(np.mean(
            [np.mean(v["jaccard_vs_labels"]) for v in by["ours_activity"].values()]))
    if any(m not in by for m in METHODS):
        return summary, {}, {}
    seeds = sorted(set.intersection(*(set(by[m]) for m in METHODS)))
    if len(seeds) < 2:
        return summary, {}, {}
    A = lambda m, k="acc_all_final": [by[m][s][k] for s in seeds]
    primary = {
        "L1_label_free_beats_ewc": test(A("ours_activity"), A("ewc")),
        "L2_label_free_beats_replay60": test(A("ours_activity"), A("replay60")),
        "L3_label_free_beats_no_sleep": test(A("ours_activity"), A("no_sleep")),
        # عدم الدونية: (بلا تسميات − بالتسميات) > −5 نقاط ⇔ (بلا تسميات + 0.05) > بالتسميات
        "L4_noninferior_to_labels": test([a + NONINF_MARGIN for a in A("ours_activity")], A("ours_labels")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v
    raw = test(A("ours_activity"), A("ours_labels"))
    primary["L4_noninferior_to_labels"]["raw_diff"] = raw["mean_diff"]
    primary["L4_noninferior_to_labels"]["raw_ci95"] = raw["ci95"]
    secondary = {
        "S1_label_free_vs_labels_two_sided": raw,
        "S2_first_task_retention_vs_ewc": test(A("ours_activity", "acc_01_final"), A("ewc", "acc_01_final")),
        "S2_first_task_retention_vs_labels": test(A("ours_activity", "acc_01_final"), A("ours_labels", "acc_01_final")),
        "S3_replicate_labels_vs_ewc": test(A("ours_labels"), A("ewc")),
        "S3_replicate_labels_vs_replay60": test(A("ours_labels"), A("replay60")),
    }
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return summary, primary, secondary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--lesson-rest", default="learn", choices=("learn", "no_stdp"))
    ap.add_argument("--log", default="phase16_label_free.jsonl")
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / args.log
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(m, args.lesson_rest, s) for s in args.seeds for m in METHODS]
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
    summary, primary, secondary = analyze(rows, args.lesson_rest)
    for m, s in summary.items():
        print(f"{m:14s}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "n" and v is not None) + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:36s} فرق {v['mean_diff']:+8.4f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")

    result = {"experiment": "phase16_label_free_consolidation", "prereg": "docs/PHASE16_PREREG.md",
              "methods": METHODS, "n_cells": N_CELLS, "ewc_lambda": EWC_LAMBDA, "noninferiority_margin": NONINF_MARGIN,
              "lesson_rest": args.lesson_rest, "seeds": sorted(wanted), "dale_all": all(r["dale"] for r in rows),
              "summary": summary, "primary": primary, "secondary": secondary,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase16_results.json" if args.log == "phase16_label_free.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
