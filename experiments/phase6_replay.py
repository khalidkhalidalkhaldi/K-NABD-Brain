"""المرحلة 6: مقارنة مع خط «إعادة العينات» (Replay) — خط مقارنة أقوى من EWC.

إعادة العينات تخزّن صوراً حقيقية من المهام القديمة (بأخذ المستودع reservoir، المعيار القياسي)
وتعيد عرضها متداخلةً مع الجديد، فما تنسى. لكنها تخزّن بيانات المستخدم (ذاكرة أكبر وخصوصية أقل).
طريقتنا لا تخزّن أي صورة خام.

نقيس شيئين معاً على MNIST (تعلّم أزواج الأرقام بالتتابع، نفس بروتوكول المرحلة 4ج):
- الدقة على 10 أرقام في النهاية.
- عدد الصور الخام المخزّنة (الخصوصية/الذاكرة): إعادة العينات > 0، طريقتنا = 0.

الطرق: no_sleep، ewc، replay (بميزانيتين)، ours.
التشغيل:  python -m experiments.phase6_replay --seeds 1 2    (تجريبي)
حفظ تلقائي في experiments/output/phase6_replay.jsonl.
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

from experiments.phase4b_mnist import (CALIB_PER_CLASS, IDLE_MS, PRESENT_MS, PROJ, REST_MS, SIZES, TASKS,
                                       TEST_PER_CLASS, TRAIN_PER_CLASS, cortex_response, data, pick,
                                       pixel_accuracy)
from experiments.phase4b_mnist import mnist_trial
from experiments.phase4c_ablation import ncm
from nabd.brain import Brain
from nabd.course import image_input

RATE_HZ = 2000.0
REPLAY_BUDGETS = (20, 60)   # إجمالي الصور الخام المخزّنة في المستودع
PIXELS_PER_IMAGE = 196      # 14×14


def reservoir_add(buffer, labels, items, item_labels, budget, rng, seen):
    """أخذ المستودع (reservoir sampling): كل صورة واردة لها فرصة متساوية للبقاء في المستودع."""
    for vec, lab in zip(items, item_labels):
        seen[0] += 1
        if len(buffer) < budget:
            buffer.append(vec); labels.append(lab)
        else:
            j = rng.integers(0, seen[0])
            if j < budget:
                buffer[j] = vec; labels[j] = lab


def replay_trial(seed, budget, lesson_rest="learn"):
    """خط إعادة العينات: بلا نوم ولا نمو ولا حماية. يخزّن صوراً قديمة ويعيد عرضها مع الجديد.

    lesson_rest: وضع الراحة بين الصور (المرحلة 15)، الافتراضي تعلّم كامل كما في المرحلة 6.
    """
    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(1000 + seed)       # نفس بذرة اختيار الصور في بقية التجارب
    train = {d: pick(Xtr, ytr, d, TRAIN_PER_CLASS, rng) for d in range(10)}
    calib = {d: Xtr[pick(Xtr, ytr, d, CALIB_PER_CLASS, rng, exclude=train[d])] for d in range(10)}
    test = {d: Xte[pick(Xte, yte, d, TEST_PER_CLASS, rng)] for d in range(10)}

    b = Brain(seed=seed, sizes=SIZES, projections=PROJ, lesson_rest=lesson_rest)   # دماغ عادي، بلا آلياتنا
    b.run(1000)
    buf, buf_y, seen = [], [], [0]
    brng = np.random.default_rng(5000 + seed)
    for task in TASKS:
        new = np.concatenate([Xtr[train[d]] for d in task])
        new_y = np.concatenate([[d] * len(train[d]) for d in task])
        mix = list(new) + list(buf)                          # تداخل الجديد مع عينات قديمة
        order = brng.permutation(len(mix))
        prev, b.net.mod.acetylcholine = b.net.mod.acetylcholine, 2.0
        try:
            for i in order:
                b.run(PRESENT_MS, image_input(b, mix[i], RATE_HZ), learn=True)
                b.run(REST_MS, learn=b.rest_learn())
        finally:
            b.net.mod.acetylcholine = prev
        reservoir_add(buf, buf_y, new, new_y, budget, brng, seen)
        b.run(IDLE_MS)
    calib_r = {d: np.array([cortex_response(b, x) for x in calib[d]]) for d in range(10)}
    test_r = {d: np.array([cortex_response(b, x) for x in test[d]]) for d in range(10)}
    return {"seed": seed, "method": f"replay{budget}",
            "acc_all_final": ncm(calib_r, test_r, list(range(10))),
            "pixel_acc_all": pixel_accuracy(calib, test, list(range(10))),
            "stored_raw_images": len(buf),
            "stored_bytes": len(buf) * PIXELS_PER_IMAGE * 4,
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}


def job(spec):
    method, seed = spec
    if method.startswith("replay"):
        r = replay_trial(seed, int(method[6:]))
    else:
        # ours / ewc / no_sleep عبر نفس دالة MNIST (نفس البروتوكول تماماً)
        lam = 0.01 if method == "ewc" else 0.0      # إصلاح: EWC كان يُستدعى بقوة صفر (مطفأ)
        r = mnist_trial(seed, "ours" if method == "ours" else method, ewc_lambda=lam)
        r["method"] = method
        r["stored_raw_images"] = 0            # طريقتنا و EWC لا تخزّنان صوراً خام
        r["stored_bytes"] = 0
    return spec, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--methods", nargs="+",
                    default=["no_sleep", "ewc", "replay20", "replay60", "ours"])
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    log = out / "phase6_replay.jsonl"
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(m, s) for m in args.methods for s in args.seeds]
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(done)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for spec, r in pool.map(job, todo):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ {spec[0]:10s} بذرة {spec[1]}: دقة {r['acc_all_final']:.3f}  "
                  f"صور مخزّنة {r['stored_raw_images']}  ({time.perf_counter()-started:.0f}s)", flush=True)
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    name = {"no_sleep": "بدون نوم", "ewc": "EWC", "replay20": "إعادة عينات(20)",
            "replay60": "إعادة عينات(60)", "ours": "طريقتنا"}
    by = {m: {r["spec"][1]: r for r in rows if r["method"] == m} for m in args.methods}
    means, stored = {}, {}
    print("\nالطريقة            الدقة            صور مخزّنة")
    for m in args.methods:
        rs = list(by[m].values())
        if rs:
            a = np.array([r["acc_all_final"] for r in rs])
            means[m] = float(a.mean()); stored[m] = rs[0]["stored_raw_images"]
            sd = a.std(ddof=1) if a.size > 1 else 0.0
            print(f"{name.get(m,m):18s} {a.mean()*100:5.1f}% ± {sd*100:4.1f}   {rs[0]['stored_raw_images']}")

    # مقارنات: طريقتنا مقابل كل خط، على البذور المشتركة فقط (t مزدوج + Holm + قلب إشارات)
    comparisons = {}
    if "ours" in by:
        from nabd.stats import holm, paired_t_test, sign_flip_test
        for m in args.methods:
            if m == "ours":
                continue
            seeds = sorted(set(by["ours"]) & set(by[m]))
            if len(seeds) < 2:
                continue
            a = [by["ours"][s]["acc_all_final"] for s in seeds]
            b = [by[m][s]["acc_all_final"] for s in seeds]
            t = paired_t_test(a, b); t["sign_flip_p"] = sign_flip_test(a, b)
            t["a"], t["b"] = list(map(float, a)), list(map(float, b))
            comparisons[f"ours_vs_{m}"] = t
        adj = holm({k: v["p"] for k, v in comparisons.items()})
        for k, v in comparisons.items():
            v["p_holm"] = adj[k]
            v["verdict"] = ("ours_better" if v["p_holm"] < 0.05 and v["mean_diff"] > 0 else
                            "other_better" if v["p_holm"] < 0.05 and v["mean_diff"] < 0 else "no_proven_difference")
            print(f"  ours مقابل {k[8:]:12s} فرق {v['mean_diff']*100:+5.1f} نقطة  p(Holm) {v['p_holm']:.3g}  {v['verdict']}")

    result = {"experiment": "phase6_replay_comparison", "prereg": "docs/PHASE6_PREREG.md",
              "seeds": sorted({r["spec"][1] for r in rows}), "mean_acc": means,
              "stored_raw_images": stored, "comparisons": comparisons,
              "python": platform.python_version(), "numpy": np.__version__}
    (out / "phase6_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    print(f"الوقت {time.perf_counter()-started:.0f}s · النتائج في output/phase6_results.json")


if __name__ == "__main__":
    main()
