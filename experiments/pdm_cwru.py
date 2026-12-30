"""تجربة الصيانة التنبّؤية على طريقة النبض الخالد — تعلّم أعطال المحامل صنفاً صنفاً (class-incremental).

تعيد استخدام محرّك K-NABD (حزمة nabd) كما هو، وتطابق قالب experiments/phase4b_mnist.py؛
الفرق في البيانات فقط (سمات اهتزاز بدل بكسلات) وتسلسل المهام (صنف عطل كل مرة بدل زوج أرقام).

⚠️ المنهج: قبل أي تشغيل **تأكيدي** نسجّل الخطة على OSF (بحث-الصيانة-التنبؤية/preregistration-EN.md).
    --smoke و --check-replay يستعملان بيانات اصطناعية = **اختبار سباكة، ليس نتيجة**.

  python -m experiments.pdm_cwru --smoke
  python -m experiments.pdm_cwru --check-replay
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
from pathlib import Path

import numpy as np

from nabd.brain import PROJECTIONS, Brain, GrowthPolicy
from nabd.course import image_input
from nabd.network import EXC
from nabd.sleep import sleep

from experiments.cwru_data import CLASSES, F, N_CLASSES, load_cwru, make_synthetic

OUT = Path(__file__).resolve().parent / "output"
TASKS = [[0], [1], [2], [3]]                       # class-incremental: سليم، ثم كل عطل على حدة
TRAIN_PER_CLASS, CALIB_PER_CLASS, TEST_PER_CLASS = 40, 10, 30
PRESENT_MS, REST_MS, MEASURE_MS, IDLE_MS = 100, 50, 100, 1500
RATE_HZ = 2000.0
SIZES = {"thalamus": 245, "sensory_cortex": 250}   # 196 سمة = 196 خلية مهاد منشّطة، 200 خلية قشرية
PROJ = (("thalamus", "sensory_cortex", 0.08, EXC, False, 0.8),) + PROJECTIONS[1:]
PROTO_K = 20


def _split(seed, synthetic=True):
    """يرجع train/calib/test: قاموس {صنف: مصفوفة سمات}. اختيار العينات ثابت لكل الطرق لنفس البذرة."""
    if synthetic:
        X, y = make_synthetic(seed, n_per_class=TRAIN_PER_CLASS + CALIB_PER_CLASS + TEST_PER_CLASS)
    else:
        X, y = load_cwru()
    rng = np.random.default_rng(1000 + seed)
    train, calib, test = {}, {}, {}
    for c in range(N_CLASSES):
        idx = rng.permutation(np.flatnonzero(y == c))
        a, bnd = TRAIN_PER_CLASS, TRAIN_PER_CLASS + CALIB_PER_CLASS
        train[c], calib[c], test[c] = X[idx[:a]], X[idx[a:bnd]], X[idx[bnd:bnd + TEST_PER_CLASS]]
    return train, calib, test


def cortex_response(b, x):
    """متجه استجابة القشرة الحسية لعيّنة (قراءة فقط، بلا تعلّم) — نفس قارئ MNIST."""
    _, ids = b.run(MEASURE_MS, image_input(b, x, RATE_HZ), learn=False)
    cortex = b.cells("sensory_cortex", EXC)
    return np.bincount(ids, minlength=b.net.n)[cortex].astype(float)


def ncm_accuracy(b, calib, test, classes):
    """أقرب متوسط (جيب التمام) بين الأصناف المعطاة فقط — نفس قارئ MNIST لكل الطرق."""
    means = []
    for c in classes:
        m = np.mean([cortex_response(b, x) for x in calib[c]], axis=0)
        means.append(m / (np.linalg.norm(m) + 1e-12))
    means = np.array(means)
    correct = total = 0
    for i, c in enumerate(classes):
        for x in test[c]:
            r = cortex_response(b, x)
            correct += int(np.argmax(means @ (r / (np.linalg.norm(r) + 1e-12))) == i)
            total += 1
    return correct / total


def teach(b, name, train, task, important):
    """درس صنف/أصناف: عرض السمات مع انتباه، ثم تسجيل ذكرى لكل صنف. يجمع أهمية EWC لو مفعّل."""
    net, mod = b.net, b.net.mod
    start = net.t
    grown = b.maybe_grow(name)
    prev, mod.acetylcholine = mod.acetylcholine, 2.0
    track, omega, shown = bool(net.ewc_lambda), 0.0, 0
    images = np.concatenate([train[c] for c in task])
    order = net.rng.permutation(len(images))
    try:
        for i in order:
            _, ids = b.run(PRESENT_MS, image_input(b, images[i], RATE_HZ), learn=True)
            if track:
                r = np.bincount(ids, minlength=net.n) * (1000.0 / PRESENT_MS)
                omega, shown = omega + np.outer(r, r), shown + 1
            b.run(REST_MS, learn=b.rest_learn())
    finally:
        mod.acetylcholine = prev
    if track and shown:
        omega = np.where(net.mask_ee, omega / shown, 0.0)
        net.ewc_consolidate(omega / max(omega.max(), 1e-12))
    for c in task:
        proto = list(np.argsort(train[c].mean(axis=0))[-PROTO_K:])
        b.memories.add(f"{name}:{CLASSES[c]}", proto, name, start,
                       importance=1.0 if important else 0.0, cells=grown.tolist())


def pdm_trial(seed, method, ewc_lambda=0.0, synthetic=True, return_brain=False):
    """method: ours (نوم+حماية+نمو) / no_sleep / ewc / no_protect (مثل ours لكن بلا تطبيع واقٍ).
    يرجع الدقة النهائية + منحنى الدقة بعد كل مهمة. return_brain=True يرجع (نتيجة، دماغ، (train,calib,test))."""
    train, calib, test = _split(seed, synthetic)
    ours_like = method in ("ours", "no_protect")                 # نفس مسار النوم/الحماية/النمو
    b = Brain(seed=seed, sizes=SIZES, projections=PROJ,
              growth=GrowthPolicy() if ours_like else None,
              ewc_lambda=ewc_lambda if method == "ewc" else 0.0)
    if method == "no_protect":                                   # H2: نطفّي التطبيع الواقي فقط
        b.net.protection_aware_norm = False
    b.run(1000)
    curve = []
    for k, task in enumerate(TASKS):
        teach(b, f"T{k}", train, task, important=ours_like)
        sleep(b) if ours_like else b.run(IDLE_MS)
        seen = [c for t in TASKS[:k + 1] for c in t]
        curve.append(round(ncm_accuracy(b, calib, test, seen), 4) if len(seen) >= 2 else None)
    allc = list(range(N_CLASSES))
    res = {"seed": seed, "method": method, "acc_all_final": ncm_accuracy(b, calib, test, allc),
           "acc_curve": curve, "cells": int(b.net.n), "growth_events": len(b.growth_log),
           "stored_raw_images": 0, "synthetic": synthetic}
    if return_brain:
        return res, b, (train, calib, test)
    return res


def teach_replay(b, images):
    """تعليم بسيط بلا نوم/حماية/نمو/ذكريات — لخط مقارنة الإعادة (replay)."""
    net, mod = b.net, b.net.mod
    prev, mod.acetylcholine = mod.acetylcholine, 2.0
    try:
        for i in net.rng.permutation(len(images)):
            b.run(PRESENT_MS, image_input(b, images[i], RATE_HZ), learn=True)
            b.run(REST_MS, learn=b.rest_learn())
    finally:
        mod.acetylcholine = prev


def replay_trial(seed, cap=200, synthetic=True):
    """خط مقارنة الإعادة: يخزّن حتى cap عيّنة خام ويعيد عرضها مع كل مهمة جديدة (عكسنا: نخزّن صفر)."""
    train, calib, test = _split(seed, synthetic)
    b = Brain(seed=seed, sizes=SIZES, projections=PROJ, growth=None, ewc_lambda=0.0)
    b.run(1000)
    rng = np.random.default_rng(5000 + seed)
    buffer = np.empty((0, F))
    curve = []
    for k, task in enumerate(TASKS):
        new = np.concatenate([train[c] for c in task])
        teach_replay(b, new if buffer.shape[0] == 0 else np.concatenate([new, buffer]))
        b.run(IDLE_MS)
        buffer = np.concatenate([buffer, new])
        if buffer.shape[0] > cap:
            buffer = buffer[rng.choice(buffer.shape[0], cap, replace=False)]
        seen = [c for t in TASKS[:k + 1] for c in t]
        curve.append(round(ncm_accuracy(b, calib, test, seen), 4) if len(seen) >= 2 else None)
    allc = list(range(N_CLASSES))
    return {"seed": seed, "method": f"replay{cap}", "acc_all_final": ncm_accuracy(b, calib, test, allc),
            "acc_curve": curve, "cells": int(b.net.n), "growth_events": 0,
            "stored_raw_images": int(buffer.shape[0]), "synthetic": synthetic}


def _progress(rows, status):
    OUT.mkdir(exist_ok=True)
    (OUT / "pdm_progress.json").write_text(json.dumps(
        {"status": status, "updated": time.strftime("%H:%M:%S"), "classes": CLASSES,
         "synthetic": True, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_progress(row):
    OUT.mkdir(exist_ok=True)
    p = OUT / "pdm_progress.json"
    rows = []
    if p.exists():
        try:
            rows = json.loads(p.read_text(encoding="utf-8")).get("rows", [])
        except Exception:
            rows = []
    rows.append(row)
    _progress(rows, "تم")


def smoke():
    """فحص سباكة فقط (بيانات اصطناعية، بذرة 5). ليس نتيجة علمية؛ غرضه أن الأنبوب يشتغل من الطرف للطرف."""
    print("— فحص سباكة (بيانات اصطناعية، بذرة 5؛ ليس نتيجة) —", flush=True)
    OUT.mkdir(exist_ok=True)
    log = OUT / "pdm_smoke.jsonl"
    if log.exists():
        log.unlink()
    rows = []
    _progress(rows, "يشتغل")
    for method, lam in (("ours", 0.0), ("no_sleep", 0.0), ("ewc", 1e-2)):
        t0 = time.perf_counter()
        r = pdm_trial(5, method, ewc_lambda=lam, synthetic=True)
        r["secs"] = round(time.perf_counter() - t0, 1)
        rows.append({"method": method, "acc_all_final": r["acc_all_final"],
                     "acc_curve": r["acc_curve"], "growth": r["growth_events"], "secs": r["secs"]})
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
        _progress(rows, "يشتغل")
        print(f"  ✓ {method:9s} دقة {r['acc_all_final'] * 100:5.1f}%  منحنى {r['acc_curve']}  "
              f"({r['secs']}s)", flush=True)
    _progress(rows, "تم")
    print("تم الفحص. السباكة سليمة إذا ours ≥ no_sleep والأرقام معقولة (تذكير: بيانات اصطناعية فقط).",
          flush=True)


def check_replay():
    """فحص سباكة لخط الإعادة فقط (اصطناعي، بذرة 5؛ ليس نتيجة). يُلحق صفّه بالصفحة الحية."""
    print("— فحص سباكة replay (بيانات اصطناعية، بذرة 5؛ ليس نتيجة) —", flush=True)
    OUT.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    r = replay_trial(5, cap=200, synthetic=True)
    r["secs"] = round(time.perf_counter() - t0, 1)
    with (OUT / "pdm_smoke.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    _append_progress({"method": r["method"], "acc_all_final": r["acc_all_final"],
                      "acc_curve": r["acc_curve"], "growth": 0, "secs": r["secs"]})
    print(f"  ✓ {r['method']} دقة {r['acc_all_final'] * 100:5.1f}%  منحنى {r['acc_curve']}  "
          f"خزّن {r['stored_raw_images']} عيّنة خام  ({r['secs']}s)", flush=True)


# ───────────────────── التشغيل التأكيدي (بيانات CWRU حقيقية، بذور محجوزة بالتسجيل) ─────────────────────
# التسجيل المسبق: osf.io/pqw48 — المنهج والبذور مقفلة قبل هذا التشغيل.
DEV_SEEDS = [0, 5]                               # للتطوير/فحص الآلة فقط (ليست نتيجة تأكيدية)
CONFIRM_SEEDS = list(range(100, 110))            # {100..109} محجوزة بالتسجيل — لا تُغيَّر إطلاقاً
CONFIRM_METHODS = ("ours", "no_sleep", "ewc", "no_protect", "replay200")
EWC_LAMBDA = 1e-2
SILENCE_K = PROTO_K                              # عدد الخلايا القشرية المُسكتة في اختبار H3 = 20


def _responses(b, samples):
    """مصفوفة متجهات استجابة القشرة لعيّنات (قراءة فقط) — نحسبها مرّة ونعيد استعمالها في كل حالات الإسكات."""
    return np.array([cortex_response(b, x) for x in samples])


def _per_class_acc(calib_R, test_R, classes, silence=None):
    """دقة NCM لكل صنف من استجابات محفوظة، مع إمكان إسكات أبعاد (خلايا) معيّنة بتصفيرها قبل القرار."""
    D = next(iter(calib_R.values())).shape[1]
    mask = np.ones(D)
    if silence is not None and len(silence):
        mask[np.asarray(list(silence), dtype=int)] = 0.0
    means = []
    for c in classes:
        m = calib_R[c].mean(axis=0) * mask
        means.append(m / (np.linalg.norm(m) + 1e-12))
    means = np.asarray(means)
    acc = {}
    for i, c in enumerate(classes):
        R = test_R[c] * mask
        Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        acc[c] = float(np.mean(np.argmax(Rn @ means.T, axis=1) == i))
    return acc


def h3_silencing(b, calib, test, seed):
    """التفسير بالبناء (اختبار occlusion/حذف الدليل): نُسكت الخلايا المنسوبة للصنف C في **عيّنات C فقط**
    (القوالب تبقى كاملة ثابتة)، فإن كانت هي حاملة دليل C تسقط دقّة C أكثر من إسكات خلايا عشوائية أو خلايا أصناف أخرى.

    «منسوبة للصنف C» = الأكثر **تمييزاً** له (عالية له ومنخفضة لغيره): الدرجة = متوسط C ناقص متوسط بقية الأصناف
    (القارئ جيب‑تمام يطبّع المقدار؛ فالخلايا العالية للكل خلفية مشتركة لا تفسير). نُسكت في العيّنة فقط لتجنّب
    إلغاء الإسكات لنفسه لو مسّ القالب أيضاً.
    (صِيغ هذا الاختبار المبدئي على بذور التطوير {0,5} قبل أي بذرة تأكيدية — تفصيل تنفيذي موثّق، لا يغيّر الفرضية.)"""
    classes = list(range(N_CLASSES))
    calib_R = {c: _responses(b, calib[c]) for c in classes}
    test_R = {c: _responses(b, test[c]) for c in classes}
    raw = {c: calib_R[c].mean(axis=0) for c in classes}                            # متوسط الاستجابة الخام
    disc = {c: raw[c] - np.mean([raw[c2] for c2 in classes if c2 != c], axis=0)    # درجة التمييز للصنف C
            for c in classes}
    D = calib_R[classes[0]].shape[1]
    means = np.asarray([raw[c] / (np.linalg.norm(raw[c]) + 1e-12) for c in classes])   # قوالب كاملة ثابتة

    def occ_acc(c_idx, silence):                                                   # دقّة C مع حذف دليل من عيّناته فقط
        mask = np.ones(D)
        if silence:
            mask[np.asarray(list(silence), dtype=int)] = 0.0
        R = test_R[classes[c_idx]] * mask
        Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        return float(np.mean(np.argmax(Rn @ means.T, axis=1) == c_idx))

    rng = np.random.default_rng(7000 + seed)
    trials = []
    for i, c in enumerate(classes):
        attr = set(np.argsort(disc[c])[-SILENCE_K:].tolist())                      # الأكثر تمييزاً للصنف C
        other_score = np.max([disc[c2] for c2 in classes if c2 != c], axis=0)
        other_attr = set(np.argsort(other_score)[-SILENCE_K:].tolist())            # ضابط: مميِّزة لأصناف أخرى
        rand = set(rng.choice(D, SILENCE_K, replace=False).tolist())               # ضابط: عشوائية
        base = occ_acc(i, ())
        d_attr, d_rand, d_other = base - occ_acc(i, attr), base - occ_acc(i, rand), base - occ_acc(i, other_attr)
        trials.append({"class": CLASSES[c], "base": round(base, 4),
                       "drop_attr": round(d_attr, 4), "drop_rand": round(d_rand, 4),
                       "drop_other": round(d_other, 4),
                       "success": bool(d_attr > d_rand and d_attr > d_other)})
    return trials


def _trial_any(seed, method):
    """يشغّل طريقة واحدة على بذرة واحدة ببيانات حقيقية؛ لـ ours يضيف اختبار الإسكات H3."""
    if method == "replay200":
        return replay_trial(seed, cap=200, synthetic=False)
    if method == "ours":
        res, b, (_, calib, test) = pdm_trial(seed, "ours", synthetic=False, return_brain=True)
        res["h3"] = h3_silencing(b, calib, test, seed)
        return res
    lam = EWC_LAMBDA if method == "ewc" else 0.0
    return pdm_trial(seed, method, ewc_lambda=lam, synthetic=False)


def _confirm_progress(agg, status, done, total, tag):
    OUT.mkdir(exist_ok=True)
    rows = []
    for m in CONFIRM_METHODS:
        a = agg[m]["accs"]
        rows.append({"method": m, "acc_all_final": round(float(np.mean(a)), 4) if a else None,
                     "n": len(a), "acc_curve": agg[m]["curve"], "growth": agg[m]["growth"],
                     "secs": round(agg[m]["secs"], 1), "stored_raw_images": agg[m]["stored"]})
    (OUT / "pdm_progress.json").write_text(json.dumps(
        {"status": status, "mode": tag, "updated": time.strftime("%H:%M:%S"), "classes": CLASSES,
         "synthetic": False, "seeds_total": total, "seeds_done": done, "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")


def run_confirmatory(seeds, tag="confirm"):
    """يشغّل كل الطرق على كل بذرة، يحفظ صفّاً لكل بذرة في jsonl، ويحدّث الصفحة الحية بعد كل خطوة.
    tag='dev' = فحص آلة على بذور التطوير (ليست نتيجة)؛ tag='confirm' = التشغيل التأكيدي الوحيد."""
    OUT.mkdir(exist_ok=True)
    jl = OUT / (f"pdm_{tag}.jsonl")
    if jl.exists():
        jl.unlink()
    agg = {m: {"accs": [], "secs": 0.0, "curve": None, "growth": 0, "stored": None} for m in CONFIRM_METHODS}
    label = "تأكيدي (بذور محجوزة)" if tag == "confirm" else "فحص آلة (بذور تطوير — ليست نتيجة)"
    print(f"— تشغيل {label}: بذور {seeds} —", flush=True)
    _confirm_progress(agg, "يشتغل", 0, len(seeds), tag)
    for i, seed in enumerate(seeds):
        rec = {"seed": seed, "synthetic": False, "tag": tag}
        for m in CONFIRM_METHODS:
            t0 = time.perf_counter()
            r = _trial_any(seed, m)
            dt = time.perf_counter() - t0
            rec[m] = {"acc_all_final": r["acc_all_final"], "acc_curve": r["acc_curve"],
                      "growth_events": r.get("growth_events", 0),
                      "stored_raw_images": r.get("stored_raw_images", 0)}
            if m == "ours" and "h3" in r:
                rec["h3"] = r["h3"]
            agg[m]["accs"].append(float(r["acc_all_final"]))
            agg[m]["secs"] += dt
            agg[m]["curve"] = r["acc_curve"]
            agg[m]["growth"] = r.get("growth_events", 0)
            agg[m]["stored"] = r.get("stored_raw_images", 0)
            _confirm_progress(agg, "يشتغل", i, len(seeds), tag)
            print(f"  بذرة {seed} · {m:10s} {r['acc_all_final'] * 100:5.1f}%  ({dt:.1f}s)", flush=True)
        with jl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        _confirm_progress(agg, "يشتغل", i + 1, len(seeds), tag)
    _confirm_progress(agg, "تم", len(seeds), len(seeds), tag)
    for m in CONFIRM_METHODS:
        a = agg[m]["accs"]
        print(f"  = {m:10s} متوسط {np.mean(a) * 100:5.1f}%  على {len(a)} بذرة", flush=True)
    print(f"تم. للتحليل: python -m experiments.pdm_cwru --analyze --tag {tag}", flush=True)


# ───────────────────────────── التحليل (اختبارات توزيع-حر + تصحيح Holm) ─────────────────────────────
def _signflip_p(diffs):
    """اختبار تبديل الإشارة المزدوج (توزيع-حر، دقيق) ثنائي الجانب لمتوسط فروق مزدوجة."""
    from itertools import product
    d = np.asarray(list(diffs), dtype=float)
    n = len(d)
    if n == 0:
        return 1.0
    obs = abs(d.mean())
    cnt = sum(1 for s in product((1, -1), repeat=n) if abs((d * np.asarray(s)).mean()) >= obs - 1e-12)
    return cnt / (2 ** n)


def _holm(pvals):
    """Holm تنازلي: يرجع {الاسم: p المصحّح}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adj[name] = running
    return adj


def analyze(tag="confirm"):
    from math import comb
    jl = OUT / (f"pdm_{tag}.jsonl")
    recs = [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(recs)
    acc = {m: np.asarray([r[m]["acc_all_final"] for r in recs], float) for m in CONFIRM_METHODS}
    d_ewc, d_rep, d_prot = acc["ours"] - acc["ewc"], acc["ours"] - acc["replay200"], acc["ours"] - acc["no_protect"]
    stored_ours = int(np.max([r["ours"]["stored_raw_images"] for r in recs]))
    stored_rep = int(np.max([r["replay200"]["stored_raw_images"] for r in recs]))
    p = {"ours>ewc": _signflip_p(d_ewc), "ours>replay200": _signflip_p(d_rep),
         "ours>no_protect(H2)": _signflip_p(d_prot)}
    h3 = [t for r in recs for t in r.get("h3", [])]
    succ, ntot = sum(t["success"] for t in h3), len(h3)
    if ntot:
        p_one = sum(comb(ntot, k) for k in range(succ, ntot + 1)) / (2 ** ntot)
        p["H3_attr>controls"] = min(1.0, 2 * p_one)
    adj = _holm(p)
    H1 = bool(int((d_ewc > 0).sum()) >= 8 and int((d_rep > 0).sum()) >= 8
              and adj["ours>ewc"] < 0.05 and adj["ours>replay200"] < 0.05 and stored_ours == 0)
    H2 = bool(d_prot.mean() >= 0.02 and adj["ours>no_protect(H2)"] < 0.05)
    H3 = bool(ntot and succ >= 18 and succ / ntot >= 0.9 and adj.get("H3_attr>controls", 1) < 0.05)
    out = {
        "tag": tag, "n_seeds": n, "seeds": [r["seed"] for r in recs],
        "mean_acc": {m: round(float(acc[m].mean()), 4) for m in CONFIRM_METHODS},
        "H1_retention_rehearsal_free": {
            "supported": H1, "ours>ewc_seeds": int((d_ewc > 0).sum()), "ours>replay_seeds": int((d_rep > 0).sum()),
            "mean_gain_vs_ewc": round(float(d_ewc.mean()), 4), "mean_gain_vs_replay": round(float(d_rep.mean()), 4),
            "p_holm_ewc": round(adj["ours>ewc"], 4), "p_holm_replay": round(adj["ours>replay200"], 4),
            "stored_raw_ours": stored_ours, "stored_raw_replay": stored_rep},
        "H2_protection_needed": {
            "supported": H2, "mean_drop_pp": round(float(d_prot.mean()) * 100, 2),
            "ours>no_protect_seeds": int((d_prot > 0).sum()), "p_holm": round(adj["ours>no_protect(H2)"], 4)},
        "H3_faithful_by_construction": {
            "supported": H3, "successes": succ, "trials": ntot,
            "mean_drop_attr": round(float(np.mean([t["drop_attr"] for t in h3])), 4) if ntot else None,
            "mean_drop_rand": round(float(np.mean([t["drop_rand"] for t in h3])), 4) if ntot else None,
            "mean_drop_other": round(float(np.mean([t["drop_other"] for t in h3])), 4) if ntot else None,
            "p_holm": round(adj.get("H3_attr>controls", 1.0), 4)},
    }
    (OUT / f"pdm_analysis_{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    note = "تأكيدي" if tag == "confirm" else "فحص تطوير (ليست نتيجة)"
    print(f"\n═══ تحليل {note} — {n} بذرة {out['seeds']} ═══", flush=True)
    print("متوسط الدقة:", "  ".join(f"{m} {v*100:.1f}%" for m, v in out["mean_acc"].items()), flush=True)
    print(f"H1 (صمود بلا تخزين): {'مدعومة ✓' if H1 else 'غير مدعومة ✗'} — "
          f"ours>ewc {out['H1_retention_rehearsal_free']['ours>ewc_seeds']}/{n} (p≤{adj['ours>ewc']:.3f})، "
          f"ours>replay {out['H1_retention_rehearsal_free']['ours>replay_seeds']}/{n} (p≤{adj['ours>replay200']:.3f})، "
          f"خزّنّا {stored_ours} خام مقابل {stored_rep}.", flush=True)
    print(f"H2 (ضرورة الحماية): {'مدعومة ✓' if H2 else 'غير مدعومة ✗'} — "
          f"هبوط {out['H2_protection_needed']['mean_drop_pp']} نقطة عند إطفائها (p≤{adj['ours>no_protect(H2)']:.3f}).", flush=True)
    if ntot:
        print(f"H3 (تفسير بالبناء): {'مدعومة ✓' if H3 else 'غير مدعومة ✗'} — "
              f"{succ}/{ntot} محاولة الإسكات المنسوب يضر أكثر (p≤{adj.get('H3_attr>controls',1):.3f}؛ "
              f"هبوط منسوب {out['H3_faithful_by_construction']['mean_drop_attr']} مقابل عشوائي "
              f"{out['H3_faithful_by_construction']['mean_drop_rand']} وأصناف أخرى "
              f"{out['H3_faithful_by_construction']['mean_drop_other']}).", flush=True)
    print("(الصدق: كل الفرضيات تُكتب كما ظهرت — المدعومة والسلبية.)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-replay", action="store_true")
    ap.add_argument("--dev-check", action="store_true", help="فحص الآلة على بذور التطوير {0,5} ببيانات حقيقية (ليست نتيجة)")
    ap.add_argument("--run", action="store_true", help="التشغيل التأكيدي على البذور المحجوزة {100..109}")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tag", default="confirm", choices=["confirm", "dev"])
    args = ap.parse_args()
    if args.smoke:
        smoke()
    elif args.check_replay:
        check_replay()
    elif args.dev_check:
        run_confirmatory(DEV_SEEDS, tag="dev")
    elif args.run:
        run_confirmatory(CONFIRM_SEEDS, tag="confirm")
    elif args.analyze:
        analyze(tag=args.tag)
    else:
        ap.error("اختر: --smoke | --check-replay | --dev-check | --run | --analyze [--tag dev|confirm]")


if __name__ == "__main__":
    main()
