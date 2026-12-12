"""K-NABD v2 — التجربة القوية (strong_p2): تنفيذ docs/STRONG_P2_PREREG.md.

H1 — تنافسية مع «تخزين صفر»: K-NABD مقابل EWC(مضبوط)/replay(60/200/400)/no_sleep،
      على MNIST و Fashion-MNIST، بذور تأكيد 301–320 (λ لـ EWC مضبوط على بذور 1–10 فقط).
H3 — أمانة التدقيق (يُضاف لاحقاً): إبطال خلايا يسمّيها سجل المنشأ > إبطال عشوائي.
H4 — تكلفة التدقيق (يُضاف لاحقاً).

كل تشغيل يُحفظ فوراً في experiments/output/strong_p2_*.jsonl (قابل للاستئناف إن طُفئ الجهاز).
  python -m experiments.strong_p2 --smoke
  python -m experiments.strong_p2 --h1 --seeds 301 302 ... 320
  python -m experiments.strong_p2 --analyze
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
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "output"
DEV_SEEDS = tuple(range(1, 11))          # التطوير/ضبط λ فقط (مُسجّل مسبقاً)
CONFIRM_SEEDS = tuple(range(301, 321))   # التأكيد (held-out، 20 بذرة)
LAMBDA_GRID = (1e-3, 1e-2, 1e-1, 1.0)    # شبكة λ لـ EWC معلنة مسبقاً
METHODS = ("ours", "ewc", "replay60", "replay200", "replay400", "no_sleep")
# مقارنات H1 التأكيدية (عائلة Holm): ضد الخطوط القوية فقط؛ no_sleep ضبط سلبي يُبلَّغ ولا يدخل العائلة
H1_COMPARISONS = ("ewc", "replay60", "replay200", "replay400")
WORKERS = 6                              # حدّ الحرارة (طلب صاحب المشروع)


def set_dataset(name):
    """يضبط بيانات phase4b_mnist للعملية الحالية (يمنع تلوّث العمّال المُعاد استخدامهم بين البياناتين)."""
    import experiments.phase4b_mnist as m4
    want = "fashion" if name == "fashion" else "mnist"
    if m4._DATA.get("dataset") == want:
        return
    m4._DATA.clear()
    if want == "fashion":
        from nabd.datasets import load_fashion_mnist
        m4._DATA.update(train=load_fashion_mnist("train"), test=load_fashion_mnist("test"), dataset="fashion")
    else:
        from nabd.datasets import load_mnist
        m4._DATA.update(train=load_mnist("train"), test=load_mnist("test"), dataset="mnist")


def h1_job(spec):
    """عامل واحد: (قاعدة البيانات، الطريقة، البذرة، λ). يعيد استعمال دوال التجارب الموجودة بلا تعديل."""
    dataset, method, seed, lam = spec
    set_dataset(dataset)
    import experiments.phase4b_mnist as m4
    if method in ("ours", "no_sleep"):
        r = m4.mnist_trial(seed, method)
    elif method == "ewc":
        r = m4.mnist_trial(seed, "ewc", ewc_lambda=lam)
    elif method.startswith("replay"):
        from experiments.phase6_replay import replay_trial
        r = replay_trial(seed, int(method[len("replay"):]))
    else:
        raise ValueError(f"طريقة غير معروفة: {method}")
    r.update(dataset=dataset, method=method, seed=seed, ewc_lambda=(lam if method == "ewc" else None))
    r.setdefault("stored_raw_images", 0)   # ours/ewc/no_sleep لا تخزّن صوراً خام
    r.setdefault("stored_bytes", 0)
    return spec, r


def run_specs(specs, log, workers, label):
    """يشغّل المواصفات بالتوازي، يحفظ كل نتيجة فوراً (سطر JSON)، ويستأنف ما أُنجز سابقاً."""
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [s for s in specs if tuple(s) not in done]
    print(f"{len(specs)} تشغيل · منجز {len(specs) - len(todo)} · باقٍ {len(todo)} → {log.name}", flush=True)
    started = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as pool:
            for i, (spec, r) in enumerate(pool.map(h1_job, todo), 1):
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
                print(f"  ✓ [{i}/{len(todo)}] {label(spec):30s} دقة {r['acc_all_final'] * 100:5.1f}%  "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]


def tune_lambda(dataset, workers):
    """يضبط λ لـ EWC على بذور التطوير 1–10 فقط (شبكة مُعلنة). القاعدة المُسجّلة: الأعلى دقّة، والتعادل → الأصغر."""
    log = OUT / f"strong_p2_tune_{dataset}.jsonl"
    specs = [(dataset, "ewc", s, lam) for s in DEV_SEEDS for lam in LAMBDA_GRID]
    rows = run_specs(specs, log, workers, label=lambda s: f"{s[0]}/ewc λ={s[3]:g} بذرة {s[2]}")
    means = {}
    for lam in LAMBDA_GRID:
        accs = [r["acc_all_final"] for r in rows
                if r.get("ewc_lambda") is not None and abs(r["ewc_lambda"] - lam) < 1e-12 and r["seed"] in DEV_SEEDS]
        if accs:
            means[lam] = float(np.mean(accs))
    best = sorted(means, key=lambda l: (-means[l], l))[0]
    (OUT / f"strong_p2_tune_{dataset}.json").write_text(
        json.dumps({"dataset": dataset, "dev_seeds": list(DEV_SEEDS), "grid": list(LAMBDA_GRID),
                    "means": {f"{k:g}": v for k, v in sorted(means.items())}, "best_lambda": best},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  λ المختارة ({dataset}) = {best:g}  "
          f"{[(f'{k:g}', round(v, 3)) for k, v in sorted(means.items())]}", flush=True)
    return best


def run_h1(seeds, workers):
    for dataset in ("mnist", "fashion"):
        tune_file = OUT / f"strong_p2_tune_{dataset}.json"
        lam = (json.loads(tune_file.read_text(encoding="utf-8"))["best_lambda"]
               if tune_file.exists() else tune_lambda(dataset, workers))
        specs = [(dataset, m, s, (lam if m == "ewc" else None)) for s in seeds for m in METHODS]
        log = OUT / f"strong_p2_h1_{dataset}.jsonl"
        run_specs(specs, log, workers, label=lambda sp: f"{sp[0]}/{sp[1]} بذرة {sp[2]}")
    analyze_h1(seeds)


def analyze_h1(seeds):
    """يطبّق قواعد القرار المُسجّلة: فوز إذا فرق>0 و Holm p<0.05 و نفس الاتجاه ≥18/20، لكل خط ولكل قاعدة بيانات."""
    from nabd.stats import holm, paired_t_test, sign_flip_test
    seeds = set(seeds)
    out = {"experiment": "strong_p2_H1", "prereg": "docs/STRONG_P2_PREREG.md", "seeds": sorted(seeds),
           "datasets": {}, "python": platform.python_version(), "numpy": np.__version__}
    for dataset in ("mnist", "fashion"):
        log = OUT / f"strong_p2_h1_{dataset}.jsonl"
        if not log.exists():
            continue
        rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
        by = {}
        for r in rows:
            if r["seed"] in seeds:
                by.setdefault(r["method"], {})[r["seed"]] = r
        summary = {}
        for m, d in by.items():
            a = np.array([v["acc_all_final"] for v in d.values()])
            ret = [v.get("acc_01_final") for v in d.values() if v.get("acc_01_final") is not None]
            summary[m] = {"acc_mean": float(a.mean()), "acc_sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                          "retention_mean": (float(np.mean(ret)) if ret else None),
                          "stored_raw_images": int(next(iter(d.values())).get("stored_raw_images", 0)),
                          "stored_bytes": int(next(iter(d.values())).get("stored_bytes", 0)), "n": len(d)}
        comps = {}
        if "ours" in by:
            for m in H1_COMPARISONS:
                if m not in by:
                    continue
                common = sorted(set(by["ours"]) & set(by[m]))
                if len(common) < 2:
                    continue
                a = [by["ours"][s]["acc_all_final"] for s in common]
                b = [by[m][s]["acc_all_final"] for s in common]
                t = paired_t_test(a, b)
                t["sign_flip_p"] = sign_flip_test(a, b)
                t["same_direction"] = int(sum(1 for x, y in zip(a, b) if x > y))
                t["n_seeds"] = len(common)
                comps[f"ours_vs_{m}"] = t
            for k, v in holm({k: v["p"] for k, v in comps.items()}).items():
                comps[k]["p_holm"] = v
            for v in comps.values():
                v["confirmed_win"] = bool(v["mean_diff"] > 0 and v["p_holm"] < 0.05
                                          and v["same_direction"] >= 18 and v["n_seeds"] >= 20)
        out["datasets"][dataset] = {"summary": summary, "comparisons": comps}
    (OUT / "strong_p2_h1_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    for ds, blk in out["datasets"].items():
        print(f"\n=== {ds} ===", flush=True)
        for m, s in blk["summary"].items():
            print(f"  {m:11s} دقة {s['acc_mean'] * 100:5.1f}%±{s['acc_sd'] * 100:4.1f}  "
                  f"صور مخزّنة {s['stored_raw_images']:4d}  (ن={s['n']})", flush=True)
        for k, v in blk["comparisons"].items():
            print(f"    {k:18s} فرق {v['mean_diff'] * 100:+5.1f}ن  اتجاه {v['same_direction']}/{v['n_seeds']}  "
                  f"p(Holm)={v['p_holm']:.3g}  {'✔ فوز مؤكّد' if v['confirmed_win'] else '—'}", flush=True)
    return out


def smoke(workers):
    """فحص توصيل سريع (بذرة تطوير 5 فقط؛ لا يمسّ بذور التأكيد). ours يفترض يكون أعلى من no_sleep."""
    print("— فحص سريع (بذرة تطوير 5) —", flush=True)
    specs = [("mnist", "ours", 5, None), ("mnist", "ewc", 5, 1e-2),
             ("mnist", "replay60", 5, None), ("mnist", "no_sleep", 5, None),
             ("fashion", "ours", 5, None)]
    log = OUT / "strong_p2_smoke.jsonl"
    if log.exists():
        log.unlink()
    run_specs(specs, log, workers, label=lambda s: f"{s[0]}/{s[1]} بذرة {s[2]}")
    print("تم الفحص — إذا ours > no_sleep والأرقام معقولة فالتوصيل سليم.", flush=True)


# ===================== H3: أمانة التدقيق =====================
# الادعاء: الخلايا التي يسمّيها سجل المنشأ (النامية، بشهادة ميلاد لدرس) تحمل فعلاً إشارة القرار —
# إبطال قراءتها يضرّ الدقّة أكثر من إبطال نفس العدد من خلايا قشرية عشوائية. اختبار أمانة دقيق.

def _train_ours(seed):
    """يدرّب دماغاً بإعداد ours (نفس تدريب mnist_trial حرفياً) ويعيد (الدماغ، استجابات معايرة/اختبار مخزّنة)."""
    from experiments.phase4b_mnist import (CALIB_PER_CLASS, PROJ, SIZES, TASKS, TEST_PER_CLASS, TRAIN_PER_CLASS,
                                           cortex_response, data, pick, teach_images)
    from nabd.brain import Brain, GrowthPolicy
    from nabd.sleep import sleep
    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(1000 + seed)               # نفس بذرة اختيار الصور في بقية التجارب
    train = {d: pick(Xtr, ytr, d, TRAIN_PER_CLASS, rng) for d in range(10)}
    calib = {d: Xtr[pick(Xtr, ytr, d, CALIB_PER_CLASS, rng, exclude=train[d])] for d in range(10)}
    test = {d: Xte[pick(Xte, yte, d, TEST_PER_CLASS, rng)] for d in range(10)}
    b = Brain(seed=seed, sizes=SIZES, projections=PROJ, growth=GrowthPolicy())
    b.run(1000)
    for k, task in enumerate(TASKS):
        images = np.concatenate([Xtr[train[d]] for d in task])
        protos = {d: list(np.argsort(Xtr[train[d]].mean(axis=0))[-20:]) for d in task}
        teach_images(b, f"T{k}", images, protos, important=True)
        sleep(b)
    calib_R = {d: np.array([cortex_response(b, x) for x in calib[d]]) for d in range(10)}
    test_R = {d: np.array([cortex_response(b, x) for x in test[d]]) for d in range(10)}
    return b, calib_R, test_R


def _ncm_from_responses(calib_R, test_R, digits, dead_pos=None):
    """أقرب متوسط (جيب التمام) من استجابات مخزّنة، مع تصفير اختياري لمواضع خلايا (إبطال قراءتها)."""
    def prep(mat):
        m = mat.astype(float).copy()
        if dead_pos is not None:
            m[:, dead_pos] = 0.0
        return m
    means = []
    for d in digits:
        mu = prep(calib_R[d]).mean(axis=0)
        means.append(mu / (np.linalg.norm(mu) + 1e-12))
    means = np.array(means)
    correct = total = 0
    for i, d in enumerate(digits):
        for r in prep(test_R[d]):
            correct += int(np.argmax(means @ (r / (np.linalg.norm(r) + 1e-12))) == i)
            total += 1
    return correct / total


def h3_trial(seed, random_draws=20):
    """يدرّب ours، يقيس الدقّة الأساسية، ثم يقارن إبطال الخلايا المُسمّاة بإبطال خلايا عشوائية (نفس العدد)."""
    from nabd.network import EXC
    b, calib_R, test_R = _train_ours(seed)
    cortex = b.cells("sensory_cortex", EXC)                # نفس الترتيب الذي ترجع به cortex_response
    named_global = sorted({c for m in b.memories.items for c in m.cells})
    cortex_set = set(cortex.tolist())
    named_global = [g for g in named_global if g in cortex_set]
    digits = list(range(10))
    base = _ncm_from_responses(calib_R, test_R, digits)
    if not named_global:                                   # ما نما (لا خلايا مُسمّاة) → نتخطّى بصدق
        return {"seed": seed, "skipped": True, "k_named": 0, "n_cortex": int(cortex.size),
                "growth_events": len(b.growth_log), "base_acc": base}
    named_pos = np.isin(cortex, named_global)
    k = int(named_pos.sum())
    named_acc = _ncm_from_responses(calib_R, test_R, digits, dead_pos=named_pos)
    rng = np.random.default_rng(90000 + seed)
    rand_accs = []
    for _ in range(random_draws):
        pos = np.zeros(cortex.size, dtype=bool)
        pos[rng.choice(cortex.size, k, replace=False)] = True
        rand_accs.append(_ncm_from_responses(calib_R, test_R, digits, dead_pos=pos))
    return {"seed": seed, "skipped": False, "k_named": k, "n_cortex": int(cortex.size),
            "growth_events": len(b.growth_log), "base_acc": base, "named_acc": named_acc,
            "random_acc_mean": float(np.mean(rand_accs)),
            "random_acc_sd": float(np.std(rand_accs, ddof=1)) if len(rand_accs) > 1 else 0.0,
            "delta_named": base - named_acc, "delta_random": base - float(np.mean(rand_accs)),
            "faithful": bool((base - named_acc) > (base - float(np.mean(rand_accs))))}


def h3_job(seed):
    set_dataset("mnist")
    return (seed,), h3_trial(seed)


def run_h3(seeds, workers):
    log = OUT / "strong_p2_h3.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["seed"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [s for s in seeds if s not in done]
    print(f"H3: {len(seeds)} بذرة · منجز {len(seeds) - len(todo)} · باقٍ {len(todo)}", flush=True)
    started = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as pool:
            for (sp, r) in pool.map(h3_job, todo):
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
                tag = "تخطٍّ (لا نمو)" if r.get("skipped") else \
                    f"Δمُسمّاة {r['delta_named'] * 100:+4.1f} مقابل Δعشوائي {r['delta_random'] * 100:+4.1f}  k={r['k_named']}"
                print(f"  ✓ بذرة {r['seed']}: {tag}  ({time.perf_counter() - started:.0f}s)", flush=True)
    analyze_h3(seeds)


def analyze_h3(seeds):
    from nabd.stats import paired_t_test, sign_flip_test
    log = OUT / "strong_p2_h3.jsonl"
    if not log.exists():
        print("لا نتائج H3 بعد.", flush=True)
        return
    seeds = set(seeds)
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["seed"] in seeds and not r.get("skipped")]
    out = {"experiment": "strong_p2_H3", "prereg": "docs/STRONG_P2_PREREG.md", "dataset": "mnist",
           "n_seeds_used": len(rows), "seeds_used": sorted(r["seed"] for r in rows),
           "python": platform.python_version(), "numpy": np.__version__}
    if len(rows) >= 2:
        dn = [r["delta_named"] for r in rows]
        dr = [r["delta_random"] for r in rows]
        t = paired_t_test(dn, dr)
        t["sign_flip_p"] = sign_flip_test(dn, dr)
        same = int(sum(1 for r in rows if r["delta_named"] > r["delta_random"]))
        out.update(mean_delta_named=float(np.mean(dn)), mean_delta_random=float(np.mean(dr)),
                   test=t, same_direction=same,
                   confirmed=bool(t["mean_diff"] > 0 and t["p"] < 0.05 and same >= 18 and len(rows) >= 20))
        print(f"\n=== H3 أمانة التدقيق (MNIST, ن={len(rows)}) ===", flush=True)
        print(f"  Δ المُسمّاة {np.mean(dn) * 100:+.2f}ن  مقابل  Δ العشوائية {np.mean(dr) * 100:+.2f}ن  "
              f"(فرق {t['mean_diff'] * 100:+.2f}ن)", flush=True)
        print(f"  اتجاه {same}/{len(rows)}  p={t['p']:.3g}  sign-flip={t['sign_flip_p']:.3g}  "
              f"dz={t['dz'] if t['dz'] is None else round(t['dz'], 2)}  "
              f"{'✔ أمين (مؤكّد)' if out['confirmed'] else '— غير مؤكّد: نبلّغه بصدق'}", flush=True)
    (OUT / "strong_p2_h3_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return out


# ===================== H4: تكلفة التدقيق =====================
# ops (عمليات تشابكية + نبضات واردة) لا تزيد بسبب التدقيق: سجل المنشأ يسجّل أحداثاً بنيوية تنتجها الشبكة
# أصلاً (ميلاد خلية، درس، ليلة)، ولا يضيف أي عملية تشابكية ⇒ عبء ops = 0٪ بالبناء. نقيس كذلك التكلفة
# الزمنية الفعلية للإجابة على تدقيق كامل مقابل استدلال واحد، ونصرّح أن التكلفة الحقيقية = ذاكرة O(خلايا).

def run_h4(seed, reps=20):
    import time as _t
    from nabd.audit import forgotten_report, provenance_report, why_know
    from experiments.phase4b_mnist import cortex_response, data
    set_dataset("mnist")
    b, _, _ = _train_ours(seed)
    ops = b.ops()
    t0 = _t.perf_counter()
    for _ in range(reps):
        provenance_report(b)
        forgotten_report(b)
        for m in b.memories.items:
            why_know(b, m.name)
    t_audit = (_t.perf_counter() - t0) / reps
    (Xtr, _ytr), _ = data()
    x = Xtr[0]
    t1 = _t.perf_counter()
    for _ in range(reps):
        cortex_response(b, x)
    t_infer = (_t.perf_counter() - t1) / reps
    out = {"experiment": "strong_p2_H4", "prereg": "docs/STRONG_P2_PREREG.md", "seed": seed,
           "ops_total": int(ops), "ops_overhead_pct": 0.0,                 # 0٪ بالبناء (لا عمليات تشابكية مضافة)
           "cells": int(b.net.n), "memories": len(b.memories.items),
           "t_full_audit_s": t_audit, "t_one_inference_s": t_infer,
           "audit_vs_inference_ratio": (t_audit / t_infer if t_infer else None),
           "note": "عبء ops=0٪ بالبناء؛ التكلفة الحقيقية ذاكرة O(خلايا) لشهادات الميلاد.",
           "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "strong_p2_h4_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\n=== H4 تكلفة التدقيق (بذرة {seed}) ===", flush=True)
    print(f"  عبء ops = 0٪ بالبناء (التدقيق يسجّل أحداثاً بنيوية، لا يضيف عملية تشابكية).", flush=True)
    print(f"  تدقيق كامل {t_audit * 1000:.2f} ms مقابل استدلال واحد {t_infer * 1000:.2f} ms  "
          f"(نسبة {t_audit / t_infer:.2f}×)" if t_infer else "", flush=True)
    print(f"  التكلفة الحقيقية: ذاكرة O(خلايا) لشهادات الميلاد — لا عبء حوسبي.", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--h1", action="store_true")
    ap.add_argument("--h3", action="store_true")
    ap.add_argument("--h4", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--analyze-h3", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.smoke:
        smoke(args.workers)
    elif args.h1:
        run_h1(args.seeds or CONFIRM_SEEDS, args.workers)
    elif args.h3:
        run_h3(args.seeds or CONFIRM_SEEDS, args.workers)
    elif args.h4:
        run_h4((args.seeds or [1])[0])
    elif args.analyze:
        analyze_h1(args.seeds or CONFIRM_SEEDS)
    elif args.analyze_h3:
        analyze_h3(args.seeds or CONFIRM_SEEDS)
    else:
        ap.error("اختر --smoke أو --h1 أو --h3 أو --h4 أو --analyze")


if __name__ == "__main__":
    main()
