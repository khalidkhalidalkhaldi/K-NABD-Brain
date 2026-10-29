"""المرحلة 7: هل عدد الخلايا المولودة بعد ذكرى يتنبّأ بنسيانها؟ (التسجيل المسبق: docs/PHASE7_PREREG.md)

نعلّم 10 دروس بالتتابع (نمو مُفعّل، نوم بينها)، ونقيس لكل ذكرى:
  - الاحتفاظ = القوة النهائية ÷ قوة الذروة.
  - cells_born_after = عدد الخلايا التي وُلدت بعد نهاية درسها (من شهادات الميلاد، دقيق).
ثم ارتباط بيرسون بينهما، في شرطين لا يختلفان إلا في مفتاح واحد:
  - protected   : الحماية الواعية مُشغّلة (الوضع الافتراضي).
  - unprotected : الحماية الواعية مُطفأة (protection_aware_norm=False).

الأساس البيولوجي: النمو العصبي قد يسبب النسيان (Akers 2014). الأداة الفريدة: سجل ميلاد كل خلية.
التشغيل:  python -m experiments.phase7_birthorder --seeds 11 12 13 14 15 16 17 18 19 20
حفظ تلقائي قابل للاستئناف في experiments/output/phase7_birthorder.jsonl
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import sys

try:  # كونسول ويندوز قد يكون cp1256؛ نخلي الإخراج UTF-8 عشان العربية والرموز ما توقف التشغيل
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

from experiments.phase3_demo import CAPACITY_PROJ
from nabd.audit import audit_integrity, forgotten_report, provenance_report, why_cell, why_know
from nabd.brain import Brain
from nabd.course import Lesson, response, teach
from nabd.sleep import SleepParams, sleep

OUT = Path(__file__).resolve().parent / "output"
N_LESSONS = 10
GROW_EXC, GROW_INH = 8, 2     # نمو ثابت بعد كل درس (متطابق في الشرطين)
P12 = [list(range(20 * k, 20 * k + 20)) for k in range(12)]   # 10 دروس + نمطان ضابطان (10، 11)
CONTROLS = (P12[10], P12[11])
FULL = SleepParams()


def _controls(b):
    return float(np.mean([response(b, CONTROLS[0]), response(b, CONTROLS[1])]))


def _pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or x.std() == 0:
        return None
    return float(np.cov(x, y, ddof=0)[0, 1] / x.var())


def trial(seed, protected):
    # نمو ثابت مجدول (متطابق في الشرطين): كل درس عدا الأخير يضيف خلايا، فالمتغيّر الوحيد بين
    # الشرطين هو الحماية الواعية، و«الخلايا المولودة بعد» متطابقة في الشرطين. (لو تركنا النمو
    # للمحفّز، الشرط بلا حماية لا ينمو أصلاً — نسبة الحماية تبقى منخفضة — فتختل المقارنة.)
    b = Brain(seed=seed, sizes={"thalamus": 300}, projections=CAPACITY_PROJ, growth=None)
    b.net.protection_aware_norm = bool(protected)   # المتغيّر الوحيد بين الشرطين
    b.run(1000)
    peak, end_step = {}, {}
    for k in range(N_LESSONS):
        teach(b, Lesson(f"L{k}", f"نمط {k}", {"p": P12[k]}, repeats=20, important=True))
        peak[k] = response(b, P12[k]) - _controls(b)
        end_step[k] = b.lesson_log[-1]["end_step"]
        sleep(b, FULL)
        if k < N_LESSONS - 1:        # نمو بعد كل درس عدا الأخير → الذكرى الأقدم يولد بعدها خلايا أكثر
            new = b.grow("sensory_cortex", GROW_EXC, GROW_INH, lesson=f"L{k}",
                         reason="جدول نمو ثابت (تجربة المرحلة 7)", purpose=f"خلايا تُضاف بعد درس L{k}")
            b.growth_log.append({"step": b.net.t, "lesson": f"L{k}", "region": "sensory_cortex",
                                 "committed_share": round(b.committed_share("sensory_cortex"), 4),
                                 "cells": new.tolist()})
    c = _controls(b)
    final = {k: response(b, P12[k]) - c for k in range(N_LESSONS)}

    born_after, retention, used = [], [], []
    for k in range(N_LESSONS):
        after = sum(1 for cell in b.net.cells if cell["born_step"] > end_step[k])
        if peak[k] > 0.05:            # الاحتفاظ غير معرّف لو ما ثبت الدرس (ذروة صفر) — يُستبعد بصدق
            born_after.append(after)
            retention.append(final[k] / peak[k])
            used.append(k)
    per_memory = [{"lesson": f"L{k}", "peak": round(peak[k], 4), "final": round(final[k], 4),
                   "retention": round(final[k] / peak[k], 4) if peak[k] > 0.05 else None,
                   "cells_born_after": sum(1 for cell in b.net.cells if cell["born_step"] > end_step[k])}
                  for k in range(N_LESSONS)]
    return {
        "seed": seed, "condition": "protected" if protected else "unprotected",
        "pearson_r": _pearson(born_after, retention),
        "slope": _slope(born_after, retention),
        "n_used": len(used),
        "per_memory": per_memory,
        "cells_total": int(b.net.n), "growth_events": len(b.growth_log),
        "sim_ms": int(b.net.t), "sops": int(b.net.sop_count),
        "dale": b.net.dale_holds(),
        "audit_ok": audit_integrity(b)["ok"],
    }, b


def job(spec):
    condition, seed = spec
    r, _ = trial(seed, condition == "protected")
    return spec, r


def _example_audit(seed):
    """مثال حيّ لواجهة الصندوق الزجاجي (من تشغيل واحد): الأسئلة الثلاثة + فحص الاتساق."""
    _, b = trial(seed, protected=True)
    first_grown = next((i for i, c in enumerate(b.net.cells) if c["origin"] == "growth"), 0)
    return {
        "why_know_L0": why_know(b, "L0:p"),
        "why_cell_first_grown": why_cell(b, first_grown),
        "forgotten_report": forgotten_report(b),
        "integrity": audit_integrity(b),
        "provenance_summary": {k: v for k, v in provenance_report(b).items()
                               if k in ("lessons_taught", "growth_events", "nights",
                                        "cells_total", "cells_initial", "cells_grown")},
    }


def main():
    from nabd.stats import holm, paired_t_test, sign_flip_test

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["protected", "unprotected"])
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--example-seed", type=int, default=None, help="بذرة لحفظ مثال الصندوق الزجاجي")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / "phase7_birthorder.jsonl"
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(c, s) for c in args.conditions for s in args.seeds]
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(done)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for spec, r in pool.map(job, todo):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ {spec[0]:11s} بذرة {spec[1]}: r={r['pearson_r']}  خلايا {r['cells_total']}  "
                  f"نمو {r['growth_events']}  ({time.perf_counter()-started:.0f}s)", flush=True)

    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    by = {c: {r["spec"][1]: r for r in rows if r["condition"] == c} for c in args.conditions}
    summary = {}
    for c in args.conditions:
        rs = [v["pearson_r"] for v in by[c].values() if v["pearson_r"] is not None]
        if rs:
            a = np.array(rs)
            summary[c] = {"mean_r": float(a.mean()), "sd_r": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                          "n": int(a.size), "all_r": [round(float(x), 4) for x in a]}
            print(f"{c:11s} متوسط r = {a.mean():+.3f}  (ن={a.size})", flush=True)

    tests = {}
    if {"protected", "unprotected"} <= set(args.conditions):
        seeds = sorted(set(by["protected"]) & set(by["unprotected"]))
        seeds = [s for s in seeds if by["protected"][s]["pearson_r"] is not None
                 and by["unprotected"][s]["pearson_r"] is not None]
        if len(seeds) >= 2:
            prot = [by["protected"][s]["pearson_r"] for s in seeds]
            unp = [by["unprotected"][s]["pearson_r"] for s in seeds]
            # الاختبار الأساسي المسجّل: r_unprotected < r_protected (أكثر سلبية بلا حماية)
            primary = paired_t_test(unp, prot)
            primary["sign_flip_p"] = sign_flip_test(unp, prot) if len(seeds) <= 16 else None
            # ثانوي: هل كل شرط يختلف عن الصفر؟
            prot_vs0 = paired_t_test(prot, [0.0] * len(prot))
            unp_vs0 = paired_t_test(unp, [0.0] * len(unp))
            adj = holm({"primary_unp_lt_prot": primary["p"], "protected_vs_0": prot_vs0["p"],
                        "unprotected_vs_0": unp_vs0["p"]})
            for d, key in ((primary, "primary_unp_lt_prot"), (prot_vs0, "protected_vs_0"), (unp_vs0, "unprotected_vs_0")):
                d["p_holm"] = adj[key]
            tests = {"seeds": seeds, "r_protected": prot, "r_unprotected": unp,
                     "primary_unprotected_lt_protected": primary,
                     "protected_vs_0": prot_vs0, "unprotected_vs_0": unp_vs0}
            supported = (primary["p_holm"] < 0.05 and primary["mean_diff"] < 0
                         and unp_vs0["p_holm"] < 0.05 and unp_vs0["mean_diff"] < 0
                         and not (prot_vs0["p_holm"] < 0.05 and prot_vs0["mean_diff"] < 0))
            tests["claim_supported"] = bool(supported)
            print(f"\nالاختبار الأساسي (unprotected − protected): فرق {primary['mean_diff']:+.3f}  "
                  f"p(Holm)={primary['p_holm']:.3g}  → الادعاء {'مدعوم' if supported else 'غير مدعوم'}", flush=True)

    example = _example_audit(args.example_seed) if args.example_seed is not None else None
    result = {"experiment": "phase7_birthorder_forgetting", "prereg": "docs/PHASE7_PREREG.md",
              "n_lessons": N_LESSONS, "seeds": sorted({r["spec"][1] for r in rows}),
              "summary": summary, "tests": tests, "example_audit": example,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase7_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")
    print(f"الوقت {time.perf_counter()-started:.0f}s · النتائج في output/phase7_results.json")


if __name__ == "__main__":
    main()
