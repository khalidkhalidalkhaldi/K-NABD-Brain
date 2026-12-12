"""strong_p4 — تحليل لاحق (غير مسجّل) يصحّح خللاً في تحليل B2 ويعطي أوصافاً.

الخلل: في strong_p4_analyze.paired تُحسب قيمة «مسمّاة» في B2 كمتوسط على كل الدروس غير المتروكة،
وقيمة «أخرى» كمتوسط على الدروس اللي لها مجموعة «أخرى» بنفس العدد فقط. في الشبكة الثابتة (dc_sleep)
المجموعتان مو نفس الدروس (مثلاً: درس سُمّيت له أكثر من نصف الخلايا ما له مقارن بنفس العدد).
المقصود في التسجيل المسبق: «Δ(مسمّاة) > Δ(أخرى بنفس العدد)» ← المقارنة على نفس الدروس.
هذا الملف يعيد B2 على الدروس المشتركة (Δ مسمّاة − Δ أخرى لنفس الدرس) ويبلَّغ بجانب النتيجة المسجّلة.

  .venv\\Scripts\\python -m experiments.strong_p4_posthoc
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nabd.stats import paired_t_test, sign_flip_test

OUT = Path(__file__).parent / "output"


def load(name):
    return [json.loads(l) for l in (OUT / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def test(a, b):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["same_direction"] = int(sum(x > y for x, y in zip(a, b)))
    t["n_seeds"] = len(a)
    t["a_mean"], t["b_mean"] = float(np.mean(a)), float(np.mean(b))
    return t


def main():
    rows = load("strong_p4_audit_confirm.jsonl")
    res = {"note": "تحليل لاحق غير مسجّل — يصحّح مقارنة B2 ويصف الإسناد والدقّة", "B2_matched": {}, "per_lesson": {},
           "attribution": {}, "accuracy_pairs": {}}
    for ds in ("mnist", "fashion"):
        rs = sorted((r for r in rows if r["dataset"] == ds and r["method"] == "dc_sleep"), key=lambda r: r["seed"])
        a, b, used = [], [], []
        for r in rs:
            ls = [l for l in r["audit4"]["sleep"]["lessons"] if not l.get("skipped") and l["delta_other"] is not None]
            if ls:
                a.append(float(np.mean([l["delta_named"] for l in ls])))
                b.append(float(np.mean([l["delta_other"] for l in ls])))
                used.append(len(ls))
        t = test(a, b)
        t["lessons_used_total"] = int(sum(used))
        t["k_named_used_mean"] = float(np.mean([l["k_named"] for r in rs for l in r["audit4"]["sleep"]["lessons"]
                                                if not l.get("skipped") and l["delta_other"] is not None]))
        res["B2_matched"][ds] = t
        # لكل درس: كم خلية سُمّيت، وكم نزلت دقّته عند إبطالها مقابل العشوائي
        per = {}
        for k in range(5):
            got = [l for r in rs for l in r["audit4"]["sleep"]["lessons"] if l["lesson"] == k]
            ok = [l for l in got if not l.get("skipped")]
            per[k] = {"seeds_with_cells": len(ok), "cells_mean": float(np.mean([l["k_named"] for l in got])),
                      "delta_named_mean": float(np.mean([l["delta_named"] for l in ok])) if ok else None,
                      "delta_random_mean": float(np.mean([l["delta_random"] for l in ok])) if ok else None}
        res["per_lesson"][ds] = per
        agree = [r["audit4"].get("agreement_sleep_birth") for r in rows if r["dataset"] == ds and r["method"] == "dc_ours"]
        res["attribution"][ds] = {"agreement_sleep_birth_mean": float(np.mean(agree)), "agreement_min": float(np.min(agree))}
        acc = {m: {r["seed"]: r["acc_all_final"] for r in rows if r["dataset"] == ds and r["method"] == m}
               for m in ("dc_sleep", "dc_grow", "dc_ours")}
        seeds = sorted(acc["dc_ours"])
        res["accuracy_pairs"][ds] = {
            "means": {m: float(np.mean(list(v.values()))) for m, v in acc.items()},
            "ours_minus_grow": test([acc["dc_ours"][s] for s in seeds], [acc["dc_grow"][s] for s in seeds]),
            "ours_minus_sleep": test([acc["dc_ours"][s] for s in seeds], [acc["dc_sleep"][s] for s in seeds])}
    (OUT / "strong_p4_posthoc.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for ds, t in res["B2_matched"].items():
        print(f"B2 مطابق ({ds}): مسمّاة {100*t['a_mean']:.1f} أخرى {100*t['b_mean']:.1f} فرق {100*t['mean_diff']:+.1f} "
              f"[{100*t['ci95'][0]:+.1f}, {100*t['ci95'][1]:+.1f}] t {t['t']:.2f} اتجاه {t['same_direction']}/{t['n_seeds']} "
              f"دروس {t['lessons_used_total']} خلايا/درس {t['k_named_used_mean']:.0f}")
        print("   لكل درس:", {k: (v["seeds_with_cells"], round(v["cells_mean"], 1), None if v["delta_named_mean"] is None
                                else round(100*v["delta_named_mean"], 1), None if v["delta_random_mean"] is None
                                else round(100*v["delta_random_mean"], 1)) for k, v in res["per_lesson"][ds].items()})
        ap = res["accuracy_pairs"][ds]
        print("   دقّة:", {m: round(100*v, 1) for m, v in ap["means"].items()},
              f"ours−grow {100*ap['ours_minus_grow']['mean_diff']:+.1f} [{100*ap['ours_minus_grow']['ci95'][0]:+.1f},"
              f"{100*ap['ours_minus_grow']['ci95'][1]:+.1f}] {ap['ours_minus_grow']['same_direction']}/20",
              "توافق نوم/ولادة", res["attribution"][ds])


if __name__ == "__main__":
    main()
