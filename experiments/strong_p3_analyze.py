"""strong_p3 — تحليل التأكيد بقواعد القرار المسجّلة (docs/STRONG_P3_PREREG.md).

نفس وحدة الإحصاء المستعملة في strong_p2 (nabd/stats.py، بلا SciPy): t مزدوج + فترة ثقة 95٪ + dz،
اختبار قلب الإشارة الدقيق (2^20 توزيعة)، و Holm داخل كل عائلة. الفوز المؤكّد = فرق > 0 و p_Holm < 0.05
و نفس الاتجاه في ≥ 18 من 20 بذرة (و n ≥ 20).

الاستعمال: python -m experiments.strong_p3_analyze   (الافتراضي: كل أجزاء التأكيد، بذور 401..420)
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nabd.stats import holm, paired_t_test, sign_flip_test  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"


def load(log, seeds):
    """log = اسم ملف أو نمط (مثل strong_p3_dc_confirm_shard*.jsonl ← يدمج أجزاء التأكيد). يرفض التكرار."""
    files = sorted(OUT.glob(log)) if any(c in log for c in "*?[") else [OUT / log]
    rows = [json.loads(l) for f in files for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = [tuple(r["spec"]) for r in rows if "spec" in r]
    if len(keys) != len(set(keys)):
        raise SystemExit("تشغيلة مكرّرة في سجلات التأكيد — راجع الأجزاء قبل التحليل.")
    return [r for r in rows if r["seed"] in seeds]


def arm(rows, dataset, method):
    """{بذرة: صف} لطريقة واحدة في قاعدة واحدة. يرفض وجود أكثر من إعداد لنفس الطريقة (يمنع الانتقاء)."""
    sel = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
    specs = {json.dumps(r["params"], sort_keys=True) for r in sel}
    if len(specs) > 1:
        raise SystemExit(f"أكثر من إعداد لـ {dataset}/{method} في سجل التأكيد: {specs}")
    return {r["seed"]: r for r in sel}


def audit_score(r, against="delta_random"):
    """لكل بذرة: (متوسط ضرر إبطال الخلايا المسندة لدرس k على صور درس k، متوسط ضرر المقارن) عبر الدروس التي لها
    خلايا مسندة. المقارن: إبطال نفس العدد من خلايا عشوائية (delta_random)، أو من خلايا مسندة لدروس أخرى
    (delta_other_lessons). الدروس بلا خلايا مسندة أو بلا مقارن تُستبعد من متوسط البذرة."""
    a = r.get("audit") or {}
    ls = [l for l in a.get("lessons", []) if not l.get("skipped") and l.get(against) is not None]
    if not ls:
        return None, None
    return float(np.mean([l["delta_named"] for l in ls])), float(np.mean([l[against] for l in ls]))


def compare(a_vals, b_vals):
    t = paired_t_test(a_vals, b_vals)
    t["sign_flip_p"] = sign_flip_test(a_vals, b_vals)
    t["same_direction"] = int(sum(1 for x, y in zip(a_vals, b_vals) if x > y))
    t["n_seeds"] = len(a_vals)
    t["a_mean"], t["b_mean"] = float(np.mean(a_vals)), float(np.mean(b_vals))
    return t


def analyze(log, seeds, families, out_name):
    rows = load(log, set(seeds))
    out = {"experiment": "strong_p3", "prereg": "docs/STRONG_P3_PREREG.md", "log": log, "seeds": sorted(seeds),
           "python": platform.python_version(), "numpy": np.__version__, "summary": {}, "families": {}}
    for ds in sorted({r["dataset"] for r in rows}):
        for m in sorted({r["method"] for r in rows if r["dataset"] == ds}):
            d = arm(rows, ds, m)
            v = lambda k: [x[k] for x in d.values() if x.get(k) is not None]  # noqa: E731
            out["summary"][f"{ds}/{m}"] = {
                "n": len(d), "params": next(iter(d.values()))["params"],
                **{f"{k}_mean": float(np.mean(v(k))) for k in
                   ("acc_all_final", "acc_ncm_all", "acc_ncm10", "acc_01_final", "acc_01_after_1",
                    "pixel_acc_all", "pixel_ncm10", "committed_share", "stored_raw_images", "presentations") if v(k)},
                "acc_all_final_sd": float(np.std(v("acc_all_final"), ddof=1)) if len(d) > 1 else 0.0,
                "per_task_final_mean": np.mean([x["per_task_final"] for x in d.values()], axis=0).tolist(),
                # وصفي: دقّة 10 أصناف لكل صنف (أول درس = الصنفان 0 و1 ← مقياس الاحتفاظ الصحيح في D&C)
                "acc10_per_class_mean": np.mean([x["acc10_per_class"] for x in d.values()], axis=0).tolist(),
                "retention_lesson1_mean": float(np.mean([np.mean(x["acc10_per_class"][:2]) for x in d.values()])),
                "cells_alive_mean": float(np.mean([x["cells_alive"] for x in d.values()])),
                "growth_events_mean": float(np.mean([len(x.get("growth_events") or []) if isinstance(x.get("growth_events"), list)
                                                     else (x.get("growth_events") or 0) for x in d.values()])),
            }
    for fam, comps in families.items():
        res = {}
        for name, ds, ma, mb, metric in comps:
            A, B = arm(rows, ds, ma), arm(rows, ds, mb) if mb else None
            common = sorted(set(A) & (set(B) if B is not None else set(A)))
            if metric in ("audit", "audit_other"):
                pairs = [audit_score(A[s], "delta_random" if metric == "audit" else "delta_other_lessons") for s in common]
                keep = [(s, p) for s, p in zip(common, pairs) if p[0] is not None]
                a_vals, b_vals = [p[0] for _, p in keep], [p[1] for _, p in keep]
            elif metric == "pixel":
                a_vals = [A[s]["acc_all_final"] for s in common]
                b_vals = [A[s]["pixel_acc_all"] for s in common]
            else:
                a_vals = [A[s][metric] for s in common]
                b_vals = [B[s][metric] for s in common]
            if len(a_vals) < 2:
                res[name] = {"missing": True, "n_seeds": len(a_vals)}
                continue
            res[name] = {"dataset": ds, "a": ma, "b": mb or metric, "metric": metric, **compare(a_vals, b_vals)}
        ok = {k: v for k, v in res.items() if not v.get("missing")}
        for k, p in holm({k: v["p"] for k, v in ok.items()}).items():
            res[k]["p_holm"] = p
        for v in ok.values():
            v["confirmed"] = bool(v["mean_diff"] > 0 and v["p_holm"] < 0.05
                                  and v["same_direction"] >= 18 and v["n_seeds"] >= 20)
        out["families"][fam] = res
    (OUT / out_name).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    for fam, res in out["families"].items():
        print(f"\n=== {fam} ===", flush=True)
        for k, v in res.items():
            if v.get("missing"):
                print(f"  {k}: ناقص ({v['n_seeds']} بذرة)")
                continue
            print(f"  {k:32s} {v['a_mean'] * 100:5.1f} مقابل {v['b_mean'] * 100:5.1f}  فرق {v['mean_diff'] * 100:+5.1f} "
                  f"[{v['ci95'][0] * 100:+.1f}, {v['ci95'][1] * 100:+.1f}]  dz {v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                  f"p_Holm {v['p_holm']:.2g}  اتجاه {v['same_direction']}/{v['n_seeds']}  "
                  f"{'✔ مؤكّد' if v['confirmed'] else '✘ غير مؤكّد'}", flush=True)
    return out


def parse_seeds(text):
    a, b = text.split("..")
    return list(range(int(a), int(b) + 1))


if __name__ == "__main__":
    from experiments.strong_p3_dc import CONFIRM_FAMILIES
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="strong_p3_dc_confirm_shard*.jsonl")
    ap.add_argument("--seeds", default="401..420")
    ap.add_argument("--out", default="strong_p3_results.json")
    a = ap.parse_args()
    analyze(a.log, parse_seeds(a.seeds), CONFIRM_FAMILIES, a.out)
