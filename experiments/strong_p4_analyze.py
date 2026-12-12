"""strong_p4 — تحليل التأكيد بقواعد القرار المسجّلة (docs/STRONG_P4_PREREG.md).

نفس وحدة الإحصاء (nabd/stats.py): t مزدوج + فترة ثقة 95٪ + dz، قلب الإشارة الدقيق، Holm داخل كل عائلة.
الفوز المؤكّد = فرق > 0 و p_Holm < 0.05 و نفس الاتجاه في ≥ 18 من 20 بذرة (و n ≥ 20).

  .venv\\Scripts\\python -m experiments.strong_p4_analyze      ← experiments/output/strong_p4_results.json
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nabd.stats import holm, paired_t_test, sign_flip_test  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
AUDIT_SEEDS = list(range(421, 441))
LF_SEEDS = list(range(321, 341))


def load(name, seeds):
    p = OUT / name
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = [tuple(r["spec"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"تشغيلة مكرّرة في {name}")
    return [r for r in rows if r["seed"] in seeds]


def compare(a, b):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["same_direction"] = int(sum(1 for x, y in zip(a, b) if x > y))
    t["n_seeds"] = len(a)
    t["a_mean"], t["b_mean"] = float(np.mean(a)), float(np.mean(b))
    return t


def per_seed(r, attribution, what):
    """قيمة البذرة (متوسط عبر الدروس الصالحة): named / random / other / spec (= named − other بنفس العدد)."""
    ls = [l for l in r["audit4"][attribution]["lessons"] if not l.get("skipped")]
    if what == "named":
        v = [l["delta_named"] for l in ls]
    elif what == "random":
        v = [l["delta_random"] for l in ls]
    elif what == "other":
        v = [l["delta_other"] for l in ls if l["delta_other"] is not None]
    elif what == "spec":
        v = [l["delta_named"] - l["delta_other"] for l in ls if l["delta_other"] is not None]
    else:
        raise ValueError(what)
    return float(np.mean(v)) if v else None


def paired(rows_a, rows_b, fa, fb):
    """قيم مزدوجة بالبذرة؛ البذور التي ينقصها أحد الطرفين تُستبعد (ويُبلَّغ العدد)."""
    a = {r["seed"]: fa(r) for r in rows_a}
    b = {r["seed"]: fb(r) for r in rows_b}
    seeds = sorted(s for s in a if s in b and a[s] is not None and b[s] is not None)
    return [a[s] for s in seeds], [b[s] for s in seeds], seeds


def family(tests):
    adj = holm({k: v["p"] for k, v in tests.items()})
    for k, v in tests.items():
        v["p_holm"] = adj[k]
        v["confirmed"] = bool(v["mean_diff"] > 0 and v["p_holm"] < 0.05 and v["same_direction"] >= 18 and v["n_seeds"] >= 20)
    return tests


def main():
    res = {"experiment": "strong_p4", "prereg": "docs/STRONG_P4_PREREG.md", "python": platform.python_version(),
           "numpy": np.__version__, "summary": {}, "families": {}}
    audit = load("strong_p4_audit_confirm.jsonl", set(AUDIT_SEEDS))
    for ds in ("mnist", "fashion"):
        arm = {m: [r for r in audit if r["dataset"] == ds and r["method"] == m] for m in ("dc_sleep", "dc_ours", "dc_grow")}
        for m, rs in arm.items():
            if not rs:
                continue
            s = {"n": len(rs), "acc_all_final_mean": float(np.mean([r["acc_all_final"] for r in rs])),
                 "acc_all_final_sd": float(np.std([r["acc_all_final"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                 "retention_lesson1_mean": float(np.mean([np.mean(r["acc10_per_class"][:2]) for r in rs]))}
            for a in rs[0]["audit4"]:
                if not isinstance(rs[0]["audit4"][a], dict):
                    continue
                ls = [l for r in rs for l in r["audit4"][a]["lessons"]]
                s[a] = {"lessons_total": len(ls), "lessons_skipped": sum(1 for l in ls if l.get("skipped")),
                        "lessons_no_equal_other": sum(1 for l in ls if not l.get("skipped") and l["delta_other"] is None),
                        "named_per_lesson_mean": float(np.mean([l["k_named"] for l in ls])),
                        "unattributed_alive_mean": float(np.mean([r["audit4"][a]["unattributed_alive"] for r in rs])),
                        **{f"{w}_mean": float(np.mean([v for v in (per_seed(r, a, w) for r in rs) if v is not None]))
                           for w in ("named", "random", "other", "spec")}}
            agr = [r["audit4"].get("agreement_sleep_birth") for r in rs if r["audit4"].get("agreement_sleep_birth") is not None]
            if agr:
                s["agreement_sleep_birth_mean"] = float(np.mean(agr))
            res["summary"][f"{ds}/{m}"] = s
        fam = {}
        a, b, _ = paired(arm["dc_sleep"], arm["dc_sleep"], lambda r: per_seed(r, "sleep", "named"), lambda r: per_seed(r, "sleep", "random"))
        if a:
            fam[f"B1 fixed-size: sleep-named>random ({ds})"] = compare(a, b)
        a, b, _ = paired(arm["dc_sleep"], arm["dc_sleep"], lambda r: per_seed(r, "sleep", "named"), lambda r: per_seed(r, "sleep", "other"))
        if a:
            fam[f"B2 fixed-size: sleep-named>other ({ds})"] = compare(a, b)
        a, b, _ = paired(arm["dc_ours"], arm["dc_ours"], lambda r: per_seed(r, "sleep", "spec"), lambda r: per_seed(r, "birth", "spec"))
        if a:
            fam[f"B3 growing: sleep-spec>birth-spec ({ds})"] = compare(a, b)
        a, b, _ = paired(arm["dc_ours"], arm["dc_grow"], lambda r: per_seed(r, "birth", "spec"), lambda r: per_seed(r, "birth", "spec"))
        if a:
            fam[f"B4 birth-spec: ours>grow-only ({ds})"] = compare(a, b)
        if fam:
            res["families"][f"B_{ds}"] = family(fam)
    lf = load("strong_p4_lf_confirm.jsonl", set(LF_SEEDS))
    if lf:
        by = {m: {r["seed"]: r for r in lf if r["method"] == m} for m in ("label_free", "ours", "ewc")}
        for m, d in by.items():
            v = [x["acc_all_final"] for x in d.values()]
            res["summary"][f"fashion_orig/{m}"] = {"n": len(v), "acc_all_final_mean": float(np.mean(v)) if v else None,
                                                   "acc_all_final_sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                                   "acc_01_final_mean": float(np.mean([x["acc_01_final"] for x in d.values()])) if v else None,
                                                   "pixel_acc_all_mean": float(np.mean([x["pixel_acc_all"] for x in d.values()])) if v else None}
        fam = {}
        for name, m in (("C1 label-free>EWC (fashion)", "ewc"), ("C2 label-free>label-defined (fashion)", "ours")):
            seeds = sorted(set(by["label_free"]) & set(by[m]))
            if seeds:
                fam[name] = compare([by["label_free"][s]["acc_all_final"] for s in seeds], [by[m][s]["acc_all_final"] for s in seeds])
        if fam:
            res["families"]["C_fashion"] = family(fam)
    (OUT / "strong_p4_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    for fname, fam in res["families"].items():
        print(f"\n=== {fname} ===")
        for k, v in fam.items():
            print(f"  {k:42s} {v['a_mean'] * 100:6.1f} مقابل {v['b_mean'] * 100:6.1f}  فرق {v['mean_diff'] * 100:+5.1f} "
                  f"[{v['ci95'][0] * 100:+.1f}, {v['ci95'][1] * 100:+.1f}]  p_Holm {v['p_holm']:.2g}  "
                  f"اتجاه {v['same_direction']}/{v['n_seeds']}  {'✔ مؤكّد' if v['confirmed'] else '✘ غير مؤكّد'}")


if __name__ == "__main__":
    main()
