"""المرحلة 4هـ: النسخة الكفؤة (بدون إعادة تشغيل وبدون وقت نوم إضافي)، وقياس الطاقة بالعمليات التشابكية.

كما في docs/PHASE4E_PREREG.md (بذور 41 إلى 50). ثلاث مهام × ثلاث طرق:
  full = طريقتنا الأصلية (نوم بإعادة تشغيل)، efficient = النسخة الكفؤة، ewc = EWC المكيّفة.
الطاقة = عمليات الطريقة نفسها (الدروس + النوم): كل نبضة × وصلاتها الخارجة + النبضات الواردة.
وقت الانتظار بين الدروس ما يُحسب لأي طريقة (هو مرور وقت، وليس جزءاً من الطريقة).

التشغيل:  python -m experiments.phase4e_energy   (حوالي ساعتين على 10 أنوية)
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

from experiments.phase3_demo import FULL, capacity_trial, forgetting_trial
from experiments.phase4c_ablation import ablation_trial
from nabd.sleep import EFFICIENT_SLEEP
from nabd.stats import holm, paired_t_test, sign_flip_test

SEEDS = list(range(41, 51))
METHODS = ("full", "efficient", "ewc")
EWC_LAMBDA = 0.01
PJ_PER_OP = {"SpiNNaker2 (~10 pJ)": 10.0, "Loihi (~24 pJ)": 23.6, "TrueNorth (~26 pJ)": 26.0}
OUT = Path(__file__).resolve().parent / "output"
WORKERS = min(10, max(1, (os.cpu_count() or 2) - 2))


def job(spec):
    task, method, seed = spec
    if task == "M":
        r = ablation_trial(seed, method)
    elif task == "F":
        if method == "ewc":
            r = forgetting_trial(seed, None, False, ewc_lambda=EWC_LAMBDA)[0]
        else:
            r = forgetting_trial(seed, FULL if method == "full" else EFFICIENT_SLEEP, True)[0]
    else:
        if method == "ewc":
            r = capacity_trial(seed, False, ewc_lambda=EWC_LAMBDA, sleep_params=None)[0]
        else:
            r = capacity_trial(seed, True, sleep_params=FULL if method == "full" else EFFICIENT_SLEEP)[0]
    return spec, r


def test_entry(a, b):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["a"], t["b"] = list(map(float, a)), list(map(float, b))
    return t


def main():
    OUT.mkdir(exist_ok=True)
    specs = ([("M", m, s) for m in METHODS for s in SEEDS] + [("K", m, s) for m in METHODS for s in SEEDS]
             + [("F", m, s) for m in METHODS for s in SEEDS])
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, out in enumerate(pool.map(job, specs), 1):
            results.append(out)
            if i % 10 == 0 or i == len(specs):
                print(f"{i}/{len(specs)} ({time.perf_counter() - started:.0f}s)", flush=True)
    g = lambda t, m, f: [r[f] for s, r in sorted(results, key=lambda x: x[0][2]) if s[0] == t and s[1] == m]
    eff = lambda m: [a / (o / 1e9) for a, o in zip(g("M", m, "acc_all_final"), g("M", m, "method_ops"))]

    primary = {
        "H16_M_energy_efficient_vs_full": test_entry(g("M", "efficient", "method_ops"), g("M", "full", "method_ops")),
        "H17_M_energy_efficient_vs_ewc": test_entry(g("M", "efficient", "method_ops"), g("M", "ewc", "method_ops")),
        "H18_M_acc_per_gigaop_vs_ewc": test_entry(eff("efficient"), eff("ewc")),
        "H19_M_accuracy_efficient_vs_ewc": test_entry(g("M", "efficient", "acc_all_final"), g("M", "ewc", "acc_all_final")),
    }
    adjusted = holm({k: v["p"] for k, v in primary.items()})
    for k, v in primary.items():
        v["p_holm"] = adjusted[k]
        v["verdict"] = ("first_higher" if v["p_holm"] < 0.05 and v["mean_diff"] > 0 else
                        "first_lower" if v["p_holm"] < 0.05 and v["mean_diff"] < 0 else "no_proven_difference")
    noninf = {}
    for name, (t, f, bound) in {"N1_M_accuracy": ("M", "acc_all_final", -0.03),
                                "N2_F_memory": ("F", "kept_AB", -1.5),
                                "N3_K_late_learning": ("K", "late_peak_mean", -1.0)}.items():
        e = test_entry(g(t, "efficient", f), g(t, "full", f))
        e["bound"], e["not_worse"] = bound, bool(e["ci95"][0] > bound)
        noninf[name] = e

    means = {}
    for t, fields in {"M": ("acc_all_final", "acc_01_final", "method_ops", "lesson_ops", "sleep_ops", "growth_events"),
                      "F": ("kept_AB", "method_ops"), "K": ("late_peak_mean", "final_mean", "method_ops",
                                                             "growth_events")}.items():
        for m in METHODS:
            for f in fields:
                means[f"{t}/{m}/{f}"] = float(np.mean(g(t, m, f)))
    chip_estimates = {m: {chip: round(means[f"M/{m}/method_ops"] * pj * 1e-12 * 1e3, 3)  # ملي جول
                          for chip, pj in PJ_PER_OP.items()} for m in METHODS}
    out = {"experiment": "phase4e_efficient_and_energy", "prereg": "docs/PHASE4E_PREREG.md", "seeds": SEEDS,
           "primary": primary, "non_inferiority": noninf, "means": means,
           "chip_energy_estimate_mJ_per_mnist_run": chip_estimates, "pj_per_op_used": PJ_PER_OP,
           "max_rate_hz": round(max(r["max_rate_hz"] for _, r in results), 1),
           "dale_always": all(r["dale"] for _, r in results),
           "trials": [{"task": s[0], "method": s[1], "seed": s[2], **r} for s, r in results],
           "runtime_s": round(time.perf_counter() - started, 1), "workers": WORKERS,
           "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase4e_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                              encoding="utf-8")
    for k, v in means.items():
        print(f"{k:32s} {v:,.3f}")
    for k, v in {**primary, **noninf}.items():
        print(f"{k:34s} diff {v['mean_diff']:+.4g} CI [{v['ci95'][0]:+.4g}, {v['ci95'][1]:+.4g}] p {v['p']:.2g} "
              f"holm {v.get('p_holm', float('nan')):.2g} {v.get('verdict', 'not_worse=' + str(v.get('not_worse')))}")
    print("تقدير طاقة تشغيل MNIST الواحد (ملي جول):", chip_estimates)
    print("النتائج في:", OUT / "phase4e_results.json")


if __name__ == "__main__":
    main()
