"""تجربة التأكيد للمرحلة 4ب، كما في docs/PHASE4B_PREREG.md بالضبط (بذور 21 إلى 30).

التشغيل:  python -m experiments.phase4b_confirm   (حوالي ساعة ونص على 10 أنوية)
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.phase3_demo import CONDITIONS, capacity_trial, forgetting_trial
from experiments.phase4b_mnist import mnist_trial
from nabd.stats import holm, paired_t_test, sign_flip_test

SEEDS = list(range(21, 31))
LAMBDA, LAMBDA_ALT = 0.01, 0.03
OUT = Path(__file__).resolve().parent / "output"
WORKERS = min(10, max(1, (os.cpu_count() or 2) - 2))
OURS_SLEEP, _ = CONDITIONS["full_sleep+important"]


def job(spec):
    kind, method, seed = spec
    if kind == "F":
        if method == "no_sleep":
            r = forgetting_trial(seed, None, False)[0]
        elif method == "ours":
            r = forgetting_trial(seed, OURS_SLEEP, True)[0]
        else:
            r = forgetting_trial(seed, None, False, ewc_lambda=LAMBDA)[0]
        r["peak_C"] = r["peak"]["C"]
    elif kind == "K":
        r = (capacity_trial(seed, True)[0] if method == "ours"
             else capacity_trial(seed, False, ewc_lambda=LAMBDA, sleep_params=None)[0])
    else:
        lam = LAMBDA_ALT if method == "ewc_0.03" else LAMBDA
        r = mnist_trial(seed, "ewc" if method.startswith("ewc") else method, ewc_lambda=lam)
    r["spikes_per_s"] = r["total_spikes"] / (r["sim_ms"] / 1000.0)
    return spec, r


def get(results, kind, method, field):
    return [r[field] for s, r in sorted(results, key=lambda x: x[0][2]) if s[0] == kind and s[1] == method]


def test_entry(a, b):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["a"], t["b"] = list(map(float, a)), list(map(float, b))
    return t


def main():
    OUT.mkdir(exist_ok=True)
    # الأبطأ أولاً عشان الأنوية تشتغل كلها حتى النهاية
    specs = ([("M", m, s) for m in ("ours", "ewc", "no_sleep", "ewc_0.03") for s in SEEDS]
             + [("K", m, s) for m in ("ours", "ewc") for s in SEEDS]
             + [("F", m, s) for m in ("ours", "ewc", "no_sleep") for s in SEEDS])
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, out in enumerate(pool.map(job, specs), 1):
            results.append(out)
            if i % 10 == 0 or i == len(specs):
                print(f"{i}/{len(specs)} ({time.perf_counter() - started:.0f}s)", flush=True)

    g = lambda k, m, f: get(results, k, m, f)
    primary = {
        "H6_F_memory": test_entry(g("F", "ours", "kept_AB"), g("F", "ewc", "kept_AB")),
        "H7_F_new_learning": test_entry(g("F", "ours", "peak_C"), g("F", "ewc", "peak_C")),
        "H8_K_late_learning": test_entry(g("K", "ours", "late_peak_mean"), g("K", "ewc", "late_peak_mean")),
        "H9_K_final_memory": test_entry(g("K", "ours", "final_mean"), g("K", "ewc", "final_mean")),
        "H10_M_all_digits": test_entry(g("M", "ours", "acc_all_final"), g("M", "ewc", "acc_all_final")),
        "H11_M_digits_01": test_entry(g("M", "ours", "acc_01_final"), g("M", "ewc", "acc_01_final")),
    }
    adjusted = holm({k: v["p"] for k, v in primary.items()})
    for k, v in primary.items():
        v["p_holm"] = adjusted[k]
        v["verdict"] = ("ours_better" if v["p_holm"] < 0.05 and v["mean_diff"] > 0 else
                        "ewc_better" if v["p_holm"] < 0.05 and v["mean_diff"] < 0 else "no_proven_difference")
    exploratory = {
        "M_ours_vs_no_sleep": test_entry(g("M", "ours", "acc_all_final"), g("M", "no_sleep", "acc_all_final")),
        "M_ours_vs_ewc_0.03": test_entry(g("M", "ours", "acc_all_final"), g("M", "ewc_0.03", "acc_all_final")),
        "M_ours_vs_pixels": test_entry(g("M", "ours", "acc_all_final"), g("M", "ours", "pixel_acc_all")),
        "energy_F_ours_vs_ewc": test_entry(g("F", "ours", "spikes_per_s"), g("F", "ewc", "spikes_per_s")),
        "energy_M_ours_vs_ewc": test_entry(g("M", "ours", "spikes_per_s"), g("M", "ewc", "spikes_per_s")),
    }
    means = {f"{k}/{m}/{f}": float(np.mean(g(k, m, f)))
             for k, m, f in [("F", m, "kept_AB") for m in ("ours", "ewc", "no_sleep")]
             + [("F", m, "peak_C") for m in ("ours", "ewc", "no_sleep")]
             + [("K", m, f) for m in ("ours", "ewc") for f in ("late_peak_mean", "final_mean", "growth_events")]
             + [("M", m, f) for m in ("ours", "ewc", "no_sleep", "ewc_0.03")
                for f in ("acc_all_final", "acc_01_final", "acc_01_after_1", "pixel_acc_all", "growth_events",
                          "spikes_per_s")]}
    out = {"experiment": "phase4b_ewc_and_mnist", "prereg": "docs/PHASE4B_PREREG.md", "seeds": SEEDS,
           "ewc_lambda": LAMBDA, "primary": primary, "exploratory": exploratory, "means": means,
           "max_rate_hz": round(max(r["max_rate_hz"] for _, r in results), 1),
           "dale_always": all(r["dale"] for _, r in results),
           "trials": [{"kind": s[0], "method": s[1], "seed": s[2], **r} for s, r in results],
           "runtime_s": round(time.perf_counter() - started, 1), "workers": WORKERS,
           "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase4b_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                              encoding="utf-8")
    for k, v in {**primary, **exploratory}.items():
        print(f"{k:24s} diff {v['mean_diff']:+9.3f} CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] "
              f"p {v['p']:.2g} holm {v.get('p_holm', float('nan')):.2g} flip {v['sign_flip_p']:.2g} "
              f"{v.get('verdict', 'استكشافي')}")
    print("النتائج في:", OUT / "phase4b_results.json")


if __name__ == "__main__":
    main()
