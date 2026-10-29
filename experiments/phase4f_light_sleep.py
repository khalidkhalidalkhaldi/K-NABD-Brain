"""المرحلة 4و: النوم الخفيف + إعادة التشغيل الانتقائية. هل تعالج أضرار النسخة الكفؤة؟

كما في docs/PHASE4F_PREREG.md (بذور 51 إلى 60):
- M (MNIST): full / efficient / light / light_selective
- F (النسيان، دروس مهمة): full / light_selective

التشغيل:  python -m experiments.phase4f_light_sleep   (حوالي ساعتين ونص)
حفظ تلقائي في experiments/output/phase4f_trials.jsonl، ونفس الأمر يكمل الباقي لو انقطع.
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

from experiments.phase3_demo import FULL, forgetting_trial
from experiments.phase4c_ablation import ablation_trial
from nabd.sleep import LIGHT_SELECTIVE_SLEEP
from nabd.stats import holm, paired_t_test, sign_flip_test

SEEDS = list(range(51, 61))
M_METHODS = ("full", "efficient", "light", "light_selective")
F_METHODS = ("full", "light_selective")
OUT = Path(__file__).resolve().parent / "output"
LOG = OUT / "phase4f_trials.jsonl"


def job(spec):
    task, method, seed = spec
    if task == "M":
        r = ablation_trial(seed, method)
    else:
        r = forgetting_trial(seed, FULL if method == "full" else LIGHT_SELECTIVE_SLEEP, True)[0]
        r["rescues"] = None
    return spec, r


def test_entry(a, b):
    t = paired_t_test(a, b)
    t["sign_flip_p"] = sign_flip_test(a, b)
    t["a"], t["b"] = list(map(float, a)), list(map(float, b))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    specs = [("M", m, s) for m in M_METHODS for s in SEEDS] + [("F", m, s) for m in F_METHODS for s in SEEDS]
    done = {}
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[tuple(r["spec"])] = r
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز سابقاً {len(done)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            done[spec] = {"spec": list(spec), **r}
            if i % 10 == 0 or i == len(todo):
                print(f"{len(done)}/{len(specs)} ({time.perf_counter() - started:.0f}s)", flush=True)

    g = lambda t, m, f: [done[(t, m, s)][f] for s in SEEDS]
    primary = {
        "H20_M_maxrate_light_vs_efficient": test_entry(g("M", "light", "max_rate_hz"), g("M", "efficient", "max_rate_hz")),
        "H21_M_energy_lightsel_vs_full": test_entry(g("M", "light_selective", "method_ops"), g("M", "full", "method_ops")),
        "H22_M_acc_lightsel_vs_light": test_entry(g("M", "light_selective", "acc_all_final"), g("M", "light", "acc_all_final")),
    }
    adjusted = holm({k: v["p"] for k, v in primary.items()})
    for k, v in primary.items():
        v["p_holm"] = adjusted[k]
        v["verdict"] = ("first_higher" if v["p_holm"] < 0.05 and v["mean_diff"] > 0 else
                        "first_lower" if v["p_holm"] < 0.05 and v["mean_diff"] < 0 else "no_proven_difference")
    noninf = {}
    for name, (t, m, f, bound) in {"N4_M_light_accuracy": ("M", "light", "acc_all_final", -0.03),
                                   "N5_M_lightsel_accuracy": ("M", "light_selective", "acc_all_final", -0.03),
                                   "N6_F_lightsel_memory": ("F", "light_selective", "kept_AB", -1.5)}.items():
        e = test_entry(g(t, m, f), g(t, "full", f))
        e["bound"], e["not_worse"] = bound, bool(e["ci95"][0] > bound)
        noninf[name] = e
    means = {f"M/{m}/{f}": float(np.mean(g("M", m, f))) for m in M_METHODS
             for f in ("acc_all_final", "acc_01_final", "max_rate_hz", "method_ops", "sleep_ops", "protected_share")}
    means["M/light_selective/rescues"] = float(np.mean(g("M", "light_selective", "rescues")))
    means.update({f"F/{m}/kept_AB": float(np.mean(g("F", m, "kept_AB"))) for m in F_METHODS})
    out = {"experiment": "phase4f_light_sleep_selective", "prereg": "docs/PHASE4F_PREREG.md", "seeds": SEEDS,
           "primary": primary, "non_inferiority": noninf, "means": means,
           "dale_always": all(r["dale"] for r in done.values()),
           "trials": list(done.values()), "python": platform.python_version(), "numpy": np.__version__}
    (OUT / "phase4f_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                              encoding="utf-8")
    for k, v in means.items():
        print(f"{k:34s} {v:,.3f}")
    for k, v in {**primary, **noninf}.items():
        print(f"{k:34s} diff {v['mean_diff']:+.4g} CI [{v['ci95'][0]:+.4g}, {v['ci95'][1]:+.4g}] p {v['p']:.2g} "
              f"holm {v.get('p_holm', float('nan')):.2g} {v.get('verdict', 'not_worse=' + str(v.get('not_worse')))}")
    print("النتائج في:", OUT / "phase4f_results.json")


if __name__ == "__main__":
    main()
