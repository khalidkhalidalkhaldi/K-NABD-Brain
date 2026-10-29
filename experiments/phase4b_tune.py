"""المرحلة 4ب، ضبط خط المقارنة EWC على بذور التطوير (1 إلى 5) فقط.

عشان المقارنة تكون عادلة، نعطي EWC أفضل فرصة: نجرب عدة قيم لقوة الشد λ ونختار الأعلى
في الذاكرة (kept_AB) على مهمة النسيان. طريقتنا ضُبطت بنفس الشكل على نفس البذور في المرحلة 3.
EWC بدون نوم: يثبّت عند نهاية كل درس، ثم يقظة 1.5 ث بدل الليلة.

التشغيل:  python -m experiments.phase4b_tune
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.phase3_demo import forgetting_trial

LAMBDAS = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
DEV_SEEDS = (1, 2, 3, 4, 5)
OUT = Path(__file__).resolve().parent / "output"


def job(spec):
    lam, seed = spec
    trial = forgetting_trial(seed, None, False, ewc_lambda=lam)[0]
    return spec, {k: trial[k] for k in ("kept_AB", "retention_AB", "peak", "max_rate_hz", "total_spikes", "dale")}


def main():
    started = time.perf_counter()
    specs = [(lam, s) for lam in LAMBDAS for s in DEV_SEEDS]
    with ProcessPoolExecutor(max_workers=min(10, max(1, (os.cpu_count() or 2) - 2))) as pool:
        results = list(pool.map(job, specs))
    table = {}
    for lam in LAMBDAS:
        rows = [r for (l, _), r in results if l == lam]
        table[str(lam)] = {"kept_AB": float(np.mean([r["kept_AB"] for r in rows])),
                           "retention_AB": float(np.mean([r["retention_AB"] for r in rows])),
                           "peak_C": float(np.mean([r["peak"]["C"] for r in rows])),
                           "max_rate_hz": float(max(r["max_rate_hz"] for r in rows)),
                           "dale": all(r["dale"] for r in rows)}
        print(f"λ={lam:<7} kept {table[str(lam)]['kept_AB']:6.2f} retention {table[str(lam)]['retention_AB']:.3f} "
              f"peakC {table[str(lam)]['peak_C']:6.2f} max {table[str(lam)]['max_rate_hz']:.1f}", flush=True)
    best = max(LAMBDAS, key=lambda lam: table[str(lam)]["kept_AB"])
    print("أفضل λ لـ EWC:", best)
    OUT.mkdir(exist_ok=True)
    (OUT / "phase4b_tune.json").write_text(json.dumps(
        {"lambdas": LAMBDAS, "dev_seeds": DEV_SEEDS, "table": table, "best_lambda": best,
         "rule": "أعلى kept_AB على بذور التطوير", "runtime_s": round(time.perf_counter() - started, 1)},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
