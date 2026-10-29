"""تجربة المرحلة 1: هل الشبكة مستقرة (لا صامتة ولا منفجرة)؟ وهل STDP يغيّر الأوزان؟

التشغيل من مجلد المشروع:  python -m experiments.phase1_demo
النتائج تُحفظ في experiments/output/ مع البذرة والإعدادات، عشان أي أحد يعيد التجربة ويطلع نفس الأرقام.
"""
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from nabd.network import SpikingNetwork
from nabd.viz import raster_svg

SEED = 1
STEPS = 5000          # ms = 5 ثوان محاكاة
EXT_RATE_HZ = 800.0   # مجموع الألياف الواردة لكل خلية
EXT_AMP = 0.8         # mV لكل نبضة واردة (اخترناها بمسح: تعطي حوالي 11 Hz، مستقرة على عدة بذور)
OUT = Path(__file__).resolve().parent / "output"


def main():
    net = SpikingNetwork(seed=SEED)
    w_before = net.mean_ee_weight()
    started = time.perf_counter()
    times, ids = net.run(STEPS, EXT_RATE_HZ, EXT_AMP, learn=True)
    elapsed = time.perf_counter() - started
    seconds = STEPS * net.lif.dt / 1000.0
    is_exc = ids < net.n_exc

    results = {
        "experiment": "phase1_stability_and_stdp",
        "seed": SEED,
        "steps_ms": STEPS,
        "input": {"ext_rate_hz": EXT_RATE_HZ, "ext_amp_mv": EXT_AMP},
        "network": {"n_exc": net.n_exc, "n_inh": net.n_inh,
                    "synapses": int(net.mask.sum()), "ee_synapses": int(net.mask_ee.sum())},
        "lif": asdict(net.lif),
        "stdp": asdict(net.stdp.p),
        "rate_exc_hz": round(float(is_exc.sum() / (net.n_exc * seconds)), 3),
        "rate_inh_hz": round(float((~is_exc).sum() / (net.n_inh * seconds)), 3),
        "mean_ee_weight_before_mv": round(w_before, 5),
        "mean_ee_weight_after_mv": round(net.mean_ee_weight(), 5),
        "dale_principle_holds": net.dale_holds(),
        "runtime_s": round(elapsed, 3),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / f"phase1_seed{SEED}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    raster_svg(times, ids, net.is_exc, 1000, OUT / f"phase1_raster_seed{SEED}.svg",
               title=f"المرحلة 1: نشاط 100 خلية أول ثانية (بذرة {SEED})",
               bands=[("منشّطة", 0, net.n_exc), ("مثبّطة", net.n_exc, net.n)])

    print(f"معدل نبض المنشّطة: {results['rate_exc_hz']} Hz | المثبّطة: {results['rate_inh_hz']} Hz")
    print(f"متوسط وزن الوصلات المنشّطة: {results['mean_ee_weight_before_mv']} ← {results['mean_ee_weight_after_mv']} mV")
    print(f"مبدأ Dale محفوظ: {results['dale_principle_holds']} | الزمن: {results['runtime_s']} ث")
    print("الخلية 0 تقول:", net.describe(0))
    print("النتائج في:", OUT)


if __name__ == "__main__":
    main()
