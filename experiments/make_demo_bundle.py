"""مولّد بيانات الديمو التفاعلي (tools/demo_pdm.html) — يعيد استخدام محرّك التجربة كما هو.

يشغّل طريقة «النبض الخالد» (ours) مرّة واحدة ببيانات CWRU الحقيقية على **بذرة تطوير (0)**
— ليست بذرة تأكيدية، فما يمسّ تجربة OSF — ويحفظ كل ما تحتاجه الصفحة لتعمل بلا بايثون:
  • قوالب الأصناف (متوسط استجابة القشرة مطبّعاً) — نفس قارئ NCM.
  • استجابات عيّنات اختبار (لنسمح للمستخدم «يغذّي» عيّنة ويشوف القرار يُحسب حياً بالجيب‑تمام).
  • خلايا الدليل المميِّزة لكل صنف (disc = متوسط الصنف ناقص متوسط البقية) — للتفسير بالبناء.
  • جدول اختبار الإسكات H3 (occlusion) — إثبات أن خلايا الدليل تضرّ أكثر من العشوائية.
  • منحنى الدقة بعد كل مهمة + «خزّن صفر خام» مقابل خط الإعادة.

التشغيل (بعد انتهاء التجربة التأكيدية حتى لا نزاحم المعالج):
  python -m experiments.make_demo_bundle
يكتب: tools/demo_bundle.json
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time
from pathlib import Path

import numpy as np

from experiments.cwru_data import CLASSES, F, N_CLASSES
from experiments.pdm_cwru import (
    SILENCE_K, _responses, cortex_response, h3_silencing, pdm_trial,
)

DEMO_SEED = 0                      # بذرة تطوير — ليست تأكيدية (لا تمسّ {100..109})
SAMPLES_PER_CLASS = 10            # عيّنات اختبار نعرضها في الصفحة
ATTR_K = SILENCE_K               # عدد خلايا الدليل المعروضة لكل صنف (= 20)
REPLAY_STORED = 160              # خط الإعادة replay200: يصل 160 عيّنة خام بعد 4 أصناف (مقابل صفر عندنا)
CLASS_AR = {"Normal": "سليم", "InnerRace": "حلقة داخلية",
            "OuterRace": "حلقة خارجية", "Ball": "كرة"}
OUT = Path(__file__).resolve().parent.parent / "tools" / "demo_bundle.json"


def main():
    t0 = time.perf_counter()
    print(f"— تجهيز بيانات الديمو (ours، بيانات حقيقية، بذرة تطوير {DEMO_SEED}) —", flush=True)
    res, b, (train, calib, test) = pdm_trial(DEMO_SEED, "ours", synthetic=False, return_brain=True)
    classes = list(range(N_CLASSES))

    # قوالب الأصناف = متوسط استجابة القشرة على عيّنات المعايرة، مطبّعاً (نفس قارئ NCM بالضبط)
    calib_R = {c: _responses(b, calib[c]) for c in classes}
    raw = {c: calib_R[c].mean(axis=0) for c in classes}
    D = int(raw[0].shape[0])
    protos = [(raw[c] / (np.linalg.norm(raw[c]) + 1e-12)) for c in classes]

    # خلايا الدليل المميِّزة لكل صنف (disc = متوسط الصنف ناقص متوسط بقية الأصناف)
    disc = {c: raw[c] - np.mean([raw[c2] for c2 in classes if c2 != c], axis=0) for c in classes}
    attribution = [sorted(int(i) for i in np.argsort(disc[c])[-ATTR_K:]) for c in classes]

    # عيّنات اختبار نعرضها: سمة الإدخال (feat) + استجابة القشرة (resp، أعداد نبضات صحيحة)
    samples = []
    for c in classes:
        for i in range(min(SAMPLES_PER_CLASS, len(test[c]))):
            x = test[c][i]
            r = cortex_response(b, x)
            samples.append({"true": c,
                            "feat": [round(float(v), 3) for v in np.asarray(x)],
                            "resp": [int(v) for v in np.asarray(r)]})

    # اختبار الإسكات (occlusion) — إثبات التفسير بالبناء
    h3 = h3_silencing(b, calib, test, DEMO_SEED)

    bundle = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": DEMO_SEED, "synthetic": False, "real": True,
        "classes": CLASSES, "class_ar": [CLASS_AR[c] for c in CLASSES],
        "D": D, "F": int(F),
        "acc_all_final": round(float(res["acc_all_final"]), 4),
        "acc_curve": res["acc_curve"],
        "stored_raw_images": int(res["stored_raw_images"]),
        "replay_stored": REPLAY_STORED,
        "cells": int(res["cells"]), "growth_events": int(res["growth_events"]),
        "prototypes": [[round(float(v), 5) for v in p] for p in protos],
        "attribution": attribution,
        "samples": samples,
        "h3": h3,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    acc = bundle["acc_all_final"] * 100
    succ = sum(t["success"] for t in h3)
    print(f"✓ كُتب {OUT}  (دقة {acc:.1f}%، {len(samples)} عيّنة، إسكات ناجح {succ}/{len(h3)}، "
          f"{time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
