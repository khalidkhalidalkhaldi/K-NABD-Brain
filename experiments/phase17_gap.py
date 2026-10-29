"""المرحلة 17: تفكيك فجوة الـ 8.7 نقاط بين التثبيت بلا تسميات وبالتسميات. (prereg: docs/PHASE17_PREREG.md)

المرحلة 16: ذكرى النشاط (أنشط 40 خلية مهاد، ذكرى واحدة لكل درس) أدنى من ذكريات التسمية (ذكريان × 20 لكل درس) بـ 8.7 نقاط.
فرضيتان تُفصلان هنا بتصميم 2×2 بلا تسميات، مع نسخة التسميات مرجعاً:
  (ب) بنية النوم: النوم يعيد كل الذكريات كل ليلة، فذكرى واحدة لكل درس = نصف مدة النوم ونصف مرات الإعادة.
      «التقسيم»: نفس الخلايا الـ 40 تُقسَّم لذكريين × 20 (بالتناوب في ترتيب الدرجة) → النوم مطابق لنسخة التسميات
      في المدة والعدد وحجم النمط، والتثبيت يحمي نفس الوصلات حرفياً (consolidate يأخذ الأعلى لكل وصلة).
  (ج) الاختيار: أنشط الخلايا قد تكون المشتركة بين كل صور الدرس. «الأكثر تمييزاً» = أعلى تباين زائد بين صور الدرس:
      تباين عدد النبضات لكل صورة ناقص متوسطه (ما يزيد عن عشوائية النبض) = خلايا تشتغل مع بعض الصور دون غيرها.
كل الشروط بلا تسميات ما عدا المرجع. حدود الدرس معروفة كما في المرحلة 16.

الشروط: ours_labels (مرجع = mnist_trial("ours") حرفياً) / act_top (= ours_activity في المرحلة 16 حرفياً)
        act_top_split / act_disc / act_disc_split
التشغيل: python -m experiments.phase17_gap --seeds 231 ... 240
حفظ قابل للاستئناف في experiments/output/phase17_gap.jsonl
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import sys

try:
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

from experiments.phase12_theta_general import test

OUT = Path(__file__).resolve().parent / "output"
CONDITIONS = ("ours_labels", "act_top", "act_top_split", "act_disc", "act_disc_split")
SPEC = {"act_top": ("top", 1), "act_top_split": ("top", 2), "act_disc": ("disc", 1), "act_disc_split": ("disc", 2)}
N_CELLS = 40                  # نفس المرحلة 16
NONINF_MARGIN = 0.05          # نفس هامش المرحلة 16


def select_cells(per_image, n_cells, selection):
    """per_image: (صور × خلايا مهاد) عدد النبضات. يرجع n_cells فهرساً مرتّبة بالدرجة، الأعلى أولاً."""
    if selection == "top":
        score = per_image.sum(axis=0)                              # = عدّاد المرحلة 16 حرفياً
    elif selection == "disc":
        score = per_image.var(axis=0) - per_image.mean(axis=0)     # تباين زائد عن عشوائية النبض
    else:
        raise ValueError(f"اختيار غير معروف: {selection!r}")
    return np.argsort(score)[-n_cells:][::-1]


def teach_images_cells(b, name, images, n_cells, selection, split):
    """مثل phase16.teach_images_activity حرفياً، لكن يحفظ النبض لكل صورة، ويختار ويقسّم الذكرى حسب الشرط."""
    from experiments.phase4b_mnist import IMAGE_RATE_HZ, PRESENT_MS, REST_MS
    from nabd.course import image_input
    from nabd.network import EXC

    net, mod = b.net, b.net.mod
    start, ops_start = net.t, b.ops()
    grown = b.maybe_grow(name)
    previous, mod.acetylcholine = mod.acetylcholine, 2.0
    thal = b.cells("thalamus", EXC)
    order = net.rng.permutation(len(images))
    per_image = np.zeros((len(images), thal.size))
    try:
        for row, i in enumerate(order):
            _, ids = b.run(PRESENT_MS, image_input(b, images[i], IMAGE_RATE_HZ), learn=True)
            per_image[row] = np.bincount(ids, minlength=net.n)[thal]
            b.run(REST_MS, learn=b.rest_learn())
    finally:
        mod.acetylcholine = previous
    b.energy_log["lesson_ops"] += b.ops() - ops_start
    ranked = select_cells(per_image, n_cells, selection)
    if split == 1:
        groups, names = [ranked], [f"{name}:activity"]
    else:
        groups, names = [ranked[j::split] for j in range(split)], [f"{name}:act{j}" for j in range(split)]
    groups = [sorted(int(i) for i in g) for g in groups]
    for nm, g in zip(names, groups):
        b.memories.add(nm, g, name, start, importance=1.0, cells=grown.tolist())
    return groups, per_image


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def trial(seed, condition, n_cells=N_CELLS):
    """بروتوكول المرحلة 6 (mnist_trial «ours») حرفياً، ما عدا تعريف الذكرى في الشروط بلا تسميات."""
    from experiments.phase4b_mnist import (CALIB_PER_CLASS, PROJ, SIZES, TASKS, TEST_PER_CLASS, TRAIN_PER_CLASS,
                                           data, ncm_accuracy, pick, pixel_accuracy, teach_images)
    from nabd.brain import Brain, GrowthPolicy
    from nabd.sleep import sleep

    (Xtr, ytr), (Xte, yte) = data()
    rng = np.random.default_rng(1000 + seed)
    train = {d: pick(Xtr, ytr, d, TRAIN_PER_CLASS, rng) for d in range(10)}
    calib = {d: Xtr[pick(Xtr, ytr, d, CALIB_PER_CLASS, rng, exclude=train[d])] for d in range(10)}
    test_set = {d: Xte[pick(Xte, yte, d, TEST_PER_CLASS, rng)] for d in range(10)}

    b = Brain(seed=seed, sizes=SIZES, projections=PROJ, growth=GrowthPolicy())
    b.run(1000)
    acc_01_after_1, jac_labels, jac_top = None, [], []
    for k, task in enumerate(TASKS):
        images = np.concatenate([Xtr[train[d]] for d in task])
        protos = {d: list(np.argsort(Xtr[train[d]].mean(axis=0))[-20:]) for d in task}
        if condition == "ours_labels":
            teach_images(b, f"T{k}", images, protos, important=True)
        else:
            selection, split = SPEC[condition]
            groups, per_image = teach_images_cells(b, f"T{k}", images, n_cells, selection, split)
            chosen = [i for g in groups for i in g]
            # تشخيص فقط (لا يدخل الطريقة): التشابه مع ذكرى التسمية ومع أنشط الخلايا للدرس نفسه
            jac_labels.append(round(jaccard(chosen, (int(i) for p in protos.values() for i in p)), 3))
            jac_top.append(round(jaccard(chosen, select_cells(per_image, n_cells, "top").tolist()), 3))
        if k == 0:
            acc_01_after_1 = ncm_accuracy(b, calib, test_set, [0, 1])
        sleep(b)
    digits = list(range(10))
    return {"seed": seed, "condition": condition,
            "acc_01_after_1": acc_01_after_1,
            "acc_01_final": ncm_accuracy(b, calib, test_set, [0, 1]),
            "acc_all_final": ncm_accuracy(b, calib, test_set, digits),
            "pixel_acc_all": pixel_accuracy(calib, test_set, digits),
            "jaccard_vs_labels": jac_labels or None, "jaccard_vs_top": jac_top or None,
            "memories": len(b.memories.items),
            "sleep_steps": int(sum(e["end_step"] - e["start_step"] for e in b.sleep_log)),
            "protected_synapses": int(sum(e["protected_synapses"] for e in b.sleep_log)),
            "cells": int(b.net.n), "growth_events": len(b.growth_log),
            "total_spikes": int(b.net.spike_count.sum()), "sim_ms": int(b.net.t),
            "max_rate_hz": max(b.region_rates(*b.run(500), 500).values()), "dale": b.net.dale_holds()}


def job(spec):
    condition, seed = spec
    return spec, trial(seed, condition)


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault(r["condition"], {})[r["seed"]] = r
    summary = {}
    for c, d in by.items():
        v = list(d.values())
        summary[c] = {"acc_all_final": float(np.mean([x["acc_all_final"] for x in v])),
                      "sd": float(np.std([x["acc_all_final"] for x in v], ddof=1)) if len(v) > 1 else 0.0,
                      "acc_01_final": float(np.mean([x["acc_01_final"] for x in v])),
                      "sleep_steps": float(np.mean([x["sleep_steps"] for x in v])), "n": len(v)}
        if v[0]["jaccard_vs_labels"] is not None:
            summary[c]["jaccard_vs_labels"] = float(np.mean([np.mean(x["jaccard_vs_labels"]) for x in v]))
            summary[c]["jaccard_vs_top"] = float(np.mean([np.mean(x["jaccard_vs_top"]) for x in v]))
    if any(c not in by for c in CONDITIONS):
        return summary, {}, {}
    seeds = sorted(set.intersection(*(set(by[c]) for c in CONDITIONS)))
    if len(seeds) < 2:
        return summary, {}, {}
    A = lambda c, k="acc_all_final": [by[c][s][k] for s in seeds]
    D = lambda a, b: [x - y for x, y in zip(A(a), A(b))]
    primary = {
        "H1_sleep_structure_split_beats_one": test(A("act_top_split"), A("act_top")),
        "H2_selection_disc_beats_top": test(A("act_disc"), A("act_top")),
        # عدم الدونية: (الإصلاحان معاً − بالتسميات) > −5 نقاط ⇔ (الإصلاحان + 0.05) > بالتسميات
        "H3_both_fixes_noninferior_to_labels": test([a + NONINF_MARGIN for a in A("act_disc_split")], A("ours_labels")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v
    raw = test(A("act_disc_split"), A("ours_labels"))
    primary["H3_both_fixes_noninferior_to_labels"]["raw_diff"] = raw["mean_diff"]
    primary["H3_both_fixes_noninferior_to_labels"]["raw_ci95"] = raw["ci95"]
    secondary = {
        "S1_interaction": test(D("act_disc_split", "act_disc"), D("act_top_split", "act_top")),
        "S2_both_fixes_vs_top": test(A("act_disc_split"), A("act_top")),
        "S3_replicate_phase16_gap_labels_vs_top": test(A("ours_labels"), A("act_top")),
        "S4_remaining_gap_labels_vs_both_fixes": raw,
        "S5_split_effect_under_disc": test(A("act_disc_split"), A("act_disc")),
        "S5_disc_effect_under_split": test(A("act_disc_split"), A("act_top_split")),
    }
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return summary, primary, secondary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--log", default="phase17_gap.jsonl")
    ap.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / args.log
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = [(c, s) for s in args.seeds for c in args.conditions]
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:15s} بذرة {spec[1]}: دقة {r['acc_all_final'] * 100:5.1f}%  "
                  f"(نوم {r['sleep_steps']} ms)  ({time.perf_counter()-started:.0f}s)", flush=True)

    wanted = set(args.seeds)
    rows = [r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()) if r["seed"] in wanted]
    summary, primary, secondary = analyze(rows)
    for c, s in summary.items():
        print(f"{c:15s}: " + "  ".join(f"{k} {v:.3f}" for k, v in s.items() if k != "n") + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:40s} فرق {v['mean_diff']:+8.4f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")

    result = {"experiment": "phase17_label_free_gap", "prereg": "docs/PHASE17_PREREG.md",
              "conditions": CONDITIONS, "n_cells": N_CELLS, "noninferiority_margin": NONINF_MARGIN,
              "seeds": sorted(wanted), "dale_all": all(r["dale"] for r in rows),
              "summary": summary, "primary": primary, "secondary": secondary,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase17_results.json" if args.log == "phase17_gap.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
