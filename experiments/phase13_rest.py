"""المرحلة 13: تفكيك أثر الراحة (D15) — هل هو تباعد فعلاً، وكم يلزم، وهل يحتاج لدونة، وهل يحمي القديم؟
(prereg: docs/PHASE13_PREREG.md)

نفس إعداد المرحلة 12 بالضبط (أنماط 20 خلية، ضابط 60–79، M=30 كتلة × 80ms، 2000 Hz).
مهام العرض معاً: ov8 (نمطان، تداخل 8) و k4 (4 أنماط، تداخل 8)، كل الأنماط تُعرض معاً في كل كتلة.
  rest0 / spaced40 / spaced80 / spaced160 / spaced320 : بعد كل كتلة راحة بهذا الطول (التعلم شغّال)
  massed_rest160 : كل الكتل متتالية، ثم كل الراحة (M×160ms) في النهاية → نفس الزمن والعرض والراحة الكلية لـ spaced160
  spaced160_off  : مثل spaced160 لكن الراحة والتعلم مطفأ (الأوزان وآثار STDP والتطبيع مجمّدة، الخلايا تشتغل)
مهمة تتابعية seq (نمطا ov8): درس A كامل ثم درس B كامل، بنفس أنماط العرض:
  seq_massed / seq_spaced160 / seq_massed_rest160 ؛ المقياس الأساسي sel_A في النهاية (هل القديم يصمد؟)

التشغيل: python -m experiments.phase13_rest --seeds 161 162 ... 180
حفظ قابل للاستئناف في experiments/output/phase13_rest.jsonl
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

from experiments.phase12_theta_general import BLOCK_MS, CTRL, M, P, RATE, patterns, slope, test
from nabd.brain import Brain
from nabd.course import pattern_input, response

OUT = Path(__file__).resolve().parent / "output"
TASKS = {"ov8": (2, 8), "k4": (4, 8)}
SEQ_TASK = "seq"                                   # نمطا ov8 بالتتابع
REST_LEVELS = (0, 40, 80, 160, 320)
# الشرط → (طريقة الراحة، طول الراحة لكل كتلة ms، التعلّم أثناء الراحة)
SIM_CONDS = {"rest0": ("spaced", 0, True), "spaced40": ("spaced", 40, True), "spaced80": ("spaced", 80, True),
             "spaced160": ("spaced", 160, True), "spaced320": ("spaced", 320, True),
             "massed_rest160": ("massed_rest", 160, True), "spaced160_off": ("spaced", 160, False)}
SEQ_CONDS = {"seq_massed": ("spaced", 0, True), "seq_spaced160": ("spaced", 160, True),
             "seq_massed_rest160": ("massed_rest", 160, True)}


def present(b, pat, mode, rest_ms, rest_learn):
    """درس واحد: M كتلة عرض للنمط، مع راحة موزّعة بعد كل كتلة (spaced) أو مجمّعة في النهاية (massed_rest)."""
    extra = pattern_input(b, pat, RATE)
    for _ in range(M):
        b.run(BLOCK_MS, extra, learn=True)
        if mode == "spaced" and rest_ms:
            b.run(rest_ms, learn=rest_learn)               # راحة: نشاط خلفي فقط
    if mode == "massed_rest" and rest_ms:
        b.run(M * rest_ms, learn=rest_learn)


def trial(seed, task, condition):
    if task == SEQ_TASK:
        pats, (mode, rest_ms, rest_learn) = patterns(*TASKS["ov8"]), SEQ_CONDS[condition]
        lessons = [[p] for p in pats]                      # A وحده ثم B وحده
    else:
        pats, (mode, rest_ms, rest_learn) = patterns(*TASKS[task]), SIM_CONDS[condition]
        lessons = [[sorted(set().union(*pats))]]           # كل الأنماط معاً في درس واحد
    b = Brain(seed=seed)
    b.run(1000)
    t0, ops0 = b.net.t, b.ops()
    prev, b.net.mod.acetylcholine = b.net.mod.acetylcholine, 2.0   # انتباه أثناء التعلم
    try:
        for lesson in lessons:
            for pat in lesson:
                present(b, pat, mode, rest_ms, rest_learn)
    finally:
        b.net.mod.acetylcholine = prev
    learn_steps, learn_ops = b.net.t - t0, b.ops() - ops0
    c = response(b, CTRL)
    raw = [response(b, pat) for pat in pats]
    sels = [r - c for r in raw]
    return {"seed": seed, "task": task, "condition": condition, "mode": mode, "rest_ms": rest_ms,
            "rest_learn": rest_learn, "sels": [float(s) for s in sels], "min_sel": float(min(sels)),
            "mean_sel": float(np.mean(sels)), "sel_A": float(sels[0]), "sel_B": float(sels[1]),
            "ctrl_hz": float(c), "raw_hz": float(np.mean(raw)), "learn_steps": int(learn_steps),
            "learn_ops": int(learn_ops), "dale": b.net.dale_holds()}


def job(spec):
    task, condition, seed = spec
    return spec, trial(seed, task, condition)


def all_specs(seeds):
    return ([(t, c, s) for s in seeds for t in TASKS for c in SIM_CONDS]
            + [(SEQ_TASK, c, s) for s in seeds for c in SEQ_CONDS])


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault((r["task"], r["condition"]), {})[r["seed"]] = r
    groups = [(t, c) for t in TASKS for c in SIM_CONDS] + [(SEQ_TASK, c) for c in SEQ_CONDS]
    summary = {}
    for g in groups:
        if g in by:
            vs = list(by[g].values())
            arr = lambda k: np.array([v[k] for v in vs])
            summary[f"{g[0]}/{g[1]}"] = {
                "min_sel": float(arr("min_sel").mean()),
                "min_sel_sd": float(arr("min_sel").std(ddof=1)) if len(vs) > 1 else 0.0,
                "mean_sel": float(arr("mean_sel").mean()), "sel_A": float(arr("sel_A").mean()),
                "sel_B": float(arr("sel_B").mean()), "ctrl_hz": float(arr("ctrl_hz").mean()),
                "raw_hz": float(arr("raw_hz").mean()), "learn_ops": float(arr("learn_ops").mean()), "n": len(vs)}
    if any(g not in by for g in groups):
        return [], summary, {}, {}
    seeds = sorted(set.intersection(*(set(by[g]) for g in groups)))
    if len(seeds) < 2:
        return seeds, summary, {}, {}

    def sim(c, metric="min_sel"):
        """لكل بذرة: متوسط المقياس عبر مهمتي العرض معاً (ov8 و k4)."""
        return [float(np.mean([by[(t, c)][s][metric] for t in TASKS])) for s in seeds]

    seq = lambda c, metric: [by[(SEQ_TASK, c)][s][metric] for s in seeds]
    level = {0: "rest0", 40: "spaced40", 80: "spaced80", 160: "spaced160", 320: "spaced320"}
    per_level = {r: sim(level[r]) for r in REST_LEVELS}
    xs = [r / 100.0 for r in REST_LEVELS]                  # الميل لكل 100ms راحة
    slopes = [slope(xs, [per_level[r][i] for r in REST_LEVELS]) for i in range(len(seeds))]

    primary = {
        "H1_spacing_not_total_time": test(sim("spaced160"), sim("massed_rest160")),
        "H2_dose_response": test(slopes, [0.0] * len(slopes)),
        "H3_needs_plasticity_in_rest": test(sim("spaced160"), sim("spaced160_off")),
        "H4_protects_old_lesson": test(seq("seq_spaced160", "sel_A"), seq("seq_massed_rest160", "sel_A")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v

    one = lambda t, a, b_: test([by[(t, a)][s]["min_sel"] for s in seeds], [by[(t, b_)][s]["min_sel"] for s in seeds])
    secondary = {}
    for t in TASKS:
        secondary[f"S1_H1_{t}"] = one(t, "spaced160", "massed_rest160")
        secondary[f"S1_H3_{t}"] = one(t, "spaced160", "spaced160_off")
    for r in REST_LEVELS[1:]:
        secondary[f"S2_rest{r}_vs_rest0"] = test(per_level[r], per_level[0])
    secondary["S3_seq_new_lesson_sel_B"] = test(seq("seq_spaced160", "sel_B"), seq("seq_massed_rest160", "sel_B"))
    secondary["S3_seq_min_sel"] = test(seq("seq_spaced160", "min_sel"), seq("seq_massed_rest160", "min_sel"))
    secondary["S3_seq_sel_A_vs_massed"] = test(seq("seq_spaced160", "sel_A"), seq("seq_massed", "sel_A"))
    secondary["S4_H1_mean_sel"] = test(sim("spaced160", "mean_sel"), sim("massed_rest160", "mean_sel"))
    secondary["S4_H3_mean_sel"] = test(sim("spaced160", "mean_sel"), sim("spaced160_off", "mean_sel"))
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v
    return seeds, summary, primary, secondary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--log", default="phase13_rest.jsonl")
    ap.add_argument("--workers", type=int, default=min(10, max(1, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    log = OUT / args.log
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines()}
    specs = all_specs(args.seeds)
    todo = [s for s in specs if s not in done]
    print(f"{len(specs)} تشغيل، المنجز {len(specs) - len(todo)}، الباقي {len(todo)}", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(todo) or 1))) as pool:
        for i, (spec, r) in enumerate(pool.map(job, todo), 1):
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:4s} {spec[1]:18s} بذرة {spec[2]}: "
                  f"min {r['min_sel']:6.2f}  A {r['sel_A']:6.2f}  B {r['sel_B']:6.2f}  "
                  f"({time.perf_counter()-started:.0f}s)", flush=True)

    wanted = set(args.seeds)
    rows = [r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()) if r["seed"] in wanted]
    seeds, summary, primary, secondary = analyze(rows)
    for key, s in summary.items():
        print(f"{key:24s}: min {s['min_sel']:6.2f}±{s['min_sel_sd']:.2f}  A {s['sel_A']:6.2f}  B {s['sel_B']:6.2f}  "
              f"ctrl {s['ctrl_hz']:5.1f}  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:30s} فرق {v['mean_diff']:+7.3f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")

    result = {"experiment": "phase13_rest_dissection", "prereg": "docs/PHASE13_PREREG.md",
              "pattern_size": P, "ctrl": [CTRL[0], CTRL[-1]], "tasks": TASKS, "seq_task": "ov8 patterns, A then B",
              "sim_conditions": SIM_CONDS, "seq_conditions": SEQ_CONDS, "rest_levels_ms": REST_LEVELS,
              "exposures_per_pattern": M, "block_ms": BLOCK_MS, "rate_hz": RATE, "seeds": seeds,
              "dale_all": all(r["dale"] for r in rows), "summary": summary,
              "primary": primary, "secondary": secondary, "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase13_results.json" if args.log == "phase13_rest.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
