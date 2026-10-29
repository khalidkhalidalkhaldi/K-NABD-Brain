"""المرحلة 14: سدّ تحفّظَي المرحلة 13 (prereg: docs/PHASE14_PREREG.md)

(أ) تحفّظ H3 — هل الفائدة من تعلّم الأوزان أثناء الراحة، أم من اضمحلال آثار STDP؟
    مهمتا العرض معاً ov8 و k4، راحة 160ms بعد كل كتلة، بأربعة أنواع راحة:
      rest_learn        : التعلّم شغّال (= spaced160 في المرحلة 13)
      rest_off          : كل شيء مجمّد، حتى الآثار (= spaced160_off)
      rest_traces       : الأوزان مجمّدة (بلا STDP ولا تطبيع) والآثار تضمحل — learn=TRACES_ONLY
      rest_traces_norm  : مثل rest_traces + التطبيع التشابكي بجدوله المعتاد (بلا تغيير STDP للأوزان)
(ب) تحفّظ H4 — ترميز أقوى أم نسيان أقل؟ تصميم 2×2 (جدول A × جدول B) على نمطَي ov8، والقياس بعد A مباشرة وفي النهاية:
      AsBs / AmBm / AsBm / AmBs  (s = راحة 160 موزّعة، m = نفس الراحة مجمّعة في نهاية الدرس)
      AsBs_nomid / AmBm_nomid    : بلا قياس وسطي (للتأكد أن القياس نفسه لا يغيّر النتيجة)
    بنفس البذرة، AsBs و AsBm متطابقان حتى نهاية A بالضبط → فرق sel_A في النهاية = فرق نسيان خالص.

التشغيل: python -m experiments.phase14_split --seeds 181 182 ... 200
حفظ قابل للاستئناف في experiments/output/phase14_split.jsonl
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

from experiments.phase12_theta_general import BLOCK_MS, CTRL, M, P, RATE, patterns, test
from nabd.brain import Brain
from nabd.course import pattern_input, response
from nabd.network import TRACES_ONLY

OUT = Path(__file__).resolve().parent / "output"
REST_MS = 160
TASKS = {"ov8": (2, 8), "k4": (4, 8)}
SEQ_TASK = "seq"                                    # نمطا ov8: درس A ثم درس B
REST_KINDS = ("rest_learn", "rest_off", "rest_traces", "rest_traces_norm")
# الشرط → (جدول درس A، جدول درس B، قياس وسطي بعد A؟)
SEQ_CONDS = {"AsBs": ("spaced", "spaced", True), "AmBm": ("massed_rest", "massed_rest", True),
             "AsBm": ("spaced", "massed_rest", True), "AmBs": ("massed_rest", "spaced", True),
             "AsBs_nomid": ("spaced", "spaced", False), "AmBm_nomid": ("massed_rest", "massed_rest", False)}


def rest(b, ms, kind):
    if kind == "rest_learn":
        b.run(ms, learn=True)
    elif kind == "rest_off":
        b.run(ms, learn=False)
    elif kind == "rest_traces":
        b.run(ms, learn=TRACES_ONLY)
    elif kind == "rest_traces_norm":
        net = b.net
        for _ in range(ms):                          # نفس جدول التطبيع في التعلّم العادي (كل 100 خطوة)
            b.run(1, learn=TRACES_ONLY)
            if net._normalize_steps and net.t % net._normalize_steps == 0:
                net.normalize_incoming()
    else:
        raise ValueError(kind)


def present(b, pat, schedule, kind="rest_learn"):
    """درس واحد: M كتلة عرض، والراحة موزّعة بعد كل كتلة (spaced) أو مجمّعة في نهايته (massed_rest)."""
    extra = pattern_input(b, pat, RATE)
    for _ in range(M):
        b.run(BLOCK_MS, extra, learn=True)
        if schedule == "spaced":
            rest(b, REST_MS, kind)
    if schedule == "massed_rest":
        rest(b, M * REST_MS, kind)


def measure(b, pats):
    c = response(b, CTRL)
    return c, [response(b, pat) - c for pat in pats]


def trial(seed, task, condition):
    b = Brain(seed=seed)
    b.run(1000)
    t0, ops0 = b.net.t, b.ops()
    prev, b.net.mod.acetylcholine = b.net.mod.acetylcholine, 2.0   # انتباه أثناء التعلم
    out = {"seed": seed, "task": task, "condition": condition}
    try:
        if task == SEQ_TASK:
            pats = patterns(*TASKS["ov8"])
            sched_a, sched_b, mid = SEQ_CONDS[condition]
            present(b, pats[0], sched_a)
            if mid:
                b.net.mod.acetylcholine = prev                   # القياس بنفس شروط القياس النهائي
                c_mid, s_mid = measure(b, pats)
                b.net.mod.acetylcholine = 2.0
                out.update(ctrl_mid=float(c_mid), sel_A_mid=float(s_mid[0]), sel_B_mid=float(s_mid[1]))
            present(b, pats[1], sched_b)
        else:
            pats = patterns(*TASKS[task])
            present(b, sorted(set().union(*pats)), "spaced", condition)
    finally:
        b.net.mod.acetylcholine = prev
    learn_steps, learn_ops = b.net.t - t0, b.ops() - ops0
    c, sels = measure(b, pats)
    out.update(sels=[float(s) for s in sels], min_sel=float(min(sels)), mean_sel=float(np.mean(sels)),
               sel_A=float(sels[0]), sel_B=float(sels[1]), ctrl_hz=float(c), learn_steps=int(learn_steps),
               learn_ops=int(learn_ops), dale=b.net.dale_holds())
    if "sel_A_mid" in out:
        out["drop_A"] = out["sel_A_mid"] - out["sel_A"]
    return out


def job(spec):
    task, condition, seed = spec
    return spec, trial(seed, task, condition)


def all_specs(seeds):
    return ([(t, c, s) for s in seeds for t in TASKS for c in REST_KINDS]
            + [(SEQ_TASK, c, s) for s in seeds for c in SEQ_CONDS])


def analyze(rows):
    from nabd.stats import holm

    by = {}
    for r in rows:
        by.setdefault((r["task"], r["condition"]), {})[r["seed"]] = r
    groups = [(t, c) for t in TASKS for c in REST_KINDS] + [(SEQ_TASK, c) for c in SEQ_CONDS]
    summary = {}
    for g in groups:
        if g in by:
            vs = list(by[g].values())
            keys = [k for k in ("min_sel", "sel_A", "sel_B", "ctrl_hz", "sel_A_mid", "drop_A", "learn_ops") if k in vs[0]]
            summary[f"{g[0]}/{g[1]}"] = {k: float(np.mean([v[k] for v in vs])) for k in keys} | {"n": len(vs)}
    if any(g not in by for g in groups):
        return [], summary, {}, {}, {}
    seeds = sorted(set.intersection(*(set(by[g]) for g in groups)))
    if len(seeds) < 2:
        return seeds, summary, {}, {}, {}

    def sim(c, metric="min_sel"):
        """لكل بذرة: متوسط المقياس عبر مهمتي العرض معاً (ov8 و k4)."""
        return [float(np.mean([by[(t, c)][s][metric] for t in TASKS])) for s in seeds]

    seq = lambda c, metric: [by[(SEQ_TASK, c)][s][metric] for s in seeds]
    primary = {
        "P1_trace_decay_restores": test(sim("rest_traces"), sim("rest_off")),
        "P2_weights_learn_in_rest": test(sim("rest_learn"), sim("rest_traces")),
        "P3_stronger_encoding": test(seq("AsBs", "sel_A_mid"), seq("AmBm", "sel_A_mid")),
        "P4_stronger_at_end": test(seq("AsBs", "sel_A"), seq("AmBm", "sel_A")),
        "P5_spaced_new_lesson_forgets_less": test(seq("AsBs", "sel_A"), seq("AsBm", "sel_A")),
    }
    for k, v in holm({k: v["p"] for k, v in primary.items()}).items():
        primary[k]["p_holm"] = v

    one = lambda t, a, b_: test([by[(t, a)][s]["min_sel"] for s in seeds], [by[(t, b_)][s]["min_sel"] for s in seeds])
    secondary = {}
    for t in TASKS:
        secondary[f"S1_P1_{t}"] = one(t, "rest_traces", "rest_off")
        secondary[f"S1_P2_{t}"] = one(t, "rest_learn", "rest_traces")
    secondary["S2_norm_in_rest"] = test(sim("rest_traces_norm"), sim("rest_traces"))
    secondary["S2_stdp_in_rest"] = test(sim("rest_learn"), sim("rest_traces_norm"))
    secondary["S3_forgetting_at_massed_A"] = test(seq("AmBs", "sel_A"), seq("AmBm", "sel_A"))
    secondary["S4_new_lesson_sel_B"] = test(seq("AsBs", "sel_B"), seq("AsBm", "sel_B"))
    secondary["S5_mid_measure_effect_AsBs"] = test(seq("AsBs", "sel_A"), seq("AsBs_nomid", "sel_A"))
    secondary["S5_mid_measure_effect_AmBm"] = test(seq("AmBm", "sel_A"), seq("AmBm_nomid", "sel_A"))
    secondary["S6_ctrl_traces_vs_off"] = test(sim("rest_traces", "ctrl_hz"), sim("rest_off", "ctrl_hz"))
    for k, v in holm({k: v["p"] for k, v in secondary.items()}).items():
        secondary[k]["p_holm"] = v

    # فحص سلامة: نفس البذرة ونفس درس A → قياس وسطي متطابق بالضبط بين AsBs و AsBm (وبين AmBm و AmBs)
    integrity = {"A_identical_spaced": all(by[(SEQ_TASK, "AsBs")][s]["sel_A_mid"] == by[(SEQ_TASK, "AsBm")][s]["sel_A_mid"]
                                           for s in seeds),
                 "A_identical_massed": all(by[(SEQ_TASK, "AmBm")][s]["sel_A_mid"] == by[(SEQ_TASK, "AmBs")][s]["sel_A_mid"]
                                           for s in seeds)}
    return seeds, summary, primary, secondary, integrity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--log", default="phase14_split.jsonl")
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
            mid = f"  A_mid {r['sel_A_mid']:6.2f}" if "sel_A_mid" in r else ""
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:4s} {spec[1]:17s} بذرة {spec[2]}: min {r['min_sel']:6.2f}  "
                  f"A {r['sel_A']:6.2f}{mid}  ctrl {r['ctrl_hz']:5.1f}  ({time.perf_counter()-started:.0f}s)", flush=True)

    wanted = set(args.seeds)
    rows = [r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()) if r["seed"] in wanted]
    seeds, summary, primary, secondary, integrity = analyze(rows)
    for key, s in summary.items():
        print(f"{key:22s}: " + "  ".join(f"{k} {v:.2f}" for k, v in s.items() if k not in ("n", "learn_ops"))
              + f"  (ن={s['n']})")
    for name, fam in (("الأساسية", primary), ("الثانوية", secondary)):
        if fam:
            print(f"\n— الفرضيات {name} (Holm داخل العائلة) —")
            for k, v in fam.items():
                print(f"  {k:36s} فرق {v['mean_diff']:+7.3f}  dz={v['dz'] if v['dz'] is None else round(v['dz'], 2)}  "
                      f"p(Holm)={v['p_holm']:.3g}  sign-flip={v['sign_flip_p']:.3g}")
    if integrity:
        print(f"\nفحص السلامة: {integrity}")

    result = {"experiment": "phase14_split_H3_H4", "prereg": "docs/PHASE14_PREREG.md", "pattern_size": P,
              "ctrl": [CTRL[0], CTRL[-1]], "tasks": TASKS, "rest_kinds": REST_KINDS, "seq_conditions": SEQ_CONDS,
              "rest_ms": REST_MS, "exposures_per_pattern": M, "block_ms": BLOCK_MS, "rate_hz": RATE,
              "seeds": seeds, "dale_all": all(r["dale"] for r in rows), "integrity": integrity,
              "summary": summary, "primary": primary, "secondary": secondary,
              "runtime_s": round(time.perf_counter() - started, 1),
              "python": platform.python_version(), "numpy": np.__version__}
    name = "phase14_results.json" if args.log == "phase14_split.jsonl" else f"{Path(args.log).stem}_results.json"
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nالوقت {time.perf_counter()-started:.0f}s · النتائج في output/{name}")


if __name__ == "__main__":
    main()
