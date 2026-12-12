"""ملخّص التشخيص الصادق (strong_p3_diag، بذور تطوير 1–10، استكشافي — ليس تأكيداً).

يقارن على نفس البذور (مزدوج): الشبكة بلا تعلّم (frozen) مقابل المتتابع بنومنا/بلا نوم، والمخلوط بنومنا/بلا نوم.
يكتب output/strong_p3_diag_summary.json ويطبع جدولاً. لا قاعدة قرار هنا: أرقام وصفية بفترات ثقة.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nabd.stats import paired_t_test  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
PAIRS = [("seq_ours", "frozen"), ("seq_nosleep", "frozen"), ("joint_ours", "frozen"), ("joint_nosleep", "frozen"),
         ("seq_ours", "joint_ours"), ("seq_ours", "seq_nosleep"), ("joint_ours", "joint_nosleep")]


def main():
    rows = [json.loads(l) for l in (OUT / "strong_p3_diag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {"note": "exploratory, development seeds 1-10; not confirmatory", "datasets": {}}
    for ds in sorted({r["dataset"] for r in rows}):
        by = {}
        for r in rows:
            if r["dataset"] == ds:
                by.setdefault(r["method"], {})[r["seed"]] = r
        summ = {m: {"n": len(d), "acc_mean": float(np.mean([v["acc_all_final"] for v in d.values()])),
                    "acc_sd": float(np.std([v["acc_all_final"] for v in d.values()], ddof=1)) if len(d) > 1 else 0.0,
                    "acc01_mean": float(np.mean([v["acc_01_final"] for v in d.values()])),
                    "pixel_mean": float(np.mean([v["pixel_acc_all"] for v in d.values()]))} for m, d in by.items()}
        comps = {}
        for a, b in PAIRS:
            if a in by and b in by:
                common = sorted(set(by[a]) & set(by[b]))
                if len(common) >= 2:
                    t = paired_t_test([by[a][s]["acc_all_final"] for s in common], [by[b][s]["acc_all_final"] for s in common])
                    t["same_direction"] = sum(by[a][s]["acc_all_final"] > by[b][s]["acc_all_final"] for s in common)
                    t["n_seeds"] = len(common)
                    comps[f"{a}_vs_{b}"] = t
        out["datasets"][ds] = {"summary": summ, "paired": comps}
        print(f"\n=== {ds} (بذور تطوير) ===")
        for m, v in sorted(summ.items(), key=lambda kv: -kv[1]["acc_mean"]):
            print(f"  {m:14s} {v['acc_mean'] * 100:5.1f} ± {v['acc_sd'] * 100:3.1f}  (ن={v['n']}، بكسل {v['pixel_mean'] * 100:.1f})")
        for k, t in comps.items():
            print(f"  {k:28s} {t['mean_diff'] * 100:+5.1f} [{t['ci95'][0] * 100:+.1f}, {t['ci95'][1] * 100:+.1f}]  "
                  f"{t['same_direction']}/{t['n_seeds']}")
    (OUT / "strong_p3_diag_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float),
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
