"""strong_p4 (الجزء C) — تأكيد مستقل لنتيجة ثانوية: الذكرى بلا تسميات («الأكثر تمييزاً») على Fashion-MNIST.

في المرحلة 20 (بذور 261–270) كانت النسخة بلا تسميات الأفضل على Fashion-MNIST (51.6٪)، فوق EWC المضبوط وفوق
النسخة المعرّفة بالتسميات — لكنها كانت فرضية ثانوية، والورقة قالت «تحتاج تأكيداً خاصاً». هنا نؤكّدها على بذور
جديدة 321–340 بنفس الكود حرفياً (experiments.phase20_fashion.job، بلا أي تعديل) ونفس الشبكة الأصلية.

  الأذرع: label_free (= phase17_gap.trial «act_disc») / ours (المعرّفة بالتسميات) / ewc (λ = 0.01، المضبوطة
  بالقاعدة المسجّلة على بذور 1–10: strong_p2_tune_fashion_proper.json)

  python -m experiments.strong_p4_labelfree --confirm --workers 2     (نفس مفسّر strong_p2: Python 3.14 + NumPy 2.5.3)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from experiments.phase20_fashion import OUT, job

# ---------------- التأكيد (مثبّت في docs/STRONG_P4_PREREG.md) ----------------
CONFIRM_SEEDS = list(range(321, 341))
EWC_LAMBDA = 0.01
CONFIRM_ARMS = [("label_free", 0.0), ("ours", 0.0), ("ewc", EWC_LAMBDA)]
LOG_CONFIRM = "strong_p4_lf_confirm.jsonl"


def confirm_specs():
    return [(m, param, s) for s in CONFIRM_SEEDS for m, param in CONFIRM_ARMS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not args.confirm:
        raise SystemExit("هذا الملف للتأكيد المسجّل فقط (--confirm). الكود نفسه مُختبر في المرحلة 20.")
    log = OUT / LOG_CONFIRM
    specs = confirm_specs()
    done = set()
    if log.exists():
        done = {tuple(json.loads(l)["spec"]) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [s for s in specs if tuple(s) not in done]
    print(f"{len(specs)} تشغيل · باقٍ {len(todo)} → {log.name}", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 6, len(todo) or 1))) as pool:
        futs = [pool.submit(job, t) for t in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            spec, r = fut.result()
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]:10s} بذرة {spec[2]}: دقّة {r['acc_all_final'] * 100:5.1f}%  "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
