"""strong_p4 (الجزء B) — هل سجل النوم يحمل معلومة فعلاً، أم أن «شهادة الميلاد» تكفي؟ (docs/STRONG_P4_PREREG.md)

الدافع (من نتائج strong_p3): في Fashion تطابقت المجموعات المسندة من سجل النوم تقريباً مع دفعات النمو، فما عرفنا
هل الأمانة من سجل النوم أم من سجل الولادة. وفي A2 كان المقارن أحياناً يُبطل خلايا أقل.

الأذرع (تدريب حرفياً كما في experiments/strong_p3_dc.trial — نستدعيها بلا تعديل):
  dc_sleep : 400 خلية من البداية، نوم + حماية بعد كل درس، بلا نمو ← لا يوجد سجل ولادة مفيد (كل الخلايا «أولية»)
  dc_ours  : نفس إعداد strong_p3 (80 ← 400، نمو مشروط + نوم + حماية)
  dc_grow  : نفس النمو بلا نوم ولا حماية ← سجل ولادة فقط

الإسنادات:
  sleep  : من سجل النوم وحده (attribute_from_log، min_gain = 1.0) — كما سُجّل في strong_p3
  birth  : دفعة الميلاد: الخلايا الأولية ↔ الدرس 1، والخلايا المولودة قبل الدرس k ↔ الدرس k

القياس (لكل درس k له خلايا مسندة): دقّة 10 أصناف على 300 صورة اختبار من صنفي الدرس k، قبل/بعد إبطال:
  named  : الخلايا المسندة لـ k
  random : نفس العدد من خلايا حيّة عشوائية (10 سحبات)
  other  : نفس العدد بالضبط من الخلايا المسندة لدروس أخرى مجمّعة (10 سحبات) — يصحّح عيب A2 في strong_p3
نفس الصور ونفس نبضات المدخل لكل الحالات وكل الإسنادات في نفس الشبكة (مقارنات مزدوجة دقيقة).

  .venv\\Scripts\\python -m experiments.strong_p4_audit --dev --seeds 1 --limit 200      (فحص سريع، بذور ≤ 100)
  .venv\\Scripts\\python -m experiments.strong_p4_audit --confirm --workers 4            (التأكيد المسجّل 421–440)
"""
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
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

import numpy as np

import experiments.dc_numba as dcn
import experiments.strong_p3_dc as p3

OUT = p3.OUT
TASKS = p3.TASKS

# ---------------- التأكيد (مثبّت في docs/STRONG_P4_PREREG.md — لا يُعدَّل بعد commit التسجيل) ----------------
CONFIRM_SEEDS = list(range(421, 441))
CONFIRM_DATASETS = ["mnist", "fashion"]
_BASE = {"train_per_class": 2000}
AUDIT = {"audit_images": 300, "audit_draws": 5, "min_gain": 1.0}   # 5 سحبات (تعديل قبل التأكيد: الحساب، انظر التسجيل)
CONFIRM_ARMS = [
    ("dc_sleep", {"N": 400, "tag_full": 0.1, **_BASE}, ("sleep",)),
    ("dc_ours", {"N": 80, "n_new": 80, "max_committed": 0.3, "tag_full": 0.1, **_BASE}, ("sleep", "birth")),
    ("dc_grow", {"N": 80, "n_new": 80, **_BASE}, ("birth",)),
]
LOG_CONFIRM = "strong_p4_audit_confirm.jsonl"


def confirm_specs():
    specs = []
    for s in CONFIRM_SEEDS:
        for ds in CONFIRM_DATASETS:
            for m, p, attrs in CONFIRM_ARMS:
                specs.append((ds, m, s, json.dumps({**p, "attributions": list(attrs), **AUDIT}, sort_keys=True)))
    return specs


class _RecordingNet(dcn.Net):
    """نفس الشبكة حرفياً؛ فقط تحتفظ بآخر نسخة لنقرأ سجلاتها بعد التدريب (لا تغيّر أي حساب)."""
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._lab_R_full = None
        _RecordingNet.last = self

    def respond(self, images, key):
        out = super().respond(images, key)
        if key == 1:                      # p3.trial: استجابات الصور المسمّاة (بلا تعلّم) ← نعيد استعمالها بدل إعادة حسابها
            self._lab_R_full = out
        return out


def attribute_birth(net):
    """دفعة الميلاد: الأولية ↔ الدرس 0، والمولودة بدرس «Tk» ↔ الدرس k. لا تسميات ولا استجابات."""
    out = {}
    for c in net.cells:
        if not net.alive[c["id"]]:
            continue
        k = 0 if c["lesson"] is None else int(str(c["lesson"])[1:])
        out.setdefault(k, []).append(int(c["id"]))
    return out


def audit(net, lab_R_all, lab_y, Xte, yte, seed, attributions, p):
    """لكل إسناد: لكل درس k، دقّة صور k كاملة وبعد إبطال (named / random / other بنفس العدد بالضبط)."""
    alive = np.flatnonzero(net.alive)
    rates = np.array([lab_R_all[lab_y == d].mean(axis=0) for d in range(10)])
    assign = np.argmax(rates, axis=0)

    def acc(R, y):
        scores = np.zeros((len(R), 10))
        for d in range(10):
            sel = alive[assign[alive] == d]
            if sel.size:
                scores[:, d] = R[:, sel].mean(axis=1)
        return float(np.mean(np.argmax(scores, axis=1) == y))

    def silenced_acc(cells, X, y, k):
        net.silenced = np.zeros(net.N, dtype=bool); net.silenced[np.asarray(cells, dtype=int)] = True
        try:
            return acc(net.respond(X, key=500 + k), y)
        finally:
            net.silenced = None

    img_rng = np.random.default_rng([seed, 4242])              # نفس الصور لكل الإسنادات
    lessons = []
    for k, task in enumerate(TASKS):
        idx = np.flatnonzero(np.isin(yte, task))
        idx = img_rng.choice(idx, min(p["audit_images"], idx.size), replace=False)
        X, y = Xte[idx], yte[idx]
        lessons.append((k, X, y, acc(net.respond(X, key=500 + k), y)))
    out = {}
    for a_i, name in enumerate(attributions):
        attr = p3.attribute_from_log(net, p["min_gain"]) if name == "sleep" else attribute_birth(net)
        rng = np.random.default_rng([seed, 4243, a_i])
        rows = []
        for k, X, y, base in lessons:
            named = np.array(attr.get(k, []), dtype=int)
            pool_other = np.array([c for j, cs in attr.items() if j != k for c in cs], dtype=int)
            if named.size == 0:
                rows.append({"lesson": k, "k_named": 0, "base_acc": base, "skipped": True})
                continue
            named_acc = silenced_acc(named, X, y, k)
            rand = [silenced_acc(rng.choice(alive, named.size, replace=False), X, y, k)
                    for _ in range(p["audit_draws"])]
            equal = pool_other.size >= named.size
            other = ([silenced_acc(rng.choice(pool_other, named.size, replace=False), X, y, k)
                      for _ in range(p["audit_draws"])] if equal else [])
            rows.append({"lesson": k, "k_named": int(named.size), "pool_other": int(pool_other.size),
                         "base_acc": base, "named_acc": named_acc,
                         "random_acc_mean": float(np.mean(rand)), "other_acc_mean": (float(np.mean(other)) if other else None),
                         "delta_named": base - named_acc, "delta_random": base - float(np.mean(rand)),
                         "delta_other": (base - float(np.mean(other))) if other else None,
                         "skipped": False})
        out[name] = {"attributed_per_lesson": {str(k): len(v) for k, v in sorted(attr.items())},
                     "unattributed_alive": int(net.alive.sum() - sum(len(v) for v in attr.values())),
                     "lessons": rows}
    # تشابه الإسنادين (إن وُجدا): نسبة خلايا نفس الدرس في السجلّين (وصفي)
    if "sleep" in out and "birth" in out:
        a_s, a_b = p3.attribute_from_log(net, p["min_gain"]), attribute_birth(net)
        lab_s = {c: k for k, cs in a_s.items() for c in cs}
        lab_b = {c: k for k, cs in a_b.items() for c in cs}
        common = [c for c in lab_s if c in lab_b]
        out["agreement_sleep_birth"] = float(np.mean([lab_s[c] == lab_b[c] for c in common])) if common else None
    return out


def trial(dataset, method, seed, p):
    """التدريب = p3.trial حرفياً (بلا تدقيق strong_p3)، ثم تدقيق strong_p4 على نفس الشبكة."""
    train_p = {k: v for k, v in p.items() if k not in ("attributions", "audit_images", "audit_draws", "min_gain")}
    dcn.Net = _RecordingNet
    try:
        r = p3.trial(dataset, method, seed, train_p)
    finally:
        dcn.Net = _RecordingNet.__mro__[1]
    net = _RecordingNet.last
    (Xtr, ytr), (Xte, yte) = p3.data(dataset)
    rng = np.random.default_rng([seed, 2026])                      # نفس اختيار الصور المسمّاة في p3.trial
    labelled = np.concatenate([rng.choice(np.flatnonzero(ytr == d), p3.LABELLED_PER_CLASS, replace=False)
                               for d in range(10)])
    lab_R_full = net._lab_R_full                                   # نفس استجابات p3.trial (key=1) بلا إعادة حساب
    assert lab_R_full is not None and lab_R_full.shape[0] == labelled.size
    t0 = time.perf_counter()
    r["params"] = p
    r["audit4"] = audit(net, lab_R_full, ytr[labelled], Xte, yte, seed, p["attributions"], p)
    r["audit4_s"] = round(time.perf_counter() - t0, 1)
    r["birth_cohorts"] = {str(k): len(v) for k, v in sorted(attribute_birth(net).items())}
    r["sleep_log_bytes"] = int(sum(len(s["gained_protected_mass"]) for s in net.sleep_log) * 8)
    return r


def job(spec):
    dataset, method, seed, pjson = spec
    return spec, trial(dataset, method, seed, json.loads(pjson))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=["mnist"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--limit", type=int, default=None, help="فحص سريع فقط (تطوير): حد الصور لكل درس")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--log", default="strong_p4_audit_dev.jsonl")
    args = ap.parse_args()
    if args.confirm == args.dev:
        raise SystemExit("اختر --dev أو --confirm.")
    if args.dev and any(s > 100 for s in args.seeds):
        raise SystemExit("وضع التطوير: بذور ≤ 100 فقط.")
    log = OUT / (LOG_CONFIRM if args.confirm else args.log)
    if args.confirm:
        specs = confirm_specs()
    else:
        specs = []
        for ds in args.datasets:
            for s in args.seeds:
                for m, p, attrs in CONFIRM_ARMS:
                    q = {**p, "attributions": list(attrs), **AUDIT}
                    if args.limit:
                        q["limit"] = args.limit
                    specs.append((ds, m, s, json.dumps(q, sort_keys=True)))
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
            summ = []
            for name, a in r["audit4"].items():
                if not isinstance(a, dict):
                    continue
                ls = [l for l in a["lessons"] if not l.get("skipped")]
                if ls:
                    dn = np.mean([l["delta_named"] for l in ls]) * 100
                    dr = np.mean([l["delta_random"] for l in ls]) * 100
                    do = [l["delta_other"] for l in ls if l["delta_other"] is not None]
                    summ.append(f"{name}: مسمّاة {dn:+.1f} عشوائية {dr:+.1f} أخرى {np.mean(do) * 100 if do else float('nan'):+.1f}")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]}/{spec[1]} بذرة {spec[2]}: دقّة {r['acc_all_final'] * 100:5.1f}%  "
                  f"{' | '.join(summ)}  ({r['wall_s']:.0f}+{r['audit4_s']:.0f}s)  [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
