"""strong_p3 — آلية K-NABD على شبكة Diehl & Cook بالحجم الكامل (60 ألف صورة).

تطوير فقط (بذور ≤ 100) حتى يُكتب التسجيل المسبق؛ بذور التأكيد محجوزة ويرفضها هذا الملف في وضع --dev.
يشتغل في البيئة المعزولة: .venv\\Scripts\\python -m experiments.strong_p3_dc ...

البروتوكول:
  التدريب: كل صور التدريب (60 ألف) مرة واحدة. joint = مخلوطة؛ المتتابع = 5 دروس (0,1)…(8,9) كل درس كل صور رقميه.
  القراءة (المعتمدة في أبحاث D&C): خلايا تُسمّى من استجابات 1000 صورة تدريب لكل رقم (بلا تعلّم)، ثم
  التصويت على كل صور الاختبار العشرة آلاف. نبلّغ أيضاً: أقرب متوسط بنفس الصور، وأقرب متوسط بـ 10 صور
  فقط (بروتوكول المشروع السابق)، ومراجع البكسلات الخام بنفس الصور المسمّاة بالضبط.
  النسيان: دقّة 0 مقابل 1 بعد الدرس الأول، وبعد آخر درس.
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
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "output"
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
LABELLED_PER_CLASS, CALIB_SMALL = 1000, 10

# ---------------- التأكيد (مثبّت في docs/STRONG_P3_PREREG.md — لا يُعدَّل بعد commit التسجيل) ----------------
CONFIRM_SEEDS = list(range(401, 421))
CONFIRM_DATASETS = ["mnist", "fashion"]
_BASE = {"train_per_class": 2000}
CONFIRM_ARMS = [
    ("dc_seq", {"N": 400, **_BASE}),
    ("dc_grow", {"N": 80, "n_new": 80, **_BASE}),
    ("dc_ours", {"N": 80, "n_new": 80, "max_committed": 0.3, "tag_full": 0.1, **_BASE,
                 "audit": True, "audit_images": 300, "audit_draws": 10}),
    ("dc_replay", {"N": 400, "buffer": 200, **_BASE}),
]
CONFIRM_REFERENCE = [("dc_joint", {"N": 400, **_BASE}, list(range(401, 406)))]   # سقف وصفي، 5 بذور، بلا فرضية
CONFIRM_FAMILIES = {
    f"P_{ds}": [(f"P1 ours>seq ({ds})", ds, "dc_ours", "dc_seq", "acc_all_final"),
                (f"P2 ours>grow ({ds})", ds, "dc_ours", "dc_grow", "acc_all_final"),
                (f"P3 ours>replay ({ds})", ds, "dc_ours", "dc_replay", "acc_all_final")]
    for ds in CONFIRM_DATASETS
} | {
    f"A_{ds}": [(f"A1 named>random ({ds})", ds, "dc_ours", None, "audit"),
                (f"A2 named>other-lesson ({ds})", ds, "dc_ours", None, "audit_other")]
    for ds in CONFIRM_DATASETS
}


def confirm_specs():
    specs = []
    for s in CONFIRM_SEEDS:                               # بالبذرة أولاً ← نتائج جزئية متوازنة
        for ds in CONFIRM_DATASETS:
            for m, p in CONFIRM_ARMS:
                specs.append((ds, m, s, json.dumps(p, sort_keys=True)))
            for m, p, seeds in CONFIRM_REFERENCE:
                if s in seeds:
                    specs.append((ds, m, s, json.dumps(p, sort_keys=True)))
    return specs
_DATA = {}


def data(ds):
    if _DATA.get("ds") != ds:
        from nabd.datasets import load_fashion_mnist, load_mnist
        load = load_fashion_mnist if ds == "fashion" else load_mnist
        _DATA.clear()
        _DATA.update(ds=ds, train=load("train", downsample=False), test=load("test", downsample=False))
    return _DATA["train"], _DATA["test"]


def by_class(R, y, digits):
    return {d: R[y == d] for d in digits}


def vote_pred(lab_R, lab_y, test_R, test_y, digits):
    """قارئ D&C: كل خلية تُنسب للرقم الأعلى متوسط استجابة، والتنبؤ = الرقم الأعلى متوسط بين خلاياه."""
    m = np.isin(lab_y, digits); t = np.isin(test_y, digits)
    rates = np.array([lab_R[m][lab_y[m] == d].mean(axis=0) for d in digits])
    assign = np.argmax(rates, axis=0)
    scores = np.zeros((t.sum(), len(digits)))
    for k in range(len(digits)):
        if np.any(assign == k):
            scores[:, k] = test_R[t][:, assign == k].mean(axis=1)
    return np.array(digits)[np.argmax(scores, axis=1)], test_y[t], np.bincount(assign, minlength=len(digits))


def vote(lab_R, lab_y, test_R, test_y, digits):
    pred, true, _ = vote_pred(lab_R, lab_y, test_R, test_y, digits)
    return float(np.mean(pred == true))


def ncm(lab_R, lab_y, test_R, test_y, digits):
    m = np.isin(lab_y, digits); t = np.isin(test_y, digits)
    M = np.array([lab_R[m][lab_y[m] == d].mean(axis=0) for d in digits])
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
    T = test_R[t] / (np.linalg.norm(test_R[t], axis=1, keepdims=True) + 1e-12)
    return float(np.mean(np.array(digits)[np.argmax(T @ M.T, axis=1)] == test_y[t]))


def attribute_from_log(net, min_gain):
    """إسناد بلا تسميات، من سجل النوم وحده: كل خلية تُنسب لليلة التي اكتسبت فيها أكبر كتلة حماية
    (إذا ≥ min_gain). الليلة k ↔ الدرس k. يرجع {رقم الدرس: [خلايا]}. لا يقرأ أي تسمية ولا أي استجابة."""
    if not net.sleep_log:
        return {}
    gains = np.array([s["gained_protected_mass"] for s in net.sleep_log])      # (ليالٍ، خلايا)
    best, top = gains.argmax(axis=0), gains.max(axis=0)
    out = {}
    for j in np.flatnonzero(net.alive & (top >= min_gain)):
        out.setdefault(int(best[j]), []).append(int(j))
    return out


def audit_faithfulness(net, lab_R_all, lab_y, Xte, yte, p, seed):
    """H3' (أمانة التدقيق): إبطال خلايا يسندها السجل لدرس k يضرّ صور ذلك الدرس أكثر من إبطال نفس العدد
    من خلايا عشوائية حيّة؟ نفس نبضات المدخل للنسخة الكاملة والمُبطَلة (مقارنة مزدوجة دقيقة)."""
    attr = attribute_from_log(net, p.get("min_gain", 1.0))
    alive = np.flatnonzero(net.alive)
    rates = np.array([lab_R_all[lab_y == d].mean(axis=0) for d in range(10)])    # (أرقام، كل الخلايا)
    assign = np.argmax(rates, axis=0)

    def acc(R, y):
        scores = np.zeros((len(R), 10))
        for d in range(10):
            sel = alive[assign[alive] == d]
            if sel.size:
                scores[:, d] = R[:, sel].mean(axis=1)
        return float(np.mean(np.argmax(scores, axis=1) == y))

    rng = np.random.default_rng([seed, 4242])
    rows = []
    for k, task in enumerate(TASKS):
        idx = np.flatnonzero(np.isin(yte, task))
        idx = rng.choice(idx, min(p.get("audit_images", 600), idx.size), replace=False)
        X, y = Xte[idx], yte[idx]
        named = np.array(attr.get(k, []), dtype=int)
        base = acc(net.respond(X, key=500 + k), y)
        if named.size == 0:
            rows.append({"lesson": k, "k_named": 0, "base_acc": base, "skipped": True})
            continue

        def silenced_acc(cells):
            net.silenced = np.zeros(net.N, dtype=bool); net.silenced[cells] = True
            try:
                return acc(net.respond(X, key=500 + k), y)
            finally:
                net.silenced = None
        named_acc = silenced_acc(named)
        rand = [silenced_acc(rng.choice(alive, named.size, replace=False)) for _ in range(p.get("audit_draws", 10))]
        # خصوصية الإسناد: إبطال خلايا مسندة لدرس آخر j ≠ k (بنفس العدد، عيّنة من خلايا j) — هل يضرّ درس k أقل؟
        other = []
        for j, cells_j in attr.items():
            if j != k and len(cells_j) > 0:
                cj = np.array(cells_j, dtype=int)
                m = min(named.size, cj.size)
                other.append(silenced_acc(rng.choice(cj, m, replace=False)))
        rows.append({"lesson": k, "k_named": int(named.size), "base_acc": base, "named_acc": named_acc,
                     "random_acc_mean": float(np.mean(rand)), "random_acc_sd": float(np.std(rand, ddof=1)),
                     "delta_named": base - named_acc, "delta_random": base - float(np.mean(rand)),
                     "delta_other_lessons": (base - float(np.mean(other))) if other else None,
                     "skipped": False})
    return {"attributed_per_lesson": {str(k): len(v) for k, v in attr.items()}, "lessons": rows}


def trial(dataset, method, seed, p):
    from experiments.dc_numba import Net
    (Xtr, ytr), (Xte, yte) = data(dataset)
    rng = np.random.default_rng([seed, 2026])            # اختيار الصور المسمّاة وترتيب العرض
    labelled = np.concatenate([rng.choice(np.flatnonzero(ytr == d), LABELLED_PER_CLASS, replace=False)
                               for d in range(10)])
    lab_y = ytr[labelled]
    small = np.concatenate([labelled[lab_y == d][:CALIB_SMALL] for d in range(10)])
    N, grow = p["N"], method in ("dc_ours", "dc_grow")      # dc_grow = تحكّم: نفس النمو بلا نوم/حماية
    n_max = N + (len(TASKS) - 1) * p.get("n_new", 0) if grow else N
    net = Net(n_max, N, seed, tag_full=p.get("tag_full", 0.1))
    sleeps = method in ("dc_sleep", "dc_ours")
    t0 = time.perf_counter()
    pool = np.arange(len(ytr))
    if p.get("train_per_class"):                         # مجموعة تدريب فرعية ثابتة لكل صنف (نفسها لكل الطرق)
        pool = np.sort(np.concatenate([rng.choice(np.flatnonzero(ytr == d), p["train_per_class"], replace=False)
                                       for d in range(10)]))
    lessons = ([("ALL", rng.permutation(pool))] if method == "dc_joint" else
               [(f"T{k}", rng.permutation(pool[np.isin(ytr[pool], task)])) for k, task in enumerate(TASKS)])
    acc01_after_1 = None
    # إعادة عينات حقيقية (خط مقارنة يخزّن صوراً خام): مستودع reservoir بسعة ثابتة من كل ما رآه،
    # وبعد الدرس الأول كل صورة جديدة تتبعها صورة من المستودع (نسبة 1:1، Chaudhry et al. 2019).
    replay = method == "dc_replay"
    buf, seen = [], 0
    rep_rng = np.random.default_rng([seed, 31337])
    for k, (name, order) in enumerate(lessons):
        if grow and k > 0:
            if method == "dc_ours":
                net.maybe_grow(name, p.get("max_committed", 0.3), p["n_new"])
            else:
                net.birth(p["n_new"], "growth", name, "تحكّم: نمو ثابت كل درس بلا نوم")
                net.growth_log.append({"lesson": name, "n_new": p["n_new"], "forced": True})
        scope = p.get("scope", "all_tagged")
        s1 = np.zeros(Xtr.shape[1]); s2 = np.zeros(Xtr.shape[1]); n_seen = 0   # إحصاءات المدخل فقط (لا صور)
        for i in order[:p.get("limit", None)]:
            net.train(Xtr[i])
            if sleeps and scope != "all_tagged":
                x = Xtr[i]; s1 += x; s2 += x * x; n_seen += 1
            if replay:
                if k > 0 and buf:
                    net.train(Xtr[buf[rep_rng.integers(len(buf))]])
                seen += 1
                if len(buf) < p["buffer"]:
                    buf.append(i)
                else:
                    j = rep_rng.integers(seen)
                    if j < p["buffer"]:
                        buf[j] = i
        if sleeps:
            mem = None
            if scope != "all_tagged":
                # ذكرى الدرس بلا تسميات (نفس الإصدار الأول): أنشط خلايا المدخل (active)، أو الأكثر تمييزاً
                # (discriminative = تباين الشدّة بين صور الدرس = زيادة تباين عدد النبضات عن متوسطه في Poisson)
                mean = s1 / max(n_seen, 1)
                score = mean if scope == "active" else s2 / max(n_seen, 1) - mean ** 2
                mem = np.argsort(score)[-int(round(p.get("mem_frac", 0.2) * Xtr.shape[1])):]
            net.sleep(name, memory_inputs=mem)
        if k == 0 and method != "dc_joint":
            sel_l = np.isin(lab_y, (0, 1)); sel_t = np.isin(yte, (0, 1))
            Rl = net.respond(Xtr[labelled[sel_l]], key=11)[:, net.alive]
            Rt = net.respond(Xte[sel_t], key=12)[:, net.alive]
            acc01_after_1 = vote(Rl, lab_y[sel_l], Rt, yte[sel_t], [0, 1])
    t_train = time.perf_counter() - t0
    lab_R_full = net.respond(Xtr[labelled], key=1)                  # نفس key ← نفس النبضات؛ يُعاد استعماله للتدقيق
    lab_R = lab_R_full[:, net.alive]
    test_R = net.respond(Xte, key=2)[:, net.alive]
    digits = list(range(10))
    sm = np.isin(labelled, small)
    pix_l, pix_s = Xtr[labelled], Xtr[small]
    return {
        "dataset": dataset, "method": method, "seed": seed, "params": p,
        "acc_all_final": vote(lab_R, lab_y, test_R, yte, digits),           # القراءة المعتمدة (تصويت)
        "acc_ncm_all": ncm(lab_R, lab_y, test_R, yte, digits),
        "acc_ncm10": ncm(lab_R[sm], lab_y[sm], test_R, yte, digits),
        "acc_01_after_1": acc01_after_1,
        "acc_01_final": vote(lab_R, lab_y, test_R, yte, [0, 1]),
        # النسيان بمعنى «تعلّم الأصناف تدريجياً»: دقّة 10 أصناف لكل صنف، وعدد الخلايا المنسوبة لكل صنف
        **(lambda pr: {"acc10_per_class": [float(np.mean(pr[0][pr[1] == d] == d)) for d in range(10)],
                       "cells_per_class": pr[2].tolist()})(vote_pred(lab_R, lab_y, test_R, yte, digits)),
        "per_task_final": [vote(lab_R, lab_y, test_R, yte, list(t)) for t in TASKS],
        "pixel_acc_all": ncm(pix_l, lab_y, Xte, yte, digits),               # بكسلات: أقرب متوسط بنفس الصور
        "pixel_ncm10": ncm(pix_s, lab_y[sm], Xte, yte, digits),
        "cells_alive": int(net.alive.sum()), "n_max": int(n_max),
        "stored_raw_images": len(buf) if replay else 0, "presentations": int(net.images_seen),
        "train_presentations": int(net.train_presentations),
        "growth_events": len(net.growth_log), "nights": net.nights,
        "committed_share": net.committed_share(),
        "spikes_per_test_image": float(test_R.sum(axis=1).mean()),
        "train_s": round(t_train, 1),
        "audit": (audit_faithfulness(net, lab_R_full, lab_y, Xte, yte, p, seed)
                  if p.get("audit") and net.sleep_log else None),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def job(spec):
    dataset, method, seed, pjson = spec
    return spec, trial(dataset, method, seed, json.loads(pjson))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="بذور تطوير فقط (≤100)")
    ap.add_argument("--confirm", action="store_true", help="التشغيل التأكيدي المسجّل (بذور 401–420، الإعداد مثبّت أعلاه)")
    ap.add_argument("--shard", default="0/1", help="للتأكيد: K[,K2..]/N ← هذه العملية تشغّل مجموعات (بذرة، قاعدة) ذات الترتيب i حيث i mod N ضمن K "
                    "(تقسيم الحساب فقط؛ كل تشغيلة محدّدة كلياً بمواصفتها)")
    ap.add_argument("--datasets", nargs="+", default=["mnist"])
    ap.add_argument("--methods", nargs="+", default=["dc_joint", "dc_seq", "dc_sleep"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--N", type=int, default=400)
    ap.add_argument("--train-per-class", type=int, default=None, help="صور تدريب لكل صنف (افتراضياً الكل)")
    ap.add_argument("--tag-full", type=float, nargs="+", default=[0.1])
    ap.add_argument("--scope", nargs="+", default=["all_tagged"], choices=["all_tagged", "active", "discriminative"])
    ap.add_argument("--n-new", type=int, default=80)
    ap.add_argument("--buffer", type=int, default=200, help="سعة مستودع إعادة العينات (صور خام)")
    ap.add_argument("--audit", action="store_true", help="اختبار أمانة التدقيق بعد التدريب (لطرق النوم)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--log", default="strong_p3_dc_dev.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="فحص سريع فقط: حد الصور لكل درس (يُسجَّل في المعاملات)")
    args = ap.parse_args()
    if args.dev and any(s > 100 for s in args.seeds):
        raise SystemExit("وضع التطوير: بذور ≤ 100 فقط. بذور التأكيد محجوزة للتسجيل المسبق.")
    if args.confirm == args.dev:
        raise SystemExit("اختر --dev (تطوير) أو --confirm (التأكيد المسجّل) — واحداً فقط.")
    OUT.mkdir(exist_ok=True)
    ks_txt, n_txt = args.shard.split("/")
    ks, n_sh = {int(x) for x in ks_txt.split(",")}, int(n_txt)
    if not ks or not all(0 <= k < n_sh for k in ks):
        raise SystemExit("صيغة --shard: K[,K2...]/N مع 0 ≤ K < N")
    log = OUT / (f"strong_p3_dc_confirm_shard{ks_txt}of{n_sh}.jsonl" if args.confirm else args.log)
    if args.confirm:                                     # التقسيم بمجموعة (بذرة، قاعدة) ← كل جزء فيه مقارنات مزدوجة كاملة
        groups = list(dict.fromkeys((sp[2], sp[0]) for sp in confirm_specs()))
        mine = {g for i, g in enumerate(groups) if i % n_sh in ks}
        specs = [sp for sp in confirm_specs() if (sp[2], sp[0]) in mine]
    else:
        specs = []
    for ds in ([] if args.confirm else args.datasets):
        for s in args.seeds:
            for m in args.methods:
                tfs = args.tag_full if m in ("dc_sleep", "dc_ours") else [None]
                scopes = args.scope if m in ("dc_sleep", "dc_ours") else [None]
                for tf, sc in [(a, b) for a in tfs for b in scopes]:
                    p = {"N": args.N}
                    if args.train_per_class:
                        p["train_per_class"] = args.train_per_class
                    if args.limit:
                        p["limit"] = args.limit
                    if tf is not None:
                        p["tag_full"] = tf
                    if sc is not None and sc != "all_tagged":
                        p["scope"] = sc
                    if m == "dc_ours":
                        p.update(n_new=args.n_new, max_committed=0.3)
                    if m == "dc_grow":
                        p["n_new"] = args.n_new
                    if m == "dc_replay":
                        p["buffer"] = args.buffer
                    if args.audit and m in ("dc_sleep", "dc_ours"):
                        p["audit"] = True
                    specs.append((ds, m, s, json.dumps(p, sort_keys=True)))
    done = set()
    for f in ([*OUT.glob("strong_p3_dc_confirm*.jsonl")] if args.confirm else [log]):
        if f.exists():
            done |= {tuple(json.loads(l)["spec"]) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [s for s in specs if tuple(s) not in done]
    print(f"{len(specs)} تشغيل · باقٍ {len(todo)}", flush=True)
    t0 = time.perf_counter()
    # الحدّ الأعلى 6 عمّال (حرارة الجهاز). كل نتيجة تُكتب فور انتهائها (لا تضيع لو انقطع التشغيل).
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 6, len(todo) or 1))) as pool:
        futs = [pool.submit(job, t) for t in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            spec, r = fut.result()
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"spec": list(spec), **r}, ensure_ascii=False, default=float) + "\n")
            print(f"  ✓ [{i}/{len(todo)}] {spec[0]}/{spec[1]} {spec[3]} بذرة {spec[2]}: تصويت {r['acc_all_final'] * 100:5.1f}%  "
                  f"(0/1 بعد الدرس الأول {r['acc_01_after_1']} ← بعد الكل {r['acc_01_final']:.3f}; "
                  f"بكسل {r['pixel_acc_all'] * 100:4.1f}%; {r['wall_s']:.0f}s)  [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
