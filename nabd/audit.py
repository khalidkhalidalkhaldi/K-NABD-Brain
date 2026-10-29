"""المنشأ القابل للتدقيق (المرحلة 7): الدماغ يجاوب — بدقة من سجلاته، لا بتقدير لاحق —

ثلاثة أسئلة لا تجيب عليها الطرق الأخرى (EWC، إعادة العينات، الشبكات العميقة) إلا بتقريب:
  1. «ليش أعرف هذا؟»            → why_know   (من أي درس، أي خلايا تحمله، تاريخه)
  2. «وش نسيت وليش؟»           → forgotten_report (ما ضعف، وطبقته، وكم خلية وُلدت بعده)
  3. «ليش هذه الخلية موجودة؟»   → why_cell   (شهادة الميلاد: متى، وين، من أي درس، بأي سبب)

كل الدوال هنا **قراءة فقط**: ما تشغّل الشبكة ولا تغيّر حالتها ولا تستهلك عشوائية. المصدر هو
السجلات المبنية وقت التعلم (`net.cells`، `lesson_log`، `growth_log`، `sleep_log`، `memories`)،
فالجواب دقيق بالبناء (by construction)، لا تقدير بعد وقوع الحدث.

الفرق عن الآخرين: نسب القرار بدوال التأثير (Koh & Liang 2017) تقديري ولاحق وموثوقيته متنازع عليها،
وسجلات التدقيق المشفّرة (AuditableLLM) تسجّل أحداثاً خارجية (نقاط حفظ، تحديثات) لا ميلاد كل خلية.
"""
import numpy as np


def _int(x):
    return int(x)


def cells_born_after(brain, step):
    """أرقام الخلايا التي وُلدت بعد خطوة معيّنة (born_step > step)، دقيقة من شهادات الميلاد."""
    return [i for i, c in enumerate(brain.net.cells) if c["born_step"] > step]


def _lesson_entry(brain, lesson_name):
    """آخر مدخل في سجل الدروس يحمل هذا الاسم (أو None)."""
    hits = [e for e in brain.lesson_log if e["lesson"] == lesson_name]
    return hits[-1] if hits else None


def why_cell(brain, i):
    """«ليش هذه الخلية موجودة؟» — شهادة ميلادها الكاملة + حالتها الحيّة (قراءة فقط)."""
    info = brain.describe(i)
    if info["origin"] == "growth":
        sentence = (f"وُلدت الخلية {i} في الخطوة {info['born_step']} لتعلّم درس «{info['lesson']}»؛ "
                    f"السبب: {info['reason']}")
    else:
        sentence = f"الخلية {i} من البنية الأولية (وُلدت في الخطوة {info['born_step']})."
    info["explanation"] = sentence
    return info


def why_know(brain, name):
    """«ليش أعرف هذا؟» — منشأ ذكرى باسمها: درسها، خلاياها، تاريخها (قراءة فقط، بلا تشغيل الشبكة)."""
    m = brain.memories.get(name)
    if m is None:
        raise KeyError(f"ما فيه ذكرى بهذا الاسم: {name}")
    entry = _lesson_entry(brain, m.lesson)
    end_step = entry["end_step"] if entry else m.born_step
    grown = [c for c in m.cells]
    return {
        "name": m.name,
        "lesson": m.lesson,
        "description": entry["description"] if entry else None,
        "learned_at_step": _int(m.born_step),
        "lesson_window": [_int(entry["start_step"]), _int(end_step)] if entry else None,
        "tier": m.tier,
        "important": bool(m.importance >= 0.5),
        "pattern_size": len(m.pattern),
        "cells_grown_for_it": [_int(c) for c in grown],
        "cells_born_after_it": len(cells_born_after(brain, end_step)),
        "last_strength": None if m.last_strength is None else float(m.last_strength),
        "reference_strength": None if m.reference is None else float(m.reference),
        "history": [[_int(step), event] for step, event in m.history],
        "explanation": (f"أعرف «{name}» من درس «{m.lesson}» (الخطوة {m.born_step})، "
                        f"طبقتها الآن «{m.tier}»، ووُلدت بعدها {len(cells_born_after(brain, end_step))} خلية."),
    }


def forgotten_report(brain):
    """«وش نسيت وليش؟» — لكل ذكرى: طبقتها، قوتها مقابل مرجعها، وكم خلية وُلدت بعدها (قراءة فقط).

    لا يشغّل الشبكة؛ يستعمل القوى المسجّلة سابقاً (reference/last_strength) إن وُجدت. الذكرى في
    الأرشيف أو التي قوتها الحالية أقل من مرجعها = «ضعفت»، والسبب من آخر حدث في تاريخها.
    """
    out = []
    for m in brain.memories.items:
        entry = _lesson_entry(brain, m.lesson)
        end_step = entry["end_step"] if entry else m.born_step
        ref = None if m.reference is None else float(m.reference)
        cur = None if m.last_strength is None else float(m.last_strength)
        weakened = m.tier == "archive" or (ref is not None and cur is not None and ref > 0 and cur < ref)
        last_event = m.history[-1][1] if m.history else None
        out.append({
            "name": m.name,
            "tier": m.tier,
            "important": bool(m.importance >= 0.5),
            "nights": _int(m.nights),
            "reference_strength": ref,
            "current_strength": cur,
            "retention": None if (ref in (None, 0) or cur is None) else round(cur / ref, 3),
            "cells_born_after_it": len(cells_born_after(brain, end_step)),
            "weakened": bool(weakened),
            "last_event": last_event,
        })
    return out


def provenance_report(brain):
    """سجل المنشأ الكامل القابل للتدقيق: الدروس، أحداث النمو (بالسبب)، الليالي، والذاكرة.

    هذا هو «الدفتر» الدقيق للدماغ: كل حدث تعلّم أو نمو أو تثبيت مسجّل، ويمكن مراجعته بالكامل.
    """
    net = brain.net
    origins = [c["origin"] for c in net.cells]
    growth = []
    for g in brain.growth_log:
        first = g["cells"][0] if g["cells"] else None
        growth.append({
            "step": _int(g["step"]),
            "lesson": g["lesson"],
            "region": g["region"],
            "committed_share_when_triggered": float(g["committed_share"]),
            "n_cells": len(g["cells"]),
            "first_cell_certificate": brain.describe(first) if first is not None else None,
        })
    nights = [{
        "night": _int(s["night"]),
        "protected_synapses": _int(s.get("protected_synapses", 0)),
        "pruned_synapses": _int(s.get("pruned_synapses", 0)),
        "replayed": s.get("replayed", []),
        "rescued": s.get("rescued", []),
    } for s in brain.sleep_log]
    return {
        "lessons_taught": [{"lesson": e["lesson"], "window": [_int(e["start_step"]), _int(e["end_step"])],
                            "grew_cells": len(e["grown_cells"])} for e in brain.lesson_log],
        "growth_events": growth,
        "nights": nights,
        "cells_total": len(net.cells),
        "cells_initial": origins.count("initial"),
        "cells_grown": origins.count("growth"),
        "memories": brain.memories.summary(),
    }


def audit_integrity(brain):
    """فحص اتساق الدفتر: هل كل خلية نامية مربوطة بدرس مسجّل؟ هل خلايا الذكريات موجودة فعلاً؟

    يرجع {ok: bool, issues: [...]}. غرضه: إثبات أن سجل المنشأ متّسق مع نفسه (قابل للتدقيق).
    """
    issues = []
    lesson_names = {e["lesson"] for e in brain.lesson_log}
    n = len(brain.net.cells)
    for i, c in enumerate(brain.net.cells):
        if c["origin"] == "growth":
            if c["lesson"] is None:
                issues.append(f"الخلية {i} نامية بلا اسم درس")
            elif c["lesson"] not in lesson_names:
                issues.append(f"الخلية {i} تشير لدرس غير مسجّل: {c['lesson']}")
    for m in brain.memories.items:
        for c in m.cells:
            if not (0 <= c < n):
                issues.append(f"الذكرى «{m.name}» تشير لخلية غير موجودة: {c}")
    return {"ok": not issues, "n_issues": len(issues), "issues": issues}
