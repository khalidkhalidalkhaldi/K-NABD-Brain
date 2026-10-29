"""الدورات والدروس: الطريقة اللي «نعلّم» فيها الدماغ.

الدورة = دروس مرتبة. الدرس = أنماط (أي خلايا في المهاد تنشط، مثل صورة أو ملمس) تُعرض
عدة مرات مع رفع الأسيتيل كولين (انتباه = تعلم أسرع)، وكل درس يُسجَّل في سجل الدروس
عشان شهادات ميلاد الخلايا تقدر تشير له.
"""
from dataclasses import dataclass, field

import numpy as np

from .network import EXC


@dataclass
class Lesson:
    name: str
    description: str
    patterns: dict            # اسم النمط → أرقام خلايا منشّطة داخل المهاد (من 0)
    repeats: int = 10
    present_ms: int = 100
    rest_ms: int = 100
    rate_hz: float = 2000.0   # مدخل إضافي لخلايا النمط وقت العرض
    attention: float = 2.0    # مستوى الأسيتيل كولين وقت الدرس
    important: bool = False   # المعلم يحدد: ذكرى أساسية تُحمى بقوة


@dataclass
class Course:
    name: str
    lessons: list = field(default_factory=list)


def pattern_input(brain, pattern, rate_hz, region="thalamus"):
    extra = np.zeros(brain.net.n)
    extra[brain.pattern_cells(pattern, region)] = rate_hz
    return extra


def image_input(brain, image, rate_hz, region="thalamus"):
    """صورة (قيم 0 إلى 1): كل بكسل يغذي خلية مهاد (أو scale خلايا مع التكبير) بقوة تناسب شدته."""
    extra = np.zeros(brain.net.n)
    cells = brain.cells(region, EXC)
    extra[cells[:image.size * brain.scale]] = np.repeat(image, brain.scale) * rate_hz
    return extra


def teach(brain, lesson, course=None):
    """يعرض الدرس على الدماغ والتعلم شغّال، ويسجّله في سجل الدروس وسجل الذكريات.

    إذا الدماغ عنده سياسة نمو وسعته ملتزمة بذكريات محمية، يولد خلايا جديدة للدرس أولاً.
    """
    mod = brain.net.mod
    start, ops_start = brain.net.t, brain.ops()
    grown = brain.maybe_grow(lesson.name)
    previous = mod.acetylcholine
    mod.acetylcholine = lesson.attention
    track = bool(brain.net.ewc_lambda)  # خط مقارنة EWC: نجمع أهمية MAS المحلية أثناء الدرس
    omega, shown = 0.0, 0
    try:
        for _ in range(lesson.repeats):
            for pattern in lesson.patterns.values():
                _, ids = brain.run(lesson.present_ms, pattern_input(brain, pattern, lesson.rate_hz), learn=True)
                if track:
                    r = np.bincount(ids, minlength=brain.net.n) * (1000.0 / lesson.present_ms)
                    omega = omega + np.outer(r, r)
                    shown += 1
                brain.run(lesson.rest_ms, learn=brain.rest_learn())   # الافتراضي True (المرحلة 15: خيار بلا STDP)
    finally:
        mod.acetylcholine = previous
    if track and shown:
        omega = np.where(brain.net.mask_ee, omega / shown, 0.0)
        brain.net.ewc_consolidate(omega / max(omega.max(), 1e-12))
    brain.energy_log["lesson_ops"] += brain.ops() - ops_start
    for label, pattern in lesson.patterns.items():
        brain.memories.add(f"{lesson.name}:{label}", pattern, lesson.name, start,
                           importance=1.0 if lesson.important else 0.0, cells=grown.tolist())
    entry = {"lesson": lesson.name, "course": course.name if course else None,
             "description": lesson.description, "patterns": list(lesson.patterns),
             "start_step": start, "end_step": brain.net.t, "grown_cells": grown.tolist()}
    brain.lesson_log.append(entry)
    return entry


def teach_course(brain, course):
    return [teach(brain, lesson, course) for lesson in course.lessons]


def response(brain, pattern, region="sensory_cortex", ms=500, rate_hz=2000.0):
    """معدل نبض المنشّطة في المنطقة (Hz) أثناء عرض النمط، والتعلم مطفأ (قياس فقط)."""
    _, ids = brain.run(ms, pattern_input(brain, pattern, rate_hz), learn=False)
    cells = brain.cells(region, EXC)
    return float(np.isin(ids, cells).sum() / (cells.size * ms / 1000.0))


def recall(brain, name, rate_hz=2000.0, ms=500):
    """استرجاع ذكرى باسمها: نعرض نمطها (المثير) ونقيس الاستجابة. ذكرى الأرشيف ترجع عاملة."""
    m = brain.memories.get(name)
    if m is None:
        raise KeyError(f"ما فيه ذكرى بهذا الاسم: {name}")
    strength = response(brain, m.pattern, ms=ms, rate_hz=rate_hz)
    brain.memories.recalled(m, brain.net.t)
    return strength
