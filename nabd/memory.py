"""سجل الذكريات بثلاث طبقات، وبدون حذف أبداً.

كل درس يترك ذكرى: اسمها، ونمطها (أي خلايا في المهاد نشطت)، ودرسها، ووقتها، وأهميتها،
والخلايا اللي ولدت لها. الطبقات:
- عاملة (working): جديدة، تُعاد في النوم وتُثبَّت جزئياً.
- أساسية (core): مهمة (المعلم حددها)، تُعاد كل ليلة وتُثبَّت بقوة.
- أرشيف (archive): ذكرى عاملة مرت عليها ليالٍ بدون استرجاع. ما تُعاد في النوم فتضعف
  تدريجياً مع التعلم الجديد، لكنها ما تنحذف: سجلها ونمطها باقيان، والاسترجاع يرجعها عاملة.
  الفكرة مستوحاة من Ryan et al. 2015: الذكرى «المنسية» قد تكون عطل استرجاع لا حذف.

هذا السجل مبسّط: في الدماغ الحقيقي الحُصين يعيد تنشيط القشرة مباشرة، وهنا السجل يحفظ
النمط الحسي ويعيد عرضه وقت النوم.
"""
from dataclasses import dataclass, field

WORKING, CORE, ARCHIVE = "working", "core", "archive"


@dataclass
class Memory:
    name: str
    pattern: list
    lesson: str
    born_step: int
    importance: float = 0.0
    tier: str = WORKING
    nights: int = 0                 # ليالي منذ آخر تعلم أو استرجاع
    last_recalled_step: int = -1
    cells: list = field(default_factory=list)   # خلايا ولدت لهذي الذكرى
    history: list = field(default_factory=list)  # (الخطوة، الحدث)
    reference: float = None         # قوة الذكرى في أول ليلة (للمقارنة في الفحص الانتقائي)
    last_strength: float = None


class MemoryStore:
    def __init__(self, archive_after_nights=2):
        self.items = []
        self.archive_after_nights = archive_after_nights

    def add(self, name, pattern, lesson, step, importance=0.0, cells=None):
        existing = self.get(name)
        if existing:  # إعادة الدرس = تعلم من جديد لنفس الذكرى
            existing.nights = 0
            existing.importance = max(existing.importance, importance)
            existing.cells += list(cells or [])
            if existing.tier == ARCHIVE:
                existing.tier = WORKING
            existing.history.append((step, "أعيد تعلمها"))
            return existing
        m = Memory(name, list(pattern), lesson, step, importance, cells=list(cells or []))
        m.history.append((step, "ولدت"))
        self.items.append(m)
        return m

    def get(self, name):
        return next((m for m in self.items if m.name == name), None)

    def by_tier(self, tier):
        return [m for m in self.items if m.tier == tier]

    def to_replay(self):
        return [m for m in self.items if m.tier in (WORKING, CORE)]

    def after_sleep(self, step):
        """قواعد الطبقات بعد كل ليلة. لا شي ينحذف."""
        for m in self.items:
            m.nights += 1
            if m.tier == WORKING and m.importance >= 0.5:
                m.tier = CORE
                m.history.append((step, "صارت أساسية"))
            elif m.tier == WORKING and m.nights >= self.archive_after_nights:
                m.tier = ARCHIVE
                m.history.append((step, "انتقلت للأرشيف"))

    def rescued(self, m, step, strength):
        """الفحص في النوم لقى الذكرى ضعفت فأُعيد تشغيلها. ذكرى الأرشيف ترجع عاملة.

        تُحسب كأنها تعلمت الليلة: after_sleep لنفس الليلة يرجع عدّادها صفراً، فما ترجع للأرشيف فوراً.
        """
        m.nights = -1
        if m.tier == ARCHIVE:
            m.tier = WORKING
        m.history.append((step, f"أُنقذت في النوم (قوتها {strength:.1f} من {m.reference:.1f})"))

    def recalled(self, m, step):
        m.nights = 0
        m.last_recalled_step = step
        if m.tier == ARCHIVE:
            m.tier = WORKING
            m.history.append((step, "استُرجعت من الأرشيف"))
        else:
            m.history.append((step, "استُرجعت"))

    def summary(self):
        return [{"name": m.name, "tier": m.tier, "lesson": m.lesson, "importance": m.importance,
                 "nights": m.nights, "cells": len(m.cells), "history": m.history} for m in self.items]
