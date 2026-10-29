"""المرحلة 2: دماغ من سبع مناطق، كل منطقة لها وظيفة، والمناطق متصلة بمسارات حقيقية مبسّطة.

كل منطقة فيها خلايا منشّطة ومثبّطة (80/20 افتراضياً). المسارات بين المناطق تخرج من نوع
خلايا محدد (منشّطة غالباً، ومثبّطة من العقد القاعدية للمهاد كما في الدماغ الحقيقي).
الخلايا الجديدة (grow) تتصل بنفس قواعد منطقتها، ولها شهادة ميلاد بالدرس والسبب.

التعلم: STDP الثلاثية (Pfister & Gerstner 2006) + تطبيع تشابكي كل 100 ms (Diehl & Cook 2015
استخدموا نفس الجمع). جربنا البدائل ووثقناها في docs/PHASE2_NOTES.md:
- الثنائية: الدرس يضعف مساره بدل ما يقويه.
- الثلاثية بلا ضبط: تنفجر. مع عتبة منزلقة سريعة (1 ث): تمنع التعلم. بطيئة (60 ث): تنفجر.
"""
from dataclasses import dataclass

import numpy as np

from .memory import MemoryStore
from .network import EXC, INH, NO_STDP, SpikingNetwork
from .sparse import SparseNetwork
from .stdp import TRIPLET_VISUAL_CORTEX


@dataclass(frozen=True)
class Region:
    name: str
    title: str
    role: str
    note: str = ""


REGIONS = (
    Region("thalamus", "المهاد", "يمرر المعلومات الحسية إلى القشرة وإلى اللوزة",
           "في الحقيقة أنوية كثيرة متخصصة، هنا كتلة واحدة"),
    Region("sensory_cortex", "القشرة الحسية", "تحلل المدخل الحسي إلى خصائص (حواف، أشكال، ملمس)"),
    Region("hippocampus", "الحُصين", "يكوّن ذكريات الأحداث الجديدة ويعيد تشغيلها أثناء النوم",
           "يتصل بالقشرة عبر القشرة الشمية الداخلية، هنا اتصال مباشر"),
    Region("amygdala", "اللوزة", "تعطي الأحداث وزناً عاطفياً، خصوصاً الخوف والأهمية"),
    Region("prefrontal", "الفص الجبهي", "الذاكرة العاملة والتخطيط وكبح الاندفاع"),
    Region("basal_ganglia", "العقد القاعدية", "اختيار الفعل والتعلم بالمكافأة (الدوبامين)",
           "أغلب خلاياها الحقيقية مثبّطة، هنا 80/20 تبسيطاً، ومخرجها للمهاد مثبّط كالحقيقة"),
    Region("cerebellum", "المخيخ", "تنسيق الحركة والتعلم من الخطأ",
           "يصل للقشرة عبر الجسر والمهاد، هنا تبسيط"),
)

# (المصدر، الهدف، الاحتمال، نوع خلايا المصدر، تعلم بالدوبامين، [وزن mV اختياري])
PROJECTIONS = (
    ("thalamus", "sensory_cortex", 0.20, EXC, False, 0.8),  # أقوى مسار: المهاد يحرك القشرة فعلاً
    ("sensory_cortex", "thalamus", 0.05, EXC, False),       # تغذية راجعة قشرية-مهادية
    ("thalamus", "amygdala", 0.05, EXC, False),             # «الطريق المنخفض» (LeDoux)
    ("sensory_cortex", "amygdala", 0.05, EXC, False),       # «الطريق العالي»
    ("sensory_cortex", "hippocampus", 0.05, EXC, False),
    ("amygdala", "hippocampus", 0.05, EXC, False),
    ("hippocampus", "amygdala", 0.05, EXC, False),
    ("hippocampus", "prefrontal", 0.05, EXC, False),
    ("amygdala", "prefrontal", 0.05, EXC, False),
    ("sensory_cortex", "basal_ganglia", 0.05, EXC, True),   # قشري-مخطّطي: يتعلم بالدوبامين
    ("prefrontal", "basal_ganglia", 0.05, EXC, True),
    ("basal_ganglia", "thalamus", 0.10, INH, False),        # مخرج العقد القاعدية مثبّط
    ("sensory_cortex", "cerebellum", 0.05, EXC, False),
    ("prefrontal", "cerebellum", 0.05, EXC, False),
    ("cerebellum", "thalamus", 0.05, EXC, False),
)


@dataclass(frozen=True)
class GrowthPolicy:
    """النمو المقيّد (المرحلة 3): الدماغ يولد خلايا جديدة لدرس جديد فقط إذا كانت سعة المنطقة
    ملتزمة بذكريات محمية. الخلايا الجديدة حرة التعلم، والوصلات المحمية القديمة ما تتأثر بها
    (التطبيع يرفع هدف الخلية القديمة بقدر الوصلة الجديدة)، فالنمو ما يمسح القديم.
    تصميمنا. (Akers 2014: الخلايا الجديدة في الحُصين قد تسبب النسيان، فلذلك النمو مقيّد.)
    """
    region: str = "sensory_cortex"
    max_committed: float = 0.3   # متوسط نسبة الوزن المحمي فوقه = المنطقة ممتلئة (من التجربة الأولية)
    n_exc: int = 16              # 20% من حجم المنطقة
    n_inh: int = 4


class Brain:
    def __init__(self, size=100, exc_fraction=0.8, p_local=0.1, w_exc=0.5, w_inh=2.0,
                 background_hz=800.0, background_mv=0.8, regions=REGIONS, projections=PROJECTIONS,
                 stdp=TRIPLET_VISUAL_CORTEX, normalize_every_ms=100, growth=None,
                 archive_after_nights=2, sizes=None, ewc_lambda=0.0, engine="dense", scale=1,
                 dtype=np.float64, lesson_rest="learn", seed=0):
        # engine: "dense" = المحرك الأصلي (جداول كاملة)، "sparse" = يحفظ الوصلات الموجودة فقط (للتكبير)
        # scale: يضرب أحجام المناطق، ويقسم احتمالات الاتصال، فعدد مدخلات كل خلية يبقى ثابتاً
        # lesson_rest: الراحة بين أمثلة الدرس. "learn" = تعلّم كامل (الافتراضي، كل النتائج السابقة)،
        #   "no_stdp" = كالمعتاد بلا تغيير STDP للأوزان (المرحلة 15؛ المرحلة 14 وجدتها الأفضل على الأنماط)
        if lesson_rest not in ("learn", NO_STDP):
            raise ValueError(f"lesson_rest غير معروف: {lesson_rest!r}")
        if lesson_rest != "learn" and engine == "sparse":
            raise ValueError("الراحة بلا STDP غير مدعومة في المحرك المتفرق")
        self.lesson_rest = lesson_rest
        if engine == "sparse":
            if ewc_lambda:
                raise ValueError("خط مقارنة EWC غير مدعوم في المحرك المتفرق")
            self.net = SparseNetwork(stdp=stdp, seed=seed, normalize_every_ms=normalize_every_ms, dtype=dtype)
        else:
            self.net = SpikingNetwork(n_exc=0, n_inh=0, stdp=stdp, seed=seed,
                                      normalize_every_ms=normalize_every_ms)
            self.net.ewc_lambda = ewc_lambda  # خط مقارنة فقط (المرحلة 4ب)
        self.engine, self.scale = engine, int(scale)
        self._region_ids = {}
        self.regions = {r.name: r for r in regions}
        self.projections = projections
        self.p_local, self.w_exc, self.w_inh = p_local, w_exc, w_inh
        self.background_hz, self.background_mv = background_hz, background_mv
        self.growth = growth
        self.memories = MemoryStore(archive_after_nights)
        self.nights = 0
        self.lesson_log, self.sleep_log, self.growth_log = [], [], []
        # طاقة الطريقة نفسها: عمليات تشابكية + نبضات واردة، وقت الدروس ووقت النوم فقط
        self.energy_log = {"lesson_ops": 0, "sleep_ops": 0}
        # النوم الموضعي (المرحلة 4ز): المناطق النايمة الحين، وسجل الصحو
        self.sleeping, self.wake_log = {}, []
        sizes = sizes or {}  # حجم مختلف لمنطقة معينة، مثل {"thalamus": 250}
        for r in regions:
            n = sizes.get(r.name, size) * self.scale
            n_exc = int(round(n * exc_fraction))
            self._add(r.name, n_exc, n - n_exc, origin="initial", reason="البنية الأولية")

    def _add(self, region, n_exc, n_inh, **certificate):
        if region not in self.regions:
            raise KeyError(f"منطقة غير معروفة: {region}")
        net = self.net
        new = net.add_cells(n_exc, n_inh, region, **certificate)
        self._region_ids[region] = np.concatenate([self._region_ids.get(region, np.array([], dtype=int)), new])
        local = self.cells(region)
        old = np.setdiff1d(local, new)
        p_local = self.p_local / self.scale
        net.connect(local, new, p_local, self.w_exc, self.w_inh)
        net.connect(new, old, p_local, self.w_exc, self.w_inh)
        new_kind = {EXC: new[net.is_exc[new]], INH: new[~net.is_exc[new]]}
        for src, dst, p, kind, reward, *weight in self.projections:
            w = weight[0] if weight else self.w_exc
            p = p / self.scale
            if dst == region:
                net.connect(self.cells(src, kind), new, p, w, self.w_inh, reward)
            if src == region:
                net.connect(new_kind[kind], self.cells(dst), p, w, self.w_inh, reward)
        return new

    def grow(self, region, n_exc, n_inh=0, lesson=None, reason="", purpose=""):
        """يولّد خلايا جديدة في منطقة، بشهادة ميلاد."""
        return self._add(region, n_exc, n_inh, origin="growth", lesson=lesson,
                         reason=reason, purpose=purpose)

    def rest_learn(self):
        """وضع التعلّم لراحة بين أمثلة الدرس: True (تعلّم كامل) أو NO_STDP، حسب lesson_rest."""
        return True if self.lesson_rest == "learn" else NO_STDP

    def ops(self):
        """إجمالي العمليات حتى الآن: تشابكية داخلية + واردة من الخارج (مؤشر الطاقة)."""
        return self.net.sop_count + self.net.input_events

    def committed_share(self, region):
        """متوسط نسبة الوزن المحمي في خلايا المنطقة المنشّطة (0 = فاضية، 1 = ممتلئة)."""
        return float(self.net.protected_share(self.cells(region, EXC)).mean())

    def maybe_grow(self, lesson):
        """يطبق سياسة النمو قبل الدرس. يرجع أرقام الخلايا الجديدة (فاضية لو ما نما)."""
        g = self.growth
        if g is None:
            return np.array([], dtype=int)
        share = self.committed_share(g.region)
        if share <= g.max_committed:
            return np.array([], dtype=int)
        new = self.grow(g.region, g.n_exc * self.scale, g.n_inh * self.scale, lesson=lesson,
                        reason=f"السعة: {share:.0%} من وزن المنطقة محمي بذكريات سابقة (الحد {g.max_committed:.0%})",
                        purpose=f"تعلّم درس «{lesson}» بخلايا حرة بدون المساس بالمحمي")
        self.growth_log.append({"step": self.net.t, "lesson": lesson, "region": g.region,
                                "committed_share": round(share, 4), "cells": new.tolist()})
        return new

    def cells(self, region, kind=None):
        idx = self._region_ids.get(region, np.array([], dtype=int))
        if kind is None or idx.size == 0:
            return idx
        return idx[self.net.is_exc[idx] == (kind == EXC)]

    def pattern_cells(self, pattern, region="thalamus"):
        """أرقام الخلايا لنمط مكتوب بفهارس الدماغ الأصلي (0 إلى 79). مع التكبير كل فهرس = scale خلية."""
        base = self.cells(region, EXC)
        idx = np.asarray(list(pattern), dtype=int)
        if self.scale == 1:
            return base[idx]
        return base[(idx[:, None] * self.scale + np.arange(self.scale)).ravel()]

    def run(self, steps, extra_hz=None, learn=True):
        """كل خلية تاخذ مدخلاً خلفياً (نشاط الدماغ العادي) + مدخلاً إضافياً اختيارياً (مثير).

        النوم الموضعي: المنطقة النايمة نشاطها الخلفي أهدى. **أي مدخل خارجي يصحّي كل المناطق فوراً**
        (مثل صوت عالٍ يوقظ النائم)، فما فيه منطقة نايمة وقت الاستخدام.
        """
        if self.sleeping and extra_hz is not None and np.any(extra_hz > 0):
            for region in list(self.sleeping):
                self._wake(region, "صحت بسبب مدخل خارجي")
        if not self.sleeping:
            rates = np.full(self.net.n, self.background_hz)
            if extra_hz is not None:
                rates = rates + extra_hz
            return self.net.run(steps, rates, self.background_mv, learn=learn)
        times, ids, left = [], [], steps
        while left > 0:
            chunk = left if not self.sleeping else min(left, min(s["remaining"] for s in self.sleeping.values()))
            rates = np.full(self.net.n, self.background_hz)
            for region, state in self.sleeping.items():
                rates[self.cells(region)] *= state["background_scale"]
            t, i = self.net.run(chunk, rates, self.background_mv, learn=learn)
            times.append(t)
            ids.append(i)
            left -= chunk
            for region in list(self.sleeping):
                self.sleeping[region]["remaining"] -= chunk
                if self.sleeping[region]["remaining"] <= 0:
                    self._wake(region, "انتهى نومها")
        return np.concatenate(times), np.concatenate(ids)

    def put_to_sleep(self, region, quiet_ms, consolidation, background_scale, tag_full_mv):
        """تنويم منطقة لمدة quiet_ms. التثبيت يصير لحظة صحوها (طبيعي أو بمدخل)."""
        state = {"remaining": quiet_ms, "slept_from": self.net.t, "consolidation": consolidation,
                 "background_scale": background_scale, "tag_full_mv": tag_full_mv}
        if quiet_ms <= 0:
            self.sleeping[region] = state
            self._wake(region, "ما احتاجت نوم")
        else:
            self.sleeping[region] = state

    def _wake(self, region, reason):
        state = self.sleeping.pop(region)
        post = self.cells(region)
        protected = sum(self.net.consolidate(pre, level, state["tag_full_mv"], post=post)
                        for pre, level in state["consolidation"])
        self.net.reset_tags(post=post)
        self.wake_log.append({"region": region, "step": self.net.t, "reason": reason,
                              "slept_ms": self.net.t - state["slept_from"], "protected_synapses": protected})

    def region_rates(self, times, ids, ms):
        """معدل نبض الخلايا المنشّطة في كل منطقة (Hz)."""
        seconds = ms * self.net.lif.dt / 1000.0
        out = {}
        for name in self.regions:
            exc = self.cells(name, EXC)
            out[name] = round(float(np.isin(ids, exc).sum() / (exc.size * seconds)), 3) if exc.size else 0.0
        return out

    def describe(self, i):
        """الخلية تجاوب: من أنا، وش منطقتي، وش وظيفتها، ومتى ولدت وليش."""
        info = self.net.describe(i)
        r = self.regions[info["region"]]
        info.update(region_title=r.title, region_role=r.role)
        return info

    def explain_region(self, name):
        r = self.regions[name]
        idx = self.cells(name)
        grown = int(self.net.grown_mask(idx).sum())
        return {"name": name, "title": r.title, "role": r.role, "note": r.note,
                "exc": int(self.net.is_exc[idx].sum()), "inh": int((~self.net.is_exc[idx]).sum()),
                "grown": grown,
                "inputs_from": sorted({s for s, d, *_ in self.projections if d == name}),
                "outputs_to": sorted({d for s, d, *_ in self.projections if s == name})}
