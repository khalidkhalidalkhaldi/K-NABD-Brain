"""النوم: إعادة تشغيل ذكريات اليوم، ثم تثبيت الموسوم منها، ثم تقليم الضعيف.

1. إعادة التشغيل (replay): الذكريات العاملة والأساسية تُعرض بشدة أخف ومتداخلة (ذكرى، ثم ذكرى
   ثانية، ثم الأولى...) والمدخل الحسي الخارجي مطفأ والنشاط الخلفي أقل.
   الأساس: الحُصين يعيد تشغيل الذكريات في النوم العميق (مراجعة Nature Neuroscience 2019).
2. التثبيت: الوصلات اللي قويت منذ آخر نوم (موسومة، Frey & Morris 1997) والخارجة من خلايا
   الذكرى تُحمى. العاملة حماية متوسطة، والأساسية قوية. المحمي يتغير أبطأ ولا يدخل في
   منافسة التطبيع. (فكرة حماية الوصلات المهمة موجودة سابقاً: EWC 2017، Benna & Fusi 2016.)
3. التقليم: الوصلات الضعيفة جداً وغير المحمية تنشال (فرضية التوازن التشابكي، Tononi & Cirelli 2006).

كل ليلة تُسجَّل في سجل النوم.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .course import pattern_input, response
from .memory import CORE, WORKING
from .network import EXC


@dataclass(frozen=True)
class SleepParams:
    replay: bool = True
    consolidate: bool = True
    prune: bool = True
    cycles: int = 5               # كم مرة تُعاد كل ذكرى
    replay_ms: int = 50
    gap_ms: int = 100
    replay_rate_hz: float = 1000.0  # نصف شدة الدرس
    background_scale: float = 0.8   # نشاط خلفي أقل وقت النوم
    acetylcholine: float = 1.0      # سرعة التعلم وقت النوم (انظر الملاحظات: Hasselmo)
    protection_working: float = 0.5
    protection_core: float = 0.95
    tag_full_mv: float = 0.3        # وسم بهذا الحجم أو أكثر = حماية كاملة لطبقته
    prune_below_mv: float = 0.02
    # "memory" = نثبّت الوصلات الخارجة من خلايا نمط كل ذكرى (يحتاج سجل الذكريات)
    # "all_tagged" = نثبّت كل وصلة موسومة بغض النظر عن الذكرى (ما يحتاج يعرف وش تعلّم)
    consolidate_scope: str = "memory"
    # بدون إعادة تشغيل: كم ms نشاط هادئ قبل التثبيت. −1 = نفس مدة إعادة التشغيل (للمقارنات القديمة)
    quiet_ms: int = -1
    # إعادة التشغيل الانتقائية (المرحلة 4و): فحص سريع لكل ذكرى، وإعادة تشغيل اللي ضعفت فقط
    selective: bool = False
    probe_ms: int = 50
    probe_rate_hz: float = 2000.0
    risk_ratio: float = 0.8          # أقل من 80% من قوتها في أول ليلة = في خطر
    rescue_cycles: int = 3
    probe_region: str = "sensory_cortex"
    # النوم الموضعي بضغط التعلم (المرحلة 4ز): كل منطقة تنام بقدر ما تعلّمت.
    # الأساس: النوم العميق يزيد موضعياً في المنطقة اللي تعلّمت (Huber et al. 2004، Nature)،
    # وأجزاء من الدماغ «تنام» وحدها (Vyazovskiy et al. 2011، Nature)، وضغط النوم يتراكم مع اليقظة (Borbély 1982).
    local: bool = False
    quiet_ref_ms: float = 300.0      # مدة الهدوء لمنطقة ضغطها = pressure_ref
    pressure_ref: float = 1.0        # ضغط مرجعي (يُضبط على بذرة تطوير)
    min_pressure: float = 0.0        # تحته المنطقة ما تنام أبداً
    max_quiet_ms: int = 600


# النسخة الكفؤة (من المرحلة 4هـ): التفكيك أثبت أن إعادة التشغيل ما تفيد (المراحل 3 و 4 و 4ج)،
# فنشيلها ونشيل فترة النشاط الإضافية. الليلة = تثبيت موجّه + تقليم فقط، بدون نبضات زائدة.
EFFICIENT_SLEEP = SleepParams(replay=False, quiet_ms=0)

# الانتقائية (من المرحلة 4و): مثل الكفؤة، لكن تفحص كل ذكرى بسرعة وتعيد تشغيل اللي ضعفت فقط.
# الأساس: الدماغ يعيد الذكريات الأضعف أكثر وقت الراحة (Schapiro et al. 2018، Nature Communications).
# فكرة اختيار ما يُعاد سابقة في الذكاء الاصطناعي (MIR، Aljundi 2019). الجديد المحتمل: الفحص داخل
# دماغ نبضي بقوة استجابة الذكرى نفسها، ثم الإنقاذ + التثبيت الموجّه.
SELECTIVE_SLEEP = SleepParams(replay=False, quiet_ms=0, selective=True)

# النوم الخفيف (من المرحلة 4و): المرحلة 4هـ بيّنت أن شيل وقت النوم كلياً يرفع النشاط في الصور،
# فنرجّع فترة هادئة قصيرة ثابتة (300 ms، بدون إعادة تشغيل) لدور «التهدئة» المحتمل.
LIGHT_SLEEP = SleepParams(replay=False, quiet_ms=300)
LIGHT_SELECTIVE_SLEEP = SleepParams(replay=False, quiet_ms=300, selective=True)

# النوم الموضعي (المرحلة 4ز). المعايرة على بذرة التطوير 1: بدون تعلم الضغط حوالي 0.013،
# وبعد درس اصطناعي القشرة الحسية 0.31 والمناطق الأخرى 0.10 إلى 0.23. فالمرجع 0.3 = 300 ms
# للمنطقة اللي تعلمت درساً كاملاً، وتحت 0.05 المنطقة ما تنام.
LOCAL_SLEEP = SleepParams(replay=False, local=True, quiet_ref_ms=300.0, pressure_ref=0.3,
                          min_pressure=0.05, max_quiet_ms=600)


def _selective_check(brain, p):
    """يفحص كل ذكرى لها نمط (حتى الأرشيف)، ويعيد تشغيل اللي ضعفت. يرجع أسماء المنقذة."""
    candidates = [m for m in brain.memories.items if m.pattern]
    if not candidates:
        return []
    base = response(brain, [], region=p.probe_region, ms=p.probe_ms, rate_hz=0.0)
    rescued = []
    for m in candidates:
        strength = response(brain, m.pattern, region=p.probe_region, ms=p.probe_ms,
                            rate_hz=p.probe_rate_hz) - base
        m.last_strength = strength
        if m.reference is None:
            m.reference = strength
            continue
        if m.reference > 0 and strength < p.risk_ratio * m.reference:
            for _ in range(p.rescue_cycles):
                brain.run(p.replay_ms, pattern_input(brain, m.pattern, p.replay_rate_hz), learn=True)
                brain.run(p.gap_ms, learn=True)
            brain.memories.rescued(m, brain.net.t, strength)
            rescued.append(m.name)
    return rescued


def region_pressure(brain):
    """ضغط التعلم لكل منطقة: متوسط جزء الوزن اللي تعلمته خلاياها المنشّطة منذ آخر نوم."""
    return {r: float(brain.net.tag_load(brain.cells(r, EXC)).mean()) if brain.cells(r, EXC).size else 0.0
            for r in brain.regions}


def maybe_sleep(brain, params, threshold):
    """ضغط النوم: ينام فقط إذا تجاوز ضغط أعلى منطقة الحد (وإلا يكمل صاحي). يرجع سجل الليلة أو None."""
    if max(region_pressure(brain).values()) >= threshold:
        return sleep(brain, params)
    return None


def _local_sleep(brain, p, replayed, level_of):
    """كل منطقة تنام مدة تناسب ضغطها، والتثبيت لكل منطقة لحظة صحوها. يرجع (الضغط، المدد)."""
    pressure = region_pressure(brain)
    plan = [(brain.pattern_cells(m.pattern), level_of(m)) for m in replayed if m.pattern] if p.consolidate else []
    quiet = {}
    for region, value in pressure.items():
        ms = 0 if value < p.min_pressure else int(round(min(p.max_quiet_ms, p.quiet_ref_ms * value / p.pressure_ref)))
        quiet[region] = ms
        brain.put_to_sleep(region, ms, plan, p.background_scale, p.tag_full_mv)
    longest = max(quiet.values()) if quiet else 0
    if longest:
        brain.run(longest, learn=True)  # بدون أي مدخل: كل منطقة تصحى لما يخلص وقتها
    return pressure, quiet


def sleep(brain, params=None):
    p = params or SleepParams()
    net, mod = brain.net, brain.net.mod
    start, ops_start = net.t, brain.ops()
    if p.local:
        replayed = brain.memories.to_replay()
        level_of = lambda m: p.protection_core if (m.tier == CORE or m.importance >= 0.5) else p.protection_working
        wakes_before = len(brain.wake_log)
        pressure, quiet = _local_sleep(brain, p, replayed, level_of)
        pruned = net.prune(p.prune_below_mv) if p.prune else 0
        brain.memories.after_sleep(net.t)
        brain.nights += 1
        brain.energy_log["sleep_ops"] += brain.ops() - ops_start
        wakes = brain.wake_log[wakes_before:]
        entry = {"night": brain.nights, "start_step": start, "end_step": net.t, "local": True,
                 "replayed": [m.name for m in replayed], "rescued": [],
                 "pressure": pressure, "quiet_ms": quiet,
                 "protected_synapses": sum(w["protected_synapses"] for w in wakes),
                 "pruned_synapses": pruned, "params": asdict(p)}
        brain.sleep_log.append(entry)
        return entry
    replayed = brain.memories.to_replay()
    previous = (mod.acetylcholine, brain.background_hz)
    mod.acetylcholine = p.acetylcholine
    brain.background_hz *= p.background_scale
    duration = p.cycles * max(len(replayed), 1) * (p.replay_ms + p.gap_ms)
    try:
        if p.replay and replayed:
            for _ in range(p.cycles):
                for i in net.rng.permutation(len(replayed)):
                    m = replayed[i]
                    brain.run(p.replay_ms, pattern_input(brain, m.pattern, p.replay_rate_hz), learn=True)
                    brain.run(p.gap_ms, learn=True)
        else:
            quiet = duration if p.quiet_ms < 0 else p.quiet_ms
            if quiet:
                brain.run(quiet, learn=True)  # نشاط هادئ بدون إعادة تشغيل
        rescued = _selective_check(brain, p) if p.selective else []
    finally:
        mod.acetylcholine, brain.background_hz = previous
    if rescued:  # ذكرى أرشيف أُنقذت صارت عاملة، فتدخل التثبيت الليلة
        replayed = brain.memories.to_replay()

    protected = 0
    level_of = lambda m: p.protection_core if (m.tier == CORE or m.importance >= 0.5) else p.protection_working
    if p.consolidate and p.consolidate_scope == "all_tagged":
        if replayed:
            level = max(level_of(m) for m in replayed)
            protected += net.consolidate(np.flatnonzero(net.is_exc), level, p.tag_full_mv)
    elif p.consolidate:
        for m in replayed:
            protected += net.consolidate(brain.pattern_cells(m.pattern), level_of(m), p.tag_full_mv)
    pruned = net.prune(p.prune_below_mv) if p.prune else 0
    net.reset_tags()
    brain.memories.after_sleep(net.t)
    brain.nights += 1
    brain.energy_log["sleep_ops"] += brain.ops() - ops_start
    entry = {"night": brain.nights, "start_step": start, "end_step": net.t,
             "replayed": [m.name for m in replayed], "rescued": rescued, "protected_synapses": protected,
             "pruned_synapses": pruned, "params": asdict(p)}
    brain.sleep_log.append(entry)
    return entry
