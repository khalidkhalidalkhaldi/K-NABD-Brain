"""عرض حيّ للدماغ: يتعلّم نمطين بالتتابع، ونقارن ماذا يتذكّر بدون نوم ومع النوم، ونسأل خلية عن نفسها.

عرض تعليمي بسيط (ليس تجربة بحثية). كل الأرقام من الدماغ نفسه لحظة التشغيل.
التشغيل:  python -m experiments.live_demo
"""
import sys

import numpy as np

try:  # كونسول ويندوز قد يكون cp1256؛ نخلي الإخراج UTF-8 عشان العربية ما توقف العرض
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from nabd.brain import Brain, GrowthPolicy
from nabd.course import Lesson, recall, response, teach
from nabd.network import EXC
from nabd.sleep import sleep
from nabd.viz import raster_svg

A = list(range(0, 20))   # «الدرس الأول» = نمط على أول 20 خلية مهاد
B = list(range(40, 60))  # «الدرس الثاني» = نمط مختلف
D = list(range(60, 80))  # نمط لم يُدرَّس (للمقارنة)


def line(c="-"):
    print(c * 58)


def show(brain, title):
    a = response(brain, A) - response(brain, D)
    b = response(brain, B) - response(brain, D)
    print(f"  {title}")
    print(f"    قوة تذكّر الدرس الأول (A): {a:5.1f}")
    print(f"    قوة تذكّر الدرس الثاني (B): {b:5.1f}")
    return a, b


def run(with_sleep):
    label = "مع النوم" if with_sleep else "بدون نوم"
    line("=")
    print(f"الحالة: {label}")
    line("=")
    b = Brain(seed=1, growth=GrowthPolicy())
    b.run(1000)

    print("\n[1] نعلّمه الدرس الأول (A)...")
    teach(b, Lesson("الدرس الأول", "نمط A", {"A": A}, repeats=20, important=True))
    a1, _ = show(b, "بعد الدرس الأول:")
    if with_sleep:
        print("\n[2] ينام ويثبّت...")
        night = sleep(b)
        print(f"    (ثبّت {night['protected_synapses']} وصلة، وقلّم {night['pruned_synapses']})")
    else:
        print("\n[2] (لا نوم) — يكمل مستيقظاً...")
        b.run(1500)

    print("\n[3] نعلّمه الدرس الثاني (B) — هل ينسى الأول؟")
    teach(b, Lesson("الدرس الثاني", "نمط B", {"B": B}, repeats=20, important=True))
    if with_sleep:
        sleep(b)
    else:
        b.run(1500)

    print()
    a_final, b_final = show(b, "النتيجة النهائية بعد تعلّم الدرسين:")
    kept = 100 * a_final / a1 if a1 > 0 else 0
    print(f"\n  >> احتفظ بـ {kept:.0f}% من الدرس الأول.")
    return b, kept


def main():
    print("\n" + "#" * 58)
    print("#  عرض حيّ: دماغ النبض الخالد — هل يتعلّم دون أن ينسى؟")
    print("#" * 58)

    _, kept_no = run(with_sleep=False)
    brain, kept_yes = run(with_sleep=True)

    line("=")
    print("الخلاصة:")
    print(f"  بدون نوم: احتفظ بـ {kept_no:.0f}% من الدرس الأول")
    print(f"  مع النوم: احتفظ بـ {kept_yes:.0f}% من الدرس الأول")
    line("=")

    # خلية تشرح نفسها
    print("\nنسأل خلية وُلدت أثناء التعلّم عن نفسها:")
    grown = [c["id"] for c in brain.net.cells] if brain.engine == "dense" else []
    grown = [i for i in range(brain.net.n) if brain.net.grown_mask([i])[0]]
    if grown:
        info = brain.describe(grown[0])
        print(f"  الخلية رقم {info['id']} في منطقة «{info['region_title']}»")
        print(f"  وُلدت من: {info.get('lesson')}")
        print(f"  السبب: {info.get('reason')}")
    else:
        info = brain.describe(int(brain.cells('sensory_cortex', EXC)[0]))
        print(f"  الخلية رقم {info['id']} في «{info['region_title']}»: {info['region_role']}")

    # استرجاع ذكرى بالاسم
    print("\nنطلب منه يسترجع الدرس الأول بالاسم:")
    strength = recall(brain, "الدرس الأول:A")
    print(f"  استجابة الدماغ لذكرى «الدرس الأول»: {strength:.1f}")

    # رسم النشاط
    t, ids = brain.run(1000)
    bands = [(brain.regions[r].title, int(brain.cells(r)[0]), int(brain.cells(r)[0]) + 100) for r in brain.regions]
    out = "experiments/output/live_demo_raster.svg"
    raster_svg(t - t.min() if t.size else t, ids, brain.net.is_exc, 1000, out,
               title="نشاط الدماغ الحيّ — ثانية واحدة", bands=bands)
    print(f"\nرسم النشاط الحيّ حُفظ في: {out}")


if __name__ == "__main__":
    main()
