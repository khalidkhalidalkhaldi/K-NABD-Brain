"""تقرير عرض بصفحة HTML (نسختان: إنجليزي + عربي) تفتح في المتصفح — العرض النظيف للجنة أو لأي أحد.

يشغّل الدماغ حيّاً (مع النوم وبدونه)، ويكتب صفحتين أنيقتين فيهما النتائج + رسم النشاط، ويفتح الإنجليزية.
التشغيل: python -m experiments.demo_report   (أو انقر run_demo.bat)
المخرجات: experiments/output/demo_report_en.html و demo_report_ar.html
"""
import sys
import webbrowser
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from nabd.brain import Brain, GrowthPolicy
from nabd.course import Lesson, recall, response, teach
from nabd.network import EXC
from nabd.sleep import sleep
from nabd.viz import raster_svg

A = list(range(0, 20))
B = list(range(40, 60))
D = list(range(60, 80))


def run(with_sleep):
    b = Brain(seed=1, growth=GrowthPolicy())
    b.run(1000)
    teach(b, Lesson("الدرس الأول", "نمط A", {"A": A}, repeats=20, important=True))
    a1 = response(b, A) - response(b, D)
    sleep(b) if with_sleep else b.run(1500)
    teach(b, Lesson("الدرس الثاني", "نمط B", {"B": B}, repeats=20, important=True))
    sleep(b) if with_sleep else b.run(1500)
    a_final = response(b, A) - response(b, D)
    kept = 100 * a_final / a1 if a1 > 0 else 0
    return b, kept


def page(lang, d, svg):
    if lang == "ar":
        t = dict(dir="rtl", lang="ar", other="English version ‹", otherfile="demo_report_en.html",
                 title="دماغ النبض الخالد — عرض حيّ",
                 sub="كل الأرقام محسوبة من الدماغ نفسه لحظة التشغيل (محاكاة بحثية تعليمية).",
                 q="السؤال: هل يتذكّر الدرس القديم بعد ما يتعلّم درساً جديداً؟",
                 cstate="الحالة", ckept="كم احتفظ بالدرس الأول", nosleep="بدون نوم", wsleep="مع النوم والتثبيت",
                 big=f"النوم رفع الاحتفاظ من <span class='bad'>{d['no']:.0f}%</span> إلى <span class='good'>{d['yes']:.0f}%</span> — جوهر الفكرة: الدماغ لا ينسى لأنه ينام فيثبّت.",
                 glass="الدماغ يجاوب عن نفسه (الصندوق الزجاجي)",
                 cell=f"الخلية رقم <b>{d['cid']}</b> في منطقة «{d['reg_ar']}». سبب وجودها: {d['why']}",
                 rec=f"استرجاع ذكرى «الدرس الأول» بالاسم ← قوة الاستجابة: <b>{d['str']:.1f}</b>",
                 act="نشاط الدماغ الحيّ (ثانية واحدة)")
    else:
        t = dict(dir="ltr", lang="en", other="› النسخة العربية", otherfile="demo_report_ar.html",
                 title="K-NABD Brain — Live Demo",
                 sub="Every number is computed by the brain itself at runtime (educational research simulation).",
                 q="Question: does it still remember the old lesson after learning a new one?",
                 cstate="Condition", ckept="Kept of first lesson", nosleep="Without sleep", wsleep="With sleep + consolidation",
                 big=f"Sleep raised retention from <span class='bad'>{d['no']:.0f}%</span> to <span class='good'>{d['yes']:.0f}%</span> — the core idea: the brain doesn't forget because it sleeps and consolidates.",
                 glass="The brain explains itself (glass box)",
                 cell=f"Cell <b>#{d['cid']}</b> in region '{d['reg_en']}', created during learning to add capacity.",
                 rec=f"Recall the memory 'Lesson 1' by name → response strength: <b>{d['str']:.1f}</b>",
                 act="Live brain activity (1 second)")
    return f"""<!doctype html>
<html lang="{t['lang']}" dir="{t['dir']}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{t['title']}</title>
<style>
  body {{ font-family:'Segoe UI',Tahoma,Arial,sans-serif; background:#0f1115; color:#e8e8e8;
         max-width:860px; margin:0 auto; padding:24px; line-height:1.9; }}
  a {{ color:#8ab4f8; }} h1 {{ color:#8ab4f8; }} h2 {{ color:#8ab4f8; font-size:1.2em; margin:0 0 8px; }}
  .card {{ background:#1a1d24; border:1px solid #2a2f3a; border-radius:14px; padding:20px; margin:18px 0; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; }}
  td,th {{ padding:10px; border-bottom:1px solid #2a2f3a; text-align:{'right' if lang=='ar' else 'left'}; }}
  .good {{ color:#6ee7a0; font-weight:bold; }} .bad {{ color:#ff8a8a; font-weight:bold; }}
  .big {{ font-size:1.4em; margin-top:12px; }} .muted {{ color:#9aa3b2; font-size:.9em; }}
  svg {{ max-width:100%; height:auto; background:#fff; border-radius:8px; }}
</style></head><body>
  <p class="muted"><a href="{t['otherfile']}">{t['other']}</a></p>
  <h1>🧠 {t['title']}</h1>
  <p class="muted">{t['sub']}</p>
  <div class="card">
    <h2>{t['q']}</h2>
    <table><tr><th>{t['cstate']}</th><th>{t['ckept']}</th></tr>
      <tr><td>{t['nosleep']}</td><td class="bad">{d['no']:.0f}%</td></tr>
      <tr><td>{t['wsleep']}</td><td class="good">{d['yes']:.0f}%</td></tr></table>
    <div class="big">{t['big']}</div>
  </div>
  <div class="card"><h2>{t['glass']}</h2><p>{t['cell']}</p><p>{t['rec']}</p></div>
  <div class="card"><h2>{t['act']}</h2>{svg}</div>
</body></html>"""


def main():
    print("Running the brain... (~1 min)", flush=True)
    _, kept_no = run(with_sleep=False)
    brain, kept_yes = run(with_sleep=True)

    grown = [i for i in range(brain.net.n) if brain.net.grown_mask([i])[0]]
    cell = brain.describe(grown[0]) if grown else brain.describe(int(brain.cells("sensory_cortex", EXC)[0]))
    strength = recall(brain, "الدرس الأول:A")

    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    t, ids = brain.run(1000)
    svg_path = out / "live_demo_raster.svg"
    bands = [(brain.regions[r].title, int(brain.cells(r)[0]), int(brain.cells(r)[0]) + 100) for r in brain.regions]
    raster_svg(t - t.min() if t.size else t, ids, brain.net.is_exc, 1000, str(svg_path),
               title="Live brain activity (1 second)", bands=bands)
    svg = svg_path.read_text(encoding="utf-8")
    if svg.lstrip().startswith("<?xml"):
        svg = svg[svg.index("?>") + 2:]

    d = {"no": kept_no, "yes": kept_yes, "cid": cell["id"],
         "reg_ar": cell.get("region_title", ""), "reg_en": cell.get("region", ""),
         "why": cell.get("reason") or cell.get("region_role") or "", "str": strength}

    paths = {}
    for lang in ("en", "ar"):
        p = out / f"demo_report_{lang}.html"
        p.write_text(page(lang, d, svg), encoding="utf-8")
        paths[lang] = p
        print("تم:", p, flush=True)
    try:
        webbrowser.open(paths["en"].resolve().as_uri())   # الإنجليزية الأساسية
    except Exception:
        pass


if __name__ == "__main__":
    main()
