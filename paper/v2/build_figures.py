"""يبني رسوم الورقة (SVG) مباشرة من ملفات النتائج المحفوظة — لا رقم يُكتب يدوياً.

التشغيل: python paper/v2/build_figures.py   ← يكتب fig1_accuracy.svg و fig2_paired.svg بجانب هذا الملف
"""
import json
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments" / "output").is_dir())
OUT = ROOT / "experiments" / "output"
HERE = Path(__file__).resolve().parent


def rows(name):
    return [json.loads(l) for l in (OUT / name).read_text(encoding="utf-8").splitlines()]


def by_method(rs, key="method", relabel=None):
    by = {}
    for r in rs:
        m = relabel(r) if relabel else r[key]
        by.setdefault(m, {})[r["seed"]] = r
    return by


def label18(r):
    return {"ours": "ours", "ewc": "ewc"}.get(r["method"], f"replay{r['param']}")


P18 = by_method(rows("phase18_fairness.jsonl"), relabel=label18)
P19 = by_method(rows("phase19_order.jsonl"))
P20 = by_method(rows("phase20_fashion.jsonl"))

COLORS = {"Ours (label-free)": "#5b8fd6", "Ours": "#1f4e9c", "EWC (tuned)": "#c9792a",
          "No sleep": "#9a9a9a", "Replay-60": "#7d7d7d", "Replay-400 (all data)": "#4f4f4f"}


def stat(d):
    v = np.array([x["acc_all_final"] for x in d.values()]) * 100
    return v.mean(), v.std(ddof=1)


def fig1():
    groups = [
        ("MNIST, fixed order\n(seeds 241–250)", [("Ours", P18["ours"]), ("EWC (tuned)", P18["ewc"]),
                                                 ("Replay-60", P18["replay60"]), ("Replay-400 (all data)", P18["replay400"])],
         np.mean([r["pixel_acc_all"] for r in rows("phase18_fairness.jsonl")]) * 100),
        ("MNIST, random orders\n(seeds 251–260)", [("Ours", P19["ours"]), ("Ours (label-free)", P19["ours_activity"]),
                                                   ("EWC (tuned)", P19["ewc"]), ("Replay-60", P19["replay60"])], None),
        ("Fashion-MNIST\n(seeds 261–270)", [("Ours", P20["ours"]), ("Ours (label-free)", P20["label_free"]),
                                            ("EWC (tuned)", P20["ewc"]), ("No sleep", P20["no_sleep"]),
                                            ("Replay-60", P20["replay60"])],
         np.mean([r["pixel_acc_all"] for r in rows("phase20_fashion.jsonl")]) * 100),
    ]
    W, H, left, bottom, top = 720, 360, 56, 70, 20
    plot_h = H - bottom - top
    y = lambda v: top + plot_h * (1 - v / 80.0)
    bw, gap_g = 26, 46
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Times New Roman, serif" font-size="12">']
    for t in range(0, 81, 20):
        s.append(f'<line x1="{left}" x2="{W-10}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="#e2e2e2"/>')
        s.append(f'<text x="{left-6}" y="{y(t)+4:.1f}" text-anchor="end">{t}</text>')
    s.append(f'<text x="14" y="{top+plot_h/2}" transform="rotate(-90 14 {top+plot_h/2})" text-anchor="middle">10-class accuracy (%)</text>')
    x = left + 18
    for title, bars, pixel in groups:
        x0 = x
        for name, d in bars:
            m, sd = stat(d)
            s.append(f'<rect x="{x}" y="{y(m):.1f}" width="{bw}" height="{y(0)-y(m):.1f}" fill="{COLORS[name]}"/>')
            s.append(f'<line x1="{x+bw/2}" x2="{x+bw/2}" y1="{y(m-sd):.1f}" y2="{y(m+sd):.1f}" stroke="#000"/>')
            s.append(f'<text x="{x+bw/2}" y="{y(m+sd)-4:.1f}" text-anchor="middle" font-size="10">{m:.1f}</text>')
            x += bw + 4
        if pixel is not None:
            s.append(f'<line x1="{x0-4}" x2="{x}" y1="{y(pixel):.1f}" y2="{y(pixel):.1f}" stroke="#b22" stroke-dasharray="4 3"/>')
            s.append(f'<text x="{x}" y="{y(pixel)-4:.1f}" text-anchor="end" font-size="10" fill="#b22">raw-pixel NCM {pixel:.1f}</text>')
        for i, line in enumerate(title.split("\n")):
            s.append(f'<text x="{(x0+x-4)/2}" y="{H-bottom+18+14*i}" text-anchor="middle">{line}</text>')
        x += gap_g
    lx = left
    for i, (name, c) in enumerate(COLORS.items()):
        s.append(f'<rect x="{lx}" y="{H-14}" width="10" height="10" fill="{c}"/><text x="{lx+14}" y="{H-5}" font-size="11">{name}</text>')
        lx += 14 + 7 * len(name) + 18
    s.append("</svg>")
    (HERE / "fig1_accuracy.svg").write_text("\n".join(s), encoding="utf-8")


def fig2():
    sets = [("MNIST (seeds 241–250)", P18["ours"], P18["ewc"]), ("MNIST random orders (251–260)", P19["ours"], P19["ewc"]),
            ("Fashion-MNIST (261–270)", P20["ours"], P20["ewc"])]
    W, H, left, top = 720, 200, 230, 20
    x = lambda v: left + (v + 10) / 40 * (W - left - 20)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Times New Roman, serif" font-size="12">']
    for t in range(-10, 31, 10):
        s.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{H-40}" stroke="{"#000" if t == 0 else "#e2e2e2"}"/>')
        s.append(f'<text x="{x(t):.1f}" y="{H-24}" text-anchor="middle">{t:+d}</text>')
    s.append(f'<text x="{(left+W)/2}" y="{H-6}" text-anchor="middle">Paired difference, ours − tuned EWC (accuracy points, one dot per seed)</text>')
    for i, (name, a, b) in enumerate(sets):
        yy = top + 22 + i * 44
        seeds = sorted(set(a) & set(b))
        d = np.array([a[k]["acc_all_final"] - b[k]["acc_all_final"] for k in seeds]) * 100
        s.append(f'<text x="{left-10}" y="{yy+4}" text-anchor="end">{name}</text>')
        for v in d:
            s.append(f'<circle cx="{x(v):.1f}" cy="{yy}" r="4" fill="{"#1f4e9c" if v > 0 else "#b22"}" fill-opacity="0.75"/>')
        s.append(f'<line x1="{x(d.mean()):.1f}" x2="{x(d.mean()):.1f}" y1="{yy-10}" y2="{yy+10}" stroke="#000" stroke-width="2"/>')
        s.append(f'<text x="{x(d.mean())+6:.1f}" y="{yy-8}" font-size="10">mean {d.mean():+.1f} ({(d > 0).sum()}/{len(d)} &gt; 0)</text>')
    s.append("</svg>")
    (HERE / "fig2_paired.svg").write_text("\n".join(s), encoding="utf-8")


def fig3():
    """فروق مزدوجة في شبكة Diehl–Cook (بذور التأكيد 401–420): طريقتنا − كل ذراع، نقطة لكل بذرة."""
    rs = []
    for p in sorted(OUT.glob("strong_p3_dc_confirm_shard*.jsonl")):
        rs += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    seeds = set(range(401, 421))
    by = {}
    for r in rs:
        if r["seed"] in seeds:
            by.setdefault((r["dataset"], r["method"]), {})[r["seed"]] = r
    arms = [("dc_seq", "sequential (400)"), ("dc_grow", "growth only"), ("dc_replay", "replay, 200 images")]
    sets = []
    for ds, dname in (("mnist", "MNIST"), ("fashion", "Fashion-MNIST")):
        for m, mname in arms:
            a, b = by.get((ds, "dc_ours"), {}), by.get((ds, m), {})
            if len(set(a) & set(b)) < 20:
                print(f"fig3: ناقص {ds}/{m} ({len(set(a) & set(b))}/20) — لم يُرسم")
                return False
            sets.append((f"{dname}: ours − {mname}", a, b))
    diffs = [np.array([a[k]["acc_all_final"] - b[k]["acc_all_final"] for k in sorted(set(a) & set(b))]) * 100
             for _, a, b in sets]
    lo = 5 * np.floor(min(d.min() for d in diffs) / 5) - 5
    hi = 5 * np.ceil(max(d.max() for d in diffs) / 5) + 5
    lo, hi = min(lo, -5), max(hi, 5)
    W, top, row = 720, 20, 40
    H = top + row * len(sets) + 50
    left = 250
    x = lambda v: left + (v - lo) / (hi - lo) * (W - left - 20)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Times New Roman, serif" font-size="12">']
    step = 5 if hi - lo <= 40 else 10
    for t in np.arange(step * np.ceil(lo / step), hi + 1e-9, step):
        t = int(t)
        s.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{H-40}" stroke="{"#000" if t == 0 else "#e2e2e2"}"/>')
        s.append(f'<text x="{x(t):.1f}" y="{H-24}" text-anchor="middle">{t:+d}</text>')
    s.append(f'<text x="{(left+W)/2}" y="{H-6}" text-anchor="middle">Paired difference in 10-class accuracy (points, one dot per seed, seeds 401–420)</text>')
    for i, ((name, _, _), d) in enumerate(zip(sets, diffs)):
        yy = top + 20 + i * row
        s.append(f'<text x="{left-10}" y="{yy+4}" text-anchor="end">{name}</text>')
        for v in d:
            s.append(f'<circle cx="{x(v):.1f}" cy="{yy}" r="4" fill="{"#1f4e9c" if v > 0 else "#b22"}" fill-opacity="0.75"/>')
        s.append(f'<line x1="{x(d.mean()):.1f}" x2="{x(d.mean()):.1f}" y1="{yy-10}" y2="{yy+10}" stroke="#000" stroke-width="2"/>')
        s.append(f'<text x="{x(d.mean())+6:.1f}" y="{yy-8}" font-size="10">mean {d.mean():+.1f} ({(d > 0).sum()}/{len(d)} &gt; 0)</text>')
    s.append("</svg>")
    (HERE / "fig3_dc_paired.svg").write_text("\n".join(s), encoding="utf-8")
    return True


if __name__ == "__main__":
    fig1()
    fig2()
    print("ok: fig1_accuracy.svg, fig2_paired.svg")
    if fig3():
        print("ok: fig3_dc_paired.svg")
