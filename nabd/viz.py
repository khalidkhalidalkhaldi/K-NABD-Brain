"""رسم نشاط الشبكة (raster plot) كملف SVG بدون أي مكتبة خارجية."""
from pathlib import Path

EXC_COLOR = "#2563eb"
INH_COLOR = "#ea580c"


def raster_svg(times, ids, is_exc, t_max, path, title="", bands=None):
    """bands = [(اسم، أول خلية، آخر خلية+1), ...] لتقسيم الرسم (مناطق مثلاً)."""
    n = len(is_exc)
    width, height = 960, 440
    left, right, top, bottom = 150, 20, 40, 50
    plot_w, plot_h = width - left - right, height - top - bottom
    sx, sy = plot_w / t_max, plot_h / n
    marks = []
    for t, i in zip(times, ids):
        if t >= t_max:
            continue
        color = EXC_COLOR if is_exc[i] else INH_COLOR
        marks.append(f'<rect x="{left + t * sx:.1f}" y="{top + i * sy:.1f}" width="1.6" '
                     f'height="{max(sy * 0.8, 0.6):.2f}" fill="{color}"/>')
    labels = []
    for label, start, end in bands or []:
        y0 = top + start * sy
        labels.append(f'<line x1="{left}" y1="{y0:.1f}" x2="{left + plot_w}" y2="{y0:.1f}" '
                      f'stroke="#bbb" stroke-dasharray="4"/>')
        labels.append(f'<text x="{left - 8}" y="{top + (start + end) / 2 * sy + 4:.1f}" '
                      f'text-anchor="end" font-size="12">{label}</text>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="Tahoma, Arial">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{width / 2}" y="24" text-anchor="middle" font-size="15">{title}</text>
<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#999"/>
{''.join(labels)}
{''.join(marks)}
<text x="{left + plot_w / 2}" y="{height - 15}" text-anchor="middle" font-size="13">الزمن (ms) من 0 إلى {t_max} | أزرق = منشّطة، برتقالي = مثبّطة</text>
</svg>"""
    Path(path).write_text(svg, encoding="utf-8")
