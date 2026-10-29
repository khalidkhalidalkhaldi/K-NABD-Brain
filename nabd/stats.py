"""إحصاء بدون مكتبات خارجية (المشروع مستقل): اختبار t المزدوج، واختبار قلب الإشارات الدقيق،
وفترة ثقة 95%، وحجم الأثر، وتصحيح Holm للمقارنات المتعددة.

توزيع t محسوب من دالة بيتا غير المكتملة المنتظمة (طريقة الكسر المستمر المعروفة).
"""
import math
from itertools import product

import numpy as np


def _betacf(a, b, x, max_iter=300, eps=3e-14):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    """دالة بيتا غير المكتملة المنتظمة I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_critical(df, confidence=0.95):
    """قيمة t الحرجة (طرفين) بالتنصيف."""
    target = 1.0 - (1.0 - confidence) / 2.0
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if t_cdf(mid, df) < target else (lo, mid)
    return (lo + hi) / 2.0


def paired_t_test(a, b):
    """اختبار t مزدوج (طرفين) على الفرق a − b، مع فترة ثقة 95% وحجم أثر dz."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = d.size
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0:
        return {"n": n, "mean_diff": mean, "t": None, "df": n - 1, "p": 0.0 if mean else 1.0,
                "ci95": [mean, mean], "dz": None}
    se = sd / math.sqrt(n)
    t = mean / se
    p = 2.0 * (1.0 - t_cdf(abs(t), n - 1))
    half = t_critical(n - 1) * se
    return {"n": n, "mean_diff": mean, "t": t, "df": n - 1, "p": p,
            "ci95": [mean - half, mean + half], "dz": mean / sd}


def sign_flip_test(a, b):
    """اختبار التبديل الدقيق (قلب إشارات الفروق): ما يفترض توزيعاً طبيعياً. حتى 24 زوجاً.

    يعدّ كل توزيعات الإشارات (2^n) بالكامل — دقيق، بدون عيّنات عشوائية. فوق 16 زوجاً يمشي على دفعات
    حتى ما يكبر استهلاك الذاكرة.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = d.size
    if n > 24:
        raise ValueError("الاختبار الدقيق حتى 24 زوجاً")
    observed = abs(d.mean())
    if n <= 16:
        signs = np.array(list(product((1.0, -1.0), repeat=n)))
        means = np.abs((signs * d).mean(axis=1))
        return float((means >= observed - 1e-12).mean())
    total, chunk, bits, count = 1 << n, 1 << 16, np.arange(n), 0
    for start in range(0, total, chunk):
        codes = np.arange(start, start + chunk)[:, None]
        signs = 1.0 - 2.0 * ((codes >> bits) & 1)
        count += int((np.abs((signs * d).mean(axis=1)) >= observed - 1e-12).sum())
    return count / total


def holm(pvalues):
    """تصحيح Holm-Bonferroni. يأخذ {اسم: p} ويرجع {اسم: p مصحح}."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = running
    return out
