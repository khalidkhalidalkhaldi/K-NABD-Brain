"""بيانات الصيانة التنبّؤية (أعطال المحامل) لتجربة النبض الخالد — numpy فقط، بلا scipy.

المصدر المستهدف: Case Western Reserve University (CWRU) Bearing Data Center (بيانات عامة).
لتفادي الاعتماد على scipy، المسار الحقيقي يقرأ مقاطع اهتزاز جاهزة من
  data/cwru/cwru_segments.npz   (X = (N, L) إشارات زمنية، y = (N,) أصناف 0..3)
ثم نستخرج طيف FFT ونحوّله إلى F سمة مطبّعة [0,1]. (نجهّز خطوة التحميل والتقطيع معاً لاحقاً.)

⚠️ لين ما ننزّل البيانات: نستعمل مولّد اصطناعي (make_synthetic) **للفحص فقط = اختبار سباكة، ليس نتيجة**.

الأصناف: 0=سليم، 1=عطل حلقة داخلية، 2=عطل حلقة خارجية، 3=عطل كرة.
"""
from pathlib import Path

import numpy as np

CLASSES = ["Normal", "InnerRace", "OuterRace", "Ball"]
N_CLASSES = len(CLASSES)
F = 196  # عدد السمات = عدد خلايا المهاد المنشّطة (مطابق لقالب MNIST: thalamus=245 → 196)
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cwru"
SEG_FILE = DATA_DIR / "cwru_segments.npz"


def features_from_segments(X, n_features=F):
    """مقدار FFT → تجميع في n_features حزمة → log1p → تطبيع [0,1] لكل مقطع (numpy فقط)."""
    X = np.asarray(X, dtype=float)
    mag = np.abs(np.fft.rfft(X, axis=1))                      # (N, L//2+1)
    nb = mag.shape[1]
    edges = np.linspace(0, nb, n_features + 1).astype(int)
    feats = np.stack([mag[:, edges[i]:max(edges[i] + 1, edges[i + 1])].mean(axis=1)
                      for i in range(n_features)], axis=1)
    feats = np.log1p(feats)
    lo = feats.min(axis=1, keepdims=True)
    hi = feats.max(axis=1, keepdims=True)
    return np.clip((feats - lo) / np.where(hi > lo, hi - lo, 1.0), 0.0, 1.0)


def load_cwru():
    """يقرأ المقاطع الحقيقية من data/cwru/cwru_segments.npz ويعيد (سمات [0,1] بشكل N×F، أصناف N)."""
    if not SEG_FILE.exists():
        raise FileNotFoundError(
            f"ما فيه بيانات CWRU في {SEG_FILE}. ننزّلها من CWRU Bearing Data Center ونحوّلها إلى "
            f"مصفوفتين X=(N,L) و y=(N,) داخل {SEG_FILE.name} (نجهّز هالخطوة معاً بعد التسجيل).")
    d = np.load(SEG_FILE, allow_pickle=False)                 # آمن: بلا pickle
    return features_from_segments(d["X"]), d["y"].astype(int)


def make_synthetic(seed, n_per_class=80, n_features=F):
    """بيانات اصطناعية **للفحص فقط** (ليست نتيجة): لكل صنف بصمة طيفية مميّزة + ضوضاء.

    مو محاكاة فيزيائية حقيقية؛ غرضها الوحيد اختبار أن خط الأنابيب (الترميز→الدماغ→القراءة) يشتغل.
    """
    rng = np.random.default_rng(seed)
    peaks = {0: [], 1: [28, 56, 84], 2: [18, 36, 54, 72], 3: [44, 92]}  # ترددات عطل مميّزة لكل صنف
    idx = np.arange(n_features)
    X, y = [], []
    for c in range(N_CLASSES):
        for _ in range(n_per_class):
            v = 0.05 + 0.05 * rng.random(n_features)
            v += 0.15 * np.exp(-idx / 60.0)                   # انحدار عام منخفض التردد
            for p in peaks[c]:
                v += rng.uniform(0.6, 1.0) * np.exp(-0.5 * ((idx - p) / 2.5) ** 2)
            v += 0.03 * rng.standard_normal(n_features)
            v = np.clip(v, 0, None)
            X.append(v / (v.max() + 1e-9))
            y.append(c)
    return np.array(X), np.array(y)
