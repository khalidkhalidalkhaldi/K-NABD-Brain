"""تحويل ملفات CWRU الخام (.mat) إلى مقاطع جاهزة data/cwru/cwru_segments.npz — numpy + zlib فقط.

يقرأ أربعة ملفات 12kHz Drive-End (0 حصان): 97=سليم، 105=حلقة داخلية، 130=حلقة خارجية@6، 118=كرة
(كلها عطل 0.007 بوصة). ملف السليم (97) مسجّل بـ48kHz، فنعيد تعيينه إلى 12kHz بمتوسّط كل 4 عيّنات
عشان كل الأصناف بنفس المعدّل الفعلي (نتفادى فرقاً مصطنعاً بين السليم والأعطال). ثم نقطّع كل إشارة
لنوافذ ثابتة، ونوازن عدد النوافذ بين الأصناف.

هذا سكربت تجهيز بيانات لمرة واحدة؛ ما يشغّل أي تجربة. بعده نتحقق فقط أن المحمّل يقرأ الأشكال صحيحة.

  python -m experiments.prep_cwru
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "cwru" / "raw"
OUT_NPZ = REPO / "data" / "cwru" / "cwru_segments.npz"

# (رقم الملف، رقم الصنف 0..3، معامل إعادة التعيين إلى 12kHz)  — الأصناف: 0 سليم،1 داخلية،2 خارجية،3 كرة
FILES = [("97", 0, 4), ("105", 1, 1), ("130", 2, 1), ("118", 3, 1)]
L, HOP = 1024, 512          # طول النافذة وخطوة الإزاحة (تداخل 50%)
TARGET_FS = 12000

# ---- قارئ MATLAB v5 مصغّر (double arrays، مضغوطة أو لا) بـ numpy + zlib فقط ----
_NPMAP = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f4", 9: "f8", 12: "i8", 13: "u8"}


def _tag(buf, off, e):
    first = struct.unpack_from(e + "I", buf, off)[0]
    if (first >> 16) & 0xFFFF:                       # صيغة العنصر الصغير (البيانات ≤ 4 بايت)
        return first & 0xFFFF, (first >> 16) & 0xFFFF, off + 4, off + 8
    nb = struct.unpack_from(e + "I", buf, off + 4)[0]
    pad = (8 - nb % 8) % 8
    return first, nb, off + 8, off + 8 + nb + pad


def _matrix(buf, start, e, out):
    off = start
    _, _, _, off = _tag(buf, off, e)                 # array flags (نتجاوزها)
    dt, nb, do, off = _tag(buf, off, e)              # الأبعاد
    dims = np.frombuffer(buf, dtype=e + "i4", count=nb // 4, offset=do).astype(int)
    dt, nb, do, off = _tag(buf, off, e)              # الاسم
    name = bytes(buf[do:do + nb]).decode("latin1")
    dt, nb, do, off = _tag(buf, off, e)              # الجزء الحقيقي
    npt = _NPMAP.get(dt)
    if npt is None:
        return
    vals = np.frombuffer(buf, dtype=e + npt, count=nb // np.dtype(npt).itemsize, offset=do)
    out[name] = vals.astype(np.float64).reshape(tuple(dims), order="F")


def _element(buf, off, e, out):
    dt, nb, do, noff = _tag(buf, off, e)
    if dt == 15:                                     # miCOMPRESSED → فكّ ضغط ثم أعد التحليل
        _element(zlib.decompress(buf[do:do + nb]), 0, e, out)
    elif dt == 14:                                   # miMATRIX
        _matrix(buf, do, e, out)
    return noff


def read_mat5(path):
    buf = Path(path).read_bytes()
    e = "<" if buf[126:128] == b"IM" else ">"
    out, off, n = {}, 128, len(buf)
    while off + 8 <= n:
        new = _element(buf, off, e, out)
        if new <= off:
            break
        off = new
    return out


# ---- تجهيز المقاطع ----
def de_signal(mat):
    """الإشارة الزمنية لحساس طرف المحرّك (Drive End)."""
    key = next(k for k in mat if k.endswith("_DE_time"))
    return mat[key].ravel().astype(np.float64)


def decimate_mean(x, factor):
    if factor <= 1:
        return x
    m = (len(x) // factor) * factor
    return x[:m].reshape(-1, factor).mean(axis=1)


def windows(x, length, hop):
    starts = range(0, len(x) - length + 1, hop)
    return np.array([x[i:i + length] for i in starts], dtype=np.float64)


def main():
    if not RAW.exists():
        raise SystemExit(f"ما فيه ملفات خام في {RAW}")
    per_class = {}
    for num, cls, dec in FILES:
        mat = read_mat5(RAW / f"{num}.mat")
        sig = decimate_mean(de_signal(mat), dec)
        win = windows(sig, L, HOP)
        per_class[cls] = win
        print(f"  ملف {num} → صنف {cls}: إشارة {len(sig)} عيّنة (معدّل÷{dec}) → {len(win)} نافذة", flush=True)
    cap = min(len(v) for v in per_class.values())
    print(f"  موازنة الأصناف على {cap} نافذة لكل صنف", flush=True)
    X = np.concatenate([per_class[c][:cap] for c in sorted(per_class)]).astype(np.float32)
    y = np.concatenate([np.full(cap, c, dtype=int) for c in sorted(per_class)])
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_NPZ, X=X, y=y, fs=TARGET_FS, window=L, hop=HOP,
             files="97,105,130,118", classes="Normal,InnerRace,OuterRace,Ball",
             note="normal(97) decimated 48k->12k by x4 mean; 12k DE; 0HP; fault 0.007in")
    print(f"✓ حُفظ {OUT_NPZ}  |  X={X.shape}  y_counts={np.bincount(y).tolist()}", flush=True)


if __name__ == "__main__":
    main()
