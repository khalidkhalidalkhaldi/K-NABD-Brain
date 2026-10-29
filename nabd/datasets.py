"""قراءة قاعدة MNIST (صور أرقام مكتوبة بخط اليد) من ملفاتها الأصلية بدون مكتبات خارجية.

المصدر: LeCun, Cortes & Burges. الرخصة CC BY-SA 3.0. الملفات في data/mnist (غير مرفوعة للمستودع).
الصور تُصغّر من 28×28 إلى 14×14 (متوسط كل 2×2) = 196 قيمة بين 0 و 1، لكل قيمة خلية في المهاد.
"""
import gzip
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mnist"
MD5 = {  # بصمات الملفات الرسمية المعروفة
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


# Fashion-MNIST (صور ملابس، نفس الصيغة والأبعاد): Xiao, Rasul & Vollgraf 2017، Zalando Research، رخصة MIT.
# الملفات في data/fashion-mnist (غير مرفوعة للمستودع)، نُزّلت من github.com/zalandoresearch/fashion-mnist.
FASHION_DIR = Path(__file__).resolve().parent.parent / "data" / "fashion-mnist"
FASHION_MD5 = {  # البصمات الرسمية المنشورة في README المشروع
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _read(name, offset, directory=DATA_DIR):
    with gzip.open(directory / name, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load_mnist(split="train", downsample=True, directory=DATA_DIR):
    """يرجع (صور، أرقام). الصور: مصفوفة (عدد، 196) أو (عدد، 784) بين 0 و 1."""
    prefix = "train" if split == "train" else "t10k"
    images = _read(f"{prefix}-images-idx3-ubyte.gz", 16, directory).reshape(-1, 28, 28).astype(float) / 255.0
    labels = _read(f"{prefix}-labels-idx1-ubyte.gz", 8, directory).astype(int)
    if downsample:
        images = images.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
    return images.reshape(images.shape[0], -1), labels


def load_fashion_mnist(split="train", downsample=True):
    """مثل load_mnist حرفياً (نفس التصغير والتطبيع)، لكن من ملفات Fashion-MNIST. الأصناف: FASHION_CLASSES."""
    return load_mnist(split, downsample, directory=FASHION_DIR)


def verify_files(directory=DATA_DIR, md5s=MD5):
    import hashlib
    return {name: hashlib.md5((directory / name).read_bytes()).hexdigest() == md5 for name, md5 in md5s.items()}


# ---------- UNSW-NB15 (كشف اختراق الشبكات) ----------
# المصدر: نسخة Zenodo (CC BY 4.0، مطابقة للأصل) من قاعدة UNSW-NB15، Moustafa & Slay 2015.
# ملفات float32 بسيطة (آمنة، بلا pickle) في data/unsw-nb15 (غير مرفوعة للمستودع).
# 42 خاصية (0..41) + نوع الهجوم (العمود 42، عشرة أصناف).
UNSW_DIR = Path(__file__).resolve().parent.parent / "data" / "unsw-nb15"
UNSW_MD5 = {"raw_train.npy": "5cc7c86c2ad18044673dba0f8fb0c8d0",
            "raw_test.npy": "19b4f7463efb306abb009d49cb21d15d"}
# أسماء الأصناف بالترتيب المعروف لـ UNSW-NB15 (الفهرس = قيمة العمود 42)
UNSW_CLASSES = ["Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                "Normal", "Reconnaissance", "Shellcode", "Worms"]


def load_unsw(split="train"):
    """يرجع (خصائص مطبّعة 0..1 بشكل N×42، نوع الهجوم N). التطبيع log1p ثم min-max بحدود التدريب."""
    name = "raw_train.npy" if split == "train" else "raw_test.npy"
    arr = np.load(UNSW_DIR / name, allow_pickle=False)   # آمن: float32 بلا pickle
    X, y = arr[:, :42].astype(np.float64), arr[:, 42].astype(int)
    # حدود التطبيع من التدريب دائماً (ما نسرّب معلومات الاختبار)
    train = np.load(UNSW_DIR / "raw_train.npy", allow_pickle=False)[:, :42].astype(np.float64)
    lo = np.log1p(np.clip(train, 0, None))
    p1, p99 = np.percentile(lo, 1, axis=0), np.percentile(lo, 99, axis=0)
    span = np.where(p99 > p1, p99 - p1, 1.0)
    Xn = np.clip((np.log1p(np.clip(X, 0, None)) - p1) / span, 0.0, 1.0)
    return Xn, y


def verify_unsw_files():
    import hashlib
    return {n: hashlib.md5((UNSW_DIR / n).read_bytes()).hexdigest() == md5 for n, md5 in UNSW_MD5.items()}
