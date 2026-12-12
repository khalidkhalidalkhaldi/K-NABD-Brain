"""نواة سريعة (numba) لشبكة Diehl & Cook — نفس معادلات experiments/dc_snn.py حرفياً، مترجمة لكود آلة.

تشتغل فقط في البيئة المعزولة: .venv (numba 0.68.1). مكتبة المشروع nabd/ تبقى NumPy خالص.
المطابقة مع نسخة NumPy مفحوصة إحصائياً (نفس النموذج؛ المولّد العشوائي مختلف فلا تطابق بت-ببت).

المدخل: قطار Poisson (Bernoulli لكل خطوة 0.5 ms) مولّد بفجوات هندسية — مكافئ رياضياً لسحب Bernoulli
في كل خطوة لكل بكسل، لكن بعدد سحبات = عدد النبضات. البذرة لكل عرض = دالة (بذرة التجربة، رقم العرض)،
فالنتيجة لا تعتمد على ترتيب التشغيل أو تجميعه، ونفس البذرة = نفس نبضات المدخل (مقارنات مزدوجة دقيقة).
"""
import numpy as np
from numba import njit

from experiments.dc_snn import (BASE_RATE, DT, E_INH_E, MIN_SPIKES, NORM_TOTAL, NU_POST, NU_PRE, OFFSET,
                                REFRAC_E, REFRAC_I, T_PRESENT, TAU_E, TAU_GE, TAU_GI, TAU_I, TAU_POST1,
                                TAU_POST2, TAU_PRE, THETA_DECAY, THETA_INIT, THETA_PLUS, V_REST_E, V_REST_I, V_RESET_E,
                                V_RESET_I, V_THRESH_E, V_THRESH_I, W_EI, W_IE, W_MAX)

STEPS = int(T_PRESENT / DT)
R_E, R_I = int(REFRAC_E / DT), int(REFRAC_I / DT)
DE_GE, DE_GI = np.exp(-DT / TAU_GE), np.exp(-DT / TAU_GI)
DE_PRE, DE_P1, DE_P2 = np.exp(-DT / TAU_PRE), np.exp(-DT / TAU_POST1), np.exp(-DT / TAU_POST2)
KE, KI = DT / TAU_E, DT / TAU_I
RATE_TO_P = BASE_RATE / 2.0 * (DT / 1000.0)


@njit(cache=True)
def _events(image, intensity, seed):
    """أحداث المدخل مرتّبة بالخطوة: (حدود لكل خطوة، رقم البكسل). Bernoulli دقيق عبر فجوات هندسية."""
    np.random.seed(seed)
    n_in = image.size
    cap = 64
    ts = np.empty(cap, np.int64); cs = np.empty(cap, np.int64); m = 0
    for i in range(n_in):
        p = image[i] * intensity * RATE_TO_P
        if p <= 0.0:
            continue
        t = np.random.geometric(p) - 1
        while t < STEPS:
            if m == cap:
                cap *= 2
                ts2 = np.empty(cap, np.int64); cs2 = np.empty(cap, np.int64)
                ts2[:m] = ts[:m]; cs2[:m] = cs[:m]
                ts, cs = ts2, cs2
            ts[m] = t; cs[m] = i; m += 1
            t += np.random.geometric(p)
    bounds = np.zeros(STEPS + 1, np.int64)
    for k in range(m):
        bounds[ts[k] + 1] += 1
    for s in range(STEPS):
        bounds[s + 1] += bounds[s]
    fill = bounds[:-1].copy()
    cols = np.empty(m, np.int64)
    for k in range(m):                       # ترتيب ثابت: بالخطوة ثم بالبكسل
        cols[fill[ts[k]]] = cs[k]; fill[ts[k]] += 1
    return bounds, cols


@njit(cache=True)
def run_image(W, C, theta, blocked, image, intensity, seed, learn, protected, counts):
    """عرض صورة واحدة 350 ms. W/C: (مدخلات × خلايا). blocked: خلايا لا تطلق (غير مولودة أو مُبطَلة).
    learn=True: STDP + θ (والحماية تضرب التغيير في 1−C إذا protected). يكتب عدد النبضات في counts."""
    n_in, N = W.shape
    bounds, cols = _events(image, intensity, seed)
    v_e = np.full(N, V_REST_E); ge_e = np.zeros(N); gi_e = np.zeros(N); ref_e = np.full(N, -1, np.int64)
    v_i = np.full(N, V_REST_I); ge_i = np.zeros(N); ref_i = np.full(N, -1, np.int64)
    pre = np.zeros(n_in); post1 = np.zeros(N); post2 = np.zeros(N)
    thresh = np.empty(N)
    for j in range(N):
        thresh[j] = np.inf if blocked[j] else theta[j] - OFFSET + V_THRESH_E
        counts[j] = 0.0
    fired_i = np.zeros(N, np.bool_)
    for t in range(STEPS):
        if learn:
            for i in range(n_in):
                pre[i] *= DE_PRE
            for j in range(N):
                post1[j] *= DE_P1; post2[j] *= DE_P2
        for k in range(bounds[t], bounds[t + 1]):
            i = cols[k]
            for j in range(N):
                ge_e[j] += W[i, j]
            if learn:
                pre[i] = 1.0
                for j in range(N):
                    dw = NU_PRE * post1[j]
                    if protected:
                        dw *= 1.0 - C[i, j]
                    w = W[i, j] - dw
                    W[i, j] = w if w > 0.0 else 0.0
        # المنشّطة (LIF موصلية، E_exc = 0)
        for j in range(N):
            if ref_e[j] < t:
                # أويلر الأسّية (دقيقة لموصليات ثابتة خلال الخطوة، مستقرة دائماً): نفس معادلة D&C،
                # بدل أويلر المباشرة التي تنفجر لما تنبض مثبّطات كثيرة في نفس الخطوة (gi·dt/τ > 2).
                g = 1.0 + ge_e[j] + gi_e[j]
                v_inf = (V_REST_E + gi_e[j] * E_INH_E) / g
                v_e[j] = v_inf + (v_e[j] - v_inf) * np.exp(-g * KE)
            ge_e[j] *= DE_GE; gi_e[j] *= DE_GI
        for j in range(N):
            if ref_e[j] < t and v_e[j] > thresh[j]:
                v_e[j] = V_RESET_E
                ref_e[j] = t + R_E
                counts[j] += 1.0
                ge_i[j] += W_EI
                if learn:
                    theta[j] += THETA_PLUS
                    thresh[j] += THETA_PLUS
                    p2 = post2[j]                         # قبل هذي النبضة
                    for i in range(n_in):
                        dw = NU_POST * pre[i] * p2
                        if protected:
                            dw *= 1.0 - C[i, j]
                        w = W[i, j] + dw
                        W[i, j] = w if w < W_MAX else W_MAX
                    post1[j] = 1.0; post2[j] = 1.0
        # المثبّطة
        n_fi = 0
        for j in range(N):
            if ref_i[j] < t:
                g = 1.0 + ge_i[j]
                v_inf = V_REST_I / g
                v_i[j] = v_inf + (v_i[j] - v_inf) * np.exp(-g * KI)
            ge_i[j] *= DE_GE
            fired_i[j] = False
            if ref_i[j] < t and v_i[j] > V_THRESH_I:
                v_i[j] = V_RESET_I
                ref_i[j] = t + R_I
                fired_i[j] = True
                n_fi += 1
        if n_fi:
            for j in range(N):
                gi_e[j] += W_IE * (n_fi - (1 if fired_i[j] else 0))


@njit(cache=True)
def normalize(W, C, alive):
    """تطبيع مدرك للحماية (نفس nabd): الجزء المحمي ثابت، والحر يملأ الباقي حتى 78."""
    n_in, N = W.shape
    for j in range(N):
        if not alive[j]:
            continue
        prot = 0.0; free = 0.0
        for i in range(n_in):
            prot += W[i, j] * C[i, j]
            free += W[i, j] * (1.0 - C[i, j])
        scale = (max(NORM_TOTAL - prot, 0.0) / free) if free > 0.0 else 1.0
        for i in range(n_in):
            w = W[i, j] * C[i, j] + W[i, j] * (1.0 - C[i, j]) * scale
            W[i, j] = min(max(w, 0.0), W_MAX)


def present(net, image, learn, seed):
    """قاعدة D&C: أقل من 5 نبضات ← نزيد الشدة ونعيد. يرجع عدد نبضات كل خلية."""
    counts = np.zeros(net.N)
    blocked = ~net.alive if net.silenced is None else (~net.alive | net.silenced)
    intensity = 2.0
    while True:
        run_image(net.W, net.C, net.theta, blocked, image, intensity,
                  (seed * 7 + int(intensity)) % (2 ** 32), learn, net.protected, counts)
        if learn:
            net.train_presentations += 1
            net.theta *= THETA_DECAY                     # تلاشي θ خلال العرض + الراحة (كود D&C)
        if counts.sum() >= MIN_SPIKES or intensity >= 32:
            break
        intensity += 1.0
    if learn:
        normalize(net.W, net.C, net.alive)
    return counts


class Net:
    """حالة شبكة واحدة + آلية K-NABD (وسم، نوم، نمو بشهادة ميلاد، سجلات)."""

    def __init__(self, n_max, n_init, seed, n_in=784, protect_level=0.95, tag_full=0.1):
        self.N, self.n_in, self.seed = n_max, n_in, int(seed)
        self.rng = np.random.default_rng([self.seed, 17])
        self.protect_level, self.tag_full = protect_level, tag_full
        self.W = np.zeros((n_in, n_max)); self.C = np.zeros((n_in, n_max))
        self.theta = np.full(n_max, THETA_INIT)
        self.alive = np.zeros(n_max, dtype=bool)
        self.silenced = None
        self.protected = False
        self.cells, self.sleep_log, self.growth_log = [], [], []
        self.images_seen, self.nights = 0, 0
        self.train_presentations = 0                     # عروض التدريب الفعلية (مع إعادات قاعدة الـ 5 نبضات)
        self.birth(n_init, "initial", None, "البنية الأولية")
        self.W_ref = self.W.copy()

    def birth(self, k, origin, lesson, reason):
        free = np.flatnonzero(~self.alive)[:k]
        if free.size < k:
            raise RuntimeError("السعة القصوى لا تكفي للنمو")
        w = (self.rng.random((self.n_in, k)) + 0.01) * 0.3
        w *= NORM_TOTAL / w.sum(axis=0, keepdims=True)
        self.W[:, free] = w; self.C[:, free] = 0.0; self.theta[free] = THETA_INIT
        if hasattr(self, "W_ref"):
            self.W_ref[:, free] = w
        self.alive[free] = True
        for j in free:
            self.cells.append({"id": int(j), "origin": origin, "lesson": lesson,
                               "born_image": int(self.images_seen), "reason": reason})
        return free

    def train(self, image):
        present(self, image, True, self.seed * 1_000_003 + self.images_seen)
        self.images_seen += 1

    def respond(self, images, key):
        """استجابات بلا تعلّم (صور × كل الخلايا). نفس key = نفس نبضات المدخل."""
        out = np.zeros((len(images), self.N))
        for k, img in enumerate(images):
            out[k] = present(self, img, False, (self.seed * 1_000_003 + 977 * key + k) % (2 ** 62))
        return out

    def committed_share(self):
        a = self.alive
        return float(((self.W[:, a] * self.C[:, a]).sum(axis=0) / NORM_TOTAL).mean())

    def maybe_grow(self, lesson, max_committed, n_new):
        share = self.committed_share()
        if share <= max_committed:
            return np.array([], dtype=int)
        new = self.birth(n_new, "growth", lesson,
                         f"السعة: {share:.0%} من الوزن محمي بذكريات سابقة (الحد {max_committed:.0%})")
        self.growth_log.append({"image": self.images_seen, "lesson": lesson,
                                "committed_share": round(share, 4), "cells": new.tolist()})
        return new

    def sleep(self, lesson=None, memory_inputs=None):
        """التثبيت: الحماية = level·min(1, الوسم/tag_full)، والوسوم تُصفَّر.
        memory_inputs=None ← كل وصلة موسومة (all_tagged). وإلا ← فقط الوصلات الخارجة من خلايا مدخل الذكرى
        (نفس الطريقة المنشورة في الإصدار الأول: «التثبيت الموجّه»)."""
        before = (self.W * self.C).sum(axis=0)
        tags = np.maximum(self.W - self.W_ref, 0.0)
        new_c = self.protect_level * np.minimum(1.0, tags / self.tag_full)
        new_c[:, ~self.alive] = 0.0
        if memory_inputs is not None:
            keep = np.zeros(self.n_in, dtype=bool); keep[np.asarray(memory_inputs, dtype=int)] = True
            new_c[~keep, :] = 0.0
        self.C = np.maximum(self.C, new_c)
        self.protected = bool(self.C.any())
        gained = (self.W * self.C).sum(axis=0) - before
        self.W_ref = self.W.copy()
        self.nights += 1
        self.sleep_log.append({"night": self.nights, "image": self.images_seen, "lesson": lesson,
                               "protected_synapses": int((new_c > 0).sum()),
                               "gained_protected_mass": gained.round(4).tolist()})
