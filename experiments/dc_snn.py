"""شبكة Diehl & Cook (2015) بـ NumPy خالص + زرع آلية K-NABD عليها (strong_p3، الخيار ٤).

لماذا: شبكتنا الأصلية (مناطق متعددة، 200 خلية قشرية بمدخلات عشوائية متفرقة) ضعيفة كمستخرج ميزات
(حتى البكسلات الخام تغلبها). فنختبر الآلية نفسها — وسم → نوم يثبّت الموسوم → حماية + نمو بشهادة ميلاد —
على أشهر شبكة نبضية بتعلّم محلي بلا معلّم، ونقارن بخطوط في نفس الشبكة بالضبط.

الشبكة (من Diehl & Cook 2015، Front. Comput. Neurosci. 9:99، وكودهم المنشور):
  مدخل 784 بكسل كنبضات Poisson (المعدّل = البكسل × 63.75 Hz)، 350 ms لكل صورة، ثم راحة (تُصفَّر المتغيرات).
  طبقة منشّطة LIF موصلية مع عتبة متكيّفة θ (+0.05 mV لكل نبضة)، وكل خلية منشّطة تثير خلية مثبّطة
  واحدة (10.4) تثبّط كل المنشّطة الأخرى (17.0) ← تنافس «الفائز يأخذ أكثر».
  STDP (قاعدة كودهم): نبضة قبلية: w −= 0.0001·post1 ؛ نبضة بعدية: w += 0.01·pre·post2 ؛ 0 ≤ w ≤ 1.
  تطبيع بعد كل صورة: مجموع أوزان كل خلية = 78. إذا أقل من 5 نبضات: نزيد الشدة ونعيد.
  تبسيط واحد مصرّح: بلا تأخيرات تشابكية عشوائية (0–10 ms في الأصل).
  تلاشي θ (tc_theta = 1e7 ms) يُطبَّق مرة بعد كل عرض تدريب (350 + 150 ms راحة) في dc_numba و dc_fleet.
  التكامل العددي: أويلر الأسّية لجهد الغشاء (دقيقة لموصليات ثابتة خلال الخطوة) بدل أويلر المباشرة، لأن الأخيرة
  تنفجر عددياً (gi·dt/τ_e > 2) لما تنبض مثبّطات كثيرة معاً — حصل فعلاً في التعلّم المتتابع (2026-12-11). DCNet لم تُحدَّث.

ملاحظة تحقّق (2026-12-10): DCNet._run هنا فيها تقريبات تسريع (تخطّي المثبّطة وهي ساكنة، وتصفير gi بعد 20 ms)
فتختلف قليلاً في عتبات حدّية. **المرجع الدقيق = experiments/dc_fleet.py** (Euler كامل بلا تخطٍّ)، والنواة السريعة
experiments/dc_numba.py تطابقه حرفياً على نفس نبضات المدخل: 100/100 صورة نفس عدد النبضات، أقصى فرق أوزان 8e-16،
ومع الحماية + التطبيع 60/60 (8.9e-16). التجارب تستخدم dc_numba؛ DCNet للتوضيح فقط.

زرع K-NABD (نفس تعريفات nabd/network.py حرفياً، بمقياس الأوزان هنا):
  الوسم = max(w − w_عند_آخر_نوم، 0). النوم = حماية كل وصلة موسومة (all_tagged، بلا تسميات):
  C = level · min(1, وسم/tag_full). الوصلة المحمية تتعلّم بمعدّل (1−C) ولا تدخل منافسة التطبيع
  (الجزء المحمي ثابت والحر يملأ الباقي). النمو: قبل درس جديد، إذا متوسط حصة الوزن المحمي > 0.3
  تولد خلايا جديدة بشهادة ميلاد (الدرس + السبب). كل ليلة تُسجَّل: أي خلايا اكتسبت حماية وكم.
"""
import numpy as np

# ---- ثوابت Diehl & Cook (كودهم المنشور) ----
DT = 0.5                     # ms
T_PRESENT = 350.0            # ms
V_REST_E, V_RESET_E, V_THRESH_E, REFRAC_E = -65.0, -65.0, -52.0, 5.0
V_REST_I, V_RESET_I, V_THRESH_I, REFRAC_I = -60.0, -45.0, -40.0, 2.0
TAU_E, TAU_I, TAU_GE, TAU_GI = 100.0, 10.0, 1.0, 2.0
E_EXC, E_INH_E, E_INH_I = 0.0, -100.0, -85.0
THETA_PLUS, THETA_INIT, OFFSET = 0.05, 20.0, 20.0
# θ تتلاشى ببطء (كودهم: dtheta/dt = −θ/tc_theta، tc_theta = 1e7 ms) خلال العرض والراحة (150 ms).
# أُضيفت 2026-12-11 بعد تشغيلة تطوير أظهرت أن غيابها يرفع العتبات بلا حد (فتنفجر إعادات قاعدة الـ 5 نبضات).
T_REST, TC_THETA = 150.0, 1e7
THETA_DECAY = float(np.exp(-(T_PRESENT + T_REST) / TC_THETA))
W_EI, W_IE = 10.4, 17.0
TAU_PRE, TAU_POST1, TAU_POST2 = 20.0, 20.0, 40.0
NU_PRE, NU_POST, W_MAX = 0.0001, 0.01, 1.0
NORM_TOTAL = 78.0
MIN_SPIKES = 5
BASE_RATE = 63.75            # Hz عند شدة 2 (البكسل/8×2 من 255)


class DCNet:
    def __init__(self, n_exc, n_in=784, seed=0, protect_level=0.95, tag_full=0.1):
        self.rng = np.random.default_rng(seed)
        self.n_in = n_in
        self.protect_level, self.tag_full = protect_level, tag_full
        self.W = np.zeros((n_in, 0))
        self.C = np.zeros((n_in, 0))
        self.W_ref = np.zeros((n_in, 0))
        self.theta = np.zeros(0)
        self.cells = []                         # شهادات الميلاد
        self.nights, self.sleep_log, self.growth_log, self.lesson_log = 0, [], [], []
        self.images_seen = 0
        self.silenced = None                    # لاختبار أمانة التدقيق (إبطال خلايا)
        self._add(n_exc, origin="initial", lesson=None, reason="البنية الأولية")

    # ---------- البنية ----------
    @property
    def n(self):
        return self.W.shape[1]

    def _add(self, k, origin, lesson, reason):
        w = (self.rng.random((self.n_in, k)) + 0.01) * 0.3
        w *= NORM_TOTAL / w.sum(axis=0, keepdims=True)
        start = self.n
        self.W = np.concatenate([self.W, w], axis=1)
        self.C = np.concatenate([self.C, np.zeros((self.n_in, k))], axis=1)
        self.W_ref = np.concatenate([self.W_ref, w.copy()], axis=1)
        self.theta = np.concatenate([self.theta, np.full(k, THETA_INIT)])
        for j in range(k):
            self.cells.append({"id": start + j, "origin": origin, "lesson": lesson,
                               "born_image": self.images_seen, "reason": reason})
        return np.arange(start, start + k)

    def committed_share(self):
        """متوسط حصة الوزن المحمي من مجموع كل خلية (0 = حرة، 1 = ملتزمة) — نفس تعريف nabd."""
        return float(((self.W * self.C).sum(axis=0) / NORM_TOTAL).mean())

    def maybe_grow(self, lesson, max_committed, n_new):
        share = self.committed_share()
        if share <= max_committed:
            return np.array([], dtype=int)
        new = self._add(n_new, origin="growth", lesson=lesson,
                        reason=f"السعة: {share:.0%} من الوزن محمي بذكريات سابقة (الحد {max_committed:.0%})")
        self.growth_log.append({"image": self.images_seen, "lesson": lesson,
                                "committed_share": round(share, 4), "cells": new.tolist()})
        return new

    # ---------- النوم (K-NABD) ----------
    def tags(self):
        return np.maximum(self.W - self.W_ref, 0.0)

    def tag_load(self):
        """ضغط التعلّم لكل خلية: مجموع وسوم وصلاتها ÷ المجموع الكلي (نفس تعريف nabd)."""
        return self.tags().sum(axis=0) / NORM_TOTAL

    def sleep(self, lesson=None):
        """تثبيت all_tagged: يحمي كل وصلة موسومة، ويسجّل الليلة (أي خلايا اكتسبت حماية وكم)."""
        before = (self.W * self.C).sum(axis=0)
        new_c = self.protect_level * np.minimum(1.0, self.tags() / self.tag_full)
        self.C = np.maximum(self.C, new_c)
        gained = (self.W * self.C).sum(axis=0) - before
        self.W_ref = self.W.copy()
        self.nights += 1
        self.sleep_log.append({"night": self.nights, "image": self.images_seen, "lesson": lesson,
                               "protected_synapses": int((new_c > 0).sum()),
                               "gained_protected_mass": gained.tolist()})

    # ---------- التطبيع ----------
    def normalize(self):
        protected = (self.W * self.C).sum(axis=0)
        free_w = self.W * (1.0 - self.C)
        free = free_w.sum(axis=0)
        scale = np.ones(self.n)
        ok = free > 0
        scale[ok] = np.maximum(NORM_TOTAL - protected[ok], 0.0) / free[ok]
        self.W = np.clip(self.W * self.C + free_w * scale[None, :], 0.0, W_MAX)

    # ---------- العرض ----------
    def present(self, image, learn):
        """يعرض صورة (784 قيمة بين 0 و1). يرجع عدد نبضات كل خلية منشّطة. يعيد بشدة أعلى إذا < 5 نبضات."""
        intensity = 2.0
        while True:
            counts = self._run(image, intensity, learn)
            if counts.sum() >= MIN_SPIKES or intensity >= 32:
                break
            intensity += 1.0
        if learn:
            self.normalize()
            self.images_seen += 1
        return counts

    def _run(self, image, intensity, learn):
        """محاكاة صورة واحدة (خطوة 0.5 ms). الآثار محسوبة بدقة من وقت آخر نبضة (pre/post تُضبط على 1
        عند النبضة في قاعدة D&C، فقيمتها = exp(−الزمن منذ آخر نبضة/τ) بالضبط). المثبّطة تُتخطّى وهي ساكنة
        (بلا مدخل؛ معادلتها خطية فنطبّق الاضمحلال الدقيق عند الرجوع)."""
        n, rng = self.n, self.rng
        steps = int(T_PRESENT / DT)
        p = image * (BASE_RATE * intensity / 2.0) * (DT / 1000.0)
        rows, cols = np.nonzero(rng.random((steps, self.n_in)) < p[None, :])
        bounds = np.searchsorted(rows, np.arange(steps + 1))
        W, theta = self.W, self.theta
        protected = learn and bool(self.C.any())
        plastic = (1.0 - self.C) if protected else None
        v_e = np.full(n, V_REST_E); ge_e = np.zeros(n); gi_e = np.zeros(n)
        ref_until = np.full(n, -1); ref_window = -1
        v_i = np.full(n, V_REST_I); ge_i = np.zeros(n); ref_i_until = np.full(n, -1)
        inh_busy_until, inh_last_t, gi_busy_until = -1, 0, -1
        t_pre = np.full(self.n_in, -1e9); t_post = np.full(n, -1e9); any_post = False
        counts = np.zeros(n)
        k1, k2, kpre = DT / TAU_POST1, DT / TAU_POST2, DT / TAU_PRE
        de_ge, de_gi, ke, ki = np.exp(-DT / TAU_GE), np.exp(-DT / TAU_GI), DT / TAU_E, DT / TAU_I
        thresh = theta - OFFSET + V_THRESH_E
        if self.silenced is not None:
            thresh = np.where(self.silenced, np.inf, thresh)
        for t in range(steps):
            a, b = bounds[t], bounds[t + 1]
            if b > a:
                idx = cols[a:b]
                ge_e += W[idx].sum(axis=0)
                if learn:
                    t_pre[idx] = t
                    if any_post:
                        post1 = np.exp((t_post - t) * k1)
                        dw = NU_PRE * (post1[None, :] * plastic[idx] if protected else post1[None, :])
                        W[idx] = np.maximum(W[idx] - dw, 0.0)
            # المنشّطة: LIF موصلية (E_exc = 0)
            dv = V_REST_E - v_e - ge_e * v_e
            if t <= gi_busy_until:
                dv += gi_e * (E_INH_E - v_e)
                gi_e *= de_gi
            dv *= ke
            if t <= ref_window:
                dv[ref_until >= t] = 0.0
            v_e += dv
            ge_e *= de_ge
            fired = v_e > thresh
            if fired.any():
                f = np.flatnonzero(fired)
                if t <= ref_window:
                    f = f[ref_until[f] < t]
            else:
                f = None
            if f is not None and f.size:
                v_e[f] = V_RESET_E
                ref_until[f] = t + int(REFRAC_E / DT)
                ref_window = t + int(REFRAC_E / DT)
                counts[f] += 1
                if t > inh_busy_until:                           # إيقاظ المثبّطة: اضمحلال دقيق لما فات
                    v_i = V_REST_I + (v_i - V_REST_I) * np.exp(-(t - inh_last_t) * ki)
                ge_i[f] += W_EI
                inh_busy_until = t + 40                          # 20 ms
                if learn:
                    theta[f] += THETA_PLUS
                    thresh[f] += THETA_PLUS
                    pre = np.exp((t_pre - t) * kpre)
                    post2 = np.exp((t_post[f] - t) * k2)         # post2 قبل هذي النبضة
                    dw = NU_POST * pre[:, None] * post2[None, :]
                    if protected:
                        dw *= plastic[:, f]
                    W[:, f] = np.minimum(W[:, f] + dw, W_MAX)
                    t_post[f] = t
                    any_post = True
            # المثبّطة (فقط وهي نشطة)
            if t <= inh_busy_until:
                dvi = (V_REST_I - v_i - ge_i * v_i) * ki
                active_i = ref_i_until < t
                v_i = np.where(active_i, v_i + dvi, v_i)
                ge_i *= de_ge
                inh_last_t = t + 1
                fired_i = (v_i > V_THRESH_I) & active_i
                if fired_i.any():
                    fi = np.flatnonzero(fired_i)
                    v_i[fi] = V_RESET_I
                    ref_i_until[fi] = t + int(REFRAC_I / DT)
                    gi_e += W_IE * fi.size
                    gi_e[fi] -= W_IE                             # المثبّطة ما تثبّط شريكتها
                    gi_busy_until = t + 40
                    inh_busy_until = max(inh_busy_until, t + 40)
                if t == inh_busy_until:
                    ge_i[:] = 0.0
            if t == gi_busy_until:
                gi_e[:] = 0.0
        return counts

    def respond_batch(self, images, batch=64):
        """استجابات بلا تعلّم لعدة صور معاً (نفس المعادلات بالضبط، θ ثابتة). يعيد بشدة أعلى لمن < 5 نبضات."""
        out = np.zeros((len(images), self.n))
        todo = np.arange(len(images))
        intensity = 2.0
        while todo.size and intensity <= 32:
            for s in range(0, todo.size, batch):
                ids = todo[s:s + batch]
                out[ids] = self._run_batch(images[ids], intensity)
            todo = todo[out[todo].sum(axis=1) < MIN_SPIKES]
            intensity += 1.0
        return out

    def _run_batch(self, imgs, intensity):
        B, n, rng = len(imgs), self.n, self.rng
        steps = int(T_PRESENT / DT)
        p = imgs * (BASE_RATE * intensity / 2.0) * (DT / 1000.0)
        W = self.W
        thresh = (self.theta - OFFSET + V_THRESH_E)[None, :].repeat(B, axis=0)
        if self.silenced is not None:
            thresh[:, self.silenced] = np.inf
        v_e = np.full((B, n), V_REST_E); ge_e = np.zeros((B, n)); gi_e = np.zeros((B, n))
        ref_e = np.full((B, n), -1)
        v_i = np.full((B, n), V_REST_I); ge_i = np.zeros((B, n)); ref_i = np.full((B, n), -1)
        counts = np.zeros((B, n))
        de_ge, de_gi, ke, ki = np.exp(-DT / TAU_GE), np.exp(-DT / TAU_GI), DT / TAU_E, DT / TAU_I
        r_e, r_i = int(REFRAC_E / DT), int(REFRAC_I / DT)
        for t in range(steps):
            bi, ii = np.nonzero(rng.random((B, self.n_in)) < p)
            if bi.size:
                starts = np.flatnonzero(np.r_[True, bi[1:] != bi[:-1]])
                ge_e[bi[starts]] += np.add.reduceat(W[ii], starts, axis=0)
            act = ref_e < t
            dv = (V_REST_E - v_e - ge_e * v_e + gi_e * (E_INH_E - v_e)) * ke
            v_e += np.where(act, dv, 0.0)
            ge_e *= de_ge; gi_e *= de_gi
            fired = (v_e > thresh) & act
            if fired.any():
                v_e[fired] = V_RESET_E
                ref_e[fired] = t + r_e
                counts += fired
                ge_i += fired * W_EI
            act_i = ref_i < t
            dvi = (V_REST_I - v_i - ge_i * v_i) * ki
            v_i += np.where(act_i, dvi, 0.0)
            ge_i *= de_ge
            fired_i = (v_i > V_THRESH_I) & act_i
            if fired_i.any():
                v_i[fired_i] = V_RESET_I
                ref_i[fired_i] = t + r_i
                k = fired_i.sum(axis=1, keepdims=True)
                gi_e += W_IE * (k - fired_i)
        return counts


# ---------- القراءة ----------
def ncm_accuracy(calib_R, test_R, digits):
    """أقرب متوسط (جيب التمام) — نفس قارئ strong_p2."""
    means = []
    for d in digits:
        m = calib_R[d].mean(axis=0)
        means.append(m / (np.linalg.norm(m) + 1e-12))
    means = np.array(means)
    hits = []
    for i, d in enumerate(digits):
        R = test_R[d]
        Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        hits.extend(np.argmax(Rn @ means.T, axis=1) == i)
    return float(np.mean(hits))


def vote_accuracy(calib_R, test_R, digits):
    """قارئ Diehl & Cook: كل خلية تُنسب للرقم الأعلى استجابة (من صور المعايرة)، والتنبؤ = أعلى متوسط مجموعة."""
    rates = np.array([calib_R[d].mean(axis=0) for d in digits])      # (أرقام، خلايا)
    assign = np.argmax(rates, axis=0)
    hits = []
    for i, d in enumerate(digits):
        for r in test_R[d]:
            score = [r[assign == k].mean() if np.any(assign == k) else 0.0 for k in range(len(digits))]
            hits.append(int(np.argmax(score)) == i)
    return float(np.mean(hits))


def pixel_ncm(calib, test, digits):
    means = np.array([calib[d].mean(axis=0) for d in digits])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    hits = [np.argmax(means @ (x / np.linalg.norm(x))) == i for i, d in enumerate(digits) for x in test[d]]
    return float(np.mean(hits))
