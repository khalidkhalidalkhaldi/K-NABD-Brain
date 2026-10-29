"""شبكة خلايا نبضية (LIF) مع مبدأ Dale، ونمو خلايا جديدة بشهادة ميلاد.

المرحلة 1: شبكة واحدة 80% منشّطة و20% مثبّطة تتعلم بـ STDP.
المرحلة 2: إضافة خلايا ووصلات بعد البناء (add_cells و connect)، وشهادة ميلاد لكل خلية،
ونواقل عصبية تتحكم في سرعة التعلم وقوة المدخل والتعلم بالمكافأة.

امتداد لـ legacy/K-NABD_v0.py (خلية واحدة): نفس الفكرة، شحنة تتسرب وتنبض عند العتبة،
لكن بوحدات حقيقية (mV و ms).
"""
from dataclasses import dataclass

import numpy as np

from .neuromod import Neuromodulators
from .stdp import STDP, STDPParams

EXC, INH = "exc", "inh"
# أوضاع تعلّم إضافية (غير True/False)، الآثار تمشي وتضمحل فيها دائماً:
# TRACES_ONLY: الأوزان مجمّدة تماماً (بلا STDP ولا تطبيع ولا EWC). المرحلة 14.
# NO_STDP: كل شيء كالمعتاد (التطبيع و EWC) ما عدا تغيير STDP للأوزان. المرحلة 15 («راحة بلا STDP»).
TRACES_ONLY = "traces"
NO_STDP = "no_stdp"


def learn_flags(learn):
    """يرجع (STDP يغيّر الأوزان؟، التطبيع و EWC شغّالة؟) لوضع التعلّم."""
    if isinstance(learn, str):
        if learn == TRACES_ONLY:
            return False, False
        if learn == NO_STDP:
            return False, True
        raise ValueError(f"وضع تعلّم غير معروف: {learn!r}")
    return bool(learn), bool(learn)


@dataclass(frozen=True)
class LIFParams:
    dt: float = 1.0         # ms
    tau_m: float = 20.0     # ms: ثابت زمن الغشاء
    v_rest: float = -65.0   # mV
    v_th: float = -50.0     # mV: العتبة
    v_reset: float = -65.0  # mV
    v_min: float = -80.0    # mV: حد أدنى تقريبي (جهد انعكاس التثبيط)
    t_ref: float = 2.0      # ms: فترة الراحة بعد النبضة


class SpikingNetwork:
    """W[i, j] = أثر نبضة الخلية j على جهد الخلية i (mV). أعمدة المنشّطة موجبة والمثبّطة سالبة."""

    def __init__(self, n_exc=80, n_inh=20, p_connect=0.1, w_exc=0.5, w_inh=2.0,
                 lif=None, stdp=None, seed=0, region="cortex", normalize_every_ms=0):
        self.lif = lif or LIFParams()
        # التطبيع التشابكي: كل كذا ms يرجع مجموع الأوزان المنشّطة الداخلة لكل خلية لقيمته الأصلية
        # (Turrigiano 1998؛ Diehl & Cook 2015 مع القاعدة الثلاثية). صفر = مطفأ.
        self._normalize_steps = int(round(normalize_every_ms / self.lif.dt))
        self.stdp_params = stdp or STDPParams(dt=self.lif.dt)
        self._check_weight(w_exc)
        self.rng = np.random.default_rng(seed)
        self.mod = Neuromodulators()
        n = n_exc + n_inh

        mask = self.rng.random((n, n)) < p_connect
        np.fill_diagonal(mask, False)
        W = np.zeros((n, n))
        W[:, :n_exc] = self.rng.uniform(0.5 * w_exc, 1.5 * w_exc, (n, n_exc))
        W[:, n_exc:] = -self.rng.uniform(0.5 * w_inh, 1.5 * w_inh, (n, n_inh))
        self.mask = mask
        self.W = np.where(mask, W, 0.0)
        self.is_exc = np.arange(n) < n_exc
        self.reward_mask = np.zeros((n, n), dtype=bool)
        self.stdp = STDP(n, n, self.stdp_params)

        self.v = np.full(n, self.lif.v_rest)
        self.refractory = np.zeros(n, dtype=int)
        self.last_spikes = np.zeros(n, dtype=bool)
        self.spike_count = np.zeros(n, dtype=int)
        self.t = 0
        self._t_ref_steps = int(round(self.lif.t_ref / self.lif.dt))

        self.cells = [self._certificate(i, region, "initial", reason="البنية الأولية") for i in range(n)]
        self.born_step = np.full(n, float(self.t))  # نسخة متجهية من born_step (لحساب العمر بسرعة)
        # مؤشر الطاقة: العملية التشابكية = نبضة تصل وصلة واحدة. في الشرائح العصبية الطاقة تتبعها تقريباً.
        self.out_degree = mask.sum(axis=0)  # كم وصلة خارجة من كل خلية
        self.sop_count = 0                  # عمليات تشابكية داخلية
        self.input_events = 0               # نبضات واردة من خارج الشبكة (كل وحدة = عملية وحدة)
        self._refresh_masks()
        self.w_target = np.where(self.mask_ee, self.W, 0.0).sum(axis=1)
        # المرحلة 3: تثبيت كل وصلة (0 = حرة، 1 = محمية) والأوزان عند آخر نوم (الوسم = ما زاد بعده)
        self.C = np.zeros((n, n))
        self.W_ref = self.W.copy()
        self._free = None
        # False = التطبيع العادي يشمل الجزء المحمي أيضاً (للتفكيك فقط، المرحلة 4ج)
        self.protection_aware_norm = True
        # نافذة النضج (المرحلة 9، اختيارية ومطفأة افتراضياً): الخلية الأحدث أكثر لدونة ثم تنضج.
        # الأساس: adult-born neurons أعلى لدونة في نافذة ثم تستقر. لا تغيّر النتائج ما لم تُفعّل.
        self.maturation = False
        self.mat_boost = 2.0      # الخلية حديثة الولادة تتعلم (1 + boost)× ثم يتلاشى للنضج (= 1)
        self.mat_tau = 10000.0    # ms: زمن تلاشي النضج
        # المرحلة 4ب، للمقارنة فقط: حماية بطريقة EWC (شد كل وزن لمرساته بقدر أهميته)
        self.ewc_lambda = 0.0
        self.importance = np.zeros((n, n))
        self.anchor = self.W.copy()
        self._ewc_idx = None

    # ---------- البنية ----------

    @property
    def n(self):
        return self.is_exc.size

    @property
    def n_exc(self):
        return int(self.is_exc.sum())

    @property
    def n_inh(self):
        return self.n - self.n_exc

    def _check_weight(self, w_exc):
        if 1.5 * w_exc > self.stdp_params.w_max:
            raise ValueError("w_exc كبير: أعلى وزن ابتدائي يتجاوز w_max")

    def _certificate(self, i, region, origin, lesson=None, reason="", purpose=""):
        """شهادة ميلاد الخلية: متى ولدت، وين، ومن أي درس، وليش."""
        return {"id": int(i), "type": EXC if self.is_exc[i] else INH, "region": region,
                "born_step": self.t, "origin": origin, "lesson": lesson,
                "reason": reason, "purpose": purpose}

    def _refresh_masks(self):
        self.mask_ee = self.mask & np.outer(self.is_exc, self.is_exc)
        self.reward_mask &= self.mask_ee
        self.hebb_mask = self.mask_ee & ~self.reward_mask
        self.stdp.set_reward_synapses(self.reward_mask)

    def add_cells(self, n_exc, n_inh, region, origin="growth", lesson=None, reason="", purpose=""):
        """يضيف خلايا جديدة (بدون وصلات) في آخر الشبكة، ويرجع أرقامها. الوصلات عبر connect."""
        k = n_exc + n_inh
        new = np.arange(self.n, self.n + k)
        self.is_exc = np.concatenate([self.is_exc, np.arange(k) < n_exc])
        pad = ((0, k), (0, k))
        self.W = np.pad(self.W, pad)
        self.mask = np.pad(self.mask, pad)
        self.reward_mask = np.pad(self.reward_mask, pad)
        self.C = np.pad(self.C, pad)
        self.W_ref = np.pad(self.W_ref, pad)
        self.importance = np.pad(self.importance, pad)
        self.anchor = np.pad(self.anchor, pad)
        self._ewc_idx = None  # الفهارس تغيرت مع حجم المصفوفة
        self._update_free()
        self.v = np.concatenate([self.v, np.full(k, self.lif.v_rest)])
        self.refractory = np.concatenate([self.refractory, np.zeros(k, dtype=int)])
        self.last_spikes = np.concatenate([self.last_spikes, np.zeros(k, dtype=bool)])
        self.spike_count = np.concatenate([self.spike_count, np.zeros(k, dtype=int)])
        self.out_degree = np.concatenate([self.out_degree, np.zeros(k, dtype=int)])
        self.w_target = np.concatenate([self.w_target, np.zeros(k)])
        self.born_step = np.concatenate([self.born_step, np.full(k, float(self.t))])
        self.stdp.grow(k)
        self.cells += [self._certificate(i, region, origin, lesson, reason, purpose) for i in new]
        self._refresh_masks()
        return new

    def connect(self, src, dst, p, w_exc=0.5, w_inh=2.0, reward=False):
        """يوصل src → dst باحتمال p (بدون تكرار ولا وصلة ذاتية). الإشارة حسب نوع المصدر (Dale).

        reward=True: الوصلات المنشّطة→المنشّطة الجديدة تتعلم بالدوبامين بدل الهيبّي المباشر.
        """
        src, dst = np.asarray(src, dtype=int), np.asarray(dst, dtype=int)
        if src.size == 0 or dst.size == 0:
            return 0
        self._check_weight(w_exc)
        block = np.ix_(dst, src)
        new = ((self.rng.random((dst.size, src.size)) < p) & ~self.mask[block]
               & (dst[:, None] != src[None, :]))
        src_exc = self.is_exc[src][None, :]
        w = np.where(src_exc, self.rng.uniform(0.5 * w_exc, 1.5 * w_exc, new.shape),
                     -self.rng.uniform(0.5 * w_inh, 1.5 * w_inh, new.shape))
        self.W[block] = np.where(new, w, self.W[block])
        self.W_ref[block] = np.where(new, w, self.W_ref[block])
        self.mask[block] |= new
        ee_new = new & src_exc & self.is_exc[dst][:, None]
        if reward:
            self.reward_mask[block] |= ee_new
        self.out_degree = self.mask.sum(axis=0)
        self._refresh_masks()
        np.add.at(self.w_target, dst, np.where(ee_new, w, 0.0).sum(axis=1))
        return int(new.sum())

    def normalize_incoming(self):
        """تطبيع تشابكي مضاعف: الوصلات تحافظ على نسبها، والمجموع يرجع للهدف.

        الجزء المحمي من كل وصلة (C) ما يتغير، والجزء الحر بس هو اللي يتنافس على الباقي.
        """
        W_ee = np.where(self.mask_ee, self.W, 0.0)
        if self._free is None or not self.protection_aware_norm:
            current = W_ee.sum(axis=1)
            rows = current > 0
            scale = np.ones(self.n)
            scale[rows] = self.w_target[rows] / current[rows]
            self.W = np.where(self.mask_ee, np.clip(self.W * scale[:, None], 0.0, self.stdp_params.w_max), self.W)
            return
        protected = (W_ee * self.C).sum(axis=1)
        free = (W_ee * self._free).sum(axis=1)
        rows = free > 0
        scale = np.ones(self.n)
        scale[rows] = np.maximum(self.w_target[rows] - protected[rows], 0.0) / free[rows]
        factor = self.C + self._free * scale[:, None]
        self.W = np.where(self.mask_ee, np.clip(self.W * factor, 0.0, self.stdp_params.w_max), self.W)

    # ---------- التثبيت والتقليم (المرحلة 3) ----------

    def _update_free(self):
        self._free = 1.0 - self.C if self.C.any() else None

    def tags(self):
        """وسم الوصلة (Frey & Morris 1997): كم زادت منذ آخر نوم (mV)."""
        return np.where(self.mask_ee, np.maximum(self.W - self.W_ref, 0.0), 0.0)

    def consolidate(self, pre, level, tag_full_mv=0.3, post=None):
        """يثبّت الوصلات الموسومة الخارجة من الخلايا pre: الحماية = level × min(1, الوسم / tag_full).

        الحماية ما تنقص أبداً هنا: ذكرى محمية تبقى محمية.
        """
        tags = self.tags()
        sel = np.zeros_like(self.mask_ee)
        rows = np.arange(self.n) if post is None else np.asarray(post, dtype=int)
        sel[np.ix_(rows, np.asarray(pre, dtype=int))] = True
        sel &= self.mask_ee
        new_c = level * np.minimum(1.0, tags / tag_full_mv)
        self.C = np.where(sel, np.maximum(self.C, new_c), self.C)
        self._update_free()
        return int((sel & (new_c > 0)).sum())

    def reset_tags(self, post=None):
        """يصفّر الوسوم: كلها، أو الوصلات الداخلة لخلايا post فقط (النوم الموضعي)."""
        if post is None:
            self.W_ref = self.W.copy()
        else:
            rows = np.asarray(post, dtype=int)
            self.W_ref[rows] = self.W[rows]

    def tag_load(self, cells):
        """ضغط التعلم لكل خلية: مجموع وسوم وصلاتها الداخلة ÷ هدفها (جزء الوزن اللي تعلمته منذ آخر نوم)."""
        cells = np.asarray(cells, dtype=int)
        return self.tags()[cells].sum(axis=1) / np.maximum(self.w_target[cells], 1e-12)

    def prune(self, below_mv):
        """يقلّم الوصلات المنشّطة الضعيفة جداً وغير المحمية (تقليم النوم، Tononi & Cirelli)."""
        weak = self.mask_ee & (self.C == 0) & (self.W < below_mv)
        if not weak.any():
            return 0
        self.w_target -= np.where(weak, self.W, 0.0).sum(axis=1)
        self.W[weak] = 0.0
        self.W_ref[weak] = 0.0
        self.importance[weak] = 0.0  # وصلة مقلّمة ما تُشد لمرساتها
        self._ewc_idx = None
        self.mask[weak] = False
        self.out_degree = self.mask.sum(axis=0)
        self._refresh_masks()
        return int(weak.sum())

    def ewc_consolidate(self, omega):
        """خط مقارنة بطريقة EWC «المتصلة» (Kirkpatrick 2017؛ Schwarz 2018): الأهمية تتراكم عبر
        الدروس، والمرساة = الأوزان في نهاية آخر درس. الأهمية من نوع MAS المحلي (Aljundi 2018):
        متوسط حاصل ضرب نشاط الخليتين، لأن شبكتنا تتعلم بدون معلم وما عندها دالة خطأ لحساب Fisher.
        """
        self.importance = self.importance + np.where(self.mask_ee, omega, 0.0)
        self.anchor = self.W.copy()
        self._ewc_idx = None  # يُعاد حسابه في أول خطوة

    def protected_share(self, cells):
        """نسبة وزن الوصلات الداخلة المحمية من الهدف، لكل خلية (0 = حرة تماماً، 1 = ملتزمة تماماً)."""
        cells = np.asarray(cells, dtype=int)
        protected = np.where(self.mask_ee, self.W * self.C, 0.0)[cells].sum(axis=1)
        target = np.maximum(self.w_target[cells], 1e-12)
        return protected / target

    # ---------- التشغيل ----------

    def step(self, drive=0.0, kicks=0.0, learn=True):
        """خطوة زمنية واحدة. drive = دفع ثابت (mV)، kicks = قفزات خارجية فورية (mV)."""
        p, mod = self.lif, self.mod
        gain = mod.noradrenaline
        syn = self.W @ self.last_spikes.astype(float)  # تأخير خطوة واحدة
        dv = (p.v_rest - self.v + gain * drive) * (p.dt / p.tau_m) + syn + gain * kicks
        active = self.refractory == 0
        self.v = np.where(active, np.maximum(self.v + dv, p.v_min), self.v)
        spikes = self.v >= p.v_th
        self.v[spikes] = p.v_reset
        self.refractory = np.where(spikes, self._t_ref_steps, np.maximum(self.refractory - 1, 0))
        stdp_weights, homeostasis = learn_flags(learn)
        if learn:
            mat = None
            if self.maturation and stdp_weights:
                age = (self.t - self.born_step) * self.lif.dt          # عمر كل خلية (ms)
                mat = 1.0 + self.mat_boost * np.exp(-age / self.mat_tau)
            self.stdp.apply(self.W, self.hebb_mask, spikes, spikes,
                            rate=mod.acetylcholine, dopamine=mod.dopamine, plasticity=self._free,
                            maturation=mat, weights=stdp_weights)
            if self.ewc_lambda and homeostasis:
                # قوة الرجوع للمرساة: −λ × الأهمية × (الوزن − المرساة) كل خطوة (بحد أقصى الرجوع الكامل)
                # تُحسب على الوصلات اللي لها أهمية فقط (أسرع بكثير، ونفس النتيجة)
                if self._ewc_idx is None or self._ewc_lam != self.ewc_lambda:
                    self._ewc_idx = np.flatnonzero(self.importance)
                    self._ewc_pull = np.minimum(self.ewc_lambda * self.importance.flat[self._ewc_idx], 1.0)
                    self._ewc_lam = self.ewc_lambda
                idx, flat = self._ewc_idx, self.W.reshape(-1)
                flat[idx] -= self._ewc_pull * (flat[idx] - self.anchor.flat[idx])
        mod.step(p.dt)
        self.last_spikes = spikes
        self.spike_count += spikes
        self.sop_count += int(self.out_degree[spikes].sum())
        self.t += 1
        if homeostasis and self._normalize_steps and self.t % self._normalize_steps == 0:
            self.normalize_incoming()
        return spikes

    def run(self, steps, ext_rate_hz=0.0, ext_amp=0.0, drive=0.0, learn=True):
        """يشغّل الشبكة مع مدخل خارجي بواسون ويرجع (أزمنة النبضات، أرقام الخلايا).

        ext_rate_hz رقم واحد لكل الخلايا، أو مصفوفة بطول عدد الخلايا (مدخل مختلف لكل خلية).
        """
        lam = np.asarray(ext_rate_hz, dtype=float) * self.lif.dt / 1000.0
        has_input = bool(np.any(lam > 0))
        times, ids = [], []
        for _ in range(steps):
            if not has_input:
                kicks = 0.0
            elif lam.ndim == 0:
                arrivals = self.rng.poisson(float(lam), self.n)
                self.input_events += int(arrivals.sum())
                kicks = ext_amp * arrivals
            else:
                arrivals = self.rng.poisson(lam)
                self.input_events += int(arrivals.sum())
                kicks = ext_amp * arrivals
            t = self.t
            idx = np.flatnonzero(self.step(drive, kicks, learn))
            if idx.size:
                times.append(np.full(idx.size, t))
                ids.append(idx)
        if not times:
            return np.array([], dtype=int), np.array([], dtype=int)
        return np.concatenate(times), np.concatenate(ids)

    # ---------- القراءة ----------

    def grown_mask(self, cells):
        return np.array([self.cells[i]["origin"] == "growth" for i in cells], dtype=bool)

    def mean_ee_weight(self):
        return float(self.W[self.mask_ee].mean()) if self.mask_ee.any() else 0.0

    def dale_holds(self):
        return bool((self.W[:, self.is_exc] >= 0).all() and (self.W[:, ~self.is_exc] <= 0).all())

    def describe(self, i):
        """الخلية تجاوب عن نفسها من بياناتها الحقيقية."""
        info = dict(self.cells[i])
        seconds = (self.t - info["born_step"]) * self.lif.dt / 1000.0  # من يوم ميلادها
        info.update(inputs=int(self.mask[i].sum()), outputs=int(self.mask[:, i].sum()),
                    spikes=int(self.spike_count[i]),
                    rate_hz=round(float(self.spike_count[i]) / seconds, 2) if seconds else 0.0)
        return info
