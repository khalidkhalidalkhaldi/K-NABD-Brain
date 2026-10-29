"""المحرك المتفرق: نفس الشبكة النبضية، لكن يحفظ الوصلات الموجودة فقط (وليس جدول كل خلية مقابل كل خلية).

المحرك القديم (network.py) يحفظ جداول n × n: ألف خلية = 8 ميجا لكل جدول، ومليون خلية = 8 تيرا (مستحيل).
هنا كل وصلة = سطر في قوائم (من، إلى، وزن، تثبيت...). مليون خلية × حوالي 30 وصلة = 30 مليون سطر،
يعني تقريباً جيجا واحدة.

نفس القواعد بالضبط: LIF، مبدأ Dale، STDP الثنائية والثلاثية، التطبيع (والواعي بالحماية)،
الوسم والتثبيت والتقليم، العمليات التشابكية، شهادة الميلاد. والاختبار test_sparse.py يثبت
أنه يعطي نفس النبضات ونفس الأوزان مثل المحرك القديم إذا أخذ نفس الوصلات.

غير مدعوم هنا (غير مستخدم في تجارب التكبير): العتبة المنزلقة، وخط مقارنة EWC.
وصلات الدوبامين مجمّدة، وهذا يطابق القديم ما دام ما فيه مكافأة.
"""
import numpy as np

from .network import EXC, INH, LIFParams
from .neuromod import Neuromodulators
from .stdp import STDPParams

ORIGINS = ("initial", "growth")


def _ranges(starts, lengths):
    """فهارس كل المقاطع [start, start+len) مجمّعة في مصفوفة وحدة (بدون حلقة)."""
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offsets = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.arange(total, dtype=np.int64) - offsets + np.repeat(starts, lengths)


class SparseNetwork:
    def __init__(self, lif=None, stdp=None, seed=0, normalize_every_ms=0, dtype=np.float64):
        self.lif = lif or LIFParams()
        self.stdp_params = stdp or STDPParams(dt=self.lif.dt)
        if self.stdp_params.target_rate_hz > 0:
            raise ValueError("العتبة المنزلقة غير مدعومة في المحرك المتفرق")
        self.dtype = dtype
        self.rng = np.random.default_rng(seed)
        self.mod = Neuromodulators()
        self._normalize_steps = int(round(normalize_every_ms / self.lif.dt))
        self.ewc_lambda = 0.0
        self.protection_aware_norm = True
        self.t = 0
        self.sop_count = 0
        self.input_events = 0
        self._t_ref_steps = int(round(self.lif.t_ref / self.lif.dt))
        p = self.stdp_params
        self._decay_pre = np.exp(-p.dt / p.tau_plus)
        self._decay_post = np.exp(-p.dt / p.tau_minus)
        self._decay_post2 = np.exp(-p.dt / p.tau_y)

        # الخلايا
        self.is_exc = np.zeros(0, dtype=bool)
        self.v = np.zeros(0)
        self.refractory = np.zeros(0, dtype=np.int64)
        self.last_spikes = np.zeros(0, dtype=bool)
        self.spike_count = np.zeros(0, dtype=np.int64)
        self.x_pre = np.zeros(0)
        self.y_post = np.zeros(0)
        self.y2_post = np.zeros(0)
        self.w_target = np.zeros(0)
        self.out_degree = np.zeros(0, dtype=np.int64)
        # شهادات الميلاد بشكل مضغوط (مليون قاموس يستهلك ذاكرة كبيرة)
        self._region_names, self._region_code = [], {}
        self.cert_region = np.zeros(0, dtype=np.int32)
        self.cert_born = np.zeros(0, dtype=np.int64)
        self.cert_origin = np.zeros(0, dtype=np.int8)
        self.cert_extra = {}  # تفاصيل الخلايا اللي ولدت بالنمو: الدرس والسبب والغرض

        # الوصلات: سطر لكل وصلة
        self.pre = np.zeros(0, dtype=np.int64)
        self.post = np.zeros(0, dtype=np.int64)
        self.w = np.zeros(0, dtype=dtype)
        self.C = np.zeros(0, dtype=dtype)
        self.w_ref = np.zeros(0, dtype=dtype)
        self.ee = np.zeros(0, dtype=bool)       # منشّطة → منشّطة
        self.reward = np.zeros(0, dtype=bool)   # تتعلم بالدوبامين (مجمّدة بدونه)
        self._indexed = False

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

    @property
    def n_synapses(self):
        return self.pre.size

    def add_cells(self, n_exc, n_inh, region, origin="growth", lesson=None, reason="", purpose=""):
        k = n_exc + n_inh
        new = np.arange(self.n, self.n + k)
        grow = lambda a, fill, dt=None: np.concatenate([a, np.full(k, fill, dtype=dt or a.dtype)])
        self.is_exc = np.concatenate([self.is_exc, np.arange(k) < n_exc])
        self.v = grow(self.v, self.lif.v_rest)
        self.refractory = grow(self.refractory, 0)
        self.last_spikes = grow(self.last_spikes, False)
        self.spike_count = grow(self.spike_count, 0)
        self.x_pre, self.y_post, self.y2_post = grow(self.x_pre, 0.0), grow(self.y_post, 0.0), grow(self.y2_post, 0.0)
        self.w_target = grow(self.w_target, 0.0)
        self.out_degree = grow(self.out_degree, 0)
        if region not in self._region_code:
            self._region_code[region] = len(self._region_names)
            self._region_names.append(region)
        self.cert_region = grow(self.cert_region, self._region_code[region])
        self.cert_born = grow(self.cert_born, self.t)
        self.cert_origin = grow(self.cert_origin, ORIGINS.index(origin))
        if origin != "initial":
            for i in new:
                self.cert_extra[int(i)] = {"lesson": lesson, "reason": reason, "purpose": purpose}
        self._indexed = False
        return new

    def connect(self, src, dst, p, w_exc=0.5, w_inh=2.0, reward=False):
        """كل خلية في dst تاخذ مدخلات من src باحتمال p (بدون تكرار ولا وصلة ذاتية). الإشارة حسب المصدر."""
        src, dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
        if src.size == 0 or dst.size == 0 or p <= 0:
            return 0
        if 1.5 * w_exc > self.stdp_params.w_max:
            raise ValueError("w_exc كبير: أعلى وزن ابتدائي يتجاوز w_max")
        if dst.size * src.size <= 4_000_000:
            # كتلة صغيرة: قرعة لكل زوج بالضبط (نفس توزيع المحرك القديم)
            hit = self.rng.random((dst.size, src.size)) < p
            d_idx, s_idx = np.nonzero(hit)
            posts, pres = dst[d_idx], src[s_idx]
        else:
            # كتلة كبيرة: عدد مدخلات كل خلية من توزيع ذي الحدين، والمصادر بسحب عشوائي.
            # التكرار نادر هنا (المصادر كثيرة)، والمكرر يُحذف تحت.
            counts = self.rng.binomial(src.size, p, size=dst.size)
            posts = np.repeat(dst, counts)
            pres = src[self.rng.integers(0, src.size, size=posts.size)]
        keep = pres != posts
        pres, posts = pres[keep], posts[keep]
        codes = pres * (self.n + 1) + posts
        codes, first = np.unique(codes, return_index=True)        # بدون تكرار داخل الدفعة
        pres, posts = pres[first], posts[first]
        if self.pre.size:                                          # بدون تكرار مع الموجود
            existing = np.sort(self.pre * (self.n + 1) + self.post)
            new_mask = ~np.isin(codes, existing, assume_unique=True)
            pres, posts = pres[new_mask], posts[new_mask]
        exc = self.is_exc[pres]
        w = np.where(exc, self.rng.uniform(0.5 * w_exc, 1.5 * w_exc, pres.size),
                     -self.rng.uniform(0.5 * w_inh, 1.5 * w_inh, pres.size)).astype(self.dtype)
        ee = exc & self.is_exc[posts]
        self.pre = np.concatenate([self.pre, pres])
        self.post = np.concatenate([self.post, posts])
        self.w = np.concatenate([self.w, w])
        self.w_ref = np.concatenate([self.w_ref, w])
        self.C = np.concatenate([self.C, np.zeros(pres.size, dtype=self.dtype)])
        self.ee = np.concatenate([self.ee, ee])
        self.reward = np.concatenate([self.reward, ee & bool(reward)])
        np.add.at(self.w_target, posts[ee], w[ee].astype(float))
        self.out_degree += np.bincount(pres, minlength=self.n)
        self._indexed = False
        return int(pres.size)

    def add_synapses(self, pres, posts, weights, reward=None):
        """وصلات محددة بالضبط (لبناء نسخة من المحرك القديم في الاختبارات)."""
        pres, posts = np.asarray(pres, dtype=np.int64), np.asarray(posts, dtype=np.int64)
        w = np.asarray(weights, dtype=self.dtype)
        ee = self.is_exc[pres] & self.is_exc[posts]
        rew = np.zeros(pres.size, dtype=bool) if reward is None else np.asarray(reward, dtype=bool) & ee
        self.pre, self.post = np.concatenate([self.pre, pres]), np.concatenate([self.post, posts])
        self.w, self.w_ref = np.concatenate([self.w, w]), np.concatenate([self.w_ref, w])
        self.C = np.concatenate([self.C, np.zeros(pres.size, dtype=self.dtype)])
        self.ee, self.reward = np.concatenate([self.ee, ee]), np.concatenate([self.reward, rew])
        np.add.at(self.w_target, posts[ee], w[ee].astype(float))
        self.out_degree += np.bincount(pres, minlength=self.n)
        self._indexed = False

    def _reindex(self):
        self._out_order = np.argsort(self.pre, kind="stable")
        self._out_ptr = np.searchsorted(self.pre[self._out_order], np.arange(self.n + 1))
        self._in_order = np.argsort(self.post, kind="stable")
        self._in_ptr = np.searchsorted(self.post[self._in_order], np.arange(self.n + 1))
        self._plastic = self.ee & ~self.reward
        self._indexed = True

    def _outgoing(self, cells):
        starts = self._out_ptr[cells]
        return self._out_order[_ranges(starts, self._out_ptr[cells + 1] - starts)]

    def _incoming(self, cells):
        starts = self._in_ptr[cells]
        return self._in_order[_ranges(starts, self._in_ptr[cells + 1] - starts)]

    # ---------- التشغيل ----------

    def step(self, drive=0.0, kicks=0.0, learn=True):
        if isinstance(learn, str):
            raise NotImplementedError("وضع «الآثار فقط» مدعوم في المحرك الأصلي فقط (المرحلة 14)")
        if not self._indexed:
            self._reindex()
        p, mod = self.lif, self.mod
        gain = mod.noradrenaline
        syn = np.zeros(self.n)
        firing = np.flatnonzero(self.last_spikes)
        if firing.size:
            ids = self._outgoing(firing)
            syn = np.bincount(self.post[ids], weights=self.w[ids], minlength=self.n)
        dv = (p.v_rest - self.v + gain * drive) * (p.dt / p.tau_m) + syn + gain * kicks
        active = self.refractory == 0
        self.v = np.where(active, np.maximum(self.v + dv, p.v_min), self.v)
        spikes = self.v >= p.v_th
        self.v[spikes] = p.v_reset
        self.refractory = np.where(spikes, self._t_ref_steps, np.maximum(self.refractory - 1, 0))
        if learn:
            self._stdp(spikes, mod.acetylcholine)
        mod.step(p.dt)
        self.last_spikes = spikes
        self.spike_count += spikes
        self.sop_count += int(self.out_degree[spikes].sum())
        self.t += 1
        if learn and self._normalize_steps and self.t % self._normalize_steps == 0:
            self.normalize_incoming()
        return spikes

    def _stdp(self, spikes, rate):
        """نفس STDP في stdp.py (الثنائية والثلاثية)، على الوصلات المتأثرة فقط."""
        p = self.stdp_params
        self.x_pre *= self._decay_pre
        self.y_post *= self._decay_post
        self.y2_post *= self._decay_post2
        fired = np.flatnonzero(spikes)
        if fired.size:
            spk = spikes.astype(float)
            a_plus_post = p.a_plus + p.a3_plus * self.y2_post
            a_minus = rate * p.a_minus
            s_in = self._incoming(fired)                     # لاحقتها نبضت: تقوية (+ إضعاف لو السابقة نبضت معها)
            s_in = s_in[self._plastic[s_in]]
            pre_i, post_i = self.pre[s_in], self.post[s_in]
            dw_in = (rate * a_plus_post[post_i] * self.x_pre[pre_i]
                     - (a_minus * self.y_post[post_i]) * spk[pre_i])
            s_out = self._outgoing(fired)                    # سابقتها نبضت ولاحقتها ما نبضت: إضعاف
            s_out = s_out[self._plastic[s_out] & ~spikes[self.post[s_out]]]
            dw_out = -(a_minus * self.y_post[self.post[s_out]])
            ids = np.concatenate([s_in, s_out])
            dw = np.concatenate([dw_in, dw_out]) * (1.0 - self.C[ids])
            self.w[ids] = np.clip(self.w[ids] + dw, 0.0, p.w_max)
            self.x_pre += spk
            self.y_post += spk
            self.y2_post += spk

    def run(self, steps, ext_rate_hz=0.0, ext_amp=0.0, drive=0.0, learn=True):
        lam =np.asarray(ext_rate_hz, dtype=float) * self.lif.dt / 1000.0
        has_input = bool(np.any(lam > 0))
        times, ids = [], []
        for _ in range(steps):
            if not has_input:
                kicks = 0.0
            else:
                arrivals = self.rng.poisson(float(lam), self.n) if lam.ndim == 0 else self.rng.poisson(lam)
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

    # ---------- التطبيع والتثبيت والتقليم ----------

    def normalize_incoming(self):
        ee = self.ee
        post, w, C = self.post[ee], self.w[ee].astype(float), self.C[ee].astype(float)
        if not C.any() or not self.protection_aware_norm:
            current = np.bincount(post, weights=w, minlength=self.n)
            scale = np.ones(self.n)
            rows = current > 0
            scale[rows] = self.w_target[rows] / current[rows]
            factor = scale[post]
        else:
            protected = np.bincount(post, weights=w * C, minlength=self.n)
            free = np.bincount(post, weights=w * (1.0 - C), minlength=self.n)
            scale = np.ones(self.n)
            rows = free > 0
            scale[rows] = np.maximum(self.w_target[rows] - protected[rows], 0.0) / free[rows]
            factor = C + (1.0 - C) * scale[post]
        self.w[ee] = np.clip(w * factor, 0.0, self.stdp_params.w_max)

    def tags(self):
        return np.where(self.ee, np.maximum(self.w - self.w_ref, 0.0), 0.0)

    def consolidate(self, pre, level, tag_full_mv=0.3, post=None):
        sel = self.ee & np.isin(self.pre, np.asarray(pre, dtype=np.int64))
        if post is not None:
            sel &= np.isin(self.post, np.asarray(post, dtype=np.int64))
        new_c = (level * np.minimum(1.0, self.tags() / tag_full_mv)).astype(self.dtype)
        self.C = np.where(sel, np.maximum(self.C, new_c), self.C)
        return int((sel & (new_c > 0)).sum())

    def reset_tags(self, post=None):
        if post is None:
            self.w_ref = self.w.copy()
        else:
            sel = np.isin(self.post, np.asarray(post, dtype=np.int64))
            self.w_ref[sel] = self.w[sel]

    def tag_load(self, cells):
        load = np.bincount(self.post, weights=self.tags().astype(float), minlength=self.n)
        cells = np.asarray(cells, dtype=np.int64)
        return load[cells] / np.maximum(self.w_target[cells], 1e-12)

    def prune(self, below_mv):
        weak = self.ee & (self.C == 0) & (self.w < below_mv)
        if not weak.any():
            return 0
        np.subtract.at(self.w_target, self.post[weak], self.w[weak].astype(float))
        keep = ~weak
        for name in ("pre", "post", "w", "C", "w_ref", "ee", "reward"):
            setattr(self, name, getattr(self, name)[keep])
        self.out_degree = np.bincount(self.pre, minlength=self.n)
        self._indexed = False
        return int(weak.sum())

    def protected_share(self, cells):
        ee = self.ee
        protected = np.bincount(self.post[ee], weights=(self.w[ee] * self.C[ee]).astype(float), minlength=self.n)
        cells = np.asarray(cells, dtype=np.int64)
        return protected[cells] / np.maximum(self.w_target[cells], 1e-12)

    # ---------- القراءة ----------

    def region_of(self, i):
        return self._region_names[self.cert_region[i]]

    def grown_mask(self, cells):
        return self.cert_origin[np.asarray(cells, dtype=np.int64)] == ORIGINS.index("growth")

    def certificate(self, i):
        i = int(i)
        extra = self.cert_extra.get(i, {"lesson": None, "reason": "البنية الأولية", "purpose": ""})
        return {"id": i, "type": EXC if self.is_exc[i] else INH, "region": self.region_of(i),
                "born_step": int(self.cert_born[i]), "origin": ORIGINS[self.cert_origin[i]], **extra}

    def mean_ee_weight(self):
        return float(self.w[self.ee].mean()) if self.ee.any() else 0.0

    def dale_holds(self):
        exc_pre = self.is_exc[self.pre]
        return bool((self.w[exc_pre] >= 0).all() and (self.w[~exc_pre] <= 0).all())

    def describe(self, i):
        info = self.certificate(i)
        seconds = (self.t - info["born_step"]) * self.lif.dt / 1000.0
        info.update(inputs=int((self.post == i).sum()), outputs=int(self.out_degree[i]),
                    spikes=int(self.spike_count[i]),
                    rate_hz=round(float(self.spike_count[i]) / seconds, 2) if seconds else 0.0)
        return info

    @classmethod
    def from_dense(cls, net, normalize_every_ms=0):
        """نسخة متفرقة من شبكة المحرك القديم بنفس الوصلات والأوزان بالضبط (للتحقق من التطابق)."""
        s = cls(lif=net.lif, stdp=net.stdp_params, normalize_every_ms=normalize_every_ms)
        s.add_cells(net.n_exc, net.n_inh, "cortex", origin="initial")
        s.is_exc = net.is_exc.copy()
        posts, pres = np.nonzero(net.mask)
        s.add_synapses(pres, posts, net.W[posts, pres], reward=net.reward_mask[posts, pres])
        return s

    def memory_bytes(self):
        arrays = [self.pre, self.post, self.w, self.C, self.w_ref, self.ee, self.reward]
        return int(sum(a.nbytes for a in arrays))
