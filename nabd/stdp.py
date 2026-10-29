"""تعلّم STDP (اللدونة المعتمدة على توقيت النبضات)، بنوعين:

1. هيبّي مباشر: إذا نبضت السابقة قبل اللاحقة تقوى الوصلة فوراً، وإذا نبضت بعدها تضعف.
2. مشروط بالدوبامين (ثلاثي العوامل، Izhikevich 2007): STDP يترك «أثر أهلية» على الوصلة
   يتلاشى خلال ثوانٍ، والوزن ما يتغير إلا إذا وصل دوبامين (مكافأة أو عقاب) قبل ما يتلاشى الأثر.

التطبيق بآثار (traces) تتلاشى أسّياً، وهي الطريقة القياسية في المحاكاة.

القاعدة الثنائية (a3_plus = 0) تُضعف الوصلات لما تكون النبضات سريعة، والتجارب على الدماغ
تبيّن العكس. القاعدة الثلاثية (Pfister & Gerstner 2006) تضيف أثراً بطيئاً للخلية اللاحقة:
التقوية تكبر كل ما كانت اللاحقة نشطة مؤخراً. النتيجة: تحت حوالي 19 Hz تضعف الوصلات، وفوقها
تقوى (عتبة شبيهة بنظرية BCM)، فالدرس اللي ينشّط الخلايا بقوة يقوّي مساره.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class STDPParams:
    a_plus: float = 0.01      # mV: تقوية ثنائية لكل اقتران (A2+)
    a_minus: float = 0.012    # mV: إضعاف ثنائي (A2-)، أكبر قليلاً للاستقرار
    tau_plus: float = 20.0    # ms
    tau_minus: float = 20.0   # ms
    a3_plus: float = 0.0      # mV: تقوية ثلاثية (A3+). صفر = القاعدة الثنائية
    tau_y: float = 114.0      # ms: الأثر البطيء للخلية اللاحقة (للقاعدة الثلاثية)
    w_max: float = 2.0        # mV: سقف الوزن
    dt: float = 1.0           # ms
    tau_elig: float = 1000.0  # ms: عمر أثر الأهلية (Izhikevich 2007 استخدم حوالي ثانية)
    lr_dopamine: float = 0.01  # تحويل (دوبامين × أهلية) إلى تغيير وزن لكل خطوة
    # عتبة منزلقة (Pfister & Gerstner 2006: ضرب A2- في (متوسط المعدل/ρ0)^2). صفر = مطفأة.
    # الخلية اللي معدلها أعلى من الهدف ترتفع عتبتها فتميل للإضعاف، والعكس: هذا يمنع الانفجار.
    target_rate_hz: float = 0.0
    tau_homeo: float = 1000.0  # ms: زمن متوسط معدل كل خلية (اختيارنا)


# Pfister & Gerstner 2006، جدول 3: القشرة البصرية، all-to-all، النموذج المصغّر
# (A2+ = 0، A3- = 0). القيم الأصلية بلا وحدة، هنا نقرأها mV على نفس مقياس المرحلة 1.
TRIPLET_VISUAL_CORTEX = STDPParams(a_plus=0.0, a_minus=7.1e-3, tau_plus=16.8, tau_minus=33.7,
                                   a3_plus=6.5e-3, tau_y=114.0)
# نفسها مع العتبة المنزلقة: نقطة التوازن 10 Hz
TRIPLET_HOMEOSTATIC = replace(TRIPLET_VISUAL_CORTEX, target_rate_hz=10.0)


def bcm_threshold_hz(p):
    """معدل نبض اللاحقة اللي فوقه تقوى الوصلة وتحته تضعف (لمدخل بواسون عشوائي)."""
    if p.a3_plus == 0:
        return float("inf") if p.a_minus * p.tau_minus > p.a_plus * p.tau_plus else 0.0
    return (p.a_minus * p.tau_minus - p.a_plus * p.tau_plus) / (p.a3_plus * p.tau_plus * p.tau_y / 1000.0)


class STDP:
    def __init__(self, n_pre, n_post, params=None):
        self.p = params or STDPParams()
        self.x_pre = np.zeros(n_pre)
        self.y_post = np.zeros(n_post)
        self.y2_post = np.zeros(n_post)
        self._decay_pre = np.exp(-self.p.dt / self.p.tau_plus)
        self._decay_post = np.exp(-self.p.dt / self.p.tau_minus)
        self._decay_post2 = np.exp(-self.p.dt / self.p.tau_y)
        self._decay_elig = np.exp(-self.p.dt / self.p.tau_elig)
        self.homeostatic = self.p.target_rate_hz > 0
        if self.homeostatic:
            if self.p.a3_plus <= 0:
                raise ValueError("العتبة المنزلقة تحتاج القاعدة الثلاثية (a3_plus > 0)")
            # ρ0 بحيث العتبة تساوي المعدل نفسه عند الهدف: θ0 (r/ρ0)^2 = r عند r = الهدف
            self._rho0 = np.sqrt(self.p.target_rate_hz * bcm_threshold_hz(self.p))
        self.rate_avg = np.full(n_post, self.p.target_rate_hz)
        # وصلات الدوبامين مخزنة كقائمة (صف، عمود) مع أثر أهلية لكل وصلة
        self.reward_rows = np.array([], dtype=int)
        self.reward_cols = np.array([], dtype=int)
        self.eligibility = np.array([])

    def grow(self, k):
        """خلايا جديدة تنضاف في آخر الشبكة (للشبكات المربعة)."""
        self.x_pre = np.concatenate([self.x_pre, np.zeros(k)])
        self.y_post = np.concatenate([self.y_post, np.zeros(k)])
        self.y2_post = np.concatenate([self.y2_post, np.zeros(k)])
        self.rate_avg = np.concatenate([self.rate_avg, np.full(k, self.p.target_rate_hz)])

    def set_reward_synapses(self, reward_mask):
        """يحدد أي الوصلات تتعلم بالدوبامين، ويحتفظ بأثر الأهلية للوصلات القديمة."""
        old = np.zeros(reward_mask.shape)
        old[self.reward_rows, self.reward_cols] = self.eligibility
        self.reward_rows, self.reward_cols = np.nonzero(reward_mask)
        self.eligibility = old[self.reward_rows, self.reward_cols]

    def apply(self, W, mask, pre_spikes, post_spikes, rate=1.0, dopamine=0.0, plasticity=None,
              maturation=None, weights=True):
        """يعدّل W في مكانها (الصفوف = اللاحقة، الأعمدة = السابقة).

        mask = الوصلات الهيبّية المباشرة. rate = مضاعف سرعة التعلم (الأسيتيل كولين).
        dopamine = مستوى الدوبامين الحالي لوصلات المكافأة.
        plasticity = مصفوفة 0..1 لكل وصلة (1 = حرة، 0 = محمية تماماً). None = كلها حرة.
        maturation = متجه لكل خلية لاحقة (post): مضاعف لدونة حسب عمرها (نافذة النضج). None = مطفأ.
          الأساس: الخلايا حديثة الولادة أكثر لدونة لفترة ثم تنضج (adult-born neurons). اختياري.
        weights = False: الآثار (والأهلية والمعدل المتوسط) تمشي بنفس المسار بالضبط، لكن ولا وزن يتغير
          (المرحلة 14: «أوزان مجمّدة والآثار تضمحل»، لفصل اضمحلال الآثار عن تعلّم الأوزان).
        """
        p = self.p
        self.x_pre *= self._decay_pre
        self.y_post *= self._decay_post
        self.y2_post *= self._decay_post2
        self.eligibility *= self._decay_elig
        pre = pre_spikes.astype(float)
        post = post_spikes.astype(float)
        rows = np.flatnonzero(post)
        cols = np.flatnonzero(pre)
        # تقوية كل خلية لاحقة: الثنائية + الثلاثية (حسب نشاطها الحديث قبل هذي النبضة)
        a_plus_post = p.a_plus + p.a3_plus * self.y2_post
        # إضعاف كل خلية لاحقة: ثابت، أو مضروب في (معدلها/ρ0)^2 مع العتبة المنزلقة
        if self.homeostatic:
            minus_post = p.a_minus * (self.rate_avg / self._rho0) ** 2
        else:
            minus_post = np.full(self.y_post.size, p.a_minus)
        a_minus_post = rate * minus_post

        # نحسب فقط صفوف وأعمدة الخلايا اللي نبضت (أسرع بكثير من المصفوفة كاملة)
        if weights and rows.size:
            sub = W[rows]
            dw = (rate * a_plus_post[rows, None] * self.x_pre[None, :]
                  - a_minus_post[rows, None] * self.y_post[rows, None] * pre[None, :])
            if plasticity is not None:
                dw = dw * plasticity[rows]
            if maturation is not None:
                dw = dw * maturation[rows, None]
            W[rows] = np.where(mask[rows], np.clip(sub + dw, 0.0, p.w_max), sub)
        if weights and cols.size:
            y = a_minus_post * self.y_post
            y[rows] = 0.0  # هذي الصفوف أخذت تحديثها كاملاً فوق
            if maturation is not None:
                y = y * maturation   # الخلية الأحدث تضعف وصلاتها أسرع أيضاً (أكثر تقلّباً)
            sub = W[:, cols]
            dw = y[:, None] if plasticity is None else y[:, None] * plasticity[:, cols]
            W[:, cols] = np.where(mask[:, cols], np.clip(sub - dw, 0.0, p.w_max), sub)

        if self.eligibility.size:
            r, c = self.reward_rows, self.reward_cols
            if rows.size or cols.size:
                self.eligibility += (a_plus_post[r] * post[r] * self.x_pre[c]
                                     - minus_post[r] * self.y_post[r] * pre[c])
            if weights and abs(dopamine) > 1e-9:
                dw = rate * p.lr_dopamine * dopamine * self.eligibility
                if plasticity is not None:
                    dw = dw * plasticity[r, c]
                if maturation is not None:
                    dw = dw * maturation[r]
                W[r, c] = np.clip(W[r, c] + dw, 0.0, p.w_max)

        if self.homeostatic:
            self.rate_avg += (post * (1000.0 / p.dt) - self.rate_avg) * (p.dt / p.tau_homeo)
        self.x_pre += pre
        self.y_post += post
        self.y2_post += post
