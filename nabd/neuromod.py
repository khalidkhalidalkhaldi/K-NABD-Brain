"""النواقل العصبية الأربعة.

الإطار: Doya 2002 (Metalearning and neuromodulation)، اللي يربط كل ناقل بمعامل في التعلم:
- الدوبامين = خطأ التنبؤ بالمكافأة. هنا: إشارة مكافأة/عقاب تتلاشى، تحوّل آثار الأهلية إلى تعلم.
- الأسيتيل كولين = سرعة تحديث الذاكرة. هنا: مضاعف سرعة التعلم (يرتفع وقت الدرس = انتباه).
  (Hasselmo: عالٍ وقت اليقظة والتعلم، ومنخفض وقت النوم للتثبيت؛ يُستخدم في المرحلة 3.)
- النورأدرينالين = الاستكشاف عند Doya، وتضخيم الإشارة عند Aston-Jones & Cohen 2005.
  هنا: مضاعف لقوة المدخل الخارجي (اليقظة). الاستكشاف في اختيار الفعل يُضاف في المرحلة 5.
- السيروتونين = أفق الزمن للمكافأة (الصبر). محجوز للمرحلة 5 (الإدمان والقرار)، لا يؤثر الآن.

هذا ربط مبسّط من خيارات عدة ممكنة، وليس وصفاً كاملاً لما تفعله هذه النواقل.
"""
import math
from dataclasses import dataclass


@dataclass
class Neuromodulators:
    dopamine: float = 0.0
    acetylcholine: float = 1.0
    noradrenaline: float = 1.0
    serotonin: float = 1.0
    tau_dopamine: float = 200.0  # ms: تلاشي الدوبامين (Izhikevich 2007 استخدم 200 ms)

    def reward(self, amount):
        """مكافأة (موجب) أو عقاب (سالب)."""
        self.dopamine += amount

    def step(self, dt):
        self.dopamine *= math.exp(-dt / self.tau_dopamine)

    def levels(self):
        return {"dopamine": self.dopamine, "acetylcholine": self.acetylcholine,
                "noradrenaline": self.noradrenaline, "serotonin": self.serotonin}
