"""المرحلة 9: نافذة النضج الاختيارية — الخلية الأحدث أكثر لدونة. مطفأة افتراضياً فلا تغيّر النتائج."""
import unittest

import numpy as np

from nabd.network import SpikingNetwork
from nabd.stdp import STDP, STDPParams


def _potentiate(mat):
    """حدث تقوية واحد (pre ثم post) ويرجع الوزن الناتج، بمضاعف نضج اختياري."""
    s = STDP(2, 2, STDPParams(a_plus=0.1, a_minus=0.0, a3_plus=0.0, tau_plus=20.0, tau_minus=20.0))
    W = np.zeros((2, 2))
    mask = np.array([[False, True], [False, False]])     # الوصلة: post=0 ← pre=1
    s.apply(W, mask, np.array([False, True]), np.array([False, False]), maturation=mat)   # pre ينبض
    s.apply(W, mask, np.array([False, False]), np.array([True, False]), maturation=mat)   # post ينبض
    return W[0, 1]


class TestMaturation(unittest.TestCase):
    def test_maturation_scales_plasticity(self):
        base = _potentiate(None)
        old = _potentiate(np.array([1.0, 1.0]))          # نضج = 1 يعادل الإطفاء
        young = _potentiate(np.array([3.0, 1.0]))        # الخلية اللاحقة «صغيرة» ×3
        self.assertGreater(base, 0.0)
        self.assertAlmostEqual(base, old, places=12)     # maturation=ones == None
        self.assertAlmostEqual(young / base, 3.0, places=6)   # اللدونة تتضاعف بدقة

    def test_born_step_array_matches_certificates(self):
        net = SpikingNetwork(seed=1)
        self.assertTrue(np.all(net.born_step == 0))
        net.run(50)
        new = net.add_cells(3, 1, "cortex")
        self.assertTrue(np.all(net.born_step[new] == 50))
        for i in range(net.n):
            self.assertEqual(net.born_step[i], net.cells[i]["born_step"])

    def test_off_is_default_and_on_changes_learning(self):
        def final_W(maturation):
            net = SpikingNetwork(seed=5)
            net.run(200)
            young = net.add_cells(5, 1, "cortex")        # خلايا «صغيرة» وُلدت عند 200
            net.connect(np.arange(net.n), young, 0.8)    # وصلات داخلة وخارجة قوية
            net.connect(young, np.arange(net.n), 0.8)
            net.maturation = maturation
            net.mat_boost, net.mat_tau = 5.0, 1000.0
            rate = np.full(net.n, 400.0)
            rate[young] = 1500.0                          # ندفع الصغيرة بقوة حتى تنبض وتتعلم
            net.run(500, ext_rate_hz=rate, ext_amp=1.0)
            return net.W.copy()

        self.assertFalse(SpikingNetwork(seed=5).maturation)   # مطفأة افتراضياً
        W_off, W_on = final_W(False), final_W(True)
        self.assertFalse(np.allclose(W_off, W_on))            # التفعيل يغيّر التعلم فعلاً


if __name__ == "__main__":
    unittest.main()
