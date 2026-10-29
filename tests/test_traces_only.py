"""المرحلة 14: وضع «الآثار فقط» — آثار STDP تمشي وتضمحل بنفس المسار، والأوزان مجمّدة تماماً.
المرحلة 15: وضع «بلا STDP» — كالمعتاد (التطبيع و EWC) ما عدا تغيير STDP للأوزان، وخياره في الدروس."""
import unittest

import numpy as np

from nabd.brain import Brain
from nabd.course import Lesson, teach
from nabd.network import NO_STDP, TRACES_ONLY, SpikingNetwork, learn_flags
from nabd.stdp import STDP, STDPParams


def _two_steps(weights):
    """pre ينبض ثم post ينبض (حدث تقوية)، ويرجع (W، آثار STDP بعد الخطوتين)."""
    s = STDP(2, 2, STDPParams(a_plus=0.1, a_minus=0.05, a3_plus=0.05, tau_plus=20.0, tau_minus=20.0))
    W = np.full((2, 2), 0.3)
    mask = np.array([[False, True], [True, False]])
    s.apply(W, mask, np.array([False, True]), np.array([False, False]), weights=weights)
    s.apply(W, mask, np.array([False, False]), np.array([True, False]), weights=weights)
    return W, (s.x_pre.copy(), s.y_post.copy(), s.y2_post.copy())


class TestTracesOnly(unittest.TestCase):
    def test_stdp_traces_identical_but_weights_frozen(self):
        W_on, tr_on = _two_steps(True)
        W_off, tr_off = _two_steps(False)
        self.assertFalse(np.allclose(W_on, 0.3))           # التعلّم العادي غيّر الوزن
        self.assertTrue(np.all(W_off == 0.3))              # الآثار فقط: ولا وزن تغيّر
        for a, b in zip(tr_on, tr_off):                    # والآثار نفسها بالضبط
            np.testing.assert_array_equal(a, b)

    def test_network_traces_mode_freezes_weights_and_norm_but_traces_decay(self):
        net = SpikingNetwork(seed=3, normalize_every_ms=10)
        net.run(200, ext_rate_hz=800.0, ext_amp=1.0, learn=True)    # نبني آثاراً
        W0 = net.W.copy()
        y2_0 = net.stdp.y2_post.copy()
        self.assertGreater(y2_0.max(), 0.0)
        net.run(300, learn=TRACES_ONLY)                              # راحة: بلا مدخل
        np.testing.assert_array_equal(net.W, W0)                     # بلا STDP ولا تطبيع
        self.assertLess(net.stdp.y2_post.max(), y2_0.max())          # الآثار اضمحلت
        net.run(300, learn=False)                                    # المطفأ القديم: الآثار مجمّدة
        y2_1 = net.stdp.y2_post.copy()
        net.run(300, learn=False)
        np.testing.assert_array_equal(net.stdp.y2_post, y2_1)

    def test_brain_passes_traces_mode(self):
        b = Brain(seed=4)
        b.run(200)
        W0 = b.net.W.copy()
        b.run(200, learn=TRACES_ONLY)
        np.testing.assert_array_equal(b.net.W, W0)

    def test_mode_validation_and_sparse_guard(self):
        self.assertEqual(learn_flags(True), (True, True))
        self.assertEqual(learn_flags(False), (False, False))
        self.assertEqual(learn_flags(TRACES_ONLY), (False, False))
        self.assertEqual(learn_flags(NO_STDP), (False, True))
        with self.assertRaises(ValueError):
            learn_flags("weights")
        b = Brain(seed=1, engine="sparse")
        with self.assertRaises(NotImplementedError):
            b.run(5, learn=TRACES_ONLY)
        with self.assertRaises(ValueError):
            Brain(seed=1, engine="sparse", lesson_rest=NO_STDP)
        with self.assertRaises(ValueError):
            Brain(seed=1, lesson_rest="sleep")

    def test_no_stdp_equals_traces_plus_scheduled_normalization(self):
        """NO_STDP بلا EWC = إجراء المرحلة 14 اليدوي (آثار فقط + تطبيع بجدوله) بالضبط، حرفاً بحرف."""
        def drive(net):
            net.run(150, ext_rate_hz=900.0, ext_amp=1.0, learn=True)
        a = SpikingNetwork(seed=7, normalize_every_ms=10)
        b = SpikingNetwork(seed=7, normalize_every_ms=10)
        drive(a)
        drive(b)
        a.run(95, ext_rate_hz=300.0, ext_amp=1.0, learn=NO_STDP)
        for _ in range(95):
            b.run(1, ext_rate_hz=300.0, ext_amp=1.0, learn=TRACES_ONLY)
            if b.t % b._normalize_steps == 0:
                b.normalize_incoming()
        np.testing.assert_array_equal(a.W, b.W)
        np.testing.assert_array_equal(a.stdp.y2_post, b.stdp.y2_post)

    def test_lesson_rest_option_default_and_effect(self):
        self.assertIs(Brain(seed=2).rest_learn(), True)                 # الافتراضي = تعلّم كامل
        self.assertEqual(Brain(seed=2, lesson_rest=NO_STDP).rest_learn(), NO_STDP)
        lesson = Lesson("L", "نمط", {"p": list(range(20))}, repeats=3)
        W = {}
        for mode in ("learn", NO_STDP):
            b = Brain(seed=2, lesson_rest=mode)
            b.run(200)
            teach(b, lesson)
            W[mode] = b.net.W.copy()
        self.assertFalse(np.allclose(W["learn"], W[NO_STDP]))          # الخيار يغيّر التعلّم فعلاً


if __name__ == "__main__":
    unittest.main()
