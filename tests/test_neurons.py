"""سلوك الخلية الواحدة: الصمت بلا مدخل، منحنى التردد والتيار (F-I)، وفترة الراحة."""
import unittest

from nabd.network import SpikingNetwork


def single_neuron():
    return SpikingNetwork(n_exc=1, n_inh=0, p_connect=0.0)


class TestSingleNeuron(unittest.TestCase):
    def test_silent_without_input(self):
        net = single_neuron()
        times, _ = net.run(500)
        self.assertEqual(times.size, 0)
        self.assertEqual(net.v[0], net.lif.v_rest)

    def test_fi_curve(self):
        # العتبة أعلى من الراحة بـ 15 mV: دفع أقل من 15 ما يوصل، وأكثر منه يزيد معدل النبض
        counts = {}
        for drive in (0, 10, 14, 16, 20, 30, 40):
            net = single_neuron()
            times, _ = net.run(1000, drive=drive)
            counts[drive] = times.size
        self.assertEqual([counts[d] for d in (0, 10, 14)], [0, 0, 0])
        above = [counts[d] for d in (16, 20, 30, 40)]
        self.assertGreater(above[0], 0)
        self.assertEqual(above, sorted(above))
        self.assertEqual(len(set(above)), len(above))

    def test_refractory_limits_rate(self):
        # نبضة ثم خطوتا راحة: أقصى معدل نبضة كل 3 خطوات
        net = single_neuron()
        times, _ = net.run(30, drive=1000)
        self.assertEqual(times.tolist(), list(range(0, 30, 3)))


if __name__ == "__main__":
    unittest.main()
