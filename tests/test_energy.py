"""المرحلة 4هـ: عدّاد العمليات التشابكية، والنوم الكفؤ."""
import unittest

import numpy as np

from nabd.brain import Brain
from nabd.course import Lesson, teach
from nabd.network import SpikingNetwork
from nabd.sleep import EFFICIENT_SLEEP, SleepParams, sleep


class TestSynapticOps(unittest.TestCase):
    def test_each_spike_costs_one_op_per_outgoing_synapse(self):
        net = SpikingNetwork(n_exc=3, n_inh=0, p_connect=0.0)
        net.connect([0], [1, 2], 1.0)  # الخلية 0 توصل خليتين
        times, ids = net.run(200, drive=np.array([30.0, 0.0, 0.0]), learn=False)
        spikes_0 = int((ids == 0).sum())
        spikes_other = int((ids != 0).sum())
        self.assertGreater(spikes_0, 0)
        self.assertEqual(spikes_other, 0)  # الوصلات ضعيفة وما تكفي توصلها للعتبة
        self.assertEqual(net.sop_count, 2 * spikes_0)

    def test_input_events_count_external_arrivals(self):
        net = SpikingNetwork(seed=1)
        net.run(100, 800.0, 0.8)
        # متوسط متوقع: 100 خلية × 100 ms × 0.8 حدث/ms = 8000
        self.assertGreater(net.input_events, 7000)
        self.assertLess(net.input_events, 9000)

    def test_pruning_updates_out_degree(self):
        net = SpikingNetwork(seed=1)
        before = net.out_degree.sum()
        weak = np.argwhere(net.mask_ee)[0]
        net.W[tuple(weak)] = 0.001
        net.prune(0.02)
        self.assertEqual(net.out_degree.sum(), before - 1)
        self.assertTrue(np.array_equal(net.out_degree, net.mask.sum(axis=0)))


class TestEfficientSleep(unittest.TestCase):
    def test_efficient_night_adds_no_time_and_still_protects(self):
        b = Brain(seed=1)
        teach(b, Lesson("A", "", {"a": list(range(20))}, repeats=5, important=True))
        t_before, sops_before = b.net.t, b.net.sop_count
        entry = sleep(b, EFFICIENT_SLEEP)
        self.assertEqual(b.net.t, t_before)
        self.assertEqual(b.net.sop_count, sops_before)
        self.assertGreater(entry["protected_synapses"], 0)
        self.assertEqual(entry["replayed"], ["A:a"])  # الذكرى تُثبّت حتى بدون إعادة تشغيل

    def test_old_default_keeps_full_length_night(self):
        b = Brain(seed=1)
        teach(b, Lesson("A", "", {"a": list(range(20))}, repeats=2))
        t_before = b.net.t
        sleep(b, SleepParams(replay=False))
        self.assertEqual(b.net.t - t_before, 5 * 1 * 150)  # 5 دورات × ذكرى × (50 + 100)


if __name__ == "__main__":
    unittest.main()
