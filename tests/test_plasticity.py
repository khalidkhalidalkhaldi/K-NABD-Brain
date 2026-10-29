"""المرحلة 2: القاعدة الثلاثية، العتبة المنزلقة، التعلم بالدوبامين، والنواقل العصبية."""
import math
import unittest
from dataclasses import replace

import numpy as np

from nabd.network import SpikingNetwork
from nabd.neuromod import Neuromodulators
from nabd.stdp import STDP, TRIPLET_HOMEOSTATIC, TRIPLET_VISUAL_CORTEX, bcm_threshold_hz

ONE = np.array([[False, False], [True, False]])  # وصلة واحدة: الخلية 0 → الخلية 1
NONE = np.zeros((2, 2), dtype=bool)


def poisson_pair(params, post_hz, pre_hz=10.0, seconds=20, seed=0, w0=1.0):
    """وصلة واحدة بمدخلين بواسون مستقلين. يرجع الوزن النهائي."""
    rng = np.random.default_rng(seed)
    rule = STDP(2, 2, params)
    W = np.array([[0.0, 0.0], [w0, 0.0]])
    for _ in range(seconds * 1000):
        pre = np.array([rng.random() < pre_hz / 1000, False])
        post = np.array([False, rng.random() < post_hz / 1000])
        rule.apply(W, ONE, pre, post)
    return W[1, 0]


class TestTriplet(unittest.TestCase):
    def test_threshold_matches_paper_parameters(self):
        # (A2- τ-) / (A3+ τ+ τy) بمعاملات Pfister & Gerstner 2006 جدول 3
        self.assertAlmostEqual(bcm_threshold_hz(TRIPLET_VISUAL_CORTEX),
                               7.1e-3 * 33.7 / (6.5e-3 * 16.8 * 0.114), places=6)

    def test_low_post_rate_depresses_high_rate_potentiates(self):
        self.assertLess(poisson_pair(TRIPLET_VISUAL_CORTEX, post_hz=5), 1.0)
        self.assertGreater(poisson_pair(TRIPLET_VISUAL_CORTEX, post_hz=50), 1.0)

    def test_sliding_threshold_turns_sustained_high_rate_into_depression(self):
        self.assertLess(poisson_pair(TRIPLET_HOMEOSTATIC, post_hz=50), 1.0)

    def test_sliding_threshold_needs_triplet_rule(self):
        with self.assertRaises(ValueError):
            STDP(2, 2, replace(TRIPLET_HOMEOSTATIC, a3_plus=0.0))


def rewarded_pairing(reward, delay_ms=50, pair=True):
    """اقتران سببي على وصلة دوبامين، ثم مكافأة بعد delay_ms. يرجع التغير في الوزن."""
    rule = STDP(2, 2)
    rule.set_reward_synapses(ONE)
    mod = Neuromodulators()
    W = np.array([[0.0, 0.0], [1.0, 0.0]])
    pre, post, quiet = np.array([True, False]), np.array([False, True]), np.zeros(2, dtype=bool)
    events = {0: (pre, quiet), 5: (quiet, post)} if pair else {}
    for t in range(3000):
        if t == 5 + delay_ms:
            mod.reward(reward)
        a, b = events.get(t, (quiet, quiet))
        rule.apply(W, NONE, a, b, dopamine=mod.dopamine)
        mod.step(1.0)
    return W[1, 0] - 1.0


class TestDopamine(unittest.TestCase):
    def test_no_dopamine_no_change(self):
        self.assertEqual(rewarded_pairing(0.0), 0.0)

    def test_reward_strengthens_punishment_weakens(self):
        self.assertGreater(rewarded_pairing(1.0), 0.0)
        self.assertLess(rewarded_pairing(-1.0), 0.0)

    def test_reward_without_activity_changes_nothing(self):
        self.assertEqual(rewarded_pairing(1.0, pair=False), 0.0)

    def test_late_reward_still_works_but_weaker(self):
        soon, late = rewarded_pairing(1.0, delay_ms=50), rewarded_pairing(1.0, delay_ms=1000)
        self.assertGreater(late, 0.0)
        self.assertLess(late, soon)

    def test_dopamine_decays(self):
        mod = Neuromodulators()
        mod.reward(1.0)
        for _ in range(200):
            mod.step(1.0)
        self.assertAlmostEqual(mod.dopamine, math.exp(-1), places=6)


class TestModulators(unittest.TestCase):
    def test_acetylcholine_scales_learning(self):
        changes = []
        for rate in (1.0, 2.0):
            rule = STDP(2, 2)
            W = np.array([[0.0, 0.0], [0.5, 0.0]])
            rule.apply(W, ONE, np.array([True, False]), np.zeros(2, dtype=bool), rate=rate)
            rule.apply(W, ONE, np.zeros(2, dtype=bool), np.array([False, True]), rate=rate)
            changes.append(W[1, 0] - 0.5)
        self.assertAlmostEqual(changes[1], 2 * changes[0])

    def test_noradrenaline_raises_input_gain(self):
        counts = []
        for gain in (1.0, 1.5):
            net = SpikingNetwork(n_exc=1, n_inh=0, p_connect=0.0)
            net.mod.noradrenaline = gain
            times, _ = net.run(1000, drive=12)  # 12 mV تحت العتبة، × 1.5 = 18 فوقها
            counts.append(times.size)
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[1], 0)


if __name__ == "__main__":
    unittest.main()
