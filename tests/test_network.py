"""الشبكة: نسبة 80/20، مبدأ Dale، الاستقرار، التكرار بنفس البذرة، وتأثير التعلم."""
import unittest

import numpy as np

from experiments.phase1_demo import EXT_AMP, EXT_RATE_HZ
from nabd.network import EXC, INH, SpikingNetwork


def run(seed=1, steps=1000, learn=True):
    net = SpikingNetwork(seed=seed)
    times, ids = net.run(steps, EXT_RATE_HZ, EXT_AMP, learn=learn)
    return net, times, ids


class TestNetwork(unittest.TestCase):
    def test_default_ratio_is_80_20(self):
        net = SpikingNetwork()
        types = [c["type"] for c in net.cells]
        self.assertEqual(types.count(EXC), 80)
        self.assertEqual(types.count(INH), 20)

    def test_dale_principle_holds_after_learning(self):
        net, _, _ = run()
        ne = net.n_exc
        self.assertTrue((net.W[:, :ne] >= 0).all())
        self.assertTrue((net.W[:, ne:] <= 0).all())
        self.assertTrue((np.diag(net.W) == 0).all())
        self.assertTrue((net.W[~net.mask] == 0).all())

    def test_activity_is_stable(self):
        # لا صامتة ولا منفجرة: معدل المنشّطة بين 1 و 50 Hz على عدة بذور
        for seed in (1, 2, 3):
            net, _, ids = run(seed=seed)
            rate = (ids < net.n_exc).sum() / (net.n_exc * 1.0)
            self.assertGreater(rate, 1.0)
            self.assertLess(rate, 50.0)

    def test_same_seed_same_result(self):
        _, t1, i1 = run(seed=7, steps=300)
        _, t2, i2 = run(seed=7, steps=300)
        _, t3, i3 = run(seed=8, steps=300)
        self.assertTrue(np.array_equal(t1, t2) and np.array_equal(i1, i2))
        self.assertFalse(np.array_equal(i1, i3) and np.array_equal(t1, t3))

    def test_learning_changes_only_when_enabled(self):
        frozen, _, _ = run(learn=False)
        w0 = SpikingNetwork(seed=1).W
        self.assertTrue(np.array_equal(frozen.W, w0))
        learned, _, _ = run(learn=True)
        self.assertFalse(np.array_equal(learned.W, w0))

    def test_cell_describes_itself(self):
        net, _, ids = run(steps=500)
        info = net.describe(85)
        self.assertEqual(info["type"], INH)
        self.assertEqual(info["spikes"], int((ids == 85).sum()))
        self.assertEqual(info["inputs"], int(net.mask[85].sum()))


if __name__ == "__main__":
    unittest.main()
