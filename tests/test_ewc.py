"""المرحلة 4ب: خط المقارنة بطريقة EWC (أهمية MAS المحلية + شد للمرساة)."""
import unittest

import numpy as np

from nabd.brain import Brain
from nabd.course import Lesson, teach
from nabd.network import SpikingNetwork


class TestEWC(unittest.TestCase):
    def test_importance_accumulates_and_anchor_moves(self):
        net = SpikingNetwork(seed=1)
        omega = np.ones((net.n, net.n))
        net.ewc_consolidate(omega)
        net.ewc_consolidate(omega)
        self.assertTrue(np.allclose(net.importance[net.mask_ee], 2.0))
        self.assertEqual(net.importance[~net.mask_ee].sum(), 0.0)
        self.assertTrue(np.array_equal(net.anchor, net.W))

    def test_pull_back_toward_anchor_keeps_dale(self):
        net = SpikingNetwork(seed=1)
        net.ewc_lambda = 0.5
        net.ewc_consolidate(np.ones((net.n, net.n)))
        anchor = net.anchor.copy()
        net.W[net.mask_ee] += 0.3
        net.step(learn=True)
        dist = np.abs(net.W - anchor)[net.mask_ee].mean()
        self.assertLess(dist, 0.3 * 0.6)
        self.assertTrue(net.dale_holds())

    def test_teach_records_hebbian_importance(self):
        b = Brain(seed=1, ewc_lambda=0.01)
        teach(b, Lesson("A", "", {"a": list(range(20))}, repeats=2))
        imp = b.net.importance
        self.assertAlmostEqual(float(imp.max()), 1.0)
        self.assertGreater(imp[b.net.mask_ee].mean(), 0.0)
        self.assertTrue(np.array_equal(b.net.anchor, b.net.W))  # المرساة = نهاية الدرس

    def test_off_by_default(self):
        b = Brain(seed=1)
        teach(b, Lesson("A", "", {"a": list(range(20))}, repeats=1))
        self.assertEqual(b.net.importance.sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
