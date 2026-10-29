"""المرحلة 3: الوسم، التثبيت، الحماية من التغيير، التطبيع مع المحمي، والتقليم."""
import unittest

import numpy as np

from nabd.network import SpikingNetwork


def tagged_net():
    """شبكة صغيرة، وصلات الخلية 0 الخارجة قويت 0.4 mV منذ آخر نوم."""
    net = SpikingNetwork(seed=1)
    out0 = net.mask_ee[:, 0]
    net.W[out0, 0] += 0.4
    return net, out0


class TestConsolidation(unittest.TestCase):
    def test_tags_are_growth_since_last_sleep(self):
        net, out0 = tagged_net()
        self.assertTrue(np.allclose(net.tags()[out0, 0], 0.4))
        self.assertEqual(net.tags()[:, 1:].sum(), 0.0)
        net.reset_tags()
        self.assertEqual(net.tags().sum(), 0.0)

    def test_consolidate_protects_only_tagged_synapses_of_the_memory(self):
        net, out0 = tagged_net()
        net.W[net.mask_ee[:, 1], 1] += 0.4  # الخلية 1 موسومة لكنها مو من الذكرى
        made = net.consolidate([0], level=0.9, tag_full_mv=0.3)
        self.assertEqual(made, int(out0.sum()))
        self.assertTrue(np.allclose(net.C[out0, 0], 0.9))
        self.assertEqual(net.C[:, 1].sum(), 0.0)
        net.consolidate([0], level=0.5)  # الحماية ما تنقص
        self.assertTrue(np.allclose(net.C[out0, 0], 0.9))

    def test_small_tag_gives_partial_protection(self):
        net, out0 = tagged_net()
        net.consolidate([0], level=1.0, tag_full_mv=0.8)
        self.assertTrue(np.allclose(net.C[out0, 0], 0.5))

    def test_protected_synapses_change_less(self):
        changes = []
        for protect in (False, True):
            net, out0 = tagged_net()
            if protect:
                net.consolidate([0], level=0.9)
            before = net.W.copy()
            net.run(500, 800.0, 0.8)
            changes.append(np.abs(net.W - before)[out0, 0].mean())
        self.assertLess(changes[1], 0.2 * changes[0])

    def test_normalization_keeps_protected_and_hits_target(self):
        net, out0 = tagged_net()
        net.consolidate([0], level=1.0)
        protected = net.W[out0, 0].copy()
        net.W[net.mask_ee] *= np.where(net.C[net.mask_ee] > 0, 1.0, 1.3)
        net.normalize_incoming()
        self.assertTrue(np.allclose(net.W[out0, 0], protected))
        rows = net.w_target > protected.max()  # الخلايا اللي هدفها أكبر من الجزء المحمي
        ee_in = np.where(net.mask_ee, net.W, 0.0).sum(axis=1)
        self.assertTrue(np.allclose(ee_in[rows], net.w_target[rows]))

    def test_prune_removes_only_weak_unprotected(self):
        net, out0 = tagged_net()
        net.consolidate([0], level=1.0)
        weak_free = net.mask_ee & (net.C == 0)
        i, j = np.argwhere(weak_free)[0]
        net.W[i, j] = 0.001
        k = np.flatnonzero(out0)[0]
        net.W[k, 0] = 0.001  # ضعيفة لكن محمية
        target_before = net.w_target[i]
        pruned = net.prune(0.02)
        self.assertGreaterEqual(pruned, 1)
        self.assertFalse(net.mask[i, j])
        self.assertTrue(net.mask[k, 0])
        self.assertAlmostEqual(net.w_target[i], target_before - 0.001)
        self.assertTrue(net.dale_holds())

    def test_growth_does_not_touch_protected_weights(self):
        net, out0 = tagged_net()
        net.consolidate([0], level=1.0)
        protected = (net.W * net.C).copy()
        new = net.add_cells(8, 2, "cortex", origin="growth")
        net.connect(np.arange(net.n), new, 0.1)
        net.connect(new, np.arange(100), 0.1)
        self.assertTrue(np.array_equal((net.W * net.C)[:100, :100], protected))


if __name__ == "__main__":
    unittest.main()
