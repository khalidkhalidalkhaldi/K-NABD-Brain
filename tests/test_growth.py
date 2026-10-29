"""المرحلة 2: خلايا جديدة بشهادة ميلاد، ووصلات بعد البناء، والتطبيع التشابكي."""
import unittest

import numpy as np

from nabd.network import EXC, INH, SpikingNetwork


class TestGrowth(unittest.TestCase):
    def test_new_cells_get_a_birth_certificate(self):
        net = SpikingNetwork(seed=1)
        net.run(50)
        new = net.add_cells(3, 1, "hippocampus", lesson="الأرقام", reason="الدرس يحتاج سعة",
                            purpose="تمثيل الرقم 7")
        self.assertEqual(new.tolist(), [100, 101, 102, 103])
        cert = net.cells[101]
        self.assertEqual((cert["origin"], cert["lesson"], cert["region"], cert["born_step"]),
                         ("growth", "الأرقام", "hippocampus", 50))
        self.assertEqual(cert["reason"], "الدرس يحتاج سعة")
        self.assertEqual([net.cells[i]["type"] for i in new], [EXC, EXC, EXC, INH])

    def test_growth_keeps_old_connections(self):
        net = SpikingNetwork(seed=1)
        before = net.W.copy()
        net.add_cells(5, 2, "cortex")
        self.assertTrue(np.array_equal(net.W[:100, :100], before))
        self.assertFalse(net.mask[100:].any() or net.mask[:, 100:].any())

    def test_connect_respects_dale_and_targets(self):
        net = SpikingNetwork(seed=1)
        new = net.add_cells(5, 2, "cortex")
        target_before = net.w_target.copy()
        made = net.connect(np.arange(net.n), new, 0.5)
        self.assertGreater(made, 0)
        self.assertTrue(net.dale_holds())
        self.assertFalse(net.mask[new, new].any())  # لا وصلة ذاتية
        ee_in = np.where(net.mask_ee, net.W, 0.0).sum(axis=1)
        self.assertTrue(np.allclose(net.w_target[new], ee_in[new]))
        self.assertTrue(np.array_equal(net.w_target[:100], target_before[:100]))

    def test_normalization_restores_incoming_totals(self):
        net = SpikingNetwork(seed=1)
        net.W[net.mask_ee] *= 1.3
        net.normalize_incoming()
        ee_in = np.where(net.mask_ee, net.W, 0.0).sum(axis=1)
        self.assertTrue(np.allclose(ee_in, net.w_target))
        self.assertTrue(net.dale_holds())


if __name__ == "__main__":
    unittest.main()
