"""المرحلة 2: المناطق السبع، المسارات، الاستقرار، والنمو داخل منطقة."""
import unittest

import numpy as np

from nabd.brain import REGIONS, Brain
from nabd.network import EXC, INH

BRAIN = Brain(seed=1)  # البناء ثابت؛ الاختبارات اللي تشغّل تبني نسختها


class TestAnatomy(unittest.TestCase):
    def test_seven_regions_each_80_20(self):
        self.assertEqual(len(BRAIN.regions), 7)
        for r in REGIONS:
            self.assertEqual(BRAIN.cells(r.name, EXC).size, 80)
            self.assertEqual(BRAIN.cells(r.name, INH).size, 20)

    def test_dale_and_basal_ganglia_output_is_inhibitory(self):
        net = BRAIN.net
        self.assertTrue(net.dale_holds())
        thal = BRAIN.cells("thalamus")
        bg_e, bg_i = BRAIN.cells("basal_ganglia", EXC), BRAIN.cells("basal_ganglia", INH)
        self.assertFalse(net.mask[np.ix_(thal, bg_e)].any())
        self.assertTrue(net.mask[np.ix_(thal, bg_i)].any())

    def test_dopamine_synapses_only_into_basal_ganglia(self):
        net = BRAIN.net
        rows, cols = np.nonzero(net.reward_mask)
        self.assertGreater(rows.size, 0)
        self.assertEqual({net.cells[i]["region"] for i in rows}, {"basal_ganglia"})
        self.assertEqual({net.cells[j]["region"] for j in cols}, {"sensory_cortex", "prefrontal"})

    def test_cell_explains_itself_and_its_region(self):
        info = BRAIN.describe(int(BRAIN.cells("hippocampus", EXC)[0]))
        self.assertEqual((info["region_title"], info["origin"]), ("الحُصين", "initial"))
        self.assertIn("ذكريات", info["region_role"])
        region = BRAIN.explain_region("amygdala")
        self.assertIn("thalamus", region["inputs_from"])
        self.assertEqual((region["exc"], region["inh"], region["grown"]), (80, 20, 0))


class TestActivity(unittest.TestCase):
    def test_all_regions_stable(self):
        b = Brain(seed=2)
        times, ids = b.run(2000)
        for name, rate in b.region_rates(times, ids, 2000).items():
            self.assertGreater(rate, 1.0, name)
            self.assertLess(rate, 60.0, name)
        self.assertTrue(b.net.dale_holds())

    def test_same_seed_same_brain(self):
        a, b = Brain(seed=3), Brain(seed=3)
        ta, ia = a.run(200)
        tb, ib = b.run(200)
        self.assertTrue(np.array_equal(a.net.W, b.net.W))
        self.assertTrue(np.array_equal(ta, tb) and np.array_equal(ia, ib))

    def test_grown_cells_join_their_region(self):
        b = Brain(seed=4)
        b.run(100)
        new = b.grow("hippocampus", 8, 2, lesson="درس 1", reason="اختبار")
        self.assertEqual(b.cells("hippocampus").size, 110)
        self.assertEqual(b.explain_region("hippocampus")["grown"], 10)
        self.assertTrue(all(b.net.cells[i]["born_step"] == 100 for i in new))
        self.assertTrue(all(b.net.mask[i].any() for i in new))  # كل خلية جديدة لها مدخل
        times, ids = b.run(1000)
        self.assertGreater(np.isin(ids, new).sum(), 0)  # وتنبض فعلاً
        self.assertTrue(b.net.dale_holds())


if __name__ == "__main__":
    unittest.main()
