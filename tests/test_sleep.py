"""المرحلة 3: النوم، والتثبيت يقلل النسيان، والنمو المقيّد بشهادة ميلاد."""
import unittest

import numpy as np

from nabd.brain import Brain, GrowthPolicy
from nabd.course import Lesson, recall, response, teach
from nabd.memory import ARCHIVE, WORKING
from nabd.network import EXC
from nabd.sleep import SleepParams, sleep

A, B, D = list(range(0, 20)), list(range(20, 40)), list(range(60, 80))


def selectivity(b, pattern):
    return response(b, pattern) - response(b, D)


class TestSleep(unittest.TestCase):
    def test_night_is_logged_and_state_restored(self):
        b = Brain(seed=1)
        teach(b, Lesson("A", "", {"a": A}, repeats=5))
        bg = b.background_hz
        entry = sleep(b)
        self.assertEqual((entry["night"], entry["replayed"]), (1, ["A:a"]))
        self.assertGreater(entry["protected_synapses"], 0)
        self.assertEqual((b.background_hz, b.net.mod.acetylcholine), (bg, 1.0))
        self.assertEqual(b.net.tags().sum(), 0.0)
        thalamus_a = b.cells("thalamus", EXC)[A]
        self.assertGreater(b.net.C[:, thalamus_a].max(), 0.0)
        self.assertEqual(b.net.C[:, b.cells("thalamus", EXC)[D]].max(), 0.0)
        self.assertTrue(b.net.dale_holds())

    def test_consolidation_reduces_forgetting(self):
        # تعلم A ثم B: مع نوم وحماية قوية يتذكر A أكثر بكثير من بدون نوم
        kept = {}
        for name, with_sleep in (("no_sleep", False), ("sleep", True)):
            b = Brain(seed=1)
            b.run(500)
            teach(b, Lesson("A", "", {"a": A}, repeats=20, important=True))
            peak = selectivity(b, A)
            sleep(b) if with_sleep else b.run(750)
            teach(b, Lesson("B", "", {"b": B}, repeats=20, important=True))
            kept[name] = selectivity(b, A) / peak
        self.assertGreater(kept["sleep"], kept["no_sleep"] + 0.2)

    def test_archive_and_recall(self):
        b = Brain(seed=2, archive_after_nights=1)
        teach(b, Lesson("A", "", {"a": A}, repeats=2))
        sleep(b)
        m = b.memories.get("A:a")
        self.assertEqual(m.tier, ARCHIVE)
        self.assertEqual(b.memories.to_replay(), [])
        recall(b, "A:a")
        self.assertEqual(m.tier, WORKING)


class TestAblationSwitches(unittest.TestCase):
    def test_all_tagged_scope_protects_without_memory_patterns(self):
        b = Brain(seed=1)
        teach(b, Lesson("A", "", {"all": []}, repeats=5, important=True))  # ذكرى بلا نمط
        entry = sleep(b, SleepParams(replay=False, consolidate_scope="all_tagged"))
        self.assertGreater(entry["protected_synapses"], 0)
        self.assertGreater(b.net.C.max(), 0.0)
        self.assertLessEqual(b.net.C.max(), 0.95)  # مستوى الذكرى الأساسية
        memory_scope = Brain(seed=1)
        teach(memory_scope, Lesson("A", "", {"all": []}, repeats=5, important=True))
        self.assertEqual(sleep(memory_scope, SleepParams(replay=False))["protected_synapses"], 0)

    def test_plain_normalization_scales_protected_too(self):
        b = Brain(seed=2)
        teach(b, Lesson("A", "", {"a": A}, repeats=5, important=True))
        sleep(b, SleepParams(replay=False))
        net = b.net
        protected = net.mask_ee & (net.C > 0)
        net.W[net.mask_ee] *= 1.2
        before = net.W[protected].copy()
        net.protection_aware_norm = False
        net.normalize_incoming()
        self.assertFalse(np.allclose(net.W[protected], before))


class TestGrowth(unittest.TestCase):
    def test_growth_waits_for_capacity_then_grows_with_certificate(self):
        b = Brain(seed=3, growth=GrowthPolicy(max_committed=0.01))
        teach(b, Lesson("A", "", {"a": A}, repeats=10, important=True))
        self.assertEqual(b.growth_log, [])  # المنطقة فاضية: ما يحتاج ينمو
        sleep(b)
        protected_before = (b.net.W * b.net.C).copy()
        n_before = b.net.n
        teach(b, Lesson("B", "", {"b": B}, repeats=1))
        self.assertEqual(len(b.growth_log), 1)
        new = b.growth_log[0]["cells"]
        self.assertEqual(len(new), 20)
        cert = b.net.cells[new[0]]
        self.assertEqual((cert["origin"], cert["lesson"], cert["region"]), ("growth", "B", "sensory_cortex"))
        self.assertIn("السعة", cert["reason"])
        self.assertEqual(b.memories.get("B:b").cells, new)
        # النمو والدرس ما مسّا الجزء المحمي إلا بقدر ما يسمح به (1 − الحماية)
        old = np.ix_(range(n_before), range(n_before))
        drift = np.abs((b.net.W * b.net.C)[old] - protected_before)[protected_before > 0]
        self.assertLess(drift.mean(), 0.05)


if __name__ == "__main__":
    unittest.main()
