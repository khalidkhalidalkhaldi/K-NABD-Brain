"""المرحلة 4ز: النوم الموضعي. المناطق تنام بقدر ما تعلمت، وأي مدخل يصحّيها فوراً، وتستجيب بعد صحوها."""
import unittest

import numpy as np

from nabd.brain import Brain
from nabd.course import Lesson, response, teach
from nabd.network import EXC
from nabd.sleep import LOCAL_SLEEP, maybe_sleep, region_pressure, sleep

A = list(range(20))


def taught(seed=1, important=True):
    b = Brain(seed=seed)
    b.run(500)
    teach(b, Lesson("A", "", {"a": A}, repeats=20, important=important))
    return b


class TestWakeOnInput(unittest.TestCase):
    def test_any_external_input_wakes_every_region(self):
        b = taught()
        plan = [(b.pattern_cells(A), 0.95)]
        b.put_to_sleep("sensory_cortex", 5000, plan, 0.8, 0.3)
        b.put_to_sleep("hippocampus", 5000, plan, 0.8, 0.3)
        self.assertEqual(set(b.sleeping), {"sensory_cortex", "hippocampus"})
        response(b, A)  # مدخل خارجي (نمط على المهاد)
        self.assertEqual(b.sleeping, {})
        reasons = {w["region"]: w["reason"] for w in b.wake_log}
        self.assertEqual(reasons["sensory_cortex"], "صحت بسبب مدخل خارجي")
        self.assertGreater(next(w for w in b.wake_log if w["region"] == "sensory_cortex")["protected_synapses"], 0)

    def test_woken_region_responds_like_awake(self):
        awake, slept = taught(seed=2), taught(seed=2)
        slept.put_to_sleep("sensory_cortex", 5000, [], 0.8, 0.3)
        self.assertAlmostEqual(response(slept, A), response(awake, A), delta=3.0)

    def test_sleeping_region_is_quieter_but_not_silent(self):
        b = taught(seed=3)
        cortex = b.cells("sensory_cortex", EXC)
        _, ids_awake = b.run(500)
        b.put_to_sleep("sensory_cortex", 500, [], 0.5, 0.3)
        _, ids_sleep = b.run(500)
        awake_rate = np.isin(ids_awake, cortex).sum()
        sleep_rate = np.isin(ids_sleep, cortex).sum()
        self.assertLess(sleep_rate, awake_rate)
        self.assertGreater(sleep_rate, 0)
        self.assertEqual(b.wake_log[-1]["reason"], "انتهى نومها")


class TestLocalNight(unittest.TestCase):
    def test_quiet_time_follows_each_regions_pressure(self):
        b = taught(seed=4)
        pressure = region_pressure(b)
        entry = sleep(b, LOCAL_SLEEP)
        for region, value in pressure.items():
            expected = 0 if value < 0.05 else int(round(min(600, 300 * value / 0.3)))
            self.assertEqual(entry["quiet_ms"][region], expected, region)
        self.assertEqual(b.sleeping, {})
        self.assertGreater(entry["protected_synapses"], 0)
        self.assertEqual(entry["end_step"] - entry["start_step"], max(entry["quiet_ms"].values()))

    def test_no_learning_means_no_sleep_and_no_cost(self):
        b = Brain(seed=5)
        b.run(500)
        b.net.reset_tags()
        before_t, before_ops = b.net.t, b.ops()
        entry = sleep(b, LOCAL_SLEEP)
        self.assertEqual(set(entry["quiet_ms"].values()), {0})
        self.assertEqual((b.net.t, b.ops()), (before_t, before_ops))

    def test_sleep_pressure_decides_when_to_sleep(self):
        b = Brain(seed=6)
        b.run(300)
        b.net.reset_tags()
        self.assertIsNone(maybe_sleep(b, LOCAL_SLEEP, threshold=0.2))
        teach(b, Lesson("A", "", {"a": A}, repeats=20))
        self.assertIsNotNone(maybe_sleep(b, LOCAL_SLEEP, threshold=0.2))

    def test_tags_reset_per_region_after_waking(self):
        b = taught(seed=7)
        sleep(b, LOCAL_SLEEP)
        loads = region_pressure(b)
        self.assertTrue(all(v < 0.05 for v in loads.values()), loads)


if __name__ == "__main__":
    unittest.main()
