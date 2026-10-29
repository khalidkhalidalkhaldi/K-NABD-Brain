"""المرحلة 4و: إعادة التشغيل الانتقائية: فحص الذكريات وإنقاذ اللي ضعفت فقط."""
import unittest

from nabd.brain import Brain
from nabd.course import Lesson, teach
from nabd.memory import ARCHIVE, WORKING
from nabd.network import EXC
from nabd.sleep import EFFICIENT_SLEEP, SELECTIVE_SLEEP, sleep

A = list(range(20))


def brain_with_memory(seed=1):
    b = Brain(seed=seed, archive_after_nights=1)
    teach(b, Lesson("A", "", {"a": A}, repeats=10))
    return b


class TestSelectiveReplay(unittest.TestCase):
    def test_first_night_only_records_reference(self):
        b = brain_with_memory()
        entry = sleep(b, SELECTIVE_SLEEP)
        m = b.memories.get("A:a")
        self.assertIsNotNone(m.reference)
        self.assertGreater(m.reference, 0.0)
        self.assertEqual(entry["rescued"], [])

    def test_weakened_memory_is_rescued_and_leaves_archive(self):
        b = brain_with_memory()
        sleep(b, SELECTIVE_SLEEP)                        # الليلة 1: مرجع، والذكرى تروح للأرشيف
        m = b.memories.get("A:a")
        self.assertEqual(m.tier, ARCHIVE)
        net = b.net
        pre = b.cells("thalamus", EXC)[A]
        net.W[:, pre] *= 0.2                              # نضعف الذكرى عمداً
        entry = sleep(b, SELECTIVE_SLEEP)
        self.assertEqual(entry["rescued"], ["A:a"])
        self.assertEqual(m.tier, WORKING)
        self.assertTrue(any("أُنقذت" in event for _, event in m.history))

    def test_healthy_memory_is_left_alone(self):
        b = brain_with_memory()
        sleep(b, SELECTIVE_SLEEP)
        entry = sleep(b, SELECTIVE_SLEEP)
        self.assertEqual(entry["rescued"], [])

    def test_selective_costs_more_than_efficient_but_little(self):
        costs = {}
        for name, params in (("efficient", EFFICIENT_SLEEP), ("selective", SELECTIVE_SLEEP)):
            b = brain_with_memory()
            before = b.ops()
            sleep(b, params)
            costs[name] = b.ops() - before
        self.assertEqual(costs["efficient"], 0)
        self.assertGreater(costs["selective"], 0)


if __name__ == "__main__":
    unittest.main()
