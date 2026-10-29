"""المرحلة 3: طبقات الذاكرة، ولا حذف أبداً، والاسترجاع من الأرشيف."""
import unittest

from nabd.memory import ARCHIVE, CORE, WORKING, MemoryStore


class TestMemoryStore(unittest.TestCase):
    def test_tiers_follow_the_rules(self):
        s = MemoryStore(archive_after_nights=2)
        normal = s.add("L1:a", [0, 1], "L1", 0)
        important = s.add("L2:b", [2, 3], "L2", 0, importance=1.0)
        self.assertEqual((normal.tier, important.tier), (WORKING, WORKING))
        s.after_sleep(100)
        self.assertEqual((normal.tier, important.tier), (WORKING, CORE))
        s.after_sleep(200)
        self.assertEqual((normal.tier, important.tier), (ARCHIVE, CORE))
        self.assertEqual([m.name for m in s.to_replay()], ["L2:b"])

    def test_nothing_is_ever_deleted(self):
        s = MemoryStore(archive_after_nights=1)
        for i in range(5):
            s.add(f"L{i}", [i], f"L{i}", i)
        for night in range(10):
            s.after_sleep(night)
        self.assertEqual(len(s.items), 5)
        self.assertTrue(all(m.tier == ARCHIVE for m in s.items))
        self.assertEqual(s.get("L3").pattern, [3])

    def test_recall_brings_archive_back(self):
        s = MemoryStore(archive_after_nights=1)
        m = s.add("L1", [0], "L1", 0)
        s.after_sleep(10)
        self.assertEqual(m.tier, ARCHIVE)
        s.recalled(m, 20)
        self.assertEqual((m.tier, m.nights, m.last_recalled_step), (WORKING, 0, 20))
        self.assertIn((20, "استُرجعت من الأرشيف"), m.history)

    def test_relearning_updates_the_same_memory(self):
        s = MemoryStore()
        s.add("L1", [0], "L1", 0, cells=[5])
        again = s.add("L1", [0], "L1", 50, importance=1.0, cells=[6])
        self.assertEqual(len(s.items), 1)
        self.assertEqual((again.importance, again.cells), (1.0, [5, 6]))


if __name__ == "__main__":
    unittest.main()
