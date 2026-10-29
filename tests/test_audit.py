"""المرحلة 7: واجهة المنشأ القابل للتدقيق (الصندوق الزجاجي) تجاوب بدقة من السجلات، وقراءة فقط."""
import unittest

import numpy as np

from nabd.audit import (audit_integrity, cells_born_after, forgotten_report, provenance_report,
                        why_cell, why_know)
from nabd.brain import Brain
from nabd.course import Lesson, teach

A = list(range(0, 20))


def _taught_brain(seed=1, grow_lesson="L0"):
    b = Brain(seed=seed)
    b.run(200)
    teach(b, Lesson("L0", "نمط أول", {"p": A}, repeats=2))
    grown = b.grow("sensory_cortex", 2, 0, lesson=grow_lesson, reason="اختبار النمو")
    return b, grown


class TestAudit(unittest.TestCase):
    def test_why_cell_reads_birth_certificate(self):
        b, grown = _taught_brain()
        gc = why_cell(b, int(grown[0]))
        self.assertEqual(gc["origin"], "growth")
        self.assertEqual(gc["lesson"], "L0")
        self.assertIn("وُلدت", gc["explanation"])
        ic = why_cell(b, 0)                      # خلية من البنية الأولية
        self.assertEqual(ic["origin"], "initial")
        self.assertEqual(ic["born_step"], 0)

    def test_why_know_traces_a_memory(self):
        b, _ = _taught_brain()
        info = why_know(b, "L0:p")
        self.assertEqual(info["lesson"], "L0")
        self.assertEqual(info["pattern_size"], len(A))
        self.assertIsNotNone(info["lesson_window"])
        self.assertTrue(any("ولدت" in ev for _, ev in info["history"]))
        with self.assertRaises(KeyError):
            why_know(b, "لا-توجد")

    def test_cells_born_after_is_exact(self):
        b, grown = _taught_brain()
        step = b.net.cells[int(grown[0])]["born_step"]
        after = cells_born_after(b, step - 1)
        self.assertEqual(set(after), set(int(g) for g in grown))   # فقط النامية بعد تلك الخطوة
        self.assertEqual(cells_born_after(b, b.net.t + 1), [])

    def test_provenance_report_counts_match(self):
        b, grown = _taught_brain()
        rep = provenance_report(b)
        self.assertEqual(rep["cells_grown"], len(grown))
        self.assertEqual(rep["cells_initial"] + rep["cells_grown"], rep["cells_total"])
        self.assertIn("L0", [e["lesson"] for e in rep["lessons_taught"]])

    def test_integrity_ok_then_flags_unknown_lesson(self):
        b, _ = _taught_brain()
        self.assertTrue(audit_integrity(b)["ok"])
        b.grow("sensory_cortex", 1, 0, lesson="درس-غير-مسجّل", reason="اختبار")
        bad = audit_integrity(b)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["n_issues"], 1)

    def test_audit_is_read_only(self):
        b, _ = _taught_brain()
        t0, w0 = b.net.t, b.net.W.copy()
        inputs0 = b.net.input_events
        why_know(b, "L0:p")
        forgotten_report(b)
        provenance_report(b)
        why_cell(b, 0)
        audit_integrity(b)
        self.assertEqual(b.net.t, t0)
        self.assertEqual(b.net.input_events, inputs0)
        self.assertTrue(np.array_equal(b.net.W, w0))


if __name__ == "__main__":
    unittest.main()
