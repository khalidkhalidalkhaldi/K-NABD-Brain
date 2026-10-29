"""المرحلة 2: الدرس يقوّي مساره هو بالذات (انتقائية)، ويُسجَّل، ويرجّع الانتباه بعده."""
import unittest

import numpy as np

from nabd.brain import Brain
from nabd.course import Course, Lesson, response, teach, teach_course

A, B = list(range(0, 20)), list(range(40, 60))


class TestCourse(unittest.TestCase):
    def test_lesson_is_selective(self):
        # النمط المتعلَّم ترتفع استجابته أكثر من النمط غير المتعلَّم، على 3 بذور
        for seed in (1, 2, 3):
            b = Brain(seed=seed)
            b.run(1000)
            a0, b0 = response(b, A), response(b, B)
            teach(b, Lesson("A", "نمط تجريبي", {"A": A}, repeats=20))
            a1, b1 = response(b, A), response(b, B)
            self.assertGreater(a1 - a0, (b1 - b0) + 5.0, f"seed {seed}")
            self.assertTrue(b.net.dale_holds())

    def test_course_is_logged_and_attention_restored(self):
        b = Brain(seed=5)
        course = Course("أساسيات", [Lesson("L1", "أول", {"A": A}, repeats=1),
                                     Lesson("L2", "ثاني", {"B": B}, repeats=1)])
        log = teach_course(b, course)
        self.assertEqual([e["lesson"] for e in b.lesson_log], ["L1", "L2"])
        self.assertEqual(log[0]["end_step"], log[1]["start_step"])
        self.assertEqual(log[1]["course"], "أساسيات")
        self.assertEqual(b.net.mod.acetylcholine, 1.0)

    def test_measuring_does_not_learn(self):
        b = Brain(seed=6)
        before = b.net.W.copy()
        response(b, A, ms=200)
        self.assertTrue(np.array_equal(b.net.W, before))


if __name__ == "__main__":
    unittest.main()
