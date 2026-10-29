"""الإحصاء: نتأكد من القيم مقابل جداول توزيع t المعروفة."""
import unittest

from nabd.stats import holm, paired_t_test, sign_flip_test, t_cdf, t_critical


class TestStats(unittest.TestCase):
    def test_t_distribution_matches_tables(self):
        # جداول t: درجات حرية 9 → 2.262 (95% طرفين)، 3.250 (99% طرفين)
        self.assertAlmostEqual(t_cdf(2.262, 9), 0.975, places=3)
        self.assertAlmostEqual(t_cdf(3.250, 9), 0.995, places=3)
        self.assertAlmostEqual(t_cdf(0.0, 5), 0.5, places=12)
        self.assertAlmostEqual(t_cdf(-1.5, 7), 1.0 - t_cdf(1.5, 7), places=12)
        self.assertAlmostEqual(t_critical(9), 2.262, places=3)
        self.assertAlmostEqual(t_critical(4), 2.776, places=3)

    def test_paired_t_test(self):
        a = [5.1, 6.0, 5.5, 6.2, 5.8]
        b = [4.0, 4.9, 4.7, 5.0, 5.1]
        r = paired_t_test(a, b)
        # الفروق 1.1, 1.1, 0.8, 1.2, 0.7: المتوسط 0.98، الانحراف 0.2168
        self.assertAlmostEqual(r["mean_diff"], 0.98, places=10)
        self.assertAlmostEqual(r["t"], 0.98 / (0.216795 / 5 ** 0.5), places=3)
        self.assertLess(r["p"], 0.001)
        self.assertLess(r["ci95"][0], 0.98)
        self.assertGreater(r["ci95"][1], 0.98)

    def test_sign_flip_exact(self):
        # 10 فروق كلها موجبة: فقط «كلها موجبة» و«كلها سالبة» بنفس القوة → 2/1024
        self.assertAlmostEqual(sign_flip_test(list(range(1, 11)), [0] * 10), 2 / 1024)
        self.assertEqual(sign_flip_test([1, -1], [0, 0]), 1.0)

    def test_sign_flip_exact_above_16_pairs(self):
        # 20 فرقاً موجبة: نفس المنطق → 2/2^20 (العدّ على دفعات)
        self.assertAlmostEqual(sign_flip_test(list(range(1, 21)), [0] * 20), 2 / 2 ** 20)
        # فرق سالب واحد صغير بين 17: يضيف حالات بنفس القوة أو أقوى، والنتيجة تبقى دقيقة ومتماثلة
        d = [3.0] * 16 + [-1.0]
        p = sign_flip_test(d, [0] * 17)
        flipped = sign_flip_test([-x for x in d], [0] * 17)
        self.assertAlmostEqual(p, flipped)
        self.assertAlmostEqual(p, 4 / 2 ** 17)   # كلها موجبة، أو السالب وحده موجب، ومعكوساهما
        with self.assertRaises(ValueError):
            sign_flip_test([1] * 25, [0] * 25)

    def test_holm(self):
        adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)


if __name__ == "__main__":
    unittest.main()
