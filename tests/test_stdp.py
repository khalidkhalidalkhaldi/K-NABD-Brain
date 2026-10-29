"""STDP: الترتيب السببي يقوي، العكسي يضعف، والحدود والقناع محترمة."""
import math
import unittest

import numpy as np

from nabd.stdp import STDP, STDPParams

PRE = np.array([True, False])
POST = np.array([False, True])
NONE = np.array([False, False])


def pair(first, second, gap=5):
    """وصلة واحدة: الخلية 0 → الخلية 1. ترجع (الوزن بعد الاقتران، المعاملات)."""
    rule = STDP(2, 2)
    W = np.array([[0.0, 0.0], [0.5, 0.0]])
    mask = np.array([[False, False], [True, False]])
    rule.apply(W, mask, *first)
    for _ in range(gap - 1):
        rule.apply(W, mask, NONE, NONE)
    rule.apply(W, mask, *second)
    return W, rule.p


class TestSTDP(unittest.TestCase):
    def test_pre_before_post_potentiates(self):
        W, p = pair((PRE, NONE), (NONE, POST))
        self.assertAlmostEqual(W[1, 0], 0.5 + p.a_plus * math.exp(-5 / p.tau_plus))

    def test_post_before_pre_depresses(self):
        W, p = pair((NONE, POST), (PRE, NONE))
        self.assertAlmostEqual(W[1, 0], 0.5 - p.a_minus * math.exp(-5 / p.tau_minus))

    def test_mask_and_bounds(self):
        params = STDPParams(a_plus=0.5)
        rule = STDP(2, 2, params)
        W = np.array([[0.0, 0.0], [1.9, 0.0]])
        mask = np.array([[False, False], [True, False]])
        for _ in range(50):
            rule.apply(W, mask, PRE, NONE)
            rule.apply(W, mask, NONE, POST)
        self.assertEqual(W[1, 0], params.w_max)
        self.assertEqual(W[0, 1], 0.0)
        self.assertEqual(W[0, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
