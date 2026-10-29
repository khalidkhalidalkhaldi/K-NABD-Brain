"""المحرك المتفرق: يطابق المحرك القديم على نفس الوصلات، ويكبر مع بقاء مدخلات كل خلية ثابتة."""
import unittest

import numpy as np

from nabd.brain import Brain, GrowthPolicy
from nabd.course import Lesson, response, teach
from nabd.network import EXC, SpikingNetwork
from nabd.sleep import SleepParams, sleep
from nabd.sparse import SparseNetwork
from nabd.stdp import TRIPLET_VISUAL_CORTEX

A, B = list(range(0, 20)), list(range(40, 60))


def twin_run(stdp=None, normalize_every_ms=0, steps=1500, seed=3):
    """نفس الشبكة بالمحركين، ونفس المدخل الخارجي بالضبط. يرجع (القديم، المتفرق، هل النبضات متطابقة)."""
    dense = SpikingNetwork(seed=1, stdp=stdp, normalize_every_ms=normalize_every_ms)
    sparse = SparseNetwork.from_dense(dense, normalize_every_ms=normalize_every_ms)
    rng = np.random.default_rng(seed)
    same = True
    for _ in range(steps):
        kicks = 0.8 * rng.poisson(0.8, dense.n)
        same &= bool(np.array_equal(dense.step(kicks=kicks), sparse.step(kicks=kicks)))
    return dense, sparse, same


def dense_weights_of(sparse, dense):
    return dense.W[sparse.post, sparse.pre]


class TestSparseMatchesDense(unittest.TestCase):
    def test_pair_stdp_same_spikes_and_weights(self):
        dense, sparse, same = twin_run()
        self.assertTrue(same)
        self.assertTrue(np.allclose(sparse.w, dense_weights_of(sparse, dense), rtol=1e-9, atol=1e-12))
        self.assertEqual(sparse.sop_count, dense.sop_count)

    def test_triplet_with_normalization_same(self):
        dense, sparse, same = twin_run(stdp=TRIPLET_VISUAL_CORTEX, normalize_every_ms=100)
        self.assertTrue(same)
        self.assertTrue(np.allclose(sparse.w, dense_weights_of(sparse, dense), rtol=1e-9, atol=1e-12))

    def test_consolidation_and_protected_normalization_same(self):
        dense, sparse, _ = twin_run(stdp=TRIPLET_VISUAL_CORTEX, normalize_every_ms=100, steps=500)
        pre = np.arange(10)
        self.assertEqual(dense.consolidate(pre, 0.9), sparse.consolidate(pre, 0.9))
        self.assertTrue(np.allclose(sparse.C, dense.C[sparse.post, sparse.pre]))
        dense.normalize_incoming()
        sparse.normalize_incoming()
        self.assertTrue(np.allclose(sparse.w, dense_weights_of(sparse, dense), rtol=1e-9, atol=1e-12))


class TestSparseBrain(unittest.TestCase):
    def test_builds_like_dense_and_stays_stable(self):
        dense, sparse = Brain(seed=1), Brain(seed=1, engine="sparse")
        self.assertEqual(dense.net.n, sparse.net.n)
        fan_dense = dense.net.mask.sum() / dense.net.n
        fan_sparse = sparse.net.n_synapses / sparse.net.n
        self.assertLess(abs(fan_sparse - fan_dense) / fan_dense, 0.05)
        times, ids = sparse.run(1000)
        for name, rate in sparse.region_rates(times, ids, 1000).items():
            self.assertGreater(rate, 1.0, name)
            self.assertLess(rate, 60.0, name)
        self.assertTrue(sparse.net.dale_holds())

    def test_lesson_is_selective_on_sparse_engine(self):
        b = Brain(seed=1, engine="sparse")
        b.run(1000)
        a0, b0 = response(b, A), response(b, B)
        teach(b, Lesson("A", "", {"a": A}, repeats=20))
        a1, b1 = response(b, A), response(b, B)
        self.assertGreater(a1 - a0, (b1 - b0) + 5.0)

    def test_scale_keeps_inputs_per_cell(self):
        small, big = Brain(seed=2, engine="sparse"), Brain(seed=2, engine="sparse", scale=10)
        self.assertEqual(big.net.n, 10 * small.net.n)
        fan_small = small.net.n_synapses / small.net.n
        fan_big = big.net.n_synapses / big.net.n
        self.assertLess(abs(fan_big - fan_small) / fan_small, 0.05)
        self.assertEqual(big.pattern_cells(A).size, 200)

    def test_sleep_growth_and_certificates_on_sparse(self):
        b = Brain(seed=3, engine="sparse", growth=GrowthPolicy(max_committed=0.01))
        teach(b, Lesson("A", "", {"a": A}, repeats=10, important=True))
        entry = sleep(b, SleepParams(replay=False, quiet_ms=0))
        self.assertGreater(entry["protected_synapses"], 0)
        teach(b, Lesson("B", "", {"b": B}, repeats=1))
        self.assertEqual(len(b.growth_log), 1)
        cert = b.describe(b.growth_log[0]["cells"][0])
        self.assertEqual((cert["origin"], cert["lesson"], cert["region"]), ("growth", "B", "sensory_cortex"))
        self.assertIn("السعة", cert["reason"])
        self.assertTrue(b.net.dale_holds())


if __name__ == "__main__":
    unittest.main()
