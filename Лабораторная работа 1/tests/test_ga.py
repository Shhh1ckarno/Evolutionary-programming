import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ga import GAConfig, make_problem, run_ga, variant_dim, variant_number
from ga import operators as op
from ga.functions import VARIANTS, alpine1

KNOWN_ARGMIN = {
    1: 0.0,
    2: 1.0,
    3: 0.0,
    4: 0.0,
    5: 0.0,
    6: 420.968746,
    7: 1.0,
    8: 0.0,
    9: None,
    11: 0.0,
    13: 0.0,
    14: -2.903534,
    15: 0.0,
    16: 0.0,
    17: 0.0,
    18: 0.0,
    19: -1.0,
    20: -1.0,
}


class TestVariant(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(variant_number(1, 1, 26), 11)
        self.assertEqual(variant_dim(11), 10)
        for n in range(1, 40):
            for q in range(3):
                self.assertIn(variant_number(n, q, 26), range(1, 21))


class TestFunctions(unittest.TestCase):
    def test_known_minima(self):
        for v, xs in KNOWN_ARGMIN.items():
            if xs is None:
                continue
            p = make_problem(v)
            self.assertAlmostEqual(
                p.func(np.full(p.dim, xs)), p.f_opt, places=3, msg=VARIANTS[v][0]
            )

    def test_alpine_other_zeros(self):

        z = np.arcsin(-0.1)
        for x in (z, np.pi - z, z + 2 * np.pi, np.pi - z + 2 * np.pi):
            self.assertAlmostEqual(alpine1(np.array([x, 0.0])), 0.0, places=12)

    def test_vectorized(self):
        p = make_problem(11)
        X = np.random.default_rng(0).uniform(-10, 10, (7, p.dim))
        np.testing.assert_allclose(p.func(X), [p.func(x) for x in X])


class TestOperators(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_reflect_stays_inside(self):
        lo, hi = np.full(3, -10.0), np.full(3, 10.0)
        x = self.rng.uniform(-100, 100, (1000, 3))
        y = op.reflect_bounds(x, lo, hi)
        self.assertTrue(np.all((y >= lo) & (y <= hi)))
        np.testing.assert_allclose(
            op.reflect_bounds(np.array([[11.0, -12.0, 5.0]]), lo, hi),
            [[9.0, -8.0, 5.0]],
        )

    def test_tournament_prefers_better(self):
        f = np.arange(100, dtype=float)
        idx = op.tournament_selection(f, 10_000, 3, self.rng)
        self.assertLess(f[idx].mean(), f.mean())

    def test_rank_selection_expected_copies(self):
        f = self.rng.random(50)
        counts = np.zeros(50)
        for _ in range(200):
            counts += np.bincount(op.rank_selection(f, 50, 1.8, self.rng), minlength=50)
        counts /= 200
        self.assertAlmostEqual(counts[np.argmin(f)], 1.8, delta=0.05)
        self.assertAlmostEqual(counts[np.argmax(f)], 0.2, delta=0.05)

    def test_crossovers_shapes(self):
        p1, p2 = self.rng.random((5, 4)), self.rng.random((5, 4))
        for c1, c2 in (
            op.blx_alpha(p1, p2, 0.5, self.rng),
            op.sbx(p1, p2, 15, self.rng),
            op.arithmetic(p1, p2, self.rng),
        ):
            self.assertEqual(c1.shape, p1.shape)
            self.assertEqual(c2.shape, p1.shape)
        c1, c2 = op.arithmetic(p1, p2, self.rng)
        np.testing.assert_allclose(c1 + c2, p1 + p2)


class TestGA(unittest.TestCase):
    def test_reproducible_and_budget(self):
        p = make_problem(11)
        cfg = GAConfig(max_evals=3_000)
        a, b = run_ga(p, cfg, 5), run_ga(p, cfg, 5)
        self.assertEqual(a.best_f, b.best_f)
        self.assertEqual(a.evals, 3_000)
        self.assertTrue(np.all(np.diff(a.hist_best) <= 0))
        self.assertTrue(np.all((a.best_x >= p.lo) & (a.best_x <= p.hi)))


if __name__ == "__main__":
    unittest.main()
