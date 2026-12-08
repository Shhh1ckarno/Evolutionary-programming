from itertools import permutations
from math import isclose
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm import BASE, METHODS, run
from operators import invert, one_point_with_repair, order_crossover, swap
from tsp import (
    CITY_FILE,
    DATA_SEED,
    TSP,
    generate_points,
    held_karp,
    load_cities,
    route_ids,
)


class ProblemTests(unittest.TestCase):
    def setUp(self):
        self.square = TSP(((0, 0), (1, 0), (1, 1), (0, 1)))

    def test_decoding_and_return_to_start(self):
        self.assertEqual(route_ids((1, 2, 3)), (1, 2, 3, 4, 1))
        self.assertEqual(self.square.length((1, 2, 3)), 4.0)
        self.assertEqual(self.square.length((3, 2, 1)), 4.0)

    def test_invalid_chromosomes_are_rejected(self):
        for tour in ((1, 1, 2), (1, 2, 4), (0, 1, 2), (1, 2), (True, 2, 3)):
            with self.subTest(tour=tour):
                self.assertFalse(self.square.is_valid(tour))
                with self.assertRaises(ValueError):
                    self.square.length(tour)

    def test_data_regeneration(self):
        self.assertEqual(load_cities(CITY_FILE).points, generate_points(15, DATA_SEED))

    def test_held_karp_matches_exhaustive_search(self):
        problem = TSP(((3, 7), (0, 3), (2, 8), (9, 2), (2, 0), (9, 9)))
        cost, chromosome = held_karp(problem)
        exhaustive = min(map(problem.length, permutations(problem.cities)))
        self.assertTrue(isclose(cost, exhaustive))
        self.assertEqual(problem.length(chromosome), cost)


class OperatorTests(unittest.TestCase):
    def test_order_crossover(self):
        tour = order_crossover((1, 2, 3, 4, 5, 6), (6, 5, 4, 3, 2, 1), Random(4))
        self.assertEqual(tour, (4, 2, 3, 1, 6, 5))

    def test_repair_replaces_duplicate_with_missing_city(self):
        tour, repaired = one_point_with_repair((1, 2, 3, 4), (4, 3, 2, 1), Random(1))
        self.assertTrue(repaired)
        self.assertEqual(tour, (1, 3, 2, 4))

    def test_variation_preserves_permutations(self):
        rng = Random(31)
        cities = tuple(range(1, 15))
        for _ in range(100):
            first = tuple(rng.sample(cities, len(cities)))
            second = tuple(rng.sample(cities, len(cities)))
            for tour in (
                order_crossover(first, second, rng),
                one_point_with_repair(first, second, rng)[0],
                invert(first, rng),
                swap(first, rng),
            ):
                self.assertEqual(sorted(tour), list(cities))


class RunTests(unittest.TestCase):
    def test_each_method_is_reproducible_and_spends_exact_budget(self):
        problem = load_cities(CITY_FILE)
        for method, config in METHODS.items():
            with self.subTest(method=method):
                first = run(problem, config, budget=337, seed=7)
                second = run(problem, config, budget=337, seed=7)
                self.assertEqual(first.evaluations, 337)
                self.assertEqual(first.history, second.history)
                self.assertEqual(first.best_tour, second.best_tour)
                self.assertTrue(
                    all(a >= b for a, b in zip(first.history, first.history[1:]))
                )
                self.assertEqual(problem.length(first.best_tour), first.best_length)

    def test_ga_cannot_start_if_initialization_exceeds_budget(self):
        with self.assertRaises(ValueError):
            run(load_cities(CITY_FILE), BASE, budget=BASE.pop_size - 1, seed=7)


if __name__ == "__main__":
    unittest.main()
