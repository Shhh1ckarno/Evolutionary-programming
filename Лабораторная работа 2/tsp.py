from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import cache
from math import dist, fsum, isfinite
from pathlib import Path
from random import Random

Chromosome = tuple[int, ...]
Point = tuple[float, float]
DATA_SEED = 10101
CITY_FILE = Path(__file__).resolve().parent / "data" / "cities.csv"


@dataclass(frozen=True)
class TSP:
    points: tuple[Point, ...]
    cities: Chromosome = field(init=False)
    distances: tuple[tuple[float, ...], ...] = field(init=False, repr=False)
    _city_set: frozenset[int] = field(init=False, repr=False)

    def __post_init__(self):
        if len(self.points) < 3 or len(set(self.points)) != len(self.points):
            raise ValueError("Нужны хотя бы три города с разными координатами")
        if any(not all(isfinite(value) for value in point) for point in self.points):
            raise ValueError("Координаты должны быть конечными числами")
        cities = tuple(range(1, len(self.points)))
        distances = tuple(tuple(dist(a, b) for b in self.points) for a in self.points)
        object.__setattr__(self, "cities", cities)
        object.__setattr__(self, "distances", distances)
        object.__setattr__(self, "_city_set", frozenset(cities))

    def is_valid(self, chromosome: Chromosome) -> bool:
        return (
            len(chromosome) == len(self.cities)
            and all(type(city) is int for city in chromosome)
            and self._city_set == set(chromosome)
        )

    def length(self, chromosome: Chromosome) -> float:
        if not self.is_valid(chromosome):
            raise ValueError(
                "Хромосома должна содержать каждый город, кроме стартового, ровно один раз"
            )
        route = (0, *chromosome, 0)
        return fsum(self.distances[a][b] for a, b in zip(route, route[1:]))


def route_ids(chromosome: Chromosome) -> tuple[int, ...]:
    return (1, *(city + 1 for city in chromosome), 1)


def generate_points(num_cities: int, seed: int) -> tuple[Point, ...]:
    if not 15 <= num_cities <= 25:
        raise ValueError("Для варианта 11 требуется от 15 до 25 городов")
    return tuple(
        divmod(cell, 100) for cell in Random(seed).sample(range(10_000), num_cities)
    )


def write_cities(path: Path, points: tuple[Point, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("city", "x", "y"))
        writer.writerows((city, *point) for city, point in enumerate(points, start=1))


def load_cities(path: Path) -> TSP:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["city", "x", "y"]:
            raise ValueError("CSV должен начинаться строкой city,x,y")
        points = []
        for expected_id, row in enumerate(reader, start=1):
            if None in row or not all(row.values()) or int(row["city"]) != expected_id:
                raise ValueError(f"Некорректная строка города {expected_id} в CSV")
            points.append((float(row["x"]), float(row["y"])))
    if not 15 <= len(points) <= 25:
        raise ValueError("В CSV должно быть от 15 до 25 городов")
    return TSP(tuple(points))


def held_karp(problem: TSP) -> tuple[float, Chromosome]:
    if len(problem.points) > 16:
        raise ValueError("Точный расчет поддерживается для экземпляров до 16 городов")
    distances = problem.distances

    def available(mask: int):
        while mask:
            bit = mask & -mask
            yield bit.bit_length(), bit
            mask ^= bit

    @cache
    def remaining(city: int, mask: int) -> float:
        if mask == 0:
            return distances[city][0]
        return min(
            distances[city][other] + remaining(other, mask ^ bit)
            for other, bit in available(mask)
        )

    mask = (1 << len(problem.cities)) - 1
    city = 0
    tour = []
    while mask:
        next_city, bit = min(
            available(mask),
            key=lambda move: (
                distances[city][move[0]] + remaining(move[0], mask ^ move[1])
            ),
        )
        tour.append(next_city)
        city = next_city
        mask ^= bit
    remaining.cache_clear()
    chromosome = tuple(tour)
    return problem.length(chromosome), chromosome
