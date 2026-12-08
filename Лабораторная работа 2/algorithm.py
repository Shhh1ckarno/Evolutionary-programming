from dataclasses import dataclass, replace
from random import Random
from time import perf_counter
from typing import Literal

from operators import invert, one_point_with_repair, order_crossover, swap
from tsp import Chromosome, TSP


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 60
    elite: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.9
    mutation_probability: float = 0.35
    crossover: Literal["ox", "repair"] = "ox"
    mutation: Literal["invert", "swap"] = "invert"

    def __post_init__(self):
        if not 1 <= self.elite < self.pop_size:
            raise ValueError(
                "Размер элиты должен быть от 1 до размера популяции минус 1"
            )
        if not 2 <= self.tournament_size <= self.pop_size:
            raise ValueError("Размер турнира должен быть от 2 до размера популяции")
        if not all(
            0 <= p <= 1 for p in (self.crossover_probability, self.mutation_probability)
        ):
            raise ValueError("Вероятности операторов должны быть в диапазоне от 0 до 1")
        if self.crossover not in ("ox", "repair") or self.mutation not in (
            "invert",
            "swap",
        ):
            raise ValueError("Неизвестный генетический оператор")


BASE = GAConfig()
METHODS = {
    "ox_invert": BASE,
    "repair_invert": replace(BASE, crossover="repair"),
    "ox_swap": replace(BASE, mutation="swap"),
    "repair_swap": replace(BASE, crossover="repair", mutation="swap"),
    "random": None,
}


@dataclass
class RunResult:
    best_tour: Chromosome
    best_length: float
    history: list[float]
    seconds: float
    crossovers: int = 0
    repairs: int = 0

    @property
    def evaluations(self) -> int:
        return len(self.history)


def run(problem: TSP, config: GAConfig | None, budget: int, seed: int) -> RunResult:
    minimum = config.pop_size if config else 1
    if budget < minimum:
        raise ValueError(f"Минимальный бюджет для этого метода равен {minimum}")
    rng = Random(seed)
    started = perf_counter()
    history = []
    best_tour = ()
    best_length = float("inf")

    def random_tour() -> Chromosome:
        return tuple(rng.sample(problem.cities, len(problem.cities)))

    def evaluate(tour: Chromosome):
        nonlocal best_tour, best_length
        length = problem.length(tour)
        if length < best_length:
            best_tour, best_length = tour, length
        history.append(best_length)
        return length, tour

    if config is None:
        for _ in range(budget):
            evaluate(random_tour())
        return RunResult(best_tour, best_length, history, perf_counter() - started)

    population = [evaluate(random_tour()) for _ in range(config.pop_size)]
    mutate = invert if config.mutation == "invert" else swap
    crossovers = repairs = 0

    def parent():
        return min(rng.sample(population, config.tournament_size))[1]

    while len(history) < budget:
        num_children = min(config.pop_size - config.elite, budget - len(history))
        kept = sorted(population)[: config.pop_size - num_children]
        offspring = []
        for _ in range(num_children):
            first = parent()
            tour = first
            if rng.random() < config.crossover_probability:
                second = parent()
                crossovers += 1
                if config.crossover == "ox":
                    tour = order_crossover(first, second, rng)
                else:
                    tour, repaired = one_point_with_repair(first, second, rng)
                    repairs += int(repaired)
            if rng.random() < config.mutation_probability:
                tour = mutate(tour, rng)
            offspring.append(evaluate(tour))
        population = kept + offspring

    return RunResult(
        best_tour, best_length, history, perf_counter() - started, crossovers, repairs
    )
