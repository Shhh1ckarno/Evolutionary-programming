from random import Random

from tsp import Chromosome


def order_crossover(first: Chromosome, second: Chromosome, rng: Random) -> Chromosome:
    left, right = sorted(rng.sample(range(len(first)), 2))
    stop = right + 1
    segment = first[left:stop]
    kept = set(segment)
    remaining = [city for city in second[stop:] + second[:stop] if city not in kept]
    tail_length = len(first) - stop
    return tuple(remaining[tail_length:]) + segment + tuple(remaining[:tail_length])


def one_point_with_repair(
    first: Chromosome,
    second: Chromosome,
    rng: Random,
) -> tuple[Chromosome, bool]:
    cut = rng.randrange(1, len(first))
    child = first[:cut] + second[cut:]
    if len(set(child)) == len(child):
        return child, False

    present = set(child)
    missing = iter(city for city in second if city not in present)
    repaired = []
    seen = set()
    for city in child:
        repaired.append(next(missing) if city in seen else city)
        seen.add(city)
    return tuple(repaired), True


def invert(chromosome: Chromosome, rng: Random) -> Chromosome:
    left, right = sorted(rng.sample(range(len(chromosome)), 2))
    return (
        chromosome[:left] + chromosome[left : right + 1][::-1] + chromosome[right + 1 :]
    )


def swap(chromosome: Chromosome, rng: Random) -> Chromosome:
    first, second = rng.sample(range(len(chromosome)), 2)
    result = list(chromosome)
    result[first], result[second] = result[second], result[first]
    return tuple(result)
