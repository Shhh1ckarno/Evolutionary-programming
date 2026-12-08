import argparse
from pathlib import Path

from algorithm import METHODS, run
from tsp import (
    CITY_FILE,
    DATA_SEED,
    generate_points,
    load_cities,
    route_ids,
    write_cities,
)


def main():
    parser = argparse.ArgumentParser(description="Задача коммивояжера, вариант 11")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="сгенерировать входной CSV")
    generate.add_argument("--size", type=int, default=15)
    generate.add_argument("--seed", type=int, default=DATA_SEED)
    generate.add_argument("--out", type=Path, default=CITY_FILE)
    solve = commands.add_parser("solve", help="выполнить один запуск")
    solve.add_argument("--cities", type=Path, default=CITY_FILE)
    solve.add_argument("--method", choices=METHODS, default="ox_invert")
    solve.add_argument("--budget", type=int, default=5000)
    solve.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        if args.command == "generate":
            write_cities(args.out, generate_points(args.size, args.seed))
            print(args.out)
            return
        problem = load_cities(args.cities)
        result = run(problem, METHODS[args.method], args.budget, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Длина маршрута {result.best_length:.6f}, вычислений {result.evaluations}")
    print(" -> ".join(map(str, route_ids(result.best_tour))))


if __name__ == "__main__":
    main()
