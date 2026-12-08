import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithm import BASE, METHODS, run
from tsp import (
    CITY_FILE,
    DATA_SEED,
    TSP,
    generate_points,
    held_karp,
    load_cities,
    route_ids,
)

LABELS = {
    "ox_invert": "OX + инверсия",
    "repair_invert": "Одноточечный + ремонт + инверсия",
    "ox_swap": "OX + обмен",
    "repair_swap": "Одноточечный + ремонт + обмен",
    "random": "Случайный поиск",
}
OPTIMUM_TOLERANCE = 1e-9


def save_csv(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def constraint_examples(problem: TSP):
    cities = problem.cities
    examples = {
        "in_order": cities,
        "rotated_tail": cities[1:] + cities[:1],
        "duplicate_and_missing": cities[:-1] + (cities[0],),
        "unknown_city": cities[:-1] + (len(problem.points),),
    }
    return [
        {
            "example": name,
            "route": " -> ".join(map(str, route_ids(tour))),
            "valid": problem.is_valid(tour),
            "length": problem.length(tour) if problem.is_valid(tour) else None,
        }
        for name, tour in examples.items()
    ]


def summaries(rows: list[dict], optimum: float | None):
    for method in METHODS:
        series = [row for row in rows if row["method"] == method]
        lengths = [row["best_length"] for row in series]
        crossovers = sum(row["crossovers"] for row in series)
        hits = [
            row["evaluations_to_optimum"]
            for row in series
            if row["evaluations_to_optimum"] is not None
        ]
        yield {
            "method": method,
            "runs": len(series),
            "evaluations": series[0]["evaluations"],
            "best": min(lengths),
            "mean": mean(lengths),
            "median": median(lengths),
            "std": stdev(lengths) if len(lengths) > 1 else None,
            "worst": max(lengths),
            "mean_seconds": mean(row["seconds"] for row in series),
            "optimum_hits": len(hits) if optimum is not None else None,
            "median_evaluations_to_optimum": median(hits) if hits else None,
            "mean_gap_percent": mean(row["gap_percent"] for row in series)
            if optimum is not None
            else None,
            "repair_rate": sum(row["repairs"] for row in series) / crossovers
            if crossovers
            else None,
        }


def plot_convergence(out: Path, checkpoints, trajectories, optimum):
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    rows = []
    for method, histories in trajectories.items():
        median_history = np.median(histories, axis=0)
        q1, q3 = np.percentile(histories, [25, 75], axis=0)
        color = axis.plot(checkpoints, median_history, label=LABELS[method])[
            0
        ].get_color()
        axis.fill_between(checkpoints, q1, q3, color=color, alpha=0.1)
        for i, evaluation in enumerate(checkpoints):
            rows.append(
                {
                    "method": method,
                    "evaluations": int(evaluation),
                    "minimum": float(histories[:, i].min()),
                    "mean": float(histories[:, i].mean()),
                    "median": float(median_history[i]),
                    "maximum": float(histories[:, i].max()),
                    "q1": float(q1[i]),
                    "q3": float(q3[i]),
                }
            )
    if optimum is not None:
        axis.axhline(
            optimum, color="0.35", linestyle="--", linewidth=1, label="Точный минимум"
        )
    axis.set(
        xlabel="Вычисления длины маршрута",
        ylabel="Лучшая найденная длина",
        title="Сходимость: медиана и интервал от 25-го до 75-го процентиля",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)
    save_csv(out / "convergence.csv", rows)


def save_best_route(out: Path, problem: TSP, ids, length: float, method: str):
    positions = [problem.points[city - 1] for city in ids]
    cumulative = 0.0
    rows = []
    for step, (city, (x, y)) in enumerate(zip(ids, positions)):
        leg = problem.distances[ids[step - 1] - 1][city - 1] if step else 0
        cumulative += leg
        rows.append(
            {
                "step": step,
                "city": city,
                "x": x,
                "y": y,
                "leg_length": leg,
                "cumulative_length": cumulative,
            }
        )
    save_csv(out / "best_route.csv", rows)

    fig, axis = plt.subplots(figsize=(7, 7), layout="constrained")
    x, y = zip(*positions)
    axis.plot(x, y, color="#146e86", linewidth=1.6, zorder=1)
    axis.scatter(x[:-1], y[:-1], color="#164445", s=32, zorder=2)
    axis.scatter(
        x[0], y[0], color="#bd592a", marker="s", s=62, zorder=3, label="Старт и финиш"
    )
    for city, (px, py) in enumerate(problem.points, start=1):
        axis.annotate(str(city), (px, py), xytext=(5, 5), textcoords="offset points")
    axis.set(
        xlabel="x",
        ylabel="y",
        aspect="equal",
        title=f"Лучший найденный маршрут\n{LABELS[method]}, длина {length:.3f}",
    )
    axis.margins(0.1)
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    fig.savefig(out / "best_route.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Сравнение генетических алгоритмов и случайного поиска"
    )
    parser.add_argument("--cities", type=Path, default=CITY_FILE)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Число запусков должно быть положительным")
    if args.budget < BASE.pop_size:
        parser.error(
            f"Бюджет должен быть не меньше размера популяции ({BASE.pop_size})"
        )
    try:
        problem = load_cities(args.cities)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if len(problem.points) <= 16:
        optimum, optimal_tour = held_karp(problem)
    else:
        optimum, optimal_tour = None, None
    checkpoints = np.unique(np.linspace(1, args.budget, 101, dtype=int))
    seeds = list(range(args.seed, args.seed + args.runs))
    rows = []
    trajectories = {}
    for method, config in METHODS.items():
        history = []
        for seed in seeds:
            result = run(problem, config, args.budget, seed)
            if optimum is not None:
                gap = max(0.0, 100 * (result.best_length - optimum) / optimum)
                hit = next(
                    (
                        i
                        for i, length in enumerate(result.history, 1)
                        if abs(length - optimum) <= OPTIMUM_TOLERANCE
                    ),
                    None,
                )
            else:
                gap = hit = None
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "best_length": result.best_length,
                    "evaluations": result.evaluations,
                    "seconds": result.seconds,
                    "crossovers": result.crossovers,
                    "repairs": result.repairs,
                    "gap_percent": gap,
                    "evaluations_to_optimum": hit,
                    "route": " -> ".join(map(str, route_ids(result.best_tour))),
                }
            )
            history.append(np.asarray(result.history)[checkpoints - 1])
        trajectories[method] = np.asarray(history)
        print(
            f"{LABELS[method]}: медиана {np.median(trajectories[method][:, -1]):.6f}",
            flush=True,
        )

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    best = min(
        (row for row in rows if row["method"] != "random"),
        key=lambda row: row["best_length"],
    )
    best_ids = tuple(map(int, best["route"].split(" -> ")))
    meta = {
        "variant": {"N": 1, "Q": 1, "Y": 26, "V": 11},
        "cities_file": args.cities.name,
        "cities_sha256": hashlib.sha256(args.cities.read_bytes()).hexdigest(),
        "city_count": len(problem.points),
        "data_seed": DATA_SEED
        if problem.points == generate_points(len(problem.points), DATA_SEED)
        else None,
        "distance": "euclidean",
        "budget": args.budget,
        "seeds": seeds,
        "methods": {
            name: asdict(config) if config else None for name, config in METHODS.items()
        },
        "exact": {
            "method": "held_karp",
            "length": optimum,
            "route": route_ids(optimal_tour),
            "tolerance": OPTIMUM_TOLERANCE,
        }
        if optimal_tour is not None
        else None,
        "best_ga": {
            "method": best["method"],
            "seed": best["seed"],
            "length": best["best_length"],
            "route": best_ids,
        },
    }
    (out / "config.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    save_csv(out / "runs.csv", rows)
    save_csv(out / "summary.csv", list(summaries(rows, optimum)))
    save_csv(out / "examples.csv", constraint_examples(problem))
    plot_convergence(out, checkpoints, trajectories, optimum)
    save_best_route(out, problem, best_ids, best["best_length"], best["method"])
    print(f"Результаты: {out.resolve()}")


if __name__ == "__main__":
    main()
