from __future__ import annotations

import argparse

import numpy as np

from ga import GAConfig, make_problem, run_ga, run_random_search, variant_number


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Одиночный запуск ГА для индивидуального варианта.\n"
            "\n"
            "Пример:\n"
            "    python main.py --N 1 --Q 1 --seed 7\n"
            "    python main.py --seed 7 --selection rank --crossover sbx --pop 50 --budget 20000\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--N", type=int, default=1)
    ap.add_argument("--Q", type=int, default=1)
    ap.add_argument("--Y", type=int, default=26)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--budget", type=int, default=50_000)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--selection", choices=["tournament", "rank"], default="tournament")
    ap.add_argument("--crossover", choices=["blx", "sbx", "arithmetic"], default="blx")
    ap.add_argument("--pc", type=float, default=0.9)
    ap.add_argument("--pm", type=float, default=None, help="по умолчанию 1/d")
    ap.add_argument("--sigma0", type=float, default=0.1)
    ap.add_argument("--sigma-adapt", choices=["one_fifth", "none"], default="one_fifth")
    ap.add_argument("--bounds", choices=["reflect", "clip"], default="reflect")
    args = ap.parse_args()

    problem = make_problem(variant_number(args.N, args.Q, args.Y))
    cfg = GAConfig(
        pop_size=args.pop,
        max_evals=args.budget,
        selection=args.selection,
        crossover=args.crossover,
        pc=args.pc,
        pm=args.pm,
        sigma0=args.sigma0,
        sigma_adapt=args.sigma_adapt,
        bounds=args.bounds,
    )
    print(f"V={problem.variant}: {problem.name}, d={problem.dim}, f*={problem.f_opt}")
    print(cfg)
    r = run_ga(problem, cfg, args.seed)
    rs = run_random_search(problem, args.budget, args.seed)
    np.set_printoptions(precision=6, suppress=True)
    print(f"ГА:   f = {r.best_f:.6e}  за {r.evals} вычислений, {r.seconds:.2f} c")
    print(f"      x = {r.best_x}")
    print(f"Случайный поиск (тот же бюджет): f = {rs.best_f:.6e}")


if __name__ == "__main__":
    main()
