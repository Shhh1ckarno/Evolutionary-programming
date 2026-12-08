"""Демонстрация сходимости ГА на двумерной версии функции (только для иллюстрации).

    python demo_2d.py --seed 3
    python demo_2d.py --seed 3 --animate
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ga import GAConfig, make_problem, run_ga


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=11)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--animate", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/plots/demo_2d.png"))
    args = ap.parse_args()

    problem = make_problem(args.variant, dim=2)
    cfg = GAConfig(pop_size=args.pop, max_evals=args.pop + args.gens * (args.pop - 2))
    gens = tuple(range(args.gens + 1))
    r = run_ga(problem, cfg, args.seed, snapshot_gens=gens)

    g = np.linspace(problem.lower, problem.upper, 400)
    X1, X2 = np.meshgrid(g, g)
    Z = problem.func(np.column_stack([X1.ravel(), X2.ravel()])).reshape(X1.shape)

    if args.animate:
        import matplotlib.animation as anim

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.contourf(X1, X2, Z, levels=40, cmap="viridis")
        sc = ax.scatter([], [], c="red", s=14)
        title = ax.set_title("")

        def update(k):
            P = r.snapshots[k]
            sc.set_offsets(P)
            title.set_text(f"поколение {k}, лучшее f = {r.hist_best[k]:.2e}, σ = {r.hist_sigma[k]:.1e}")
            return sc, title

        _ = anim.FuncAnimation(fig, update, frames=gens, interval=250, repeat=True)
        plt.show()
        return

    show = [0, 2, 5, 10, 20, args.gens]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, k in zip(axs.ravel(), show):
        ax.contourf(X1, X2, Z, levels=40, cmap="viridis")
        P = r.snapshots[k]
        ax.scatter(P[:, 0], P[:, 1], c="red", s=12, edgecolors="white", linewidths=0.4)
        ax.set_title(f"поколение {k}: лучшее f = {r.hist_best[k]:.1e}")
        ax.set_xlim(problem.lower, problem.upper)
        ax.set_ylim(problem.lower, problem.upper)
    fig.suptitle(f"{problem.name}, d = 2 (демонстрация), μ = {args.pop}, seed = {args.seed}")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Сохранено: {args.out}; итог f = {r.best_f:.3e}, x = {r.best_x}")


if __name__ == "__main__":
    main()