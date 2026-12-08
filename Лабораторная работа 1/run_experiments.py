from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ga import GAConfig, make_problem, run_ga, run_random_search, variant_number

FLOOR = 1e-16
TARGET = 1e-6
EARLY_BUDGET = 5000


def build_configs(budget: int) -> dict[str, GAConfig]:
    base = GAConfig(max_evals=budget)
    return {
        "base": base,
        "sel_rank": replace(base, selection="rank"),
        "pm_0.3": replace(base, pm=0.3),
        "sigma_fixed_0.1": replace(base, sigma_adapt="none", sigma0=0.1),
        "sigma_fixed_0.01": replace(base, sigma_adapt="none", sigma0=0.01),
        "sel_rank_sigma_0.01": replace(
            base, selection="rank", sigma_adapt="none", sigma0=0.01
        ),
        "xover_sbx": replace(base, crossover="sbx"),
        "xover_arith": replace(base, crossover="arithmetic"),
        "pc_0.5": replace(base, pc=0.5),
        "pop_30": replace(base, pop_size=30),
        "pop_300": replace(base, pop_size=300),
    }


SERIES = {
    "selection": ["base", "sel_rank"],
    "selection_fixed_sigma": ["sigma_fixed_0.01", "sel_rank_sigma_0.01"],
    "mutation_prob": ["base", "pm_0.3"],
    "mutation_scale": ["base", "sigma_fixed_0.1", "sigma_fixed_0.01"],
    "crossover": ["base", "xover_sbx", "xover_arith"],
    "crossover_prob": ["base", "pc_0.5"],
    "population": ["pop_30", "base", "pop_300"],
    "ga_vs_random": ["base", "random"],
}

LABELS = {
    "base": "база: турнир k=3, BLX-0.5, pc=0.9, pm=1/d, σ адапт., μ=100",
    "sel_rank": "ранговая селекция (sp=1.8, SUS)",
    "pm_0.3": "pm = 0.3",
    "sigma_fixed_0.1": "σ фикс. = 0.1",
    "sigma_fixed_0.01": "σ фикс. = 0.01 (турнир)",
    "sel_rank_sigma_0.01": "σ фикс. = 0.01, ранговая селекция",
    "xover_sbx": "SBX (η=15)",
    "xover_arith": "арифметический",
    "pc_0.5": "pc = 0.5",
    "pop_30": "μ = 30",
    "pop_300": "μ = 300",
    "random": "случайная выборка",
}


def evals_to_target(
    hist_evals: np.ndarray, hist_best: np.ndarray, target: float
) -> float:
    hit = np.nonzero(hist_best <= target)[0]
    return float(hist_evals[hit[0]]) if hit.size else np.nan


def value_at(hist_evals: np.ndarray, hist_best: np.ndarray, budget: int) -> float:
    i = np.searchsorted(hist_evals, budget, side="right") - 1
    return float(hist_best[max(i, 0)])


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("config", sort=False)
    out = pd.DataFrame(
        {
            "runs": g.size(),
            "best": g.best_f.min(),
            "mean": g.best_f.mean(),
            "median": g.best_f.median(),
            "std": g.best_f.std(ddof=1),
            "worst": g.best_f.max(),
            f"success_rate(f<={TARGET:g})": g.best_f.apply(
                lambda s: np.mean(s <= TARGET)
            ),
            "median_evals_to_target": g.evals_to_target.median(),
            f"median_f@{EARLY_BUDGET}": g.f_at_early.median(),
            "mean_time_s": g.seconds.mean(),
            "evals": g.evals.max(),
        }
    )
    return out


def band_plot(ax, x, Y, label, color):
    Y = np.maximum(Y, FLOOR)
    med = np.median(Y, axis=0)
    q1, q3 = np.percentile(Y, [25, 75], axis=0)
    ax.plot(x, med, color=color, lw=1.8, label=label)
    ax.fill_between(x, q1, q3, color=color, alpha=0.25, lw=0)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Серия экспериментов лабораторной работы № 1.\n"
            "\n"
            "Пример:\n"
            "    python run_experiments.py --N 1 --Q 1 --Y 26 --runs 30 --budget 50000 --seed 2026\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--N", type=int, default=1, help="номер студента в группе")
    ap.add_argument(
        "--Q", type=int, default=1, help="индекс группы: 0-507, 1-517, 2-527"
    )
    ap.add_argument("--Y", type=int, default=26, help="две последние цифры года")
    ap.add_argument(
        "--runs",
        type=int,
        default=30,
        help="число независимых запусков на конфигурацию",
    )
    ap.add_argument(
        "--budget", type=int, default=50_000, help="бюджет вычислений функции на запуск"
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="базовый seed; запуск i использует seed+i",
    )
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    v = variant_number(args.N, args.Q, args.Y)
    problem = make_problem(v)
    out: Path = args.out
    (out / "plots").mkdir(parents=True, exist_ok=True)
    seeds = [args.seed + i for i in range(args.runs)]
    configs = build_configs(args.budget)

    print(
        f"Вариант V={v}: {problem.name}, d={problem.dim}, "
        f"x_i ∈ [{problem.lower}, {problem.upper}], f* = {problem.f_opt}"
    )

    meta = {
        "N": args.N,
        "Q": args.Q,
        "Y": args.Y,
        "variant": v,
        "function": problem.name,
        "dim": problem.dim,
        "bounds": [problem.lower, problem.upper],
        "f_opt": problem.f_opt,
        "runs": args.runs,
        "budget": args.budget,
        "seeds": seeds,
        "target": TARGET,
        "configs": {k: c.to_dict() for k, c in configs.items()},
        "random_search": {"max_evals": args.budget, "batch": 100},
    }
    (out / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    rows, hist = [], {}
    for name, cfg in configs.items():
        H = {"evals": None, "best": [], "mean": [], "sigma": [], "div": []}
        for s in seeds:
            r = run_ga(problem, cfg, s)
            rows.append(
                {
                    "config": name,
                    "seed": s,
                    "best_f": r.best_f,
                    "evals": r.evals,
                    "seconds": r.seconds,
                    "evals_to_target": evals_to_target(
                        r.hist_evals, r.hist_best, TARGET
                    ),
                    "f_at_early": value_at(r.hist_evals, r.hist_best, EARLY_BUDGET),
                    "best_x": json.dumps(np.round(r.best_x, 8).tolist()),
                }
            )
            H["evals"] = r.hist_evals
            for k, a in (
                ("best", r.hist_best),
                ("mean", r.hist_mean),
                ("sigma", r.hist_sigma),
                ("div", r.hist_div),
            ):
                H[k].append(a)
        hist[name] = {k: (np.array(a) if k != "evals" else a) for k, a in H.items()}
        print(
            f"  {name:18s} median best = {np.median([x['best_f'] for x in rows if x['config'] == name]):.3e}"
        )

    H = {"evals": None, "best": []}
    for s in seeds:
        r = run_random_search(problem, args.budget, s)
        rows.append(
            {
                "config": "random",
                "seed": s,
                "best_f": r.best_f,
                "evals": r.evals,
                "seconds": r.seconds,
                "evals_to_target": evals_to_target(r.hist_evals, r.hist_best, TARGET),
                "f_at_early": value_at(r.hist_evals, r.hist_best, EARLY_BUDGET),
                "best_x": json.dumps(np.round(r.best_x, 8).tolist()),
            }
        )
        H["evals"] = r.hist_evals
        H["best"].append(r.hist_best)
    hist["random"] = {"evals": H["evals"], "best": np.array(H["best"])}
    print(
        f"  {'random':18s} median best = {np.median([x['best_f'] for x in rows if x['config'] == 'random']):.3e}"
    )

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv")
    np.savez_compressed(
        out / "histories.npz",
        **{f"{c}__{k}": a for c, h in hist.items() for k, a in h.items()},
    )
    with pd.option_context(
        "display.width",
        200,
        "display.max_columns",
        20,
        "display.float_format",
        "{:.3e}".format,
    ):
        print(summary)

    make_plots(problem, hist, df, out / "plots")
    print(f"Готово: {out.resolve()}")


def make_plots(problem, hist, df, pdir: Path):
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    h = hist["base"]
    B = np.maximum(h["best"], FLOOR)
    gens = np.arange(B.shape[1])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(
        gens,
        B.min(0),
        B.max(0),
        color=colors[0],
        alpha=0.15,
        lw=0,
        label="min–max по запускам",
    )
    ax.fill_between(
        gens,
        *np.percentile(B, [25, 75], axis=0),
        color=colors[0],
        alpha=0.35,
        lw=0,
        label="IQR (25–75%)",
    )
    ax.plot(
        gens, np.median(B, 0), color=colors[0], lw=2, label="медиана лучшего значения"
    )
    ax.plot(
        gens,
        B.mean(0),
        color=colors[0],
        lw=1,
        ls="--",
        label="среднее лучшего значения",
    )
    ax.plot(
        gens,
        np.median(np.maximum(h["mean"], FLOOR), 0),
        color=colors[1],
        lw=1.2,
        label="медиана среднего по популяции",
    )
    ax.set_yscale("log")
    ax.set_xlabel("поколение")
    ax.set_ylabel("f (лучшее найденное)")
    ax.set_title(
        f"{problem.name}, d={problem.dim}: базовая конфигурация, {B.shape[0]} запусков"
    )
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pdir / "convergence_base.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(gens, np.median(h["sigma"], 0), label="σ (медиана по запускам)")
    ax.plot(
        gens,
        np.median(np.maximum(h["div"], FLOOR), 0),
        label="разнообразие: ср. СКО гена / ширина",
    )
    ax.set_yscale("log")
    ax.set_xlabel("поколение")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title("Адаптация масштаба мутации и разнообразие (база)")
    fig.tight_layout()
    fig.savefig(pdir / "sigma_diversity.png", dpi=150)
    plt.close(fig)

    for series, names in SERIES.items():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, n in enumerate(names):
            band_plot(ax, hist[n]["evals"], hist[n]["best"], LABELS[n], colors[i])
        ax.set_yscale("log")
        ax.set_xlabel("вычисления функции")
        ax.set_ylabel("f (лучшее найденное), медиана и IQR")
        ax.set_title(f"Сравнение: {series}")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(pdir / f"compare_{series}.png", dpi=150)
        plt.close(fig)

    order = list(dict.fromkeys(df.config))
    data = [np.maximum(df.loc[df.config == c, "best_f"].values, FLOOR) for c in order]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, len(order) + 1), order, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("итоговое лучшее f")
    ax.set_title("Распределение итоговых результатов по конфигурациям")
    ax.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout()
    fig.savefig(pdir / "boxplot_final.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.linspace(problem.lower, problem.upper, 4001)
    axs[0].plot(x, np.abs(x * np.sin(x) + 0.1 * x))
    axs[0].set_title("Слагаемое g(x) = |x sin x + 0.1x|")
    axs[0].set_xlabel("x_i")
    axs[0].grid(alpha=0.3)
    g = np.linspace(problem.lower, problem.upper, 501)
    X1, X2 = np.meshgrid(g, g)
    Z = problem.func(np.column_stack([X1.ravel(), X2.ravel()])).reshape(X1.shape)
    cs = axs[1].contourf(X1, X2, Z, levels=40, cmap="viridis")
    fig.colorbar(cs, ax=axs[1])
    axs[1].set_title("Двумерное сечение (d = 2)")
    axs[1].set_xlabel("x_1")
    axs[1].set_ylabel("x_2")
    fig.tight_layout()
    fig.savefig(pdir / "landscape.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
