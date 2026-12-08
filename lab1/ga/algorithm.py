"""Генетический алгоритм с вещественным кодированием и базовая случайная выборка."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import operators as op
from .functions import Problem


@dataclass
class GAConfig:
    pop_size: int = 100
    max_evals: int = 50_000
    selection: str = "tournament"
    tournament_k: int = 3
    rank_sp: float = 1.8
    crossover: str = "blx"
    pc: float = 0.9
    blx_alpha: float = 0.5
    sbx_eta: float = 15.0
    pm: float | None = None
    sigma0: float = 0.1
    sigma_adapt: str = "one_fifth"
    adapt_factor: float = 0.9
    target_success: float = 0.2
    sigma_min: float = 1e-12
    sigma_max: float = 0.5
    elite: int = 2
    bounds: str = "reflect"
    restart_patience: int | None = None
    restart_tol: float = 1e-3

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunResult:
    best_x: np.ndarray
    best_f: float
    evals: int
    seconds: float

    hist_evals: np.ndarray = field(repr=False)
    hist_best: np.ndarray = field(repr=False)
    hist_mean: np.ndarray = field(repr=False)
    hist_worst: np.ndarray = field(repr=False)
    hist_sigma: np.ndarray = field(repr=False)
    hist_div: np.ndarray = field(repr=False)
    snapshots: dict | None = field(default=None, repr=False)
    restarts: int = 0


def run_ga(problem: Problem, cfg: GAConfig, seed: int, snapshot_gens: tuple[int, ...] = ()) -> RunResult:
    rng = np.random.default_rng(seed)
    d = problem.dim
    lo, hi = problem.lo, problem.hi
    span = hi - lo
    pm = 1.0 / d if cfg.pm is None else cfg.pm
    repair = op.reflect_bounds if cfg.bounds == "reflect" else op.clip_bounds
    f = problem.func
    t0 = time.perf_counter()


    pop = lo + rng.random((cfg.pop_size, d)) * span
    fit = f(pop)
    evals = cfg.pop_size
    sigma = cfg.sigma0

    best_i = int(np.argmin(fit))
    best_x, best_f = pop[best_i].copy(), float(fit[best_i])

    H = {k: [] for k in ("evals", "best", "mean", "worst", "sigma", "div")}
    snaps: dict[int, np.ndarray] = {}

    def record(gen: int):
        H["evals"].append(evals)
        H["best"].append(best_f)
        H["mean"].append(float(np.mean(fit)))
        H["worst"].append(float(np.max(fit)))
        H["sigma"].append(sigma)
        H["div"].append(float(np.mean(np.std(pop, axis=0) / span)))
        if gen in snapshot_gens:
            snaps[gen] = pop.copy()

    gen = 0
    restarts, stall, ref_f = 0, 0, best_f
    record(gen)
    while evals < cfg.max_evals:
        gen += 1
        n_child = min(cfg.pop_size - cfg.elite, cfg.max_evals - evals)
        n_pairs = (n_child + 1) // 2


        if cfg.selection == "tournament":
            parents = op.tournament_selection(fit, 2 * n_pairs, cfg.tournament_k, rng)
        elif cfg.selection == "rank":
            parents = op.rank_selection(fit, 2 * n_pairs, cfg.rank_sp, rng)
        else:
            raise ValueError(cfg.selection)
        i1, i2 = parents[0::2], parents[1::2]
        p1, p2 = pop[i1], pop[i2]


        if cfg.crossover == "blx":
            c1, c2 = op.blx_alpha(p1, p2, cfg.blx_alpha, rng)
        elif cfg.crossover == "sbx":
            c1, c2 = op.sbx(p1, p2, cfg.sbx_eta, rng)
        elif cfg.crossover == "arithmetic":
            c1, c2 = op.arithmetic(p1, p2, rng)
        else:
            raise ValueError(cfg.crossover)
        do_x = (rng.random(n_pairs) < cfg.pc)[:, None]
        c1 = np.where(do_x, c1, p1)
        c2 = np.where(do_x, c2, p2)
        children = np.vstack([c1, c2])[:n_child]
        ref_parent_f = np.concatenate([fit[i1], fit[i2]])[:n_child]


        children, mutated = op.gaussian_mutation(children, pm, sigma, span, rng)
        children = repair(children, lo, hi)


        child_fit = f(children)
        evals += n_child


        if cfg.sigma_adapt == "one_fifth" and mutated.any():
            success = np.mean(child_fit[mutated] < ref_parent_f[mutated])
            if success > cfg.target_success:
                sigma /= cfg.adapt_factor
            elif success < cfg.target_success:
                sigma *= cfg.adapt_factor
            sigma = float(np.clip(sigma, cfg.sigma_min, cfg.sigma_max))


        order = np.argsort(fit)
        n_keep = cfg.pop_size - n_child
        keep = order[:n_keep]
        pop = np.vstack([pop[keep], children])
        fit = np.concatenate([fit[keep], child_fit])

        i = int(np.argmin(fit))
        if fit[i] < best_f:
            best_f, best_x = float(fit[i]), pop[i].copy()


        if cfg.restart_patience is not None:
            if best_f < ref_f * (1.0 - cfg.restart_tol):
                stall, ref_f = 0, best_f
            else:
                stall += 1
            n_new = cfg.pop_size - cfg.elite
            if stall >= cfg.restart_patience and cfg.max_evals - evals >= n_new:
                order = np.argsort(fit)[: cfg.elite]
                fresh = lo + rng.random((n_new, d)) * span
                pop = np.vstack([pop[order], fresh])
                fit = np.concatenate([fit[order], f(fresh)])
                evals += n_new
                sigma = cfg.sigma0
                restarts += 1
                stall, ref_f = 0, best_f
        record(gen)

    return RunResult(
        best_x=best_x,
        best_f=best_f,
        evals=evals,
        seconds=time.perf_counter() - t0,
        hist_evals=np.array(H["evals"]),
        hist_best=np.array(H["best"]),
        hist_mean=np.array(H["mean"]),
        hist_worst=np.array(H["worst"]),
        hist_sigma=np.array(H["sigma"]),
        hist_div=np.array(H["div"]),
        snapshots=snaps or None,
        restarts=restarts,
    )


def run_random_search(problem: Problem, max_evals: int, seed: int, batch: int = 100) -> RunResult:
    """Базовая случайная выборка: равномерные точки в области, тот же бюджет вычислений."""
    rng = np.random.default_rng(seed)
    lo, hi = problem.lo, problem.hi
    t0 = time.perf_counter()
    evals, best_f, best_x = 0, np.inf, None
    he, hb = [], []
    while evals < max_evals:
        n = min(batch, max_evals - evals)
        x = lo + rng.random((n, problem.dim)) * (hi - lo)
        y = problem.func(x)
        evals += n
        i = int(np.argmin(y))
        if y[i] < best_f:
            best_f, best_x = float(y[i]), x[i].copy()
        he.append(evals)
        hb.append(best_f)
    empty = np.array([])
    return RunResult(best_x, best_f, evals, time.perf_counter() - t0,
                     np.array(he), np.array(hb), empty, empty, empty, empty)