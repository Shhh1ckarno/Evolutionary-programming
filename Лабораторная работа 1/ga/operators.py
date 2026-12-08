"""Эволюционные операторы для вещественного кодирования (реализованы вручную).

Минимизация: чем меньше значение f, тем лучше особь.
"""
from __future__ import annotations

import numpy as np




def tournament_selection(f: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Турнир размера k с возвращением: из k случайных особей выбирается лучшая."""
    contenders = rng.integers(0, len(f), size=(n, k))
    winners = np.argmin(f[contenders], axis=1)
    return contenders[np.arange(n), winners]


def rank_selection(f: np.ndarray, n: int, sp: float, rng: np.random.Generator) -> np.ndarray:
    """Линейная ранговая селекция (Baker) + стохастическая универсальная выборка (SUS).

    sp in [1, 2] — селективное давление: лучшая особь получает ожидаемое число
    копий sp, худшая — 2 - sp. Вероятности зависят только от рангов, поэтому
    масштаб значений f (и его отрицательность) не важен.
    """
    mu = len(f)
    order = np.argsort(f, kind="stable")
    rank = np.empty(mu)
    rank[order] = np.arange(mu)
    p = (sp - (2.0 * sp - 2.0) * rank / (mu - 1)) / mu
    cum = np.cumsum(p)
    cum[-1] = 1.0
    pointers = rng.uniform(0.0, 1.0 / n) + np.arange(n) / n
    idx = np.searchsorted(cum, pointers, side="right")
    idx = np.minimum(idx, mu - 1)
    rng.shuffle(idx)
    return idx





def blx_alpha(p1: np.ndarray, p2: np.ndarray, alpha: float, rng: np.random.Generator):
    """BLX-α: каждый ген потомка равномерно из [min - αI, max + αI], I = |p1 - p2|."""
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    ext = alpha * (hi - lo)
    a, b = lo - ext, hi + ext
    c1 = a + rng.random(p1.shape) * (b - a)
    c2 = a + rng.random(p1.shape) * (b - a)
    return c1, c2


def sbx(p1: np.ndarray, p2: np.ndarray, eta: float, rng: np.random.Generator):
    """Simulated Binary Crossover (Deb, Agrawal 1995), индекс распределения eta."""
    u = rng.random(p1.shape)
    beta = np.where(
        u <= 0.5,
        (2.0 * u) ** (1.0 / (eta + 1.0)),
        (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)),
    )
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return c1, c2


def arithmetic(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator):
    """Полный арифметический кроссовер: c = λ p1 + (1 - λ) p2, λ ~ U(0, 1) на пару."""
    lam = rng.random((p1.shape[0], 1))
    c1 = lam * p1 + (1 - lam) * p2
    c2 = (1 - lam) * p1 + lam * p2
    return c1, c2





def gaussian_mutation(
    x: np.ndarray, pm: float, sigma: float, span: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Гауссовская мутация: каждый ген с вероятностью pm получает шум N(0, (sigma * span)^2).

    Возвращает мутированные векторы и булеву маску «особь была изменена».
    """
    mask = rng.random(x.shape) < pm
    noise = rng.standard_normal(x.shape) * (sigma * span)
    return x + mask * noise, mask.any(axis=1)





def reflect_bounds(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Зеркальное отражение от границ (корректно и при многократном выходе)."""
    width = hi - lo
    y = np.mod(x - lo, 2.0 * width)
    y = np.where(y > width, 2.0 * width - y, y)
    return lo + y


def clip_bounds(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Проекция на границу (обрезка)."""
    return np.clip(x, lo, hi)