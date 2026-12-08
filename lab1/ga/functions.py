"""Тестовые функции лабораторной работы № 1 и вычисление индивидуального варианта.

Все функции векторизованы: принимают массив формы (n, d) (популяция)
или (d,) (одна точка) и возвращают массив значений формы (n,) или скаляр.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def _as_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return x[None, :], True
    return x, False


def _wrap(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    def inner(x):
        x2, single = _as_2d(x)
        y = fn(x2)
        return float(y[0]) if single else y

    inner.__name__ = fn.__name__
    inner.__doc__ = fn.__doc__
    return inner


def _idx(d: int) -> np.ndarray:
    return np.arange(1, d + 1, dtype=float)


@_wrap
def sphere(x):
    return np.sum(x**2, axis=1)


@_wrap
def rosenbrock(x):
    return np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (x[:, :-1] - 1.0) ** 2, axis=1)


@_wrap
def rastrigin(x):
    d = x.shape[1]
    return 10.0 * d + np.sum(x**2 - 10.0 * np.cos(2 * np.pi * x), axis=1)


@_wrap
def ackley(x):
    d = x.shape[1]
    a = -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2, axis=1) / d))
    b = -np.exp(np.sum(np.cos(2 * np.pi * x), axis=1) / d)
    return a + b + 20.0 + np.e


@_wrap
def griewank(x):
    d = x.shape[1]
    return 1.0 + np.sum(x**2, axis=1) / 4000.0 - np.prod(np.cos(x / np.sqrt(_idx(d))), axis=1)


@_wrap
def schwefel(x):
    d = x.shape[1]
    return 418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=1)


@_wrap
def levy(x):
    w = 1.0 + (x - 1.0) / 4.0
    term1 = np.sin(np.pi * w[:, 0]) ** 2
    wi = w[:, :-1]
    term2 = np.sum((wi - 1) ** 2 * (1 + 10 * np.sin(np.pi * wi + 1) ** 2), axis=1)
    wd = w[:, -1]
    term3 = (wd - 1) ** 2 * (1 + np.sin(2 * np.pi * wd) ** 2)
    return term1 + term2 + term3


@_wrap
def zakharov(x):
    d = x.shape[1]
    s = np.sum(0.5 * _idx(d) * x, axis=1)
    return np.sum(x**2, axis=1) + s**2 + s**4


@_wrap
def dixon_price(x):
    d = x.shape[1]
    i = _idx(d)[1:]
    return (x[:, 0] - 1) ** 2 + np.sum(i * (2 * x[:, 1:] ** 2 - x[:, :-1]) ** 2, axis=1)


@_wrap
def michalewicz(x):
    d = x.shape[1]
    return -np.sum(np.sin(x) * np.sin(_idx(d) * x**2 / np.pi) ** 20, axis=1)


@_wrap
def alpine1(x):
    """Функция Альпина № 1: f(x) = sum |x_i sin(x_i) + 0.1 x_i|, x_i in [-10, 10]."""
    return np.sum(np.abs(x * np.sin(x) + 0.1 * x), axis=1)


@_wrap
def qing(x):
    d = x.shape[1]
    return np.sum((x**2 - _idx(d)) ** 2, axis=1)


@_wrap
def salomon(x):
    r = np.sqrt(np.sum(x**2, axis=1))
    return 1.0 - np.cos(2 * np.pi * r) + 0.1 * r


@_wrap
def styblinski_tang(x):
    return 0.5 * np.sum(x**4 - 16 * x**2 + 5 * x, axis=1)


@_wrap
def sum_squares(x):
    d = x.shape[1]
    return np.sum(_idx(d) * x**2, axis=1)


@_wrap
def bent_cigar(x):
    return x[:, 0] ** 2 + 1e6 * np.sum(x[:, 1:] ** 2, axis=1)


@_wrap
def different_powers(x):
    d = x.shape[1]
    p = 2.0 + 4.0 * (_idx(d) - 1) / (d - 1)
    return np.sum(np.abs(x) ** p, axis=1)


@_wrap
def discus(x):
    return 1e6 * x[:, 0] ** 2 + np.sum(x[:, 1:] ** 2, axis=1)


@_wrap
def happy_cat(x):
    d = x.shape[1]
    s2 = np.sum(x**2, axis=1)
    s1 = np.sum(x, axis=1)
    return np.abs(s2 - d) ** 0.25 + (0.5 * s2 + s1) / d + 0.5


@_wrap
def hgbat(x):
    d = x.shape[1]
    s2 = np.sum(x**2, axis=1)
    s1 = np.sum(x, axis=1)
    return np.abs(s2**2 - s1**2) ** 0.5 + (0.5 * s2 + s1) / d + 0.5


@dataclass(frozen=True)
class Problem:
    variant: int
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    dim: int
    lower: float
    upper: float
    f_opt: float | None

    @property
    def lo(self) -> np.ndarray:
        return np.full(self.dim, self.lower)

    @property
    def hi(self) -> np.ndarray:
        return np.full(self.dim, self.upper)


_MICHALEWICZ_OPT = {5: -4.687658, 10: -9.66015}


VARIANTS: dict[int, tuple] = {
    1: ("Сфера", sphere, -100.0, 100.0, lambda d: 0.0),
    2: ("Розенброк", rosenbrock, -5.0, 10.0, lambda d: 0.0),
    3: ("Растригин", rastrigin, -5.12, 5.12, lambda d: 0.0),
    4: ("Экли", ackley, -32.768, 32.768, lambda d: 0.0),
    5: ("Гриванк", griewank, -600.0, 600.0, lambda d: 0.0),
    6: ("Швефель", schwefel, -500.0, 500.0, lambda d: 0.0),
    7: ("Леви", levy, -10.0, 10.0, lambda d: 0.0),
    8: ("Захаров", zakharov, -5.0, 10.0, lambda d: 0.0),
    9: ("Диксон—Прайс", dixon_price, -10.0, 10.0, lambda d: 0.0),
    10: ("Михалевич", michalewicz, 0.0, np.pi, lambda d: _MICHALEWICZ_OPT.get(d)),
    11: ("Альпина № 1", alpine1, -10.0, 10.0, lambda d: 0.0),
    12: ("Цин", qing, -500.0, 500.0, lambda d: 0.0),
    13: ("Саломон", salomon, -100.0, 100.0, lambda d: 0.0),
    14: ("Стыблинский—Танг", styblinski_tang, -5.0, 5.0, lambda d: -39.16616570377142 * d),
    15: ("Сумма квадратов", sum_squares, -10.0, 10.0, lambda d: 0.0),
    16: ("Изогнутая сигара", bent_cigar, -100.0, 100.0, lambda d: 0.0),
    17: ("Различные степени", different_powers, -1.0, 1.0, lambda d: 0.0),
    18: ("Диск", discus, -100.0, 100.0, lambda d: 0.0),
    19: ("Счастливая кошка", happy_cat, -20.0, 20.0, lambda d: 0.0),
    20: ("HGBat", hgbat, -15.0, 15.0, lambda d: 0.0),
}


def variant_number(n: int, q: int, y: int = 26) -> int:
    """V = 1 + ((17N + 7Q + Y) mod 20)."""
    return 1 + ((17 * n + 7 * q + y) % 20)


def variant_dim(v: int) -> int:
    """d = 5 + (V mod 6)."""
    return 5 + (v % 6)


def make_problem(v: int, dim: int | None = None) -> Problem:
    name, func, lo, hi, fopt = VARIANTS[v]
    d = variant_dim(v) if dim is None else dim
    return Problem(v, name, func, d, lo, hi, fopt(d))