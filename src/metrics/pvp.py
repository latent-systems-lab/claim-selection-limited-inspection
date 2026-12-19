"""Closed-form bounded-verification quantities."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _validate(n: int, f: int, b: int) -> None:
    if n < 0 or f < 0 or b < 0 or f > n or b > n:
        raise ValueError(f"Require 0 <= f,b <= n; received n={n}, f={f}, b={b}")


def bad_pass_probability(n: int, f: int, b: int) -> float:
    """Return q(n,f,b)=C(n-f,b)/C(n,b) using log-combinatorics."""
    _validate(n, f, b)
    if b == 0 or f == 0:
        return 1.0
    if n - f < b:
        return 0.0
    log_q = (
        math.lgamma(n - f + 1)
        - math.lgamma(b + 1)
        - math.lgamma(n - f - b + 1)
        - math.lgamma(n + 1)
        + math.lgamma(b + 1)
        + math.lgamma(n - b + 1)
    )
    return float(math.exp(log_q))


def bad_pass_probability_product(n: int, f: int, b: int) -> float:
    _validate(n, f, b)
    if n - f < b:
        return 0.0
    result = 1.0
    for j in range(b):
        result *= 1.0 - f / (n - j)
    return float(result)


def pvp(n: int, f: int, b: int, p: float) -> float:
    return pvp_from_q(p, bad_pass_probability(n, f, b))


def pvp_from_q(p: float, q: float) -> float:
    if not 0.0 <= p <= 1.0 or not 0.0 <= q <= 1.0:
        raise ValueError("p and q must lie in [0,1]")
    denominator = p + (1.0 - p) * q
    if denominator == 0:
        raise ValueError("PVP is undefined for p=0 and q=0")
    return float(p / denominator)


def acceptance_gamma(p: float, value_V: float, loss_L: float) -> float:
    if not 0 < p < 1 or value_V < 0 or loss_L <= 0:
        raise ValueError("Require 0<p<1, V>=0, and L>0")
    return float(p * value_V / ((1.0 - p) * loss_L))


def accept_after_pass(n: int, f: int, b: int, gamma: float) -> bool:
    return bad_pass_probability(n, f, b) <= gamma


@dataclass(frozen=True)
class NStarResult:
    n_star: int
    boundary_censored: bool


def compute_n_star(f: int, b: int, gamma: float, n_max: int) -> NStarResult:
    if f <= 0 or b <= 0 or gamma < 0 or n_max < 0:
        raise ValueError("Require f,b>0, gamma>=0, and n_max>=0")
    n_min = f + b
    if n_max < n_min or bad_pass_probability(n_min, f, b) > gamma:
        return NStarResult(0, False)
    last = n_min
    for n in range(n_min + 1, n_max + 1):
        if bad_pass_probability(n, f, b) <= gamma:
            last = n
        else:
            return NStarResult(last, False)
    return NStarResult(last, True)


def noisy_bad_pass_probability(q: float, epsilon: float) -> float:
    if not 0 <= q <= 1 or not 0 <= epsilon <= 1:
        raise ValueError("q and epsilon must lie in [0,1]")
    return float((1.0 - epsilon) * q + epsilon)


def noisy_threshold(gamma: float, epsilon: float) -> float | None:
    if not 0 <= epsilon <= 1 or gamma < 0:
        raise ValueError("Require epsilon in [0,1] and gamma>=0")
    if epsilon >= gamma or epsilon == 1:
        return None
    return float((gamma - epsilon) / (1.0 - epsilon))
