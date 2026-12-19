from __future__ import annotations

import math

from src.metrics.pvp import bad_pass_probability, bad_pass_probability_product


def test_combinatorial_and_product_forms_match() -> None:
    for n in range(6, 25):
        for f in range(1, min(5, n)):
            for b in range(1, min(5, n) + 1):
                assert math.isclose(bad_pass_probability(n, f, b), bad_pass_probability_product(n, f, b))


def test_q_increases_with_n() -> None:
    values = [bad_pass_probability(n, 2, 5) for n in (8, 12, 20, 40)]
    assert values == sorted(values)


def test_q_decreases_with_f() -> None:
    assert bad_pass_probability(40, 1, 5) > bad_pass_probability(40, 2, 5) > bad_pass_probability(40, 5, 5)


def test_q_zero_when_audit_must_hit_unsupported() -> None:
    assert bad_pass_probability(6, 3, 4) == 0.0
