"""Audit selection policies."""

from __future__ import annotations

import re

import numpy as np

from src.schemas import AtomicAuditUnit


def _budget(units: list[AtomicAuditUnit], b: int) -> int:
    if b < 0:
        raise ValueError("Audit budget must be non-negative")
    return min(b, len(units))


def random_audit(units: list[AtomicAuditUnit], b: int, rng: np.random.Generator) -> list[AtomicAuditUnit]:
    size = _budget(units, b)
    if size == 0:
        return []
    indices = rng.choice(len(units), size=size, replace=False)
    return [units[int(index)] for index in indices]


def targeted_value_claimid_audit(units: list[AtomicAuditUnit], b: int) -> list[AtomicAuditUnit]:
    """Select highest-value units with an artifact-order-independent tie-break."""
    size = _budget(units, b)
    return sorted(units, key=lambda unit: (-unit.value, unit.claim_id or "", unit.atomic_unit_id))[:size]


def targeted_value_order_sensitive_audit(units: list[AtomicAuditUnit], b: int) -> list[AtomicAuditUnit]:
    """Select highest-value units while preserving artifact order among ties."""
    return sorted(units, key=lambda unit: -unit.value)[: _budget(units, b)]


def targeted_value_random_tie_audit(
    units: list[AtomicAuditUnit], b: int, rng: np.random.Generator
) -> list[AtomicAuditUnit]:
    """Select highest-value units with seeded random tie-breaking."""
    tie_breaks = rng.random(len(units))
    ranked = sorted(zip(units, tie_breaks), key=lambda item: (-item[0].value, item[1]))
    return [unit for unit, _ in ranked[: _budget(units, b)]]


def targeted_value_audit(units: list[AtomicAuditUnit], b: int) -> list[AtomicAuditUnit]:
    """Backward-compatible alias for the order-independent primary policy."""
    return targeted_value_claimid_audit(units, b)


def noisy_scores(
    units: list[AtomicAuditUnit],
    rng: np.random.Generator,
    sigma: float = 1.0,
    score_type: str = "gaussian",
) -> dict[str, float]:
    if score_type == "role":
        role_scores = {"main": 3.0, "support": 2.0, "background": 1.0}
        return {unit.atomic_unit_id: role_scores.get(unit.role or "", 0.0) for unit in units}
    if score_type == "rank":
        values = np.array([unit.value for unit in units])
        perturbation = rng.normal(0, sigma, size=len(units))
        return {unit.atomic_unit_id: float(score) for unit, score in zip(units, values + perturbation)}
    return {unit.atomic_unit_id: float(unit.value + rng.normal(0, sigma)) for unit in units}


def targeted_noisy_audit(
    units: list[AtomicAuditUnit],
    b: int,
    rng: np.random.Generator,
    sigma: float = 1.0,
    score_type: str = "gaussian",
) -> list[AtomicAuditUnit]:
    scores = noisy_scores(units, rng, sigma=sigma, score_type=score_type)
    return sorted(units, key=lambda unit: -scores[unit.atomic_unit_id])[: _budget(units, b)]


def hybrid_audit(
    units: list[AtomicAuditUnit],
    b_targeted: int,
    b_random: int,
    rng: np.random.Generator,
    sigma: float = 1.0,
    score_type: str = "gaussian",
) -> list[AtomicAuditUnit]:
    targeted = targeted_noisy_audit(units, b_targeted, rng, sigma=sigma, score_type=score_type)
    selected_ids = {unit.atomic_unit_id for unit in targeted}
    remaining = [unit for unit in units if unit.atomic_unit_id not in selected_ids]
    random_units = random_audit(remaining, b_random, rng)
    return targeted + random_units


def canonical_policy_name(policy: str, config: dict | None = None) -> str:
    """Resolve configured policy aliases to executable policy implementations."""
    configured = str((config or {}).get("type") or policy)
    if re.fullmatch(r"random_b\d+", configured):
        return "random"
    if re.fullmatch(r"targeted_noisy_sigma_\d+", configured):
        return "targeted_noisy"
    return configured


def sigma_from_policy_alias(policy: str) -> float | None:
    match = re.fullmatch(r"targeted_noisy_sigma_(\d+)", policy)
    if not match:
        return None
    return int(match.group(1)) / 100.0


def select_units(
    policy: str,
    units: list[AtomicAuditUnit],
    b: int,
    rng: np.random.Generator,
    *,
    sigma: float = 1.0,
    b_targeted: int | None = None,
    b_random: int | None = None,
    score_type: str = "gaussian",
) -> list[AtomicAuditUnit]:
    canonical = canonical_policy_name(policy)
    alias_sigma = sigma_from_policy_alias(policy)
    if alias_sigma is not None:
        sigma = alias_sigma
    if canonical == "random":
        return random_audit(units, b, rng)
    if canonical in {"targeted_value", "targeted_value_claimid"}:
        return targeted_value_claimid_audit(units, b)
    if canonical == "targeted_value_random_tie":
        return targeted_value_random_tie_audit(units, b, rng)
    if canonical == "targeted_value_order_sensitive":
        return targeted_value_order_sensitive_audit(units, b)
    if canonical == "targeted_noisy":
        return targeted_noisy_audit(units, b, rng, sigma=sigma, score_type=score_type)
    if canonical == "hybrid":
        return hybrid_audit(
            units,
            b_targeted if b_targeted is not None else b // 2,
            b_random if b_random is not None else b - b // 2,
            rng,
            sigma=sigma,
            score_type=score_type,
        )
    raise ValueError(f"Unknown audit policy: {policy}")
