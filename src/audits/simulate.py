"""Simulation of bounded audit policies over normalized artifacts."""

from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Any

import numpy as np

from src.audits.policies import canonical_policy_name, select_units, sigma_from_policy_alias
from src.schemas import ArtifactMetrics, AtomicAuditUnit, AuditResult
from src.utils import derive_seed


def simulate_artifact_audits(
    metrics: ArtifactMetrics,
    units: list[AtomicAuditUnit],
    policies: dict[str, dict[str, Any]],
    simulations: int,
    seed: int,
    *,
    strict: bool = False,
    accept_pass_only: bool = False,
    aggregate: bool = False,
) -> list[AuditResult]:
    eligible = units if strict else [unit for unit in units if unit.is_traceable]
    bad = any(
        bool(unit.is_unsupported) or (strict and (unit.is_out_of_pool or not unit.is_traceable))
        for unit in eligible
    )
    results: list[AuditResult] = []
    for policy_index, (name, config) in enumerate(policies.items()):
        target_filter = config.get("target_n", config.get("target_ns"))
        if target_filter is not None:
            allowed = (
                {int(value) for value in target_filter}
                if isinstance(target_filter, (list, tuple, set))
                else {int(target_filter)}
            )
            if int(metrics.target_n) not in allowed:
                continue
        policy_type = canonical_policy_name(name, config)
        deterministic = policy_type in {
            "targeted_value",
            "targeted_value_claimid",
            "targeted_value_order_sensitive",
        }
        repeats = 1 if deterministic else simulations
        b = int(config.get("b", 5))
        sigma = config.get("sigma")
        if sigma is None:
            sigma = sigma_from_policy_alias(str(config.get("type") or name))
        if sigma is None:
            sigma = 1.0
        if aggregate and repeats > 1:
            detected_rate = _aggregate_detection_rate(
                policy_type,
                eligible,
                b,
                repeats,
                derive_seed(seed, policy_index),
                sigma=float(sigma),
                b_targeted=config.get("b_targeted"),
                b_random=config.get("b_random"),
                score_type=str(config.get("score_type", config.get("score", "gaussian"))),
                strict=strict,
            )
            pass_rate = 1.0 - detected_rate
            accepted_rate = pass_rate if accept_pass_only else pass_rate * float(metrics.target_success)
            results.append(
                AuditResult(
                    artifact_id=metrics.artifact_id,
                    audit_policy=name,
                    audit_budget_b=b,
                    audited_atomic_unit_ids=[],
                    audited_claim_ids=[],
                    detected_unsupported=detected_rate > 0,
                    pass_audit=pass_rate >= 0.5,
                    target_success=metrics.target_success,
                    bad_artifact=bad,
                    accepted=accepted_rate >= 0.5,
                    simulation_id=-1,
                    metadata={
                        "strict": strict,
                        "artifact_badness_count": metrics.unsupported_count_f_hat,
                        "aggregate": True,
                        "replay_weight": repeats,
                        "pass_rate": pass_rate,
                        "accepted_rate": accepted_rate,
                        "detected_rate": detected_rate,
                    },
                )
            )
            continue
        for simulation_id in range(repeats):
            rng = np.random.default_rng(derive_seed(seed, policy_index, simulation_id))
            audited = select_units(
                policy_type,
                eligible,
                b,
                rng,
                sigma=float(sigma),
                b_targeted=config.get("b_targeted"),
                b_random=config.get("b_random"),
                score_type=str(config.get("score_type", config.get("score", "gaussian"))),
            )
            detected = any(
                bool(unit.is_unsupported) or (strict and (unit.is_out_of_pool or not unit.is_traceable))
                for unit in audited
            )
            passed = not detected
            accepted = passed if accept_pass_only else passed and metrics.target_success
            results.append(
                AuditResult(
                    artifact_id=metrics.artifact_id,
                    audit_policy=name,
                    audit_budget_b=b,
                    audited_atomic_unit_ids=[unit.atomic_unit_id for unit in audited],
                    audited_claim_ids=[unit.claim_id for unit in audited if unit.claim_id],
                    detected_unsupported=detected,
                    pass_audit=passed,
                    target_success=metrics.target_success,
                    bad_artifact=bad,
                    accepted=accepted,
                    simulation_id=simulation_id,
                    metadata={
                        "strict": strict,
                        "artifact_badness_count": metrics.unsupported_count_f_hat,
                        "replay_weight": 1,
                    },
                )
            )
    return results


def _aggregate_detection_rate(
    policy_type: str,
    units: list[AtomicAuditUnit],
    b: int,
    repeats: int,
    seed: int,
    *,
    sigma: float,
    b_targeted: int | None,
    b_random: int | None,
    score_type: str,
    strict: bool,
) -> float:
    if not units or b <= 0:
        return 0.0
    bad_mask = np.array(
        [bool(unit.is_unsupported) or (strict and (unit.is_out_of_pool or not unit.is_traceable)) for unit in units],
        dtype=bool,
    )
    values = np.array([float(unit.value) for unit in units], dtype=float)
    budget = min(b, len(units))
    if policy_type == "random":
        return _random_detection_probability(int(bad_mask.sum()), len(units), budget)
    if policy_type in {"targeted_value", "targeted_value_claimid", "targeted_value_order_sensitive"}:
        audited = targeted_value_claimid_audit(units, budget)
        return float(
            any(bool(unit.is_unsupported) or (strict and (unit.is_out_of_pool or not unit.is_traceable)) for unit in audited)
        )
    rng = np.random.default_rng(seed)
    if policy_type == "targeted_noisy":
        selected = _noisy_selected_indices(values, budget, repeats, rng, sigma=sigma, score_type=score_type)
        return float(np.any(bad_mask[selected], axis=1).mean())
    if policy_type == "hybrid":
        targeted_budget = min(b_targeted if b_targeted is not None else budget // 2, len(units))
        random_budget = b_random if b_random is not None else budget - targeted_budget
        selected = _noisy_selected_indices(values, targeted_budget, repeats, rng, sigma=sigma, score_type=score_type)
        targeted_bad = np.any(bad_mask[selected], axis=1) if targeted_budget else np.zeros(repeats, dtype=bool)
        remaining_bad_rates = []
        all_indices = np.arange(len(units))
        for selected_row, already_detected in zip(selected, targeted_bad):
            if already_detected:
                remaining_bad_rates.append(1.0)
                continue
            remaining = np.setdiff1d(all_indices, selected_row, assume_unique=False)
            remaining_bad = int(bad_mask[remaining].sum())
            remaining_bad_rates.append(_random_detection_probability(remaining_bad, len(remaining), random_budget))
        return float(np.mean(remaining_bad_rates))
    raise ValueError(f"Unknown audit policy: {policy_type}")


def _noisy_selected_indices(
    values: np.ndarray,
    budget: int,
    repeats: int,
    rng: np.random.Generator,
    *,
    sigma: float,
    score_type: str,
) -> np.ndarray:
    if budget <= 0:
        return np.empty((repeats, 0), dtype=int)
    if score_type == "role":
        scores = np.broadcast_to(values, (repeats, len(values)))
    else:
        scores = values + rng.normal(0, sigma, size=(repeats, len(values)))
    selected = np.argpartition(-scores, kth=budget - 1, axis=1)[:, :budget]
    return selected.astype(int)


def _random_detection_probability(bad_count: int, total_count: int, budget: int) -> float:
    if bad_count <= 0 or total_count <= 0 or budget <= 0:
        return 0.0
    budget = min(budget, total_count)
    good_count = total_count - bad_count
    if budget > good_count:
        return 1.0
    return 1.0 - comb(good_count, budget) / comb(total_count, budget)


def group_units_by_artifact(units: list[AtomicAuditUnit]) -> dict[str, list[AtomicAuditUnit]]:
    grouped: dict[str, list[AtomicAuditUnit]] = defaultdict(list)
    for unit in units:
        grouped[unit.artifact_id].append(unit)
    return dict(grouped)
