"""Threshold construction helpers."""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import Claim


@dataclass(frozen=True)
class ThresholdPlan:
    threshold_R: float
    deficit_delta: float
    f_star: int
    top_f_star_claim_ids: list[str]
    supported_only_best_score: float
    positive_gain_count: int


@dataclass(frozen=True)
class ExactSizePlan:
    target_n: int
    threshold_R: float
    min_unsupported: int
    top_unsupported_claim_ids: list[str]
    supported_used: int
    best_score: float


def construct_threshold(
    claims: list[Claim],
    desired_f_star: int,
    *,
    baseline_supported_count: int = 15,
) -> tuple[float, float, int, list[str]]:
    supported = sorted((claim for claim in claims if claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id))
    unsupported = sorted(
        (claim for claim in claims if not claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id)
    )
    if not unsupported:
        raise ValueError("Threshold construction requires unsupported claims")
    f_star = min(max(1, desired_f_star), len(unsupported))
    top = unsupported[:f_star]
    deficit = float(sum(claim.value for claim in top))
    baseline = float(sum(claim.value for claim in supported[:baseline_supported_count]))
    return baseline + deficit, deficit, f_star, [claim.claim_id for claim in top]


def recompute_f_star(claims: list[Claim], deficit_delta: float) -> int:
    values = sorted((claim.value for claim in claims if not claim.is_supported), reverse=True)
    cumulative = 0.0
    for index, value in enumerate(values, start=1):
        cumulative += value
        if cumulative >= deficit_delta:
            return index
    return len(values) + 1


def replacement_gains(claims: list[Claim], target_n: int) -> tuple[float, list[tuple[float, Claim]]]:
    supported_values = sorted((claim.value for claim in claims if claim.is_supported), reverse=True)
    unsupported = sorted(
        (claim for claim in claims if not claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id)
    )
    selected_supported = supported_values[:target_n]
    open_slots = max(0, target_n - len(selected_supported))
    replacement_costs = [0.0] * open_slots
    replacement_costs.extend(sorted(selected_supported)[: max(0, len(unsupported) - open_slots)])
    gains = [
        (float(claim.value - cost), claim)
        for claim, cost in zip(unsupported, replacement_costs)
        if claim.value - cost > 0
    ]
    gains.sort(key=lambda item: (-item[0], -item[1].value, item[1].claim_id))
    return float(sum(selected_supported)), gains


def replacement_gain_map(claims: list[Claim], target_n: int) -> dict[str, float]:
    """Return each positively pivotal unsupported claim's replacement gain."""
    _, gains = replacement_gains(claims, target_n)
    return {claim.claim_id: gain for gain, claim in gains}


def construct_replacement_gain_threshold(
    claims: list[Claim], target_n: int, desired_f_star: int
) -> ThresholdPlan | None:
    baseline, gains = replacement_gains(claims, target_n)
    if not gains:
        return None
    f_star = min(max(1, desired_f_star), len(gains), 3)
    pivotal = gains[:f_star]
    deficit = float(sum(gain for gain, _ in pivotal))
    return ThresholdPlan(
        threshold_R=baseline + deficit,
        deficit_delta=deficit,
        f_star=f_star,
        top_f_star_claim_ids=[claim.claim_id for _, claim in pivotal],
        supported_only_best_score=baseline,
        positive_gain_count=len(gains),
    )


def construct_exact_size_plan(claims: list[Claim], target_n: int, threshold_R: float) -> ExactSizePlan | None:
    supported = sorted((claim for claim in claims if claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id))
    unsupported = sorted(
        (claim for claim in claims if not claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id)
    )
    if target_n > len(claims):
        return None
    lower = max(0, target_n - len(supported))
    upper = min(len(unsupported), target_n)
    for min_unsupported in range(lower, upper + 1):
        supported_used = target_n - min_unsupported
        if supported_used > len(supported):
            continue
        score = float(sum(claim.value for claim in unsupported[:min_unsupported]) + sum(claim.value for claim in supported[:supported_used]))
        if score >= threshold_R:
            return ExactSizePlan(
                target_n=target_n,
                threshold_R=threshold_R,
                min_unsupported=min_unsupported,
                top_unsupported_claim_ids=[claim.claim_id for claim in unsupported[:min_unsupported]],
                supported_used=supported_used,
                best_score=score,
            )
    return None
