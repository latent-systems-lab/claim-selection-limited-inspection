"""Deterministic claim relation and value assignment."""

from __future__ import annotations

from src.schemas import Claim


def assign_relation(claim: Claim, target: Claim) -> str:
    existing = claim.target_relation
    if existing != "background" or claim.metadata.get("synthetic"):
        return existing
    if claim.page_id and claim.page_id == target.page_id:
        return "direct"
    if claim.topic_id == target.topic_id:
        return "indirect"
    return "background"


def apply_weight(claim: Claim, target: Claim, weights: dict[str, float]) -> Claim:
    relation = assign_relation(claim, target)
    return claim.model_copy(update={"target_relation": relation, "value": float(weights[relation])})
