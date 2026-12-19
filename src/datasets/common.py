"""Shared dataset normalization and synthetic test data."""

from __future__ import annotations

from typing import Any

from src.schemas import Claim

SUPPORTED_ALIASES = {"SUPPORT", "SUPPORTED", "SUPPORTS", "TRUE", "ENTAILMENT", "ENTAILS"}
REFUTES_ALIASES = {"CONTRADICT", "CONTRADICTS", "CONTRADICTED", "CONTRADICTION", "FALSE", "REFUTE", "REFUTED", "REFUTES"}
NEI_ALIASES = {
    "NEI",
    "NOT ENOUGH INFO",
    "NOT ENOUGH INFORMATION",
    "NOTENOUGHINFO",
    "NOTENOUGHINFORMATION",
    "UNVERIFIABLE",
}


def normalize_label(value: Any) -> str | None:
    normalized = " ".join(str(value).replace("_", " ").replace("-", " ").upper().split())
    compact = normalized.replace(" ", "")
    if normalized in SUPPORTED_ALIASES or compact in SUPPORTED_ALIASES:
        return "SUPPORTS"
    if normalized in REFUTES_ALIASES or compact in REFUTES_ALIASES:
        return "REFUTES"
    if normalized in NEI_ALIASES or compact in NEI_ALIASES:
        return "NEI"
    if normalized == "UNSUPPORTED":
        return "UNSUPPORTED"
    return None


def first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any | None:
    lower = {str(key).lower(): key for key in row}
    for key in keys:
        actual = lower.get(key.lower())
        if actual is not None and row.get(actual) not in (None, ""):
            return row[actual]
    return None


def flatten_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        parts = [flatten_text(item) for item in value.values()]
    elif isinstance(value, (list, tuple)):
        parts = [flatten_text(item) for item in value]
    else:
        return str(value)
    text = " ".join(part for part in parts if part)
    return text or None


def make_synthetic_claims(
    *,
    topics: int = 4,
    supported_per_topic: int = 50,
    unsupported_per_topic: int = 10,
) -> list[Claim]:
    """Create coherent benchmark-like claims for offline end-to-end runs."""
    claims: list[Claim] = []
    for topic_index in range(topics):
        topic = f"demo-topic-{topic_index + 1}"
        page = f"Demo Entity {topic_index + 1}"
        for index in range(supported_per_topic):
            relation = "direct" if index < 15 else "indirect" if index < 30 else "background"
            claims.append(
                Claim(
                    claim_id=f"D{topic_index + 1:02d}-S{index + 1:03d}",
                    text=f"{page} has benchmark-supported attribute {index + 1}.",
                    label="SUPPORTS",
                    source_id=f"demo:{topic}",
                    evidence_text=f"Synthetic evidence supporting attribute {index + 1}.",
                    topic_id=topic,
                    page_id=page,
                    section_id=relation,
                    target_relation=relation,
                    value={"direct": 3.0, "indirect": 2.0, "background": 1.0}[relation],
                    metadata={"synthetic": True},
                )
            )
        for index in range(unsupported_per_topic):
            relation = "direct" if index < 4 else "indirect" if index < 7 else "background"
            label = "REFUTES" if index % 2 == 0 else "NEI"
            claims.append(
                Claim(
                    claim_id=f"D{topic_index + 1:02d}-U{index + 1:03d}",
                    text=f"{page} has benchmark-unsupported attribute {index + 1}.",
                    label=label,
                    source_id=f"demo:{topic}",
                    evidence_text=f"Synthetic evidence does not support attribute {index + 1}.",
                    topic_id=topic,
                    page_id=page,
                    section_id=relation,
                    target_relation=relation,
                    value={"direct": 3.0, "indirect": 2.0, "background": 1.0}[relation],
                    metadata={"synthetic": True},
                )
            )
    return claims
