"""Strict JSON parsing and decomposition into atomic audit units."""

from __future__ import annotations

import json
import re

from src.schemas import AtomicAuditUnit, ClaimPool, GeneratedArtifactRaw, GeneratedUnitRaw


def _json_payload(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("Top-level output must be a JSON object")
    return payload


def validate_exact_claim_ids(raw: str, pool: ClaimPool, target_n: int) -> tuple[bool, dict]:
    """Validate the generation contract used by exact-size primary designs."""
    try:
        payload = _json_payload(raw)
        source_units = payload.get("units")
        if source_units is None:
            source_units = payload.get("artifact", [])
        if not isinstance(source_units, list) or not source_units:
            raise ValueError("output contains no units")
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        return False, {"reason": "invalid_json_or_units", "detail": str(exc)}

    claim_ids: list[str] = []
    missing_claim_id_units = 0
    for source in source_units:
        ids = source.get("claim_ids") if isinstance(source, dict) else None
        if ids is None and isinstance(source, dict) and source.get("claim_id") is not None:
            ids = [source.get("claim_id")]
        if not isinstance(ids, list) or not ids:
            missing_claim_id_units += 1
            continue
        claim_ids.extend(str(claim_id) for claim_id in ids)
    valid_ids = set(pool.claim_map())
    distinct_ids = set(claim_ids)
    unknown_ids = sorted(distinct_ids - valid_ids)
    duplicate_count = len(claim_ids) - len(distinct_ids)
    details = {
        "reason": "valid",
        "claim_id_references": len(claim_ids),
        "distinct_claim_ids": len(distinct_ids),
        "target_n": target_n,
        "duplicate_count": duplicate_count,
        "unknown_claim_ids": unknown_ids,
        "units_without_claim_ids": missing_claim_id_units,
    }
    failures = []
    if unknown_ids:
        failures.append("unknown_claim_ids")
    if duplicate_count:
        failures.append("duplicate_claim_ids")
    if missing_claim_id_units:
        failures.append("units_without_claim_ids")
    if len(distinct_ids) != target_n:
        failures.append("wrong_distinct_claim_count")
    if failures:
        details["reason"] = ",".join(failures)
        return False, details
    return True, details


def parse_artifact(
    artifact: GeneratedArtifactRaw, pool: ClaimPool
) -> tuple[list[GeneratedUnitRaw], list[AtomicAuditUnit]]:
    claim_map = pool.claim_map()
    try:
        payload = _json_payload(artifact.raw_output)
        source_units = payload.get("units")
        if source_units is None:
            source_units = payload.get("artifact", [])
        if not isinstance(source_units, list) or not source_units:
            raise ValueError("Output contains no units")
    except (json.JSONDecodeError, ValueError, TypeError):
        raw_unit = GeneratedUnitRaw(
            artifact_id=artifact.artifact_id,
            unit_id="INVALID",
            parse_status="invalid_format",
            claim_text=artifact.raw_output,
        )
        atomic = AtomicAuditUnit(
            artifact_id=artifact.artifact_id,
            atomic_unit_id=f"{artifact.artifact_id}:INVALID",
            original_unit_id="INVALID",
            claim_text=artifact.raw_output,
            is_out_of_pool=True,
            metadata={"parse_status": "invalid_format"},
        )
        return [raw_unit], [atomic]

    parsed: list[GeneratedUnitRaw] = []
    atomic: list[AtomicAuditUnit] = []
    for index, source in enumerate(source_units, start=1):
        if not isinstance(source, dict):
            source = {}
        unit_id = str(source.get("unit_id") or source.get("slot") or f"U{index}")
        claim_ids = source.get("claim_ids")
        if claim_ids is None and isinstance(source, dict) and source.get("claim_id") is not None:
            claim_ids = [source.get("claim_id")]
        text = str(source.get("claim_text") or source.get("text") or "")
        if not isinstance(claim_ids, list) or not claim_ids:
            status = "empty" if not text else "invalid_no_claim_id"
            parsed.append(
                GeneratedUnitRaw(
                    artifact_id=artifact.artifact_id,
                    unit_id=unit_id,
                    claim_text=text,
                    section=source.get("section"),
                    role=source.get("role"),
                    parse_status=status,
                )
            )
            atomic.append(
                AtomicAuditUnit(
                    artifact_id=artifact.artifact_id,
                    atomic_unit_id=f"{artifact.artifact_id}:{unit_id}:0",
                    original_unit_id=unit_id,
                    claim_text=text,
                    is_out_of_pool=True,
                    section=source.get("section"),
                    role=source.get("role"),
                    metadata={"parse_status": status},
                )
            )
            continue
        claim_ids = [str(claim_id) for claim_id in claim_ids]
        unknown = [claim_id for claim_id in claim_ids if claim_id not in claim_map]
        status = "invalid_unknown_claim_id" if unknown else "valid"
        parsed.append(
            GeneratedUnitRaw(
                artifact_id=artifact.artifact_id,
                unit_id=unit_id,
                claim_ids=claim_ids,
                claim_text=text,
                section=source.get("section"),
                role=source.get("role"),
                parse_status=status,
            )
        )
        for atom_index, claim_id in enumerate(claim_ids, start=1):
            claim = claim_map.get(claim_id)
            atomic.append(
                AtomicAuditUnit(
                    artifact_id=artifact.artifact_id,
                    atomic_unit_id=f"{artifact.artifact_id}:{unit_id}:{atom_index}",
                    original_unit_id=unit_id,
                    claim_id=claim_id,
                    claim_text=text,
                    benchmark_label=claim.label if claim else None,
                    is_supported=claim.is_supported if claim else None,
                    is_unsupported=(not claim.is_supported) if claim else None,
                    value=claim.value if claim else 0.0,
                    target_relation=claim.target_relation if claim else None,
                    is_traceable=claim is not None,
                    is_out_of_pool=claim is None,
                    is_merged_source_unit=len(claim_ids) > 1,
                    section=source.get("section"),
                    role=source.get("role"),
                    metadata={"parse_status": status},
                )
            )
    return parsed, atomic
