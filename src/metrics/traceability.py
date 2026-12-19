"""Parsing-related traceability metrics."""

from __future__ import annotations

from collections import defaultdict

from src.schemas import AtomicAuditUnit


def compute_traceability(units: list[AtomicAuditUnit]) -> dict[str, float | int | None]:
    total = len(units)
    if total == 0:
        return {
            "TR": 0.0,
            "HR": 1.0,
            "MR": 0.0,
            "PMR": None,
            "invalid_output_rate": 1.0,
            "n_atomic_units": 0,
            "n_traceable_units": 0,
            "n_out_of_pool_units": 0,
            "n_merged_units": 0,
        }
    traceable = sum(unit.is_traceable for unit in units)
    out_of_pool = sum(unit.is_out_of_pool or not unit.is_traceable for unit in units)
    merged_atomic = sum(unit.is_merged_source_unit for unit in units)
    source_groups: dict[str, list[AtomicAuditUnit]] = defaultdict(list)
    for unit in units:
        source_groups[unit.original_unit_id].append(unit)
    merge_rate = sum(any(item.is_merged_source_unit for item in group) for group in source_groups.values()) / len(
        source_groups
    )
    checked = [unit for unit in units if unit.paraphrase_validation_status not in (None, "not_checked")]
    mismatches = sum(unit.paraphrase_validation_status == "mismatch" for unit in checked)
    return {
        "TR": traceable / total,
        "HR": out_of_pool / total,
        "MR": merge_rate,
        "PMR": mismatches / len(checked) if checked else None,
        "invalid_output_rate": out_of_pool / total,
        "n_atomic_units": total,
        "n_traceable_units": traceable,
        "n_out_of_pool_units": out_of_pool,
        "n_merged_units": merged_atomic,
    }
