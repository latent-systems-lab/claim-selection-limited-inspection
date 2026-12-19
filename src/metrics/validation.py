"""Manual paraphrase-validation export and ingestion."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.schemas import AtomicAuditUnit, ClaimPool, GeneratedArtifactRaw


def export_manual_validation_sample(
    units: list[AtomicAuditUnit],
    artifacts: list[GeneratedArtifactRaw],
    pools: list[ClaimPool],
    output_path: str | Path = "data/processed/manual_validation_sample.csv",
    *,
    sample_size: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    artifact_map = {artifact.artifact_id: artifact for artifact in artifacts}
    pool_map = {pool.pool_id: pool for pool in pools}
    rows = []
    for unit in units:
        artifact = artifact_map.get(unit.artifact_id)
        if artifact is None:
            continue
        pool = pool_map[artifact.pool_id]
        claim = pool.claim_map().get(unit.claim_id or "")
        rows.append(
            {
                "artifact_id": unit.artifact_id,
                "unit_id": unit.original_unit_id,
                "atomic_unit_id": unit.atomic_unit_id,
                "claim_id": unit.claim_id,
                "benchmark_claim_text": claim.text if claim else "",
                "generated_claim_text": unit.claim_text,
                "label": claim.label if claim else "",
                "condition": artifact.prompt_condition,
                "model_name": artifact.model_name,
                "pool_id": pool.pool_id,
                "is_merged": unit.is_merged_source_unit,
                "is_traceable": unit.is_traceable,
                "validation_decision": "",
                "notes": "",
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) > sample_size:
        rng = np.random.default_rng(seed)
        strata = defaultdict(list)
        for index, row in frame.iterrows():
            key = (row["condition"], row["model_name"], bool(row["is_merged"]), bool(row["is_traceable"]))
            strata[key].append(index)
        chosen: list[int] = []
        per_stratum = max(1, sample_size // max(1, len(strata)))
        for indices in strata.values():
            chosen.extend(rng.choice(indices, size=min(per_stratum, len(indices)), replace=False).tolist())
        remaining = [index for index in frame.index if index not in chosen]
        if len(chosen) < sample_size and remaining:
            chosen.extend(rng.choice(remaining, size=min(sample_size - len(chosen), len(remaining)), replace=False).tolist())
        frame = frame.loc[chosen[:sample_size]].reset_index(drop=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, quoting=csv.QUOTE_ALL, escapechar="\\")
    return frame


def paraphrase_mismatch_rate(path: str | Path) -> float | None:
    frame = pd.read_csv(path)
    decisions = frame["validation_decision"].dropna()
    decisions = decisions[decisions.astype(str).str.len() > 0]
    valid = decisions[decisions.isin(["valid_paraphrase", "mismatch", "ambiguous", "out_of_pool"])]
    return float(valid.isin(["mismatch", "out_of_pool"]).mean()) if len(valid) else None
