"""SciFact normalization into the shared benchmark claim schema."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

from src.datasets.common import first_present, flatten_text, normalize_label
from src.datasets.feverous_loader import normalize_feverous_row
from src.schemas import Claim
from src.utils import write_parquet

LOGGER = logging.getLogger(__name__)


def _iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            yield from payload
            return
        if isinstance(payload, dict):
            for key in ("claims", "data", "examples", "rows"):
                if isinstance(payload.get(key), list):
                    yield from payload[key]
                    return
        raise ValueError(f"Could not find a SciFact row list in {path}")
    raise ValueError("SciFact loader supports JSON and JSONL inputs")


def _iter_scifact_evidence(row: dict[str, Any]) -> Iterator[tuple[str | None, str, Any]]:
    evidence = row.get("evidence")
    if not isinstance(evidence, dict):
        return
    for doc_id, entries in evidence.items():
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            label = normalize_label(first_present(entry, ("label", "verdict", "class")))
            if label is None:
                continue
            yield str(doc_id), label, first_present(entry, ("sentences", "evidence", "rationale", "rationales"))


def _fallback_claim(row: dict[str, Any], row_index: int) -> Claim | None:
    claim = normalize_feverous_row(row, row_index)
    if claim is None:
        return None
    return claim.model_copy(update={"metadata": {**claim.metadata, "benchmark": "scifact"}})


def normalize_scifact_row(row: dict[str, Any], row_index: int) -> list[Claim]:
    text = first_present(row, ("claim", "text", "statement", "sentence"))
    if text is None:
        return []
    claim_id = str(first_present(row, ("claim_id", "id", "uid")) or f"scifact:{row_index}")
    rows: list[Claim] = []
    for evidence_index, (doc_id, label, evidence_text) in enumerate(_iter_scifact_evidence(row), start=1):
        rows.append(
            Claim(
                claim_id=f"{claim_id}:{doc_id}:{evidence_index}",
                text=str(text),
                label=label,
                source_id=doc_id,
                evidence_text=flatten_text(evidence_text),
                topic_id=str(doc_id or claim_id),
                page_id=doc_id,
                target_relation="background",
                metadata={
                    "benchmark": "scifact",
                    "scifact_claim_id": claim_id,
                    "scifact_doc_id": doc_id,
                    "raw_fields": sorted(row.keys()),
                },
            )
        )
    if rows:
        return rows
    fallback = _fallback_claim(row, row_index)
    return [fallback] if fallback is not None else []


def load_scifact(path: str | Path) -> list[Claim]:
    claims: list[Claim] = []
    skipped = 0
    for index, row in enumerate(_iter_rows(Path(path))):
        normalized = normalize_scifact_row(dict(row), index)
        if not normalized:
            skipped += 1
            continue
        claims.extend(normalized)
    if skipped:
        LOGGER.warning("Skipped %d SciFact rows with no usable claim/evidence label", skipped)
    if not claims:
        raise ValueError(f"No usable SciFact claims found in {path}")
    return claims


def prepare_scifact(path: str | Path, output_path: str | Path = "data/interim/scifact_claims.parquet") -> list[Claim]:
    claims = load_scifact(path)
    write_parquet(claims, output_path)
    return claims
