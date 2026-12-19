"""Flexible local FEVEROUS normalization."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterator

from src.datasets.common import first_present, flatten_text, normalize_label
from src.schemas import Claim
from src.utils import write_parquet

LOGGER = logging.getLogger(__name__)
ELEMENT_ID = re.compile(
    r"^(?P<page>.+?)_(?:sentence_\d+|cell_(?P<table>\d+)_\d+_\d+|header_cell_(?P<header_table>\d+)_\d+_\d+|title|section_(?P<section>\d+))$"
)


def _iter_rows(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        return
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            yield from payload
            return
        if isinstance(payload, dict):
            for key in ("data", "claims", "examples", "rows"):
                if isinstance(payload.get(key), list):
                    yield from payload[key]
                    return
        raise ValueError(f"Could not find a row list in {path}")
    raise ValueError("FEVEROUS loader supports JSON and JSONL inputs")


def _extract_location(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    value = first_present(row, keys)
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict):
        value = first_present(value, keys) or next(iter(value.values()), None)
    return str(value) if value not in (None, "") else None


def _iter_nested_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_nested_strings(key)
            yield from _iter_nested_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_nested_strings(item)


def _evidence_locations(evidence: Any) -> tuple[str | None, str | None, str | None]:
    page: str | None = None
    table_id: str | None = None
    section_id: str | None = None
    for value in _iter_nested_strings(evidence):
        match = ELEMENT_ID.match(value)
        if not match:
            continue
        page = page or match.group("page")
        table = match.group("table") or match.group("header_table")
        section = match.group("section")
        table_id = table_id or (f"{match.group('page')}:table:{table}" if table else None)
        section_id = section_id or (f"{match.group('page')}:section:{section}" if section else None)
    return page, table_id, section_id


def _evidence_pages(evidence: Any) -> list[str]:
    pages: list[str] = []
    for value in _iter_nested_strings(evidence):
        match = ELEMENT_ID.match(value)
        if match and match.group("page") not in pages:
            pages.append(match.group("page"))
    return pages


def _annotator_pages(value: Any) -> list[str]:
    pages: list[str] = []
    if not isinstance(value, list):
        return pages
    for operation in value:
        if not isinstance(operation, dict) or str(operation.get("operation", "")).lower() != "now on":
            continue
        page = str(operation.get("value", "")).strip()
        if page and not page.startswith("?") and page not in pages:
            pages.append(page)
    return pages


def _page_from_annotator_operations(value: Any) -> str | None:
    pages = _annotator_pages(value)
    return pages[0] if pages else None


def normalize_feverous_row(row: dict[str, Any], row_index: int) -> Claim | None:
    text = first_present(row, ("claim", "text", "statement", "sentence"))
    label = normalize_label(first_present(row, ("label", "verdict", "gold_label", "class")))
    if text is None or label is None:
        return None
    claim_id = first_present(row, ("claim_id", "id", "uid")) or f"feverous:{row_index}"
    evidence = first_present(row, ("evidence_text", "evidence", "proof", "context"))
    page_id = _extract_location(row, ("page_id", "page", "title", "entity"))
    table_id = _extract_location(row, ("table_id", "table"))
    section_id = _extract_location(row, ("section_id", "section"))
    evidence_page, evidence_table, evidence_section = _evidence_locations(evidence)
    page_id = page_id or evidence_page or _page_from_annotator_operations(row.get("annotator_operations"))
    table_id = table_id or evidence_table
    section_id = section_id or evidence_section
    source_id = _extract_location(row, ("source_id", "source", "document_id", "doc_id"))
    topic_id = str(first_present(row, ("topic_id", "topic", "entity")) or page_id or source_id or "")
    if not topic_id:
        return None
    excluded = {"claim", "text", "statement", "sentence", "label", "verdict", "gold_label", "class"}
    evidence_pages = _evidence_pages(evidence)
    for page in _annotator_pages(row.get("annotator_operations")):
        if page not in evidence_pages:
            evidence_pages.append(page)
    if page_id and page_id not in evidence_pages:
        evidence_pages.insert(0, page_id)
    return Claim(
        claim_id=str(claim_id),
        text=str(text),
        label=label,
        source_id=source_id,
        evidence_text=flatten_text(evidence),
        topic_id=topic_id,
        page_id=page_id,
        table_id=table_id,
        section_id=section_id,
        metadata={
            "raw_fields": sorted(key for key in row if key.lower() not in excluded),
            "evidence_pages": evidence_pages,
        },
    )


def load_feverous(path: str | Path, *, keep_without_location: bool = False) -> list[Claim]:
    claims: list[Claim] = []
    skipped = 0
    for index, row in enumerate(_iter_rows(Path(path))):
        claim = normalize_feverous_row(dict(row), index)
        if claim is None or (
            not keep_without_location and not any((claim.topic_id, claim.page_id, claim.table_id, claim.source_id))
        ):
            skipped += 1
            continue
        claims.append(claim)
    if skipped:
        LOGGER.warning("Skipped %d FEVEROUS rows with unknown labels or missing usable fields", skipped)
    if not claims:
        raise ValueError(f"No usable FEVEROUS claims found in {path}")
    return claims


def prepare_feverous(path: str | Path, output_path: str | Path = "data/interim/feverous_claims.parquet") -> list[Claim]:
    claims = load_feverous(path)
    write_parquet(claims, output_path)
    return claims
