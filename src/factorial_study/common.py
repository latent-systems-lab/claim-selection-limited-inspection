"""Deterministic provenance, input readers, and conservative execution helpers."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.schemas import ClaimPool


def validate_factorial_contract(text: str, pool: ClaimPool, target_n: int) -> tuple[bool, dict]:
    """New design requires exactly n units with one ID each, beyond historical IDs."""
    from src.llm.parse_outputs import validate_exact_claim_ids
    from src.schemas import GeneratedArtifactContent
    valid, detail = validate_exact_claim_ids(text, pool, target_n)
    if not valid:
        return valid, detail
    try:
        content = GeneratedArtifactContent.model_validate_json(text)
    except Exception:
        return False, {**detail, 'reason': 'factorial_schema_invalid'}
    if len(content.units) != target_n or any(len(unit.claim_ids) != 1 for unit in content.units):
        return False, {**detail, 'reason': 'factorial_requires_n_single_claim_units'}
    if len({unit.unit_id for unit in content.units}) != target_n:
        return False, {**detail, 'reason': 'factorial_duplicate_unit_ids'}
    return True, detail


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def append_json(path: Path, value: Any) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_pools(path: Path) -> list[ClaimPool]:
    if path.suffix == '.parquet':
        records = pd.read_parquet(path).to_dict('records')
    elif path.suffix == '.jsonl':
        records = read_jsonl(path)
    else:
        records = json.loads(path.read_text(encoding='utf-8'))
    result = []
    for record in records:
        # Historical parquet stores nested fields as JSON strings / numpy arrays.
        normalized = {}
        for key, value in record.items():
            if hasattr(value, 'tolist'):
                value = value.tolist()
            if isinstance(value, str) and value[:1] in ('[', '{'):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            if isinstance(value, float) and math.isnan(value):
                continue
            normalized[key] = value
        result.append(ClaimPool.model_validate(normalized))
    if len({pool.pool_id for pool in result}) != len(result):
        raise ValueError('Duplicate pool IDs')
    return result


def exact_random_pass(n: int, f: int, b: int) -> float:
    if not 0 <= f <= n or not 0 <= b <= n:
        raise ValueError('Require 0 <= f,b <= n')
    return math.comb(n - f, b) / math.comb(n, b) if n - f >= b else 0.0


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def source_manifest(root: Path, config: dict, include_factorial: bool = True) -> dict:
    paths = []
    for study in config.get('offline_studies', []):
        paths.extend([study['pools'], study['raw']])
    if include_factorial:
        paths.append(config['factorial']['pools'])
    return {str(path): file_digest(resolve(root, path)) for path in sorted(set(paths)) if resolve(root, path).is_file()}
