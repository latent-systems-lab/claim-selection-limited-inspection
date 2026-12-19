"""Configuration, reproducibility, and record IO helpers."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from types import UnionType
from typing import Any, Iterable, TypeVar, get_args, get_origin

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
LOGGER = logging.getLogger(__name__)


def load_dotenv_file(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE entries without executing the file."""
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def ensure_dirs() -> None:
    for path in (
        "data/raw/feverous",
        "data/raw/scifact",
        "data/interim",
        "data/processed",
        "outputs/figures",
        "outputs/tables",
        "outputs/logs",
    ):
        Path(path).mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def derive_seed(master_seed: int, *tokens: int) -> int:
    sequence = np.random.SeedSequence(master_seed, spawn_key=tuple(int(token) for token in tokens))
    return int(sequence.generate_state(1)[0])


_ENV_PATTERN = re.compile(r"^\$\{([A-Z0-9_]+)(?: from env)?\}$")


def _resolve_env(value: Any) -> Any:
    if isinstance(value, str):
        match = _ENV_PATTERN.match(value)
        return os.getenv(match.group(1)) if match else value
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _resolve_env(item) for key, item in value.items()}
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a mapping: {path}")
    return normalize_config(_resolve_env(config))


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Accept Study-facing config names while preserving legacy keys."""
    normalized = dict(config)
    if "experiment_name" in normalized and "run_id" not in normalized:
        normalized["run_id"] = normalized["experiment_name"]
    if "artifact_size" in normalized and "target_ns" not in normalized:
        normalized["target_ns"] = [int(normalized["artifact_size"])]
    if "audit_repetitions" in normalized and "audit_simulations" not in normalized:
        normalized["audit_simulations"] = int(normalized["audit_repetitions"])
    if "bootstrap_samples" in normalized or "bootstrap_seed" in normalized:
        bootstrap = dict(normalized.get("bootstrap") or {})
        if "bootstrap_samples" in normalized:
            bootstrap.setdefault("samples", int(normalized["bootstrap_samples"]))
        if "bootstrap_seed" in normalized:
            bootstrap.setdefault("seed", int(normalized["bootstrap_seed"]))
        normalized["bootstrap"] = bootstrap
    if "jss" not in normalized:
        normalized["jss"] = {"max_mg_exact": 1, "min_wc_gain": 0.8}
    return normalized


def write_jsonl(records: Iterable[dict[str, Any] | BaseModel], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _parquet_safe(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value, ensure_ascii=True) if isinstance(value, (dict, list)) else value
        for key, value in record.items()
    }


def write_parquet(records: Iterable[dict[str, Any] | BaseModel], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in records:
        payload = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
        rows.append(_parquet_safe(payload))
    frame = pd.DataFrame(rows)
    try:
        frame.to_parquet(output, index=False)
    except ImportError:
        LOGGER.warning("No parquet engine installed; writing JSONL fallback at %s", output)
        frame.to_json(output, orient="records", lines=True)


def _maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def read_parquet_records(path: str | Path) -> list[dict[str, Any]]:
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        LOGGER.warning("Could not read parquet at %s (%s); trying JSONL fallback", path, exc)
        try:
            frame = pd.read_json(path, orient="records", lines=True)
        except Exception:
            raise exc
    return frame.to_dict("records")


def _expects_json_value(annotation: Any) -> bool:
    origin = get_origin(annotation)
    if origin in {list, dict}:
        return True
    if origin in {UnionType, getattr(__import__("typing"), "Union")}:
        return any(_expects_json_value(arg) for arg in get_args(annotation))
    return False


def _expects_string_value(annotation: Any) -> bool:
    if annotation is str:
        return True
    origin = get_origin(annotation)
    if origin in {UnionType, getattr(__import__("typing"), "Union")}:
        return any(_expects_string_value(arg) for arg in get_args(annotation))
    return False


def _is_missing_scalar(value: Any) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def _coerce_record_for_model(record: dict[str, Any], model: type[T]) -> dict[str, Any]:
    coerced = dict(record)
    for field_name, field in model.model_fields.items():
        if field_name not in coerced:
            continue
        value = coerced[field_name]
        if _expects_json_value(field.annotation):
            coerced[field_name] = _maybe_json(value)
        elif _expects_string_value(field.annotation):
            coerced[field_name] = None if _is_missing_scalar(value) else str(value)
    return coerced


def read_models(path: str | Path, model: type[T]) -> list[T]:
    source = Path(path)
    records = read_jsonl(source) if source.suffix == ".jsonl" else read_parquet_records(source)
    return [model.model_validate(_coerce_record_for_model(record, model)) for record in records]


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
