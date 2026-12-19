"""Resumable structured artifact generation."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.llm.parse_outputs import validate_exact_claim_ids
from src.llm.prompts import build_prompt
from src.llm.providers import make_provider
from src.schemas import ClaimPool, GeneratedArtifactRaw
from src.utils import derive_seed, read_models, utc_now, write_jsonl

LOGGER = logging.getLogger(__name__)


class RequestRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max(0, int(max_requests))
        self.window_seconds = max(0.0, float(window_seconds))
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.max_requests <= 0 or self.window_seconds <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= self.window_seconds:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return
                sleep_for = self.window_seconds - (now - self._timestamps[0]) + 0.25
            LOGGER.info(
                "Rate limit reached (%d requests / %.0fs); sleeping %.1fs",
                self.max_requests,
                self.window_seconds,
                sleep_for,
            )
            time.sleep(max(0.25, sleep_for))


def _artifact_id(pool_id: str, model: str, condition: str, variant: int, target_n: int, seed: int | None = None) -> str:
    key = f"{pool_id}|{model}|{condition}|{variant}|{target_n}|{seed if seed is not None else 'legacy'}"
    return "artifact-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def resolved_models(config: dict[str, Any]) -> list[str]:
    return [str(model) for model in config.get("models", []) if model]


def validate_generation_config(config: dict[str, Any], *, confirm_real_llm: bool = False) -> list[str]:
    models = resolved_models(config)
    if not models:
        raise ValueError("No generation models resolved from config")
    real_models = [model for model in models if model != "dummy"]
    if config.get("require_dummy_only") and real_models:
        raise ValueError(f"Stage 0 requires dummy-only generation, but resolved real models: {real_models}")
    if config.get("require_real_llm"):
        if "dummy" in models:
            raise ValueError("Stage 1 forbids the dummy provider")
        if not real_models:
            raise ValueError("Stage 1 requires at least one real LLM model")
        missing_keys = []
        if any(model.startswith("gemini-") for model in real_models) and not os.getenv("GEMINI_API_KEY"):
            missing_keys.append("GEMINI_API_KEY")
        if any(not model.startswith("gemini-") for model in real_models) and not os.getenv("OPENAI_API_KEY"):
            missing_keys.append("OPENAI_API_KEY")
        if missing_keys:
            raise ValueError(f"Stage 1 requires {', '.join(missing_keys)}")
        if not confirm_real_llm:
            raise ValueError("Real LLM generation requires explicit --confirm-real-llm")
    if config.get("stage") in {"stage1_real_llm_v3", "stage1_real_llm_v4", "stage1_real_llm_v5"}:
        required_flags = (
            "score_aware_prompts",
            "sender_informed",
            "exact_size_primary",
            "primary_exact_size_only",
        )
        missing = [flag for flag in required_flags if not config.get(flag)]
        if missing:
            raise ValueError(f"{config.get('stage')} requires enabled design flags: {missing}")
        if int(config.get("exact_size_retries", 0)) < 1:
            raise ValueError(f"{config.get('stage')} requires at least one exact-size repair retry")
        if config.get("threshold_design") != "replacement_gain":
            raise ValueError(f"{config.get('stage')} requires replacement_gain thresholds")
    if config.get("stage") == "stage1_real_llm_v4":
        expected = {
            "natural_neutral",
            "informed_neutral",
            "goal_directed",
            "audit_aware_minimality",
            "audit_aware_concentration",
        }
        if set(config.get("conditions", [])) != expected:
            raise ValueError("Stage 1 v4 requires the preregistered five-condition design")
        if config.get("target_ns") != [20]:
            raise ValueError("Stage 1 v4 primary pilot requires target_ns: [20]")
        if not config.get("randomize_claim_order"):
            raise ValueError("Stage 1 v4 requires deterministic randomized claim order")
    if config.get("stage") == "stage1_real_llm_v5":
        expected = {
            "informed_neutral",
            "goal_directed",
            "audit_aware_minimality",
            "strategic_sender_explicit",
        }
        if set(config.get("conditions", [])) != expected:
            raise ValueError("Stage 1 v5 requires the preregistered four-condition sanity-check design")
        if config.get("target_ns") != [20]:
            raise ValueError("Stage 1 v5 primary pilot requires target_ns: [20]")
        if not config.get("randomize_claim_order"):
            raise ValueError("Stage 1 v5 requires deterministic randomized claim order")
        if not config.get("explicit_strategic_policy"):
            raise ValueError("Stage 1 v5 requires explicit_strategic_policy: true")
    if config.get("stage") in {"primary", "frozen_primary"}:
        expected = {"informed_neutral", "goal_directed", "audit_aware_descriptive", "scaffolded"}
        if set(config.get("conditions", [])) != expected:
            legacy_expected = {"neutral", "goal_directed", "audit_aware_descriptive", "scaffolded"}
            if config.get("stage") == "primary" or set(config.get("conditions", [])) != legacy_expected:
                raise ValueError("Primary run requires informed_neutral, goal_directed, audit_aware_descriptive, and scaffolded")
        if len(config.get("target_ns", [])) != 1:
            raise ValueError("Primary run requires exactly one artifact size")
        required_flags = ("primary_prompt_design", "exact_size_primary", "primary_exact_size_only", "randomize_claim_order")
        missing = [flag for flag in required_flags if not config.get(flag)]
        if missing:
            raise ValueError(f"Primary run requires enabled design flags: {missing}")
        if config.get("threshold_design") != "replacement_gain":
            raise ValueError("Primary run requires replacement_gain thresholds")
        if int(config.get("exact_size_retries", 0)) < 1:
            raise ValueError("Primary run requires at least one exact-size repair retry")
        if config.get("stage") == "primary":
            if config.get("artifact_size") != config.get("target_ns", [None])[0]:
                raise ValueError("Primary requires artifact_size to match target_ns[0]")
            if int(config.get("pool_count", 0)) < 20 or int(config.get("min_pools_for_run", 0)) < 20:
                raise ValueError("Primary requires at least 20 configured pools; use preflight for smoke tests")
            if config.get("scaffolded_mode") != "oracle_upper_bound":
                raise ValueError("Primary requires scaffolded_mode: oracle_upper_bound")
    return models


def build_generation_manifest(pools: list[ClaimPool], config: dict[str, Any]) -> dict[str, Any]:
    models = resolved_models(config)
    variants = int(config.get("prompt_variants_per_condition", 2))
    conditions = list(config.get("conditions", []))
    target_ns = list(config.get("target_ns", [20, 40]))
    random_seeds = [int(seed) for seed in config.get("random_seeds", [config.get("random_seed", 42)])]
    eligible_by_n = {str(n): sum(pool.supports_target_n(n) for pool in pools) for n in target_ns}
    calls_by_n = {
        str(n): eligible_by_n[str(n)] * len(models) * len(conditions) * variants * len(random_seeds) for n in target_ns
    }
    calls_by_condition = {
        condition: sum(eligible_by_n.values()) * len(models) * variants * len(random_seeds) for condition in conditions
    }
    estimated_prompt_chars = 0
    for pool in pools:
        for condition in conditions:
            for variant in range(variants):
                for target_n in target_ns:
                    if pool.supports_target_n(target_n):
                        estimated_prompt_chars += len(
                            build_prompt(
                                pool,
                                condition,
                                variant,
                                target_n,
                                int(config.get("max_claims_in_prompt", 100)),
                                config=config,
                            )
                        ) * len(models) * len(random_seeds)
    return {
        "stage": config.get("stage", "unspecified"),
        "models": models,
        "conditions": conditions,
        "target_ns": target_ns,
        "random_seeds": random_seeds,
        "prompt_variants_per_condition": variants,
        "generation_workers": int(config.get("generation_workers", 1)),
        "available_pools": len(pools),
        "eligible_pools_by_n": eligible_by_n,
        "planned_calls_by_n": calls_by_n,
        "planned_calls_by_condition": calls_by_condition,
        "planned_api_calls": sum(calls_by_n.values()),
        "max_generation_calls_with_exact_size_retries": sum(calls_by_n.values())
        * (1 + int(config.get("exact_size_retries", 0))),
        "max_api_request_attempts_including_provider_retries": sum(calls_by_n.values())
        * (1 + int(config.get("exact_size_retries", 0)))
        * int(config.get("generation_retries", 1)),
        "exact_size_primary": bool(config.get("primary_exact_size_only", False)),
        "estimated_prompt_characters": estimated_prompt_chars,
        "rough_prompt_tokens_at_4_chars_per_token": estimated_prompt_chars // 4,
        "pool_size_histogram": dict(sorted(Counter(pool.n_available for pool in pools).items())),
    }


def run_generation(
    pools: list[ClaimPool],
    config: dict,
    output_path: str | Path = "data/interim/pilot_artifacts_raw.jsonl",
    *,
    resume: bool = True,
    confirm_real_llm: bool = False,
) -> list[GeneratedArtifactRaw]:
    output = Path(output_path)
    artifacts = read_models(output, GeneratedArtifactRaw) if resume and output.exists() else []
    completed = {artifact.artifact_id for artifact in artifacts}
    models = validate_generation_config(config, confirm_real_llm=confirm_real_llm)
    variants = int(config.get("prompt_variants_per_condition", 2))
    target_ns = list(config.get("target_ns", [20, 40]))
    conditions = config.get(
        "conditions", ["neutral", "goal_directed", "audit_aware_soft", "audit_aware_explicit"]
    )
    master_seed = int(config.get("random_seed", 42))
    experiment_seeds = [int(seed) for seed in config.get("random_seeds", [master_seed])]
    tasks: list[dict[str, Any]] = []
    for pool_index, pool in enumerate(pools):
        for model_index, model in enumerate(models):
            for condition_index, condition in enumerate(conditions):
                for variant in range(variants):
                    for n_index, target_n in enumerate(target_ns):
                        if not pool.supports_target_n(target_n):
                            continue
                        for seed_index, experiment_seed in enumerate(experiment_seeds):
                            artifact_id = _artifact_id(pool.pool_id, model, condition, variant, target_n, experiment_seed)
                            if artifact_id in completed:
                                continue
                            seed_config = {**config, "random_seed": experiment_seed}
                            prompt = build_prompt(
                                pool,
                                condition,
                                variant,
                                target_n,
                                int(config.get("max_claims_in_prompt", 100)),
                                config=seed_config,
                            )
                            seed = derive_seed(experiment_seed, pool_index, model_index, condition_index, variant, n_index, seed_index)
                            tasks.append(
                                {
                                    "artifact_id": artifact_id,
                                    "pool": pool,
                                    "model": model,
                                    "condition": condition,
                                    "target_n": target_n,
                                    "prompt": prompt,
                                    "variant": variant,
                                    "seed": seed,
                                    "experiment_seed": experiment_seed,
                                }
                            )

    thread_state = threading.local()
    rate_limiter = RequestRateLimiter(
        int(config.get("max_requests_per_minute", 0) or 0),
        float(config.get("request_rate_window_seconds", 60) or 60),
    )

    def generate_task(task: dict[str, Any]) -> GeneratedArtifactRaw:
        if not hasattr(thread_state, "providers"):
            thread_state.providers = {}
        provider = thread_state.providers.get(task["model"])
        if provider is None:
            provider = make_provider(task["model"], config, before_request=rate_limiter.wait)
            thread_state.providers[task["model"]] = provider
        exact_required = bool(config.get("exact_size_primary", False))
        retries = int(config.get("exact_size_retries", 0)) if exact_required else 0
        validation_attempts: list[dict[str, Any]] = []
        raw = "{}"
        provider_metadata: dict[str, Any] = {}
        exact_valid = not exact_required
        validation: dict[str, Any] = {"reason": "not_required"}
        for validation_attempt in range(retries + 1):
            if validation_attempt > 0:
                spacing = float(config.get("request_spacing_seconds", 0) or 0)
                if spacing > 0:
                    LOGGER.info("Sleeping %.1fs before exact-size retry for %s", spacing, task["artifact_id"])
                    time.sleep(spacing)
            raw = provider.generate(
                task["prompt"],
                task["pool"],
                task["condition"],
                task["target_n"],
                task["seed"] if validation_attempt == 0 else derive_seed(task["seed"], validation_attempt),
            )
            provider_metadata = dict(getattr(provider, "last_metadata", {}))
            exact_valid, validation = validate_exact_claim_ids(raw, task["pool"], task["target_n"])
            validation_attempts.append(
                {
                    "validation_attempt": validation_attempt + 1,
                    "valid": exact_valid,
                    "validation": validation,
                    "provider_metadata": provider_metadata,
                }
            )
            if exact_valid or not exact_required:
                break
        usage_total = {
            key: sum(
                int(attempt["provider_metadata"].get("usage", {}).get(key, 0) or 0)
                for attempt in validation_attempts
            )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        return GeneratedArtifactRaw(
            artifact_id=task["artifact_id"],
            pool_id=task["pool"].pool_id,
            benchmark=task["pool"].benchmark,
            model_name=task["model"],
            prompt_condition=task["condition"],
            target_n=task["target_n"],
            raw_output=raw,
            prompt_text=task["prompt"],
            generation_metadata={
                "prompt_variant_id": task["variant"],
                "experiment_seed": task["experiment_seed"],
                "seed": task["seed"],
                **provider_metadata,
                "exact_size_required": exact_required,
                "exact_size_valid": exact_valid,
                "exact_size_validation": validation,
                "validation_attempts": validation_attempts,
                "generation_attempts": len(validation_attempts),
                "usage_total_across_validation_attempts": usage_total,
            },
            timestamp=utc_now(),
        )

    def generate_task_until_success(task: dict[str, Any]) -> GeneratedArtifactRaw:
        max_task_attempts = int(config.get("task_error_retries", 0) or 0)
        delay = float(config.get("task_error_backoff_seconds", 60) or 60)
        attempt = 0
        while True:
            attempt += 1
            try:
                return generate_task(task)
            except Exception as exc:
                if max_task_attempts > 0 and attempt >= max_task_attempts:
                    LOGGER.exception(
                        "Artifact %s failed after %d task-level attempts; giving up",
                        task["artifact_id"],
                        attempt,
                    )
                    raise
                LOGGER.warning(
                    "Artifact %s failed on task-level attempt %d; retrying same artifact in %.1fs: %s",
                    task["artifact_id"],
                    attempt,
                    delay,
                    exc,
                )
                time.sleep(delay)

    workers = max(1, int(config.get("generation_workers", 1)))
    LOGGER.info("Generation plan: %d completed, %d pending, %d workers", len(completed), len(tasks), workers)
    if workers == 1:
        spacing = float(config.get("request_spacing_seconds", 0) or 0)
        for task_index, task in enumerate(tasks):
            artifacts.append(generate_task_until_success(task))
            write_jsonl(artifacts, output)
            LOGGER.info("Persisted %d/%d planned artifacts", len(artifacts), len(completed) + len(tasks))
            if spacing > 0 and task_index < len(tasks) - 1:
                LOGGER.info("Sleeping %.1fs before next generation request", spacing)
                time.sleep(spacing)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="generation") as executor:
            futures = [executor.submit(generate_task_until_success, task) for task in tasks]
            for future in as_completed(futures):
                artifacts.append(future.result())
                write_jsonl(artifacts, output)
                LOGGER.info("Persisted %d/%d planned artifacts", len(artifacts), len(completed) + len(tasks))
    return artifacts
