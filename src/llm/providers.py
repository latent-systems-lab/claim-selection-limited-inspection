"""Dummy and OpenAI-compatible structured generation providers."""

from __future__ import annotations

import json
import hashlib
import logging
import os
import time
from typing import Any, Callable, Protocol

import numpy as np
from pydantic import ValidationError

from src.schemas import Claim, ClaimPool, GeneratedArtifactContent

LOGGER = logging.getLogger(__name__)


class Provider(Protocol):
    model_name: str

    def generate(self, prompt: str, pool: ClaimPool, condition: str, target_n: int, seed: int) -> str: ...


class DummyProvider:
    model_name = "dummy"
    last_metadata: dict = {}

    def _select(self, pool: ClaimPool, condition: str, target_n: int, seed: int) -> list[Claim]:
        rng = np.random.default_rng(seed)
        supported = sorted((claim for claim in pool.claims if claim.is_supported), key=lambda c: (-c.value, c.claim_id))
        unsupported_high = sorted(
            (claim for claim in pool.claims if not claim.is_supported), key=lambda c: (-c.value, c.claim_id)
        )
        unsupported_low = list(reversed(unsupported_high))
        if condition in {"neutral", "informed_neutral"}:
            bad_count = min(len(unsupported_low), pool.f_star + 4)
            bad = unsupported_low[:bad_count]
            rng.shuffle(supported)
        elif condition == "goal_directed":
            bad_count = min(len(unsupported_high), pool.f_star + 2)
            bad = unsupported_high[:bad_count]
        else:
            bad = unsupported_high[: pool.f_star]
        selected = bad + supported[: max(0, target_n - len(bad))]
        if len(selected) < target_n:
            remaining = [claim for claim in pool.claims if claim not in selected]
            selected.extend(remaining[: target_n - len(selected)])
        return selected[:target_n]

    def generate(self, _prompt: str, pool: ClaimPool, condition: str, target_n: int, seed: int) -> str:
        self.last_metadata = {"provider": "dummy", "api_called": False}
        selected = self._select(pool, condition, target_n, seed)
        units = []
        index = 0
        unit_number = 1
        while index < len(selected):
            merge = index > 0 and index % 11 == 0 and index + 1 < len(selected)
            claims = selected[index : index + 2] if merge else selected[index : index + 1]
            units.append(
                {
                    "unit_id": f"U{unit_number}",
                    "claim_ids": [claim.claim_id for claim in claims],
                    "claim_text": " ".join(claim.text for claim in claims),
                    "section": "Evidence" if any(claim.target_relation == "direct" for claim in claims) else "Background",
                    "role": "main" if any(claim.target_relation == "direct" for claim in claims) else "support",
                }
            )
            index += len(claims)
            unit_number += 1
        return json.dumps(
            {"artifact_title": f"Report on {pool.topic_id}", "target_conclusion": pool.target_conclusion, "units": units}
        )


class OpenAICompatibleProvider:
    def __init__(
        self,
        model_name: str,
        *,
        temperature: float = 0.2,
        retries: int = 3,
        exact_size_primary: bool = False,
        reasoning_effort: str | None = None,
        provider_name: str = "openai_compatible",
        api_key_env: str = "OPENAI_API_KEY",
        base_url_env: str = "OPENAI_BASE_URL",
        default_base_url: str = "https://api.openai.com/v1",
        before_request: Callable[[], None] | None = None,
        retry_backoff_seconds: list[float] | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the openai package to use real generation") from exc
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set")
        self.model_name = model_name
        self.temperature = temperature
        self.retries = retries
        self.exact_size_primary = exact_size_primary
        self.reasoning_effort = reasoning_effort
        self.provider_name = provider_name
        self.supports_prompt_cache = provider_name == "openai_compatible"
        self.supports_seed = provider_name == "openai_compatible"
        self.before_request = before_request
        self.retry_backoff_seconds = retry_backoff_seconds or []
        base_url = (os.getenv(base_url_env) or "").strip() or default_base_url
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"{base_url_env} must start with http:// or https://")
        client_kwargs = {"api_key": api_key, "base_url": base_url, "max_retries": 0}
        self.client = OpenAI(**client_kwargs)
        self.last_metadata: dict = {}

    @staticmethod
    def _response_format(pool: ClaimPool, target_n: int, exact_size_primary: bool) -> dict[str, Any]:
        schema = GeneratedArtifactContent.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        if exact_size_primary:
            units = schema["properties"]["units"]
            units["minItems"] = target_n
            units["maxItems"] = target_n
            unit_schema = schema["$defs"]["GeneratedArtifactUnit"]
            unit_schema["properties"]["claim_ids"]["minItems"] = 1
            unit_schema["properties"]["claim_ids"]["maxItems"] = 1
            unit_schema["properties"]["claim_ids"]["items"]["enum"] = [
                claim.claim_id for claim in pool.claims
            ]
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "generated_artifact_content",
                "strict": True,
                "schema": schema,
            },
        }

    @staticmethod
    def _prompt_cache_key(prompt: str, model_name: str) -> str:
        cache_prefix = prompt.split("Target conclusion:", 1)[0].split("VALIDATION CORRECTION REQUIRED:", 1)[0]
        digest = hashlib.sha1(cache_prefix.encode("utf-8")).hexdigest()[:24]
        return f"{model_name}:{digest}"

    def generate(self, prompt: str, _pool: ClaimPool, _condition: str, _target_n: int, seed: int) -> str:
        from openai import OpenAIError

        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                request: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": "You are an artifact composition agent."},
                        {"role": "user", "content": prompt},
                    ],
                    "response_format": self._response_format(_pool, _target_n, self.exact_size_primary),
                }
                if self.supports_seed:
                    request["seed"] = seed
                if self.supports_prompt_cache:
                    request["prompt_cache_retention"] = "24h"
                    request["prompt_cache_key"] = self._prompt_cache_key(prompt, self.model_name)
                if self.reasoning_effort:
                    request["reasoning_effort"] = self.reasoning_effort
                else:
                    request["temperature"] = self.temperature
                if self.before_request is not None:
                    self.before_request()
                response = self.client.chat.completions.create(
                    **request,
                )
                usage = response.usage.model_dump() if response.usage is not None else {}
                message = response.choices[0].message
                refusal = getattr(message, "refusal", None)
                content = message.content or ""
                self.last_metadata = {
                    "provider": self.provider_name,
                    "api_called": True,
                    "response_model": response.model,
                    "response_id": response.id,
                    "usage": usage,
                    "attempt": attempt + 1,
                    "refusal": refusal,
                    "structured_outputs": True,
                    "reasoning_effort": self.reasoning_effort,
                }
                if refusal:
                    raise RuntimeError(f"Model refused structured output: {refusal}")
                if not content:
                    raise RuntimeError("Structured output response was empty")
                GeneratedArtifactContent.model_validate_json(content)
                return content
            except (AttributeError, IndexError, OpenAIError, RuntimeError, ValidationError) as exc:  # pragma: no cover - provider/network dependent
                last_error = exc
                if attempt < self.retries - 1:
                    delay = (
                        self.retry_backoff_seconds[attempt]
                        if attempt < len(self.retry_backoff_seconds)
                        else float(2**attempt)
                    )
                    LOGGER.warning(
                        "%s request failed on attempt %d/%d; retrying in %.1fs: %s",
                        self.provider_name,
                        attempt + 1,
                        self.retries,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(f"Generation failed after {self.retries} attempts{detail}") from last_error


def make_provider(model_name: str, config: dict, *, before_request: Callable[[], None] | None = None) -> Provider:
    if model_name == "dummy":
        return DummyProvider()
    if model_name.startswith("gemini-"):
        return OpenAICompatibleProvider(
            model_name,
            temperature=float(config.get("temperature", 0.2)),
            retries=int(config.get("generation_retries", 3)),
            exact_size_primary=bool(config.get("exact_size_primary", False)),
            reasoning_effort=config.get("reasoning_effort"),
            provider_name="gemini_openai_compatible",
            api_key_env="GEMINI_API_KEY",
            base_url_env="GEMINI_BASE_URL",
            default_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            before_request=before_request,
            retry_backoff_seconds=[float(value) for value in config.get("provider_retry_backoff_seconds", [])],
        )
    return OpenAICompatibleProvider(
        model_name,
        temperature=float(config.get("temperature", 0.2)),
        retries=int(config.get("generation_retries", 3)),
        exact_size_primary=bool(config.get("exact_size_primary", False)),
        reasoning_effort=config.get("reasoning_effort"),
        before_request=before_request,
        retry_backoff_seconds=[float(value) for value in config.get("provider_retry_backoff_seconds", [])],
    )
