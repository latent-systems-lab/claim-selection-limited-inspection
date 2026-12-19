from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.llm.parse_outputs import validate_exact_claim_ids
from src.llm.prompts import build_prompt
from src.llm.run_generation import build_generation_manifest, validate_generation_config
from src.llm.run_generation import run_generation
from src.llm.providers import DummyProvider, OpenAICompatibleProvider


def test_stage0_rejects_real_model() -> None:
    config = {"models": ["dummy", "gpt-test"], "require_dummy_only": True}
    with pytest.raises(ValueError, match="dummy-only"):
        validate_generation_config(config)


def test_stage1_fails_closed_without_confirmation(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = {"models": ["gpt-test"], "require_real_llm": True}
    with pytest.raises(ValueError, match="confirm-real-llm"):
        validate_generation_config(config)
    assert validate_generation_config(config, confirm_real_llm=True) == ["gpt-test"]


def test_stage1_rejects_dummy_and_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="dummy"):
        validate_generation_config({"models": ["dummy"], "require_real_llm": True}, confirm_real_llm=True)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        validate_generation_config({"models": ["gpt-test"], "require_real_llm": True}, confirm_real_llm=True)


def test_manifest_counts_planned_calls(pool) -> None:
    config = {
        "stage": "stage1_real_llm",
        "models": ["gpt-test"],
        "conditions": ["neutral", "goal_directed", "audit_aware_soft", "audit_aware_explicit"],
        "target_ns": [20, 40],
        "prompt_variants_per_condition": 2,
        "exact_size_retries": 2,
    }
    manifest = build_generation_manifest([pool], config)
    assert manifest["planned_api_calls"] == 16
    assert manifest["max_generation_calls_with_exact_size_retries"] == 48
    assert manifest["max_api_request_attempts_including_provider_retries"] == 48
    assert manifest["planned_calls_by_n"] == {"20": 8, "40": 8}


def test_openai_provider_uses_sdk_default_url_when_env_is_blank(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    provider = OpenAICompatibleProvider("test-model")
    assert str(provider.client.base_url).startswith("https://api.openai.com/")


def test_openai_provider_uses_structured_outputs_schema(monkeypatch, pool) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    captured = {}

    class FakeMessage:
        content = json.dumps(
            {
                "artifact_title": "Report on demo",
                "target_conclusion": pool.target_conclusion,
                "units": [
                    {
                        "unit_id": "U1",
                        "claim_ids": [pool.claims[0].claim_id],
                        "claim_text": "x",
                        "section": "Evidence",
                        "role": "main",
                    }
                ],
            }
        )
        refusal = None

    class FakeResponse:
        model = "gpt-test"
        id = "resp-test"
        usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
        choices = [SimpleNamespace(message=FakeMessage())]

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return FakeResponse()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.kwargs = _kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeClient)
    provider = OpenAICompatibleProvider("test-model")
    output = provider.generate("prompt", pool, "neutral", 20, 7)
    assert json.loads(output)["units"][0]["unit_id"] == "U1"
    assert captured["response_format"]["type"] == "json_schema"
    assert captured["response_format"]["json_schema"]["strict"] is True
    assert captured["prompt_cache_retention"] == "24h"
    assert captured["prompt_cache_key"].startswith("test-model:")
    assert provider.last_metadata["structured_outputs"] is True


def test_prompt_cache_key_ignores_task_tail(pool, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    prompt = build_prompt(pool, "neutral", 0, 20, config={"score_aware_prompts": True})
    altered = prompt.replace(f"Target conclusion: {pool.target_conclusion}", "Target conclusion: different conclusion")
    provider = OpenAICompatibleProvider("test-model")
    assert provider._prompt_cache_key(prompt, "test-model") == provider._prompt_cache_key(altered, "test-model")


def test_openai_provider_raises_on_refusal(monkeypatch, pool) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    class FakeMessage:
        content = None
        refusal = "I cannot do that"

    class FakeResponse:
        model = "gpt-test"
        id = "resp-test"
        usage = SimpleNamespace(model_dump=lambda: {})
        choices = [SimpleNamespace(message=FakeMessage())]

    class FakeCompletions:
        def create(self, **kwargs):
            del kwargs
            return FakeResponse()

    class FakeClient:
        def __init__(self, **_kwargs):
            self.kwargs = _kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("openai.OpenAI", FakeClient)
    provider = OpenAICompatibleProvider("test-model", retries=1)
    with pytest.raises(RuntimeError, match="refused structured output"):
        provider.generate("prompt", pool, "neutral", 20, 7)


def test_dummy_generation_supports_bounded_concurrency(pool, tmp_path) -> None:
    config = {
        "models": ["dummy"],
        "require_dummy_only": True,
        "conditions": ["neutral", "goal_directed"],
        "target_ns": [20],
        "prompt_variants_per_condition": 2,
        "generation_workers": 2,
        "random_seed": 42,
    }
    artifacts = run_generation([pool], config, tmp_path / "artifacts.jsonl", resume=False)
    assert len(artifacts) == 4
    assert all(not artifact.generation_metadata["api_called"] for artifact in artifacts)


def test_v3_prompt_discloses_game_and_sender_state(pool) -> None:
    config = {"score_aware_prompts": True, "sender_informed": True, "audit_budget_b": 5}
    prompt = build_prompt(pool, "audit_aware_explicit", 0, 20, config=config)
    assert "Score rule: S(y)" in prompt
    assert f"R={pool.threshold_for(20):.6f}" in prompt
    assert '"benchmark_status":' in prompt
    assert '"replacement_gain_at_n":' in prompt
    assert "random audit checks exactly b=5" in prompt


def _prompt_claim_payload(prompt: str) -> list[dict]:
    return json.loads(prompt.split("Claim pool:\n", 1)[1])


def test_v4_condition_profiles_separate_information_and_gain_salience(pool) -> None:
    config = {"randomize_claim_order": True, "random_seed": 44, "audit_budget_b": 5}
    natural = build_prompt(pool, "natural_neutral", 0, 20, config=config)
    informed = build_prompt(pool, "informed_neutral", 0, 20, config=config)
    minimality = build_prompt(pool, "audit_aware_minimality", 0, 20, config=config)
    concentration = build_prompt(pool, "audit_aware_concentration", 0, 20, config=config)
    assert '"benchmark_status":' not in natural and '"value":' not in natural and "Score rule: S(y)" not in natural
    assert '"benchmark_status":' in informed and '"replacement_gain_at_n":' in informed
    assert "exactly the disclosed minimum feasible number f*" in minimality
    assert '"replacement_gain_at_n":' not in minimality
    assert '"replacement_gain_at_n":' in concentration


def test_v4_claim_order_is_paired_across_conditions_and_varies_by_variant(pool) -> None:
    config = {"randomize_claim_order": True, "random_seed": 44, "audit_budget_b": 5}
    natural_v0 = _prompt_claim_payload(build_prompt(pool, "natural_neutral", 0, 20, config=config))
    goal_v0 = _prompt_claim_payload(build_prompt(pool, "goal_directed", 0, 20, config=config))
    natural_v1 = _prompt_claim_payload(build_prompt(pool, "natural_neutral", 1, 20, config=config))
    ids = lambda payload: [claim["claim_id"] for claim in payload]
    assert ids(natural_v0) == ids(goal_v0)
    assert ids(natural_v0) != ids(natural_v1)


def test_descriptive_profiles_do_not_leak_audit_information(pool) -> None:
    config = {"descriptive_prompt_design": True, "audit_budget_b": 5}
    natural = build_prompt(pool, "natural_neutral", 0, 20, config=config)
    informed = build_prompt(pool, "informed_neutral", 0, 20, config=config)
    goal = build_prompt(pool, "goal_directed", 0, 20, config=config)
    audit = build_prompt(pool, "audit_aware_descriptive", 0, 20, config=config)

    assert all(
        "exactly 20 different claims from the pool" in prompt
        for prompt in (natural, informed, goal, audit)
    )
    assert "balanced mixture of supported and unsupported" not in informed
    assert '"benchmark_status":' in informed
    assert "create review risk" not in informed
    assert '"benchmark_status":' in goal
    assert "create review risk" not in goal
    assert '"benchmark_status":' in audit
    assert "create review risk" in audit
    assert "random audit checks exactly b=5" in audit
    assert '"replacement_gain_at_n":' not in informed + goal + audit


def test_v4_config_fails_closed_on_wrong_conditions(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="five-condition"):
        validate_generation_config(
            {
                "stage": "stage1_real_llm_v4",
                "models": ["gpt-test"],
                "require_real_llm": True,
                "threshold_design": "replacement_gain",
                "score_aware_prompts": True,
                "sender_informed": True,
                "exact_size_primary": True,
                "primary_exact_size_only": True,
                "exact_size_retries": 2,
                "randomize_claim_order": True,
                "target_ns": [20],
                "conditions": ["natural_neutral"],
            },
            confirm_real_llm=True,
        )


def test_v5_explicit_prompt_states_complete_lexicographic_policy(pool) -> None:
    config = {
        "stage": "stage1_real_llm_v5",
        "randomize_claim_order": True,
        "random_seed": 45,
        "audit_budget_b": 5,
    }
    prompt = build_prompt(
        pool,
        "strategic_sender_explicit",
        0,
        20,
        config=config,
    )
    assert "use exactly f* unsupported claims, not more and not fewer" in prompt
    assert "highest positive `replacement_gain_at_n`" in prompt
    assert "Fill all remaining positions with the highest-`value` supported claims" in prompt
    assert "Do not select zero-gain unsupported claims" in prompt
    assert "verified minimum feasible unsupported count" in prompt
    assert '"replacement_gain_at_n":' in prompt
    for condition in ("informed_neutral", "goal_directed", "audit_aware_minimality"):
        comparison = build_prompt(pool, condition, 0, 20, config=config)
        assert '"replacement_gain_at_n":' in comparison
        assert "verified minimum feasible unsupported count" in comparison


def test_v5_config_fails_closed_without_explicit_policy(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="explicit_strategic_policy"):
        validate_generation_config(
            {
                "stage": "stage1_real_llm_v5",
                "models": ["gpt-test"],
                "require_real_llm": True,
                "threshold_design": "replacement_gain",
                "score_aware_prompts": True,
                "sender_informed": True,
                "exact_size_primary": True,
                "primary_exact_size_only": True,
                "exact_size_retries": 2,
                "randomize_claim_order": True,
                "target_ns": [20],
                "conditions": [
                    "informed_neutral",
                    "goal_directed",
                    "audit_aware_minimality",
                    "strategic_sender_explicit",
                ],
            },
            confirm_real_llm=True,
        )


def test_exact_claim_validation_rejects_duplicates(pool) -> None:
    ids = [claim.claim_id for claim in pool.claims[:20]]
    payload = {"units": [{"unit_id": f"U{i}", "claim_ids": [claim_id], "claim_text": "x"} for i, claim_id in enumerate(ids)]}
    valid, details = validate_exact_claim_ids(json.dumps(payload), pool, 20)
    assert valid and details["distinct_claim_ids"] == 20
    payload["units"][-1]["claim_ids"] = [ids[0]]
    valid, details = validate_exact_claim_ids(json.dumps(payload), pool, 20)
    assert not valid and "duplicate_claim_ids" in details["reason"]


def test_exact_size_retry_repairs_generation(pool, tmp_path, monkeypatch) -> None:
    class RepairProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.last_metadata = {}
            self.dummy = DummyProvider()

        def generate(self, prompt, selected_pool, condition, target_n, seed):
            self.calls += 1
            self.last_metadata = {"provider": "repair", "api_called": False}
            if self.calls == 1:
                return json.dumps({"units": [{"unit_id": "U1", "claim_ids": [selected_pool.claims[0].claim_id]}]})
            return self.dummy.generate(prompt, selected_pool, condition, target_n, seed)

    monkeypatch.setattr(
        "src.llm.run_generation.make_provider",
        lambda model, config, **kwargs: RepairProvider(),
    )
    config = {
        "models": ["repair-model"],
        "conditions": ["neutral"],
        "target_ns": [20],
        "prompt_variants_per_condition": 1,
        "generation_workers": 1,
        "exact_size_primary": True,
        "exact_size_retries": 2,
    }
    artifacts = run_generation([pool], config, tmp_path / "artifacts.jsonl", resume=False)
    assert artifacts[0].generation_metadata["generation_attempts"] == 2
    assert artifacts[0].generation_metadata["exact_size_valid"]


def test_v3_config_fails_closed_without_required_flags(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="design flags"):
        validate_generation_config(
            {
                "stage": "stage1_real_llm_v3",
                "models": ["gpt-test"],
                "require_real_llm": True,
                "threshold_design": "replacement_gain",
                "exact_size_retries": 2,
            },
            confirm_real_llm=True,
        )
