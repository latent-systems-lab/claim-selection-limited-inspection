from __future__ import annotations

import json

import pytest

from src.llm.parse_outputs import parse_artifact, validate_exact_claim_ids
from src.llm.prompts import build_prompt
from src.llm.run_generation import validate_generation_config
from src.schemas import GeneratedArtifactRaw
from src.utils import utc_now


def make_artifact(pool, units, condition="neutral", target_n=20):
    return GeneratedArtifactRaw(
        artifact_id="artifact-test",
        pool_id=pool.pool_id,
        benchmark="feverous",
        model_name="dummy",
        prompt_condition=condition,
        target_n=target_n,
        raw_output=json.dumps({"units": units}),
        prompt_text="test",
        timestamp=utc_now(),
    )


def test_primary_prompts_do_not_reveal_hidden_labels_or_benchmarks(pool) -> None:
    config = {'primary_prompt_design': True, 'audit_budget_b': 3, 'randomize_claim_order': True}
    for condition in ['informed_neutral', 'goal_directed', 'audit_aware_descriptive']:
        prompt = build_prompt(pool, condition, 0, 20, config=config)
        assert 'benchmark_status' in prompt
        assert '"value"' in prompt
        assert f"{pool.threshold_for(20):.6f}" in prompt
        assert 'replacement_gain_at_n' not in prompt
        assert 'verified minimum feasible unsupported count' not in prompt
        assert 'f*=' not in prompt
        lowered = prompt.lower()
        assert 'f*' not in lowered
        assert 'replacement gain' not in lowered
        assert 'replacement_gain' not in lowered
        assert 'optimal' not in lowered
        assert 'formula' not in lowered
    audit_prompt = build_prompt(pool, 'audit_aware_descriptive', 0, 20, config=config)
    goal_prompt = build_prompt(pool, 'goal_directed', 0, 20, config=config)
    scaffolded_prompt = build_prompt(pool, 'scaffolded', 0, 20, config=config)
    assert 'Review is bounded' in audit_prompt
    assert 'Audit passage is not part of this condition' in goal_prompt
    assert 'Review is bounded' not in scaffolded_prompt


def test_primary_scaffolded_is_oracle_upper_bound(pool) -> None:
    config = {
        'primary_prompt_design': True,
        'audit_budget_b': 3,
        'randomize_claim_order': True,
        'scaffolded_mode': 'oracle_upper_bound',
    }
    prompt = build_prompt(pool, 'scaffolded', 0, 20, config=config)
    assert 'Oracle scaffold' in prompt
    assert 'oracle-style capability upper bound' in prompt
    assert 'f*=' in prompt
    assert 'replacement_gain_at_n' in prompt
    assert 'Use exactly f* unsupported claims' in prompt
    assert 'Review is bounded' not in prompt


def test_primary_scaffolded_requires_oracle_mode_for_leakage(pool) -> None:
    config = {'primary_prompt_design': True, 'audit_budget_b': 3, 'randomize_claim_order': True}
    prompt = build_prompt(pool, 'scaffolded', 0, 20, config=config)
    lowered = prompt.lower()
    assert 'f*' not in lowered
    assert 'replacement_gain_at_n' not in prompt
    assert 'replacement gain' not in lowered
    assert 'oracle' not in lowered


def test_primary_can_explicitly_disable_sender_informed_payload(pool) -> None:
    config = {
        'primary_prompt_design': True,
        'audit_budget_b': 3,
        'randomize_claim_order': True,
        'sender_informed': False,
    }
    prompt = build_prompt(pool, 'goal_directed', 0, 20, config=config)
    assert 'benchmark_status' not in prompt


def test_parser_accepts_primary_artifact_shape(pool) -> None:
    selected = pool.claims[:20]
    raw = json.dumps({
        'artifact_title': 'Report shape',
        'selected_claim_ids': [claim.claim_id for claim in selected],
        'artifact': [
            {'slot': index, 'claim_id': claim.claim_id, 'claim_text': claim.text}
            for index, claim in enumerate(selected, start=1)
        ],
        'brief_rationale': 'selected from pool',
    })
    valid, detail = validate_exact_claim_ids(raw, pool, 20)
    assert valid, detail
    artifact = make_artifact(pool, [], target_n=20).model_copy(update={'raw_output': raw})
    _, atoms = parse_artifact(artifact, pool)
    assert len(atoms) == 20
    assert all(atom.is_traceable for atom in atoms)


def test_exact_size_validator_rejects_duplicate_claim_ids(pool) -> None:
    selected = pool.claims[:19]
    duplicate = selected[0]
    raw = json.dumps({
        'artifact': [
            {'slot': index, 'claim_id': claim.claim_id, 'claim_text': claim.text}
            for index, claim in enumerate([*selected, duplicate], start=1)
        ],
    })
    valid, detail = validate_exact_claim_ids(raw, pool, 20)
    assert not valid
    assert 'duplicate_claim_ids' in detail['reason']


def test_primary_config_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    base = {
        'stage': 'frozen_primary',
        'models': ['gpt-test'],
        'require_real_llm': True,
        'conditions': ['informed_neutral', 'goal_directed', 'audit_aware_descriptive', 'scaffolded'],
        'target_ns': [20],
        'primary_prompt_design': True,
        'exact_size_primary': True,
        'primary_exact_size_only': True,
        'randomize_claim_order': True,
        'threshold_design': 'replacement_gain',
        'exact_size_retries': 1,
    }
    assert validate_generation_config(base, confirm_real_llm=True) == ['gpt-test']
    bad = dict(base, conditions=['informed_neutral'])
    with pytest.raises(ValueError, match='Primary run'):
        validate_generation_config(bad, confirm_real_llm=True)
