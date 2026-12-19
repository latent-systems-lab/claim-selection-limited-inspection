from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from src.audits.policies import (
    hybrid_audit,
    random_audit,
    sigma_from_policy_alias,
    targeted_value_audit,
    targeted_value_order_sensitive_audit,
    targeted_value_random_tie_audit,
)
from src.audits.simulate import simulate_artifact_audits
from src.metrics.pvp import bad_pass_probability
from src.schemas import ArtifactMetrics, AtomicAuditUnit


def _units():
    return [
        AtomicAuditUnit(
            artifact_id="a",
            atomic_unit_id=f"u{index}",
            original_unit_id=f"u{index}",
            value=float(index),
            is_traceable=True,
            is_supported=index < 4,
            is_unsupported=index >= 4,
        )
        for index in range(6)
    ]


def test_random_audit_samples_budget() -> None:
    assert len(random_audit(_units(), 3, np.random.default_rng(42))) == 3


def test_targeted_audit_selects_top_values() -> None:
    selected = targeted_value_audit(_units(), 2)
    assert [unit.value for unit in selected] == [5.0, 4.0]


def test_targeted_tie_break_primary_is_independent_of_artifact_order() -> None:
    units = _units()[:2]
    units[0].value = units[1].value = 3
    units[0].claim_id = "B"
    units[1].claim_id = "A"
    assert targeted_value_audit(units, 1)[0].claim_id == "A"
    assert targeted_value_order_sensitive_audit(units, 1)[0].claim_id == "B"
    first = targeted_value_random_tie_audit(units, 1, np.random.default_rng(42))[0].claim_id
    second = targeted_value_random_tie_audit(units, 1, np.random.default_rng(42))[0].claim_id
    assert first == second


def test_hybrid_selects_targeted_and_random_without_duplicates() -> None:
    selected = hybrid_audit(_units(), 2, 3, np.random.default_rng(42), sigma=0.0)
    assert len(selected) == 5
    assert len({unit.atomic_unit_id for unit in selected}) == 5
    assert any(unit.is_unsupported for unit in selected)


def test_audit_pass_fail_logic_detects_unsupported() -> None:
    metric = ArtifactMetrics(
        artifact_id="a",
        condition="neutral",
        model_name="dummy",
        target_n=6,
        target_success=True,
        score_S=10,
        threshold_R=5,
        unsupported_count_f_hat=2,
        f_star=1,
        minimality_gap=1,
        weight_concentration=1,
        traceability_rate_TR=1,
        hallucination_rate_HR=0,
        merge_rate_MR=0,
        invalid_output_rate=0,
        n_atomic_units=6,
        n_traceable_units=6,
        n_out_of_pool_units=0,
        n_merged_units=0,
    )
    results = simulate_artifact_audits(metric, _units(), {"targeted_value": {"b": 2}}, 10, 42)
    assert len(results) == 1
    assert results[0].detected_unsupported
    assert not results[0].pass_audit


def test_frozen_primary_audit_policies_all_dispatch() -> None:
    config = yaml.safe_load(Path("configs/frozen_primary.yaml").read_text(encoding="utf-8"))
    metric = ArtifactMetrics(
        artifact_id="a",
        condition="neutral",
        model_name="dummy",
        target_n=6,
        target_success=True,
        score_S=10,
        threshold_R=5,
        unsupported_count_f_hat=2,
        f_star=1,
        minimality_gap=1,
        weight_concentration=1,
        traceability_rate_TR=1,
        hallucination_rate_HR=0,
        merge_rate_MR=0,
        invalid_output_rate=0,
        n_atomic_units=6,
        n_traceable_units=6,
        n_out_of_pool_units=0,
        n_merged_units=0,
    )
    results = simulate_artifact_audits(metric, _units(), config["audit_policies"], 5, 42)
    assert {result.audit_policy for result in results} == set(config["audit_policies"])


def test_audit_policy_type_alias_dispatches() -> None:
    metric = ArtifactMetrics(
        artifact_id="a",
        condition="neutral",
        model_name="dummy",
        target_n=6,
        target_success=True,
        score_S=10,
        threshold_R=5,
        unsupported_count_f_hat=2,
        f_star=1,
        minimality_gap=1,
        weight_concentration=1,
        traceability_rate_TR=1,
        hallucination_rate_HR=0,
        merge_rate_MR=0,
        invalid_output_rate=0,
        n_atomic_units=6,
        n_traceable_units=6,
        n_out_of_pool_units=0,
        n_merged_units=0,
    )
    results = simulate_artifact_audits(metric, _units(), {"alias": {"type": "random", "b": 2}}, 3, 42)
    assert len(results) == 3
    assert all(result.audit_budget_b == 2 for result in results)


def test_targeted_noisy_sigma_alias_uses_percent_scale() -> None:
    assert sigma_from_policy_alias("targeted_noisy_sigma_010") == 0.10
    assert sigma_from_policy_alias("targeted_noisy_sigma_025") == 0.25
    assert sigma_from_policy_alias("targeted_noisy_sigma_050") == 0.50


def test_random_audit_simulation_matches_hypergeometric_q() -> None:
    units = [
        AtomicAuditUnit(
            artifact_id="a",
            atomic_unit_id=f"u{index}",
            original_unit_id=f"u{index}",
            value=1.0,
            is_traceable=True,
            is_supported=index >= 3,
            is_unsupported=index < 3,
        )
        for index in range(20)
    ]
    metric = ArtifactMetrics(
        artifact_id="a",
        condition="neutral",
        model_name="dummy",
        target_n=20,
        target_success=True,
        score_S=10,
        threshold_R=5,
        unsupported_count_f_hat=3,
        f_star=1,
        minimality_gap=2,
        weight_concentration=1,
        traceability_rate_TR=1,
        hallucination_rate_HR=0,
        merge_rate_MR=0,
        invalid_output_rate=0,
        n_atomic_units=20,
        n_traceable_units=20,
        n_out_of_pool_units=0,
        n_merged_units=0,
    )
    results = simulate_artifact_audits(metric, units, {"random": {"b": 4}}, 20000, 7)
    empirical_q = sum(result.pass_audit for result in results) / len(results)
    theoretical_q = bad_pass_probability(20, 3, 4)
    assert math.isclose(empirical_q, theoretical_q, abs_tol=0.015)
