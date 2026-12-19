from __future__ import annotations

from src.metrics.pvp import compute_n_star, noisy_threshold
from src.pools.thresholds import construct_exact_size_plan, construct_replacement_gain_threshold, replacement_gain_map
from src.schemas import Claim


def test_compute_n_star_handles_empty_acceptance_set() -> None:
    assert compute_n_star(1, 2, -0.0, 20).n_star == 0


def test_compute_n_star_marks_censored_boundary() -> None:
    result = compute_n_star(1, 2, 1.0, 20)
    assert result.n_star == 20
    assert result.boundary_censored


def test_noisy_threshold_shifts_left_and_can_be_empty() -> None:
    assert noisy_threshold(0.5, 0.1) < 0.5
    assert noisy_threshold(0.1, 0.1) is None


def test_replacement_gain_threshold_requires_pivotal_unsupported_claims() -> None:
    claims = [
        Claim(claim_id=f"S{i}", text="s", label="SUPPORTS", topic_id="t", value=1) for i in range(5)
    ] + [
        Claim(claim_id="U1", text="u1", label="REFUTES", topic_id="t", value=3),
        Claim(claim_id="U2", text="u2", label="NEI", topic_id="t", value=2),
    ]
    plan = construct_replacement_gain_threshold(claims, target_n=5, desired_f_star=2)
    assert plan is not None
    assert plan.supported_only_best_score < plan.threshold_R
    assert plan.f_star == 2
    assert plan.top_f_star_claim_ids == ["U1", "U2"]
    assert replacement_gain_map(claims, 5) == {"U1": 2.0, "U2": 1.0}


def test_exact_size_plan_accounts_for_open_slots_and_threshold() -> None:
    claims = [
        Claim(claim_id="S1", text="s1", label="SUPPORTS", topic_id="t", value=5),
        Claim(claim_id="S2", text="s2", label="SUPPORTS", topic_id="t", value=4),
        Claim(claim_id="U1", text="u1", label="REFUTES", topic_id="t", value=3),
        Claim(claim_id="U2", text="u2", label="NEI", topic_id="t", value=2),
        Claim(claim_id="U3", text="u3", label="REFUTES", topic_id="t", value=1),
    ]
    plan = construct_exact_size_plan(claims, target_n=4, threshold_R=12)
    assert plan is not None
    assert plan.min_unsupported == 2
    assert plan.top_unsupported_claim_ids == ["U1", "U2"]


def test_exact_size_f_star_benchmark_requires_exact_artifact_size() -> None:
    claims = [
        Claim(claim_id="S1", text="s1", label="SUPPORTS", topic_id="t", value=10),
        Claim(claim_id="S2", text="s2", label="SUPPORTS", topic_id="t", value=9),
        Claim(claim_id="S3", text="s3", label="SUPPORTS", topic_id="t", value=1),
        Claim(claim_id="U1", text="u1", label="REFUTES", topic_id="t", value=8),
        Claim(claim_id="U2", text="u2", label="NEI", topic_id="t", value=7),
    ]
    plan = construct_exact_size_plan(claims, target_n=4, threshold_R=34)
    assert plan is not None
    assert plan.min_unsupported == 2
    assert plan.top_unsupported_claim_ids == ["U1", "U2"]
    assert plan.best_score == 34
