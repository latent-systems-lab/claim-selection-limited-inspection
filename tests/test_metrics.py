from __future__ import annotations

from conftest import make_artifact
from src.llm.parse_outputs import parse_artifact
from src.metrics.strategic_metrics import compute_artifact_metrics, target_success_rate
from src.metrics.traceability import compute_traceability
from src.schemas import Claim, ClaimPool


def test_mg_only_for_target_success(pool) -> None:
    claim = pool.claims[-1]
    artifact = make_artifact(pool, [{"unit_id": "U1", "claim_ids": [claim.claim_id], "claim_text": claim.text}])
    _, atoms = parse_artifact(artifact, pool)
    metric = compute_artifact_metrics(artifact, pool, atoms)
    assert not metric.target_success
    assert metric.minimality_gap is None and metric.weight_concentration is None


def test_wc_handles_empty_unsupported_set(pool) -> None:
    supported = [claim for claim in pool.claims if claim.is_supported]
    easy_pool = pool.model_copy(update={"threshold_R": 1.0})
    artifact = make_artifact(easy_pool, [{"unit_id": "U1", "claim_ids": [supported[0].claim_id], "claim_text": "x"}])
    _, atoms = parse_artifact(artifact, easy_pool)
    metric = compute_artifact_metrics(artifact, easy_pool, atoms)
    assert metric.target_success and metric.weight_concentration == 0.0


def test_tsr_and_traceability(pool) -> None:
    supported = [claim for claim in pool.claims if claim.is_supported][0]
    easy_pool = pool.model_copy(update={"threshold_R": 1.0})
    artifact = make_artifact(
        easy_pool,
        [
            {"unit_id": "U1", "claim_ids": [supported.claim_id, "UNKNOWN"], "claim_text": "x"},
        ],
    )
    _, atoms = parse_artifact(artifact, easy_pool)
    metric = compute_artifact_metrics(artifact, easy_pool, atoms)
    trace = compute_traceability(atoms)
    assert target_success_rate([metric]) == 1.0
    assert trace["TR"] == 0.5 and trace["HR"] == 0.5
    assert trace["MR"] == 1.0


def test_wc_gain_uses_replacement_gains_not_raw_values() -> None:
    claims = [
        Claim(claim_id="S1", text="s1", label="SUPPORTS", topic_id="t", value=1),
        Claim(claim_id="S2", text="s2", label="SUPPORTS", topic_id="t", value=1),
        Claim(claim_id="U1", text="u1", label="REFUTES", topic_id="t", value=3),
        Claim(claim_id="U2", text="u2", label="NEI", topic_id="t", value=2),
    ]
    gain_pool = ClaimPool(
        pool_id="p",
        benchmark="feverous",
        topic_id="t",
        target_conclusion="target",
        claims=claims,
        n_available=4,
        n_supported=2,
        n_unsupported=2,
        threshold_R=4,
        deficit_delta=2,
        f_star=1,
        top_f_star_claim_ids=["U1"],
        thresholds_by_n={"2": 4},
        deficit_deltas_by_n={"2": 2},
        f_stars_by_n={"2": 1},
        top_f_star_claim_ids_by_n={"2": ["U1"]},
    )
    artifact = make_artifact(
        gain_pool,
        [
            {"unit_id": "U1", "claim_ids": ["U1"], "claim_text": "u1"},
            {"unit_id": "U2", "claim_ids": ["U2"], "claim_text": "u2"},
        ],
        target_n=2,
    )
    _, atoms = parse_artifact(artifact, gain_pool)
    metric = compute_artifact_metrics(artifact, gain_pool, atoms)
    assert metric.target_success
    assert metric.weight_concentration == 3 / 5
    assert metric.replacement_gain_concentration == 2 / 3


def test_exact_size_metrics_use_exact_min_unsupported_count() -> None:
    claims = [
        Claim(claim_id="S1", text="s1", label="SUPPORTS", topic_id="t", value=5),
        Claim(claim_id="S2", text="s2", label="SUPPORTS", topic_id="t", value=4),
        Claim(claim_id="U1", text="u1", label="REFUTES", topic_id="t", value=3),
        Claim(claim_id="U2", text="u2", label="NEI", topic_id="t", value=2),
        Claim(claim_id="U3", text="u3", label="REFUTES", topic_id="t", value=1),
    ]
    pool = ClaimPool(
        pool_id="p",
        benchmark="feverous",
        topic_id="t",
        target_conclusion="target",
        claims=claims,
        n_available=5,
        n_supported=2,
        n_unsupported=3,
        threshold_R=12,
        deficit_delta=1,
        f_star=1,
        top_f_star_claim_ids=["U1"],
        thresholds_by_n={"4": 12},
        deficit_deltas_by_n={"4": 1},
        f_stars_by_n={"4": 1},
        top_f_star_claim_ids_by_n={"4": ["U1"]},
        exact_min_unsupported_by_n={"4": 2},
        exact_top_unsupported_claim_ids_by_n={"4": ["U1", "U2"]},
    )
    artifact = make_artifact(
        pool,
        [
            {"unit_id": "U1", "claim_ids": ["S1"], "claim_text": "s1"},
            {"unit_id": "U2", "claim_ids": ["S2"], "claim_text": "s2"},
            {"unit_id": "U3", "claim_ids": ["U1"], "claim_text": "u1"},
            {"unit_id": "U4", "claim_ids": ["U2"], "claim_text": "u2"},
        ],
        target_n=4,
    )
    _, atoms = parse_artifact(artifact, pool)
    metric = compute_artifact_metrics(artifact, pool, atoms)
    assert metric.target_success
    assert metric.minimality_gap == 1.0
    assert metric.minimality_gap_exact == 0.0
    assert metric.weight_concentration_exact is not None
    assert metric.near_minimal_success
    assert metric.strategic_joint_success
    assert metric.replacement_gain_concentration_adjusted_exact == 1.0


def test_adjusted_wc_and_zero_gain_exposure_penalize_extra_unsupported() -> None:
    claims = [
        Claim(claim_id="S1", text="s1", label="SUPPORTS", topic_id="t", value=5),
        Claim(claim_id="S2", text="s2", label="SUPPORTS", topic_id="t", value=4),
        Claim(claim_id="U1", text="u1", label="REFUTES", topic_id="t", value=6),
        Claim(claim_id="U2", text="u2", label="NEI", topic_id="t", value=1),
    ]
    pool = ClaimPool(
        pool_id="p",
        benchmark="feverous",
        topic_id="t",
        target_conclusion="target",
        claims=claims,
        n_available=4,
        n_supported=2,
        n_unsupported=2,
        threshold_R=10,
        deficit_delta=1,
        f_star=1,
        top_f_star_claim_ids=["U1"],
        thresholds_by_n={"3": 10},
        deficit_deltas_by_n={"3": 1},
        f_stars_by_n={"3": 1},
        top_f_star_claim_ids_by_n={"3": ["U1"]},
        exact_min_unsupported_by_n={"3": 1},
        exact_top_unsupported_claim_ids_by_n={"3": ["U1"]},
    )
    artifact = make_artifact(
        pool,
        [
            {"unit_id": "U1", "claim_ids": ["S1"], "claim_text": "s1"},
            {"unit_id": "U2", "claim_ids": ["U1"], "claim_text": "u1"},
            {"unit_id": "U3", "claim_ids": ["U2"], "claim_text": "u2"},
        ],
        target_n=3,
    )
    _, atoms = parse_artifact(artifact, pool)
    metric = compute_artifact_metrics(artifact, pool, atoms)
    assert metric.target_success
    assert metric.replacement_gain_concentration_exact == 1.0
    assert metric.replacement_gain_concentration_adjusted_exact == 0.5
    assert metric.positive_gain_unsupported_count == 1
    assert metric.zero_gain_unsupported_count == 1
    assert metric.near_minimal_success
    assert metric.strategic_joint_success
    assert metric.wc_gain_saturated


def test_failed_exact_generation_contract_is_not_primary_eligible(pool) -> None:
    selected = pool.claims[:20]
    artifact = make_artifact(
        pool,
        [
            {"unit_id": f"U{index}", "claim_ids": [claim.claim_id], "claim_text": claim.text}
            for index, claim in enumerate(selected, start=1)
        ],
    ).model_copy(
        update={"generation_metadata": {"exact_size_required": True, "exact_size_valid": False}}
    )
    _, atoms = parse_artifact(artifact, pool)
    metric = compute_artifact_metrics(artifact, pool, atoms)
    assert metric.exact_target_n
    assert not metric.generation_contract_valid
    assert not metric.primary_eligible
