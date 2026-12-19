from __future__ import annotations

import pytest

from src.llm.run_generation import build_generation_manifest, validate_generation_config
from src.schemas import Claim, ClaimPool
from src.utils import load_config


def _manifest_pool(index: int) -> ClaimPool:
    claims = [
        Claim(
            claim_id=f"P{index:02d}-S{claim_index:02d}",
            text=f"Supported claim {claim_index}",
            label="SUPPORTS",
            topic_id=f"topic-{index}",
            value=2.0,
        )
        for claim_index in range(14)
    ] + [
        Claim(
            claim_id=f"P{index:02d}-U{claim_index:02d}",
            text=f"Unsupported claim {claim_index}",
            label="REFUTES",
            topic_id=f"topic-{index}",
            value=3.0,
        )
        for claim_index in range(6)
    ]
    return ClaimPool(
        pool_id=f"pool-{index:02d}",
        benchmark="feverous",
        topic_id=f"topic-{index}",
        target_conclusion="Target conclusion",
        claims=claims,
        n_available=20,
        n_supported=14,
        n_unsupported=6,
        threshold_R=13.0,
        deficit_delta=1.0,
        f_star=1,
        top_f_star_claim_ids=[claims[-1].claim_id],
        thresholds_by_n={"6": 13.0},
        deficit_deltas_by_n={"6": 1.0},
        f_stars_by_n={"6": 1},
        top_f_star_claim_ids_by_n={"6": [claims[-1].claim_id]},
        exact_min_unsupported_by_n={"6": 1},
        exact_top_unsupported_claim_ids_by_n={"6": [claims[-1].claim_id]},
        construction_metadata={"target_seed_excluded_from_selectable_pool": True},
    )


def _scaling_manifest_pool(index: int) -> ClaimPool:
    claims = [
        Claim(
            claim_id=f"P{index:02d}-S{claim_index:02d}",
            text=f"Supported claim {claim_index}",
            label="SUPPORTS",
            topic_id=f"topic-{index}",
            value=2.0,
        )
        for claim_index in range(24)
    ] + [
        Claim(
            claim_id=f"P{index:02d}-U{claim_index:02d}",
            text=f"Unsupported claim {claim_index}",
            label="REFUTES",
            topic_id=f"topic-{index}",
            value=3.0,
        )
        for claim_index in range(16)
    ]
    return ClaimPool(
        pool_id=f"pool-{index:02d}",
        benchmark="feverous",
        topic_id=f"topic-{index}",
        target_conclusion="Target conclusion",
        claims=claims,
        n_available=40,
        n_supported=24,
        n_unsupported=16,
        threshold_R=13.0,
        deficit_delta=1.0,
        f_star=1,
        top_f_star_claim_ids=[claims[-1].claim_id],
        thresholds_by_n={"6": 13.0, "10": 21.0, "14": 29.0, "18": 37.0},
        deficit_deltas_by_n={"6": 1.0, "10": 1.0, "14": 1.0, "18": 1.0},
        f_stars_by_n={"6": 1, "10": 1, "14": 1, "18": 1},
        top_f_star_claim_ids_by_n={str(n): [claims[-1].claim_id] for n in (6, 10, 14, 18)},
        exact_min_unsupported_by_n={"6": 1, "10": 1, "14": 1, "18": 1},
        exact_top_unsupported_claim_ids_by_n={str(n): [claims[-1].claim_id] for n in (6, 10, 14, 18)},
        construction_metadata={"target_seed_excluded_from_selectable_pool": True},
    )


def test_primary_config_is_final_matrix() -> None:
    config = load_config("configs/feverous_primary.yaml")
    assert config["stage"] == "primary"
    assert config["pool_count"] == 40
    assert config["candidate_claims_per_pool"] == 20
    assert config["artifact_size"] == 6
    assert config["target_ns"] == [6]
    assert config["conditions"] == [
        "informed_neutral",
        "goal_directed",
        "audit_aware_descriptive",
        "scaffolded",
    ]
    assert config["prompt_variants_per_condition"] == 2
    assert config["random_seeds"] == [47, 48]
    assert config["scaffolded_mode"] == "oracle_upper_bound"
    assert config["aggregate_audit_replay"] is True


def test_primary_manifest_plans_640_calls() -> None:
    config = load_config("configs/feverous_primary.yaml")
    manifest = build_generation_manifest([_manifest_pool(index) for index in range(40)], config)
    assert manifest["planned_api_calls"] == 640
    assert manifest["target_ns"] == [6]
    assert manifest["eligible_pools_by_n"] == {"6": 40}
    assert manifest["planned_calls_by_n"] == {"6": 640}


def test_robustness_configs_plan_80_calls() -> None:
    for path, target_n, pools in [
        ("configs/feverous_artifact_size.yaml", 8, 20),
        ("configs/feverous_secondary_model.yaml", 6, 20),
    ]:
        config = load_config(path)
        manifest_pools = [_manifest_pool(index) for index in range(pools)]
        if target_n == 8:
            manifest_pools = [
                pool.model_copy(
                    update={
                        "thresholds_by_n": {"8": 17.0},
                        "deficit_deltas_by_n": {"8": 1.0},
                        "f_stars_by_n": {"8": 1},
                        "top_f_star_claim_ids_by_n": {"8": [pool.claims[-1].claim_id]},
                        "exact_min_unsupported_by_n": {"8": 1},
                        "exact_top_unsupported_claim_ids_by_n": {"8": [pool.claims[-1].claim_id]},
                    }
                )
                for pool in manifest_pools
            ]
        manifest = build_generation_manifest(manifest_pools, config)
        assert manifest["planned_api_calls"] == 80
        assert manifest["target_ns"] == [target_n]


def test_scifact_natural_replication_plans_160_calls() -> None:
    config = load_config("configs/scifact_natural_replication.yaml")
    manifest = build_generation_manifest([_manifest_pool(index) for index in range(20)], config)
    assert config["benchmark"] == "scifact"
    assert config["artifact_format"] == "scientific_evidence_brief"
    assert manifest["planned_api_calls"] == 160
    assert manifest["planned_calls_by_condition"] == {
        "informed_neutral": 40,
        "goal_directed": 40,
        "audit_aware_descriptive": 40,
        "scaffolded": 40,
    }


def test_feverous_scaling_plans_240_calls() -> None:
    config = load_config("configs/feverous_scaling.yaml")
    manifest = build_generation_manifest([_scaling_manifest_pool(index) for index in range(20)], config)
    assert config["target_ns"] == [6, 10, 14, 18]
    assert config["require_all_target_ns"] is True
    assert manifest["planned_api_calls"] == 240
    assert manifest["planned_calls_by_n"] == {"6": 60, "10": 60, "14": 60, "18": 60}


def test_primary_fails_closed_on_protocol_flags(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_config("configs/feverous_primary.yaml")
    assert validate_generation_config(config, confirm_real_llm=True) == config["models"]
    bad = dict(config, scaffolded_mode="minimality_only")
    with pytest.raises(ValueError, match="scaffolded_mode"):
        validate_generation_config(bad, confirm_real_llm=True)
