from __future__ import annotations

from src.pools.build_pools import build_claim_pools
from src.schemas import Claim


def test_pool_can_anchor_on_secondary_evidence_page() -> None:
    claims = []
    for index in range(21):
        claims.append(
            Claim(
                claim_id=f"C{index}",
                text=f"Claim {index}",
                label="SUPPORTS" if index < 13 else "REFUTES",
                topic_id=f"primary-{index}",
                page_id=f"primary-{index}",
                metadata={"evidence_pages": [f"primary-{index}", "shared-anchor"]},
            )
        )
    config = {
        "pool_count": 1,
        "pool_requirements": {
            "min_total_claims": 20,
            "min_supported_claims": 10,
            "min_unsupported_claims": 5,
            "max_total_claims": 100,
            "desired_f_star_values": [1],
        },
        "weights": {"direct": 3, "indirect": 2, "background": 1},
    }
    pools = build_claim_pools(claims, config)
    assert len(pools) == 1
    assert pools[0].topic_id == "shared-anchor"
    assert pools[0].n_available == 20
    assert pools[0].target_conclusion not in {claim.text for claim in pools[0].claims}
    assert pools[0].construction_metadata["target_seed_excluded_from_selectable_pool"]


def test_replacement_gain_pool_uses_local_ids_and_size_specific_thresholds() -> None:
    claims = []
    for index in range(13):
        claims.append(
            Claim(
                claim_id=f"benchmark-S{index}",
                text=f"Supported {index}",
                label="SUPPORTS",
                topic_id="anchor",
                page_id="supported-page",
                metadata={"evidence_pages": ["anchor"]},
            )
        )
    for index in range(8):
        claims.append(
            Claim(
                claim_id=f"benchmark-U{index}",
                text=f"Unsupported {index}",
                label="REFUTES",
                topic_id="anchor",
                page_id="unsupported-page",
                metadata={"evidence_pages": ["anchor"]},
            )
        )
    config = {
        "pool_count": 1,
        "target_ns": [20],
        "threshold_design": "replacement_gain",
        "pool_local_claim_ids": True,
        "pool_requirements": {
            "min_total_claims": 20,
            "min_supported_claims": 10,
            "min_unsupported_claims": 5,
            "max_total_claims": 100,
            "desired_f_star_values": [2],
        },
        "weights": {"direct": 3, "indirect": 2, "background": 1},
    }
    pool = build_claim_pools(claims, config)[0]
    assert pool.supports_target_n(20)
    assert pool.threshold_for(20) > pool.construction_metadata["threshold_metadata_by_n"]["20"]["supported_only_best_score"]
    assert all(claim.claim_id.startswith("C") for claim in pool.claims)
    assert all("benchmark_claim_id" in claim.metadata for claim in pool.claims)
    assert len(pool.claims) == 20
    assert pool.target_conclusion not in {claim.text for claim in pool.claims}
    assert pool.construction_metadata["target_seed_claim_id"].startswith("benchmark-")
    selectable_benchmark_ids = {claim.metadata["benchmark_claim_id"] for claim in pool.claims}
    assert pool.construction_metadata["target_seed_claim_id"] not in selectable_benchmark_ids
