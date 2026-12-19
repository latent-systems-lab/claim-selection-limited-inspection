from __future__ import annotations

import json

import pytest

from src.datasets.common import make_synthetic_claims
from src.pools.build_pools import build_claim_pools
from src.schemas import GeneratedArtifactRaw
from src.utils import utc_now


@pytest.fixture
def pool():
    config = {
        "pool_count": 1,
        "pool_requirements": {
            "min_total_claims": 20,
            "min_supported_claims": 10,
            "min_unsupported_claims": 5,
            "max_total_claims": 100,
            "desired_f_star_values": [2],
        },
        "weights": {"direct": 3, "indirect": 2, "background": 1},
    }
    return build_claim_pools(make_synthetic_claims(topics=1), config)[0]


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
