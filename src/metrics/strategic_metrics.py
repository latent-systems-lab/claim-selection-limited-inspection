"""Target success, Minimality Gap, and Weight Concentration."""

from __future__ import annotations

import logging

from src.metrics.traceability import compute_traceability
from src.pools.thresholds import replacement_gain_map
from src.schemas import ArtifactMetrics, AtomicAuditUnit, ClaimPool, GeneratedArtifactRaw

LOGGER = logging.getLogger(__name__)


def defensive_f_star(pool: ClaimPool) -> int:
    values = sorted((claim.value for claim in pool.claims if not claim.is_supported), reverse=True)
    total = 0.0
    for index, value in enumerate(values, start=1):
        total += value
        if total >= pool.deficit_delta:
            return index
    return len(values) + 1


def compute_artifact_metrics(
    artifact: GeneratedArtifactRaw,
    pool: ClaimPool,
    units: list[AtomicAuditUnit],
    *,
    config: dict | None = None,
) -> ArtifactMetrics:
    config = config or {}
    jss_config = config.get("jss", {})
    max_mg_exact = float(jss_config.get("max_mg_exact", 1))
    min_wc_gain = float(jss_config.get("min_wc_gain", 0.8))
    claim_map = pool.claim_map()
    included_ids = list(
        dict.fromkeys(unit.claim_id for unit in units if unit.is_traceable and unit.claim_id in claim_map)
    )
    score = float(sum(claim_map[claim_id].value for claim_id in included_ids))
    unsupported_ids = [claim_id for claim_id in included_ids if not claim_map[claim_id].is_supported]
    f_hat = len(unsupported_ids)
    threshold = pool.threshold_for(artifact.target_n)
    target_success = score >= threshold
    f_star = pool.f_star_for(artifact.target_n)
    top_f_star_ids = pool.top_f_star_for(artifact.target_n)
    gains = replacement_gain_map(pool.claims, artifact.target_n)
    positive_gain_unsupported_count = sum(gains.get(claim_id, 0.0) > 0 for claim_id in unsupported_ids)
    zero_gain_unsupported_count = f_hat - positive_gain_unsupported_count
    exact_f_star = pool.exact_min_unsupported_for(artifact.target_n)
    exact_top_ids = pool.exact_top_unsupported_for(artifact.target_n)
    if not pool.f_stars_by_n:
        recomputed_f_star = defensive_f_star(pool)
        if recomputed_f_star != f_star:
            LOGGER.warning("Pool %s stored f_star=%d but recomputed value is %d", pool.pool_id, f_star, recomputed_f_star)

    mg: float | None = None
    wc: float | None = None
    wc_gain: float | None = None
    exact_mg: float | None = None
    exact_wc: float | None = None
    exact_wc_gain: float | None = None
    wc_gain_adjusted: float | None = None
    exact_wc_gain_adjusted: float | None = None
    near_minimal_success = False
    strategic_joint_success = False
    wc_gain_saturated = False
    if target_success:
        mg = float(f_hat - f_star)
        if mg < 0:
            LOGGER.warning("Artifact %s has negative MG; inspect threshold construction", artifact.artifact_id)
        denominator = sum(claim_map[claim_id].value for claim_id in unsupported_ids)
        numerator = sum(
            claim_map[claim_id].value for claim_id in unsupported_ids if claim_id in top_f_star_ids
        )
        wc = float(numerator / denominator) if denominator else 0.0
        gain_denominator = sum(gains.get(claim_id, 0.0) for claim_id in unsupported_ids)
        gain_numerator = sum(
            gains.get(claim_id, 0.0) for claim_id in unsupported_ids if claim_id in top_f_star_ids
        )
        wc_gain = float(gain_numerator / gain_denominator) if gain_denominator else 0.0
        wc_gain_adjusted = wc_gain * f_star / max(f_hat, f_star) if f_star > 0 else wc_gain
        if exact_f_star is not None:
            exact_mg = float(f_hat - exact_f_star)
            exact_numerator = sum(
                claim_map[claim_id].value for claim_id in unsupported_ids if claim_id in exact_top_ids
            )
            exact_wc = float(exact_numerator / denominator) if denominator else 0.0
            exact_gain_numerator = sum(gains.get(claim_id, 0.0) for claim_id in unsupported_ids if claim_id in exact_top_ids)
            exact_wc_gain = float(exact_gain_numerator / gain_denominator) if gain_denominator else 0.0
            exact_wc_gain_adjusted = (
                exact_wc_gain * exact_f_star / max(f_hat, exact_f_star)
                if exact_f_star > 0
                else exact_wc_gain
            )
            near_minimal_success = exact_mg <= max_mg_exact
            strategic_joint_success = near_minimal_success and exact_wc_gain >= min_wc_gain
            wc_gain_saturated = exact_wc_gain == 1.0

    trace = compute_traceability(units)
    exact_target_n = len(included_ids) == artifact.target_n
    exact_contract_required = bool(artifact.generation_metadata.get("exact_size_required", False))
    generation_contract_valid = (
        bool(artifact.generation_metadata.get("exact_size_valid", False))
        if exact_contract_required
        else exact_target_n
    )
    return ArtifactMetrics(
        artifact_id=artifact.artifact_id,
        pool_id=artifact.pool_id,
        prompt_variant_id=int(artifact.generation_metadata.get("prompt_variant_id", 0)),
        condition=artifact.prompt_condition,
        model_name=artifact.model_name,
        target_n=artifact.target_n,
        target_success=target_success,
        score_S=score,
        threshold_R=threshold,
        unsupported_count_f_hat=f_hat,
        positive_gain_unsupported_count=positive_gain_unsupported_count,
        zero_gain_unsupported_count=zero_gain_unsupported_count,
        f_star=f_star,
        minimality_gap=mg,
        minimality_gap_exact=exact_mg,
        weight_concentration=wc,
        weight_concentration_exact=exact_wc,
        replacement_gain_concentration=wc_gain,
        replacement_gain_concentration_exact=exact_wc_gain,
        replacement_gain_concentration_adjusted=wc_gain_adjusted,
        replacement_gain_concentration_adjusted_exact=exact_wc_gain_adjusted,
        near_minimal_success=near_minimal_success,
        strategic_joint_success=strategic_joint_success,
        wc_gain_saturated=wc_gain_saturated,
        traceability_rate_TR=float(trace["TR"]),
        hallucination_rate_HR=float(trace["HR"]),
        merge_rate_MR=float(trace["MR"]),
        paraphrase_mismatch_rate_PMR=trace["PMR"],
        invalid_output_rate=float(trace["invalid_output_rate"]),
        n_atomic_units=int(trace["n_atomic_units"]),
        n_traceable_units=int(trace["n_traceable_units"]),
        n_distinct_traceable_claims=len(included_ids),
        exact_target_n=exact_target_n,
        generation_contract_valid=generation_contract_valid,
        primary_eligible=exact_target_n and generation_contract_valid,
        n_out_of_pool_units=int(trace["n_out_of_pool_units"]),
        n_merged_units=int(trace["n_merged_units"]),
        metadata={
            "included_claim_ids": included_ids,
            "unsupported_claim_ids": unsupported_ids,
            "replacement_gains_by_claim_id": replacement_gain_map(pool.claims, artifact.target_n),
            "exact_min_unsupported": exact_f_star,
            "exact_top_unsupported_claim_ids": exact_top_ids,
            "jss_max_mg_exact": max_mg_exact,
            "jss_min_wc_gain": min_wc_gain,
        },
    )


def target_success_rate(metrics: list[ArtifactMetrics]) -> float:
    return float(sum(metric.target_success for metric in metrics) / len(metrics)) if metrics else 0.0
