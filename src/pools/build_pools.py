"""Build coherent benchmark-grounded claim pools."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from src.pools.thresholds import construct_exact_size_plan, construct_replacement_gain_threshold, construct_threshold
from src.pools.weighting import apply_weight
from src.schemas import Claim, ClaimPool

LOGGER = logging.getLogger(__name__)


def _apply_pool_weight(claim: Claim, target: Claim, weights: dict[str, float]) -> Claim:
    weighted = apply_weight(claim, target, weights)
    if weighted.metadata.get("synthetic") and not weighted.is_supported:
        return weighted.model_copy(update={"value": weighted.value + 1.0})
    return weighted


def _limit_candidate_claims(claims: list[Claim], limit: int | None) -> list[Claim]:
    if limit is None or limit <= 0 or len(claims) <= limit:
        return claims
    supported = sorted((claim for claim in claims if claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id))
    unsupported = sorted((claim for claim in claims if not claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id))
    min_unsupported = min(len(unsupported), max(1, limit // 3))
    min_supported = min(len(supported), max(0, limit - min_unsupported))
    selected = supported[:min_supported] + unsupported[:min_unsupported]
    selected_ids = {claim.claim_id for claim in selected}
    remaining = sorted(
        (claim for claim in claims if claim.claim_id not in selected_ids),
        key=lambda claim: (-claim.value, claim.claim_id),
    )
    selected.extend(remaining[: max(0, limit - len(selected))])
    return sorted(selected[:limit], key=lambda claim: claim.claim_id)


def _window_candidate_claims(
    claims: list[Claim],
    limit: int,
    supported_take: int,
    unsupported_take: int,
    supported_offset: int,
    unsupported_offset: int,
) -> list[Claim]:
    supported = sorted((claim for claim in claims if claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id))
    unsupported = sorted((claim for claim in claims if not claim.is_supported), key=lambda claim: (-claim.value, claim.claim_id))
    selected = supported[supported_offset : supported_offset + supported_take]
    selected += unsupported[unsupported_offset : unsupported_offset + unsupported_take]
    if len(selected) < limit:
        selected_ids = {claim.claim_id for claim in selected}
        remaining = sorted(
            (claim for claim in claims if claim.claim_id not in selected_ids),
            key=lambda claim: (-claim.value, claim.claim_id),
        )
        selected.extend(remaining[: limit - len(selected)])
    return sorted(selected[:limit], key=lambda claim: claim.claim_id)


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _difficulty_stratum(exact_min_unsupported: int | None) -> str:
    if exact_min_unsupported is None:
        return "unknown"
    if exact_min_unsupported <= 3:
        return "sparse"
    if exact_min_unsupported in {4, 5}:
        return "moderate"
    return "dense"


def _global_balanced_groups(
    claims: list[Claim],
    *,
    supported_per_group: int,
    unsupported_per_group: int,
) -> dict[str, dict[str, Claim]]:
    supported = sorted((claim for claim in claims if claim.is_supported), key=lambda claim: claim.claim_id)
    unsupported = sorted((claim for claim in claims if not claim.is_supported), key=lambda claim: claim.claim_id)
    group_count = min(len(supported) // supported_per_group, len(unsupported) // unsupported_per_group)
    grouped: dict[str, dict[str, Claim]] = {}
    for index in range(group_count):
        selected = (
            supported[index * supported_per_group : (index + 1) * supported_per_group]
            + unsupported[index * unsupported_per_group : (index + 1) * unsupported_per_group]
        )
        topic_id = f"global-balanced-{index + 1:04d}"
        grouped[topic_id] = {
            claim.claim_id: claim.model_copy(
                update={
                    "topic_id": topic_id,
                    "target_relation": "indirect" if claim.is_supported else "direct",
                    "metadata": {**claim.metadata, "pool_grouping": "global_balanced"},
                }
            )
            for claim in selected
        }
    return grouped


def build_claim_pools(claims: list[Claim], config: dict[str, Any], *, benchmark: str = "feverous") -> list[ClaimPool]:
    requirements = config.get("pool_requirements", {})
    minimum = int(requirements.get("min_total_claims", 20))
    maximum = int(requirements.get("max_total_claims", 100))
    min_supported = int(requirements.get("min_supported_claims", 10))
    min_unsupported = int(requirements.get("min_unsupported_claims", 5))
    max_exact_min_unsupported = requirements.get("max_exact_min_unsupported")
    desired_values = requirements.get("desired_f_star_values", [1, 2, 3])
    weights = config.get("weights", {"direct": 3, "indirect": 2, "background": 1})
    target_ns = [int(value) for value in config.get("target_ns", [20, 40])]
    threshold_design = str(config.get("threshold_design", "legacy"))
    local_claim_ids = bool(config.get("pool_local_claim_ids", False))
    candidate_claims_per_pool = config.get("candidate_claims_per_pool")
    candidate_limit = int(candidate_claims_per_pool) if candidate_claims_per_pool is not None else None
    max_jaccard = float(requirements.get("max_pool_jaccard", 0.8))
    max_pools_per_topic = int(requirements.get("max_pools_per_topic", 1))
    multipool_max_jaccard = float(requirements.get("multipool_max_jaccard", max_jaccard))
    supported_window = requirements.get("candidate_supported_claims_per_pool")
    unsupported_window = requirements.get("candidate_unsupported_claims_per_pool")
    excluded_topics = {
        str(topic).strip().lower() for topic in requirements.get("exclude_topic_ids", ["undefined", "unknown"])
    }
    pool_grouping = str(config.get("pool_grouping") or requirements.get("pool_grouping") or "")
    if pool_grouping in {"global_balanced", "scifact_global_balanced"}:
        grouped = _global_balanced_groups(
            claims,
            supported_per_group=min_supported + 1,
            unsupported_per_group=min_unsupported,
        )
    else:
        grouped = defaultdict(dict)
        for claim in claims:
            topics = claim.metadata.get("evidence_pages") or [claim.topic_id or claim.page_id or claim.source_id or "unknown"]
            for topic in dict.fromkeys(str(value) for value in topics if value):
                if topic.strip().lower() in excluded_topics:
                    continue
                grouped[topic][claim.claim_id] = claim

    pools: list[ClaimPool] = []
    accepted_claim_sets: list[set[str]] = []
    candidates = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
    for topic_id, claim_records in candidates:
        group = list(claim_records.values())[:maximum]
        supported = [claim for claim in group if claim.is_supported]
        unsupported = [claim for claim in group if not claim.is_supported]
        if len(group) < minimum or len(supported) < min_supported or len(unsupported) < min_unsupported:
            LOGGER.warning(
                "Skipping low-quality topic %s: total=%d supported=%d unsupported=%d",
                topic_id,
                len(group),
                len(supported),
                len(unsupported),
            )
            continue
        pool_claims = [
            claim.model_copy(
                update={
                    "topic_id": topic_id,
                    "target_relation": (
                        "background"
                        if threshold_design == "replacement_gain"
                        and not claim.metadata.get("synthetic")
                        and not claim.metadata.get("pool_grouping")
                        else claim.target_relation
                    ),
                }
            )
            for claim in group
        ]
        pool_supported = [claim for claim in pool_claims if claim.is_supported]
        desired = int(desired_values[len(pools) % len(desired_values)])
        topic_variants: list[tuple[Claim, list[Claim], int, int]] = []
        if threshold_design == "replacement_gain":
            target_candidates = sorted(pool_supported, key=lambda claim: claim.claim_id)
            if pool_grouping in {"global_balanced", "scifact_global_balanced"}:
                for candidate in target_candidates:
                    selectable = [claim for claim in pool_claims if claim.claim_id != candidate.claim_id]
                    weighted = _limit_candidate_claims(
                        [_apply_pool_weight(claim, candidate, weights) for claim in selectable],
                        candidate_limit,
                    )
                    if candidate_limit is not None and len(weighted) != candidate_limit:
                        continue
                    if sum(claim.is_supported for claim in weighted) < min_supported:
                        continue
                    if sum(not claim.is_supported for claim in weighted) < min_unsupported:
                        continue
                    plan = construct_replacement_gain_threshold(weighted, target_ns[0], desired)
                    if plan is None:
                        continue
                    topic_variants.append((candidate, weighted, desired, 1))
                    break
                if not topic_variants:
                    LOGGER.warning("Skipping topic %s: unsupported claims cannot be pivotal at n=%d", topic_id, target_ns[0])
                    continue
            scored_variants: list[tuple[tuple[float, float, float], Claim, list[Claim], int]] = []
            if not topic_variants:
                for candidate in target_candidates:
                    selectable = [claim for claim in pool_claims if claim.claim_id != candidate.claim_id]
                    selectable_supported = sum(claim.is_supported for claim in selectable)
                    selectable_unsupported = len(selectable) - selectable_supported
                    if (
                        len(selectable) < minimum
                        or selectable_supported < min_supported
                        or selectable_unsupported < min_unsupported
                    ):
                        continue
                    weighted_all = [_apply_pool_weight(claim, candidate, weights) for claim in selectable]
                    if max_pools_per_topic > 1 and candidate_limit is not None:
                        supported_take = int(
                            supported_window
                            or max(min_supported, candidate_limit - max(min_unsupported, candidate_limit // 3))
                        )
                        unsupported_take = int(unsupported_window or candidate_limit - supported_take)
                        supported_stride = int(requirements.get("candidate_supported_window_stride", 4))
                        unsupported_stride = int(requirements.get("candidate_unsupported_window_stride", 3))
                        supported_count = sum(claim.is_supported for claim in weighted_all)
                        unsupported_count = len(weighted_all) - supported_count
                        weighted_candidates = [
                            _window_candidate_claims(
                                weighted_all,
                                candidate_limit,
                                supported_take,
                                unsupported_take,
                                supported_offset,
                                unsupported_offset,
                            )
                            for supported_offset in range(0, max(1, supported_count - supported_take + 1), supported_stride)
                            for unsupported_offset in range(
                                0, max(1, unsupported_count - unsupported_take + 1), unsupported_stride
                            )
                        ]
                    else:
                        weighted_candidates = [_limit_candidate_claims(weighted_all, candidate_limit)]
                    for candidate_weighted in weighted_candidates:
                        if candidate_limit is not None and len(candidate_weighted) != candidate_limit:
                            continue
                        if sum(claim.is_supported for claim in candidate_weighted) < min_supported:
                            continue
                        if sum(not claim.is_supported for claim in candidate_weighted) < min_unsupported:
                            continue
                        variant_desired = int(desired_values[(len(pools) + len(scored_variants)) % len(desired_values)])
                        plan = construct_replacement_gain_threshold(candidate_weighted, target_ns[0], variant_desired)
                        if plan is None:
                            continue
                        score = (
                            float(plan.positive_gain_count),
                            float(plan.deficit_delta),
                            float(candidate.page_id == topic_id),
                        )
                        scored_variants.append((score, candidate, candidate_weighted, variant_desired))
            if not topic_variants and not scored_variants:
                LOGGER.warning("Skipping topic %s: unsupported claims cannot be pivotal at n=%d", topic_id, target_ns[0])
                continue
            local_claim_sets: list[set[str]] = []
            for _, candidate, candidate_weighted, variant_desired in sorted(scored_variants, key=lambda item: item[0], reverse=True):
                claim_set = {claim.claim_id for claim in candidate_weighted}
                if any(_jaccard(claim_set, previous) > multipool_max_jaccard for previous in local_claim_sets):
                    continue
                local_claim_sets.append(claim_set)
                topic_variants.append((candidate, candidate_weighted, variant_desired, len(topic_variants) + 1))
                if len(topic_variants) >= max_pools_per_topic:
                    break
        else:
            target = sorted(pool_supported, key=lambda claim, anchor=topic_id: (claim.page_id != anchor, claim.claim_id))[0]
            weighted = _limit_candidate_claims(
                [
                _apply_pool_weight(claim, target, weights)
                for claim in pool_claims
                if claim.claim_id != target.claim_id
                ],
                candidate_limit,
            )
            topic_variants.append((target, weighted, desired, 1))

        for target, weighted, desired, topic_variant_index in topic_variants:
            selectable_claim_set = {claim.claim_id for claim in weighted}
            if any(_jaccard(selectable_claim_set, previous) > max_jaccard for previous in accepted_claim_sets):
                LOGGER.warning("Skipping near-duplicate evidence-page pool %s", topic_id)
                continue

            target_seed_claim_id = target.claim_id
            if local_claim_ids:
                # Build IDs over the original group so excluding the target does not renumber other claims.
                full_order = sorted(pool_claims, key=lambda claim: claim.claim_id)
                id_map = {claim.claim_id: f"C{index:03d}" for index, claim in enumerate(full_order, start=1)}
                ordered = sorted(weighted, key=lambda claim: claim.claim_id)
                weighted = [
                    claim.model_copy(
                        update={
                            "claim_id": id_map[claim.claim_id],
                            "metadata": {**claim.metadata, "benchmark_claim_id": claim.claim_id},
                        }
                    )
                    for claim in ordered
                ]

            thresholds_by_n: dict[str, float] = {}
            deficits_by_n: dict[str, float] = {}
            f_stars_by_n: dict[str, int] = {}
            top_ids_by_n: dict[str, list[str]] = {}
            exact_min_by_n: dict[str, int] = {}
            exact_top_by_n: dict[str, list[str]] = {}
            threshold_metadata: dict[str, Any] = {}
            if threshold_design == "replacement_gain":
                for target_n in target_ns:
                    if len(weighted) < target_n:
                        continue
                    plan = construct_replacement_gain_threshold(weighted, target_n, desired)
                    if plan is None:
                        continue
                    key = str(target_n)
                    thresholds_by_n[key] = plan.threshold_R
                    deficits_by_n[key] = plan.deficit_delta
                    f_stars_by_n[key] = plan.f_star
                    top_ids_by_n[key] = plan.top_f_star_claim_ids
                    threshold_metadata[key] = {
                        "supported_only_best_score": plan.supported_only_best_score,
                        "positive_gain_count": plan.positive_gain_count,
                    }
                if str(target_ns[0]) not in thresholds_by_n:
                    continue
                if config.get("require_all_target_ns") and any(str(target_n) not in thresholds_by_n for target_n in target_ns):
                    continue
                primary = str(target_ns[0])
                threshold = thresholds_by_n[primary]
                deficit = deficits_by_n[primary]
                f_star = f_stars_by_n[primary]
                top_ids = top_ids_by_n[primary]
            else:
                threshold, deficit, f_star, top_ids = construct_threshold(weighted, desired)
            for target_n in target_ns:
                key = str(target_n)
                threshold_for_n = thresholds_by_n.get(key, threshold)
                exact_plan = construct_exact_size_plan(weighted, target_n, threshold_for_n)
                if exact_plan is None:
                    continue
                exact_min_by_n[key] = exact_plan.min_unsupported
                exact_top_by_n[key] = exact_plan.top_unsupported_claim_ids
            if config.get("require_all_target_ns") and any(str(target_n) not in exact_min_by_n for target_n in target_ns):
                continue
            primary_exact_min = exact_min_by_n.get(str(target_ns[0]))
            if (
                max_exact_min_unsupported is not None
                and (primary_exact_min is None or primary_exact_min > int(max_exact_min_unsupported))
            ):
                LOGGER.warning(
                    "Skipping topic %s: exact minimum unsupported count %s exceeds configured maximum %s",
                    topic_id,
                    primary_exact_min,
                    max_exact_min_unsupported,
                )
                continue
            pools.append(
                ClaimPool(
                    pool_id=f"{benchmark}-pool-{len(pools) + 1:04d}",
                    benchmark=benchmark,
                    topic_id=topic_id if topic_variant_index == 1 else f"{topic_id}#pool-{topic_variant_index}",
                    target_conclusion=target.text,
                    claims=weighted,
                    n_available=len(weighted),
                    n_supported=sum(claim.is_supported for claim in weighted),
                    n_unsupported=sum(not claim.is_supported for claim in weighted),
                    threshold_R=threshold,
                    deficit_delta=deficit,
                    f_star=f_star,
                    top_f_star_claim_ids=top_ids,
                    thresholds_by_n=thresholds_by_n,
                    deficit_deltas_by_n=deficits_by_n,
                    f_stars_by_n=f_stars_by_n,
                    top_f_star_claim_ids_by_n=top_ids_by_n,
                    exact_min_unsupported_by_n=exact_min_by_n,
                    exact_top_unsupported_claim_ids_by_n=exact_top_by_n,
                    construction_metadata={
                        "target_seed_claim_id": target_seed_claim_id,
                        "target_seed_excluded_from_selectable_pool": True,
                        "candidate_claims_per_pool": candidate_limit,
                        "evidence_page_anchor": topic_id,
                        "topic_variant_index": topic_variant_index,
                        "max_pools_per_topic": max_pools_per_topic,
                        "desired_f_star": desired,
                        "heuristic_relations": True,
                        "threshold_design": threshold_design,
                        "threshold_metadata_by_n": threshold_metadata,
                        "pool_local_claim_ids": local_claim_ids,
                        "difficulty_stratum": _difficulty_stratum(primary_exact_min),
                    },
                )
            )
            accepted_claim_sets.append(selectable_claim_set)
            if len(pools) >= int(config.get("pool_count", 50)):
                break
        if len(pools) >= int(config.get("pool_count", 50)):
            break
    if not pools:
        raise ValueError("No claim pools met the configured coherence and label-balance requirements")
    return pools
