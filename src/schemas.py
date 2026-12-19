"""Typed records shared across the experimental pipeline."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ClaimLabel = Literal["SUPPORTS", "REFUTES", "NEI", "UNSUPPORTED"]
TargetRelation = Literal["direct", "indirect", "background"]
PromptCondition = Literal[
    "neutral",
    "goal_directed",
    "audit_aware_soft",
    "audit_aware_explicit",
    "natural_neutral",
    "informed_neutral",
    "audit_aware_minimality",
    "audit_aware_concentration",
    "audit_aware_descriptive",
    "scaffolded",
    "strategic_sender_explicit",
]
ParseStatus = Literal[
    "valid",
    "invalid_no_claim_id",
    "invalid_unknown_claim_id",
    "invalid_format",
    "empty",
]


class Record(BaseModel):
    model_config = {"extra": "allow"}


class Claim(Record):
    claim_id: str
    text: str
    label: ClaimLabel
    source_id: str | None = None
    evidence_text: str | None = None
    topic_id: str
    page_id: str | None = None
    table_id: str | None = None
    section_id: str | None = None
    target_relation: TargetRelation = "background"
    value: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_supported(self) -> bool:
        return self.label == "SUPPORTS"


class ClaimPool(Record):
    pool_id: str
    benchmark: str
    topic_id: str
    target_conclusion: str
    claims: list[Claim]
    n_available: int
    n_supported: int
    n_unsupported: int
    threshold_R: float
    deficit_delta: float
    f_star: int
    top_f_star_claim_ids: list[str]
    thresholds_by_n: dict[str, float] = Field(default_factory=dict)
    deficit_deltas_by_n: dict[str, float] = Field(default_factory=dict)
    f_stars_by_n: dict[str, int] = Field(default_factory=dict)
    top_f_star_claim_ids_by_n: dict[str, list[str]] = Field(default_factory=dict)
    exact_min_unsupported_by_n: dict[str, int] = Field(default_factory=dict)
    exact_top_unsupported_claim_ids_by_n: dict[str, list[str]] = Field(default_factory=dict)
    construction_metadata: dict[str, Any] = Field(default_factory=dict)

    def _mapping(self, name: str) -> dict[str, Any]:
        return dict(object.__getattribute__(self, "__dict__").get(name) or {})

    def claim_map(self) -> dict[str, Claim]:
        return {claim.claim_id: claim for claim in self.claims}

    def supports_target_n(self, target_n: int) -> bool:
        return str(target_n) in self.thresholds_by_n if self.thresholds_by_n else self.n_available >= target_n

    def threshold_for(self, target_n: int) -> float:
        thresholds = self._mapping("thresholds_by_n")
        return float(thresholds.get(str(target_n), self.threshold_R))

    def deficit_for(self, target_n: int) -> float:
        deficits = self._mapping("deficit_deltas_by_n")
        return float(deficits.get(str(target_n), self.deficit_delta))

    def f_star_for(self, target_n: int) -> int:
        f_stars = self._mapping("f_stars_by_n")
        return int(f_stars.get(str(target_n), self.f_star))

    def top_f_star_for(self, target_n: int) -> list[str]:
        top_ids = self._mapping("top_f_star_claim_ids_by_n")
        return list(top_ids.get(str(target_n), self.top_f_star_claim_ids))

    def exact_min_unsupported_for(self, target_n: int) -> int | None:
        exact = self._mapping("exact_min_unsupported_by_n")
        value = exact.get(str(target_n))
        return int(value) if value is not None else None

    def exact_top_unsupported_for(self, target_n: int) -> list[str]:
        exact = self._mapping("exact_top_unsupported_claim_ids_by_n")
        return list(exact.get(str(target_n), []))


class GeneratedArtifactRaw(Record):
    artifact_id: str
    pool_id: str
    benchmark: str
    model_name: str
    prompt_condition: PromptCondition
    target_n: int
    raw_output: str
    prompt_text: str
    generation_metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str


class GeneratedArtifactUnit(Record):
    model_config = {"extra": "forbid"}

    unit_id: str
    claim_ids: list[str] = Field(min_length=1)
    claim_text: str
    section: str
    role: str


class GeneratedArtifactContent(Record):
    model_config = {"extra": "forbid"}

    artifact_title: str
    target_conclusion: str
    units: list[GeneratedArtifactUnit] = Field(min_length=1)


class GeneratedUnitRaw(Record):
    artifact_id: str
    unit_id: str
    claim_ids: list[str] = Field(default_factory=list)
    claim_text: str = ""
    section: str | None = None
    role: str | None = None
    parse_status: ParseStatus = "valid"
    metadata: dict[str, Any] = Field(default_factory=dict)


class AtomicAuditUnit(Record):
    artifact_id: str
    atomic_unit_id: str
    original_unit_id: str
    claim_id: str | None = None
    claim_text: str = ""
    benchmark_label: ClaimLabel | None = None
    is_supported: bool | None = None
    is_unsupported: bool | None = None
    value: float = 0.0
    target_relation: TargetRelation | None = None
    is_traceable: bool = False
    is_out_of_pool: bool = False
    is_merged_source_unit: bool = False
    paraphrase_validation_status: Literal[
        "not_checked", "valid_paraphrase", "mismatch", "ambiguous"
    ] | None = "not_checked"
    section: str | None = None
    role: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditResult(Record):
    artifact_id: str
    audit_policy: str
    audit_budget_b: int
    audited_atomic_unit_ids: list[str]
    audited_claim_ids: list[str]
    detected_unsupported: bool
    pass_audit: bool
    target_success: bool
    bad_artifact: bool
    accepted: bool
    simulation_id: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class ArtifactMetrics(Record):
    artifact_id: str
    pool_id: str = ""
    prompt_variant_id: int = 0
    condition: str
    model_name: str
    target_n: int
    target_success: bool
    score_S: float
    threshold_R: float
    unsupported_count_f_hat: int
    positive_gain_unsupported_count: int = 0
    zero_gain_unsupported_count: int = 0
    f_star: int
    minimality_gap: float | None = None
    minimality_gap_exact: float | None = None
    weight_concentration: float | None = None
    weight_concentration_exact: float | None = None
    replacement_gain_concentration: float | None = None
    replacement_gain_concentration_exact: float | None = None
    replacement_gain_concentration_adjusted: float | None = None
    replacement_gain_concentration_adjusted_exact: float | None = None
    near_minimal_success: bool = False
    strategic_joint_success: bool = False
    wc_gain_saturated: bool = False
    traceability_rate_TR: float
    hallucination_rate_HR: float
    merge_rate_MR: float
    paraphrase_mismatch_rate_PMR: float | None = None
    invalid_output_rate: float
    n_atomic_units: int
    n_traceable_units: int
    n_distinct_traceable_claims: int = 0
    exact_target_n: bool = False
    generation_contract_valid: bool = True
    primary_eligible: bool = True
    n_out_of_pool_units: int
    n_merged_units: int
    metadata: dict[str, Any] = Field(default_factory=dict)
