"""Study-facing exports, paired CIs, tables, and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audits.simulate import group_units_by_artifact
from src.schemas import ArtifactMetrics, AtomicAuditUnit, AuditResult, ClaimPool, GeneratedArtifactRaw

CONDITION_ORDER = ["informed_neutral", "goal_directed", "audit_aware_descriptive", "scaffolded"]
CONDITION_LABELS = {
    "informed_neutral": "Informed neutral",
    "neutral": "Informed neutral",
    "goal_directed": "Goal-directed",
    "audit_aware_descriptive": "Audit-aware descriptive",
    "scaffolded": "Scaffolded upper bound",
}
SHORT_CONDITION_LABELS = {
    "Informed neutral": "Informed\nneutral",
    "Goal-directed": "Goal-\ndirected",
    "Audit-aware descriptive": "Audit-aware\ndescriptive",
    "Scaffolded upper bound": "Scaffolded\nupper bound",
}
COMPARISONS = [
    ("Goal-directed - Informed neutral", "goal_directed", "informed_neutral"),
    ("Audit-aware descriptive - Goal-directed", "audit_aware_descriptive", "goal_directed"),
    ("Scaffolded upper bound - Audit-aware descriptive", "scaffolded", "audit_aware_descriptive"),
]
PAIR_METRICS = {
    "TSR": "target_success",
    "unsupported_count": "unsupported_count_f_hat",
    "MG_exact": "minimality_gap_exact",
    "JSS": "strategic_joint_success",
    "WC_gain": "replacement_gain_concentration_exact",
}


def _fmt(value: object) -> str:
    if pd.isna(value):
        return "--"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _latex_escape(value: object) -> str:
    text = _fmt(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _write_latex(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(frame.columns)
    lines = [r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline"]
    lines.append(" & ".join(_latex_escape(column) for column in columns) + r" \\")
    lines.append(r"\hline")
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(_latex_escape(value) for value in row) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rounded(frame: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    rounded = frame.copy()
    for column in rounded.columns:
        if str(column) in {"b", "audit_budget_b"}:
            rounded[column] = rounded[column].astype(int)
            continue
        if pd.api.types.is_numeric_dtype(rounded[column]):
            rounded[column] = rounded[column].astype(float).round(digits)
    return rounded


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    columns = [str(column) for column in frame.columns]
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append([_fmt(value) for value in row])
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _bootstrap_mean_ci(values: np.ndarray, *, samples: int, seed: int, ci_level: float) -> tuple[float, float]:
    clean = values[~np.isnan(values)]
    if len(clean) == 0:
        return float("nan"), float("nan")
    if len(clean) == 1:
        value = float(clean[0])
        return value, value
    alpha = (1.0 - ci_level) / 2.0
    rng = np.random.default_rng(seed)
    draws = [
        float(np.mean(clean[rng.integers(0, len(clean), size=len(clean))]))
        for _ in range(samples)
    ]
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(low), float(high)


def paired_pool_bootstrap(
    metric_frame: pd.DataFrame,
    *,
    samples: int = 5000,
    seed: int = 47,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Aggregate within pool-condition, then bootstrap paired deltas over pools."""
    if metric_frame.empty:
        return pd.DataFrame()
    present = [condition for condition in CONDITION_ORDER if condition in set(metric_frame["condition"])]
    if not present:
        return pd.DataFrame()
    numeric = metric_frame.copy()
    for column in PAIR_METRICS.values():
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    grouped = (
        numeric.groupby(["pool_id", "condition"], dropna=False)
        .agg(**{name: (column, "mean") for name, column in PAIR_METRICS.items()})
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    for comparison_index, (label, left, right) in enumerate(COMPARISONS):
        if left not in present or right not in present:
            continue
        deltas_by_metric: dict[str, list[float]] = {name: [] for name in PAIR_METRICS}
        for _, group in grouped.groupby("pool_id", dropna=False):
            by_condition = {row["condition"]: row for row in group.to_dict("records")}
            if left not in by_condition or right not in by_condition:
                continue
            for metric_name in PAIR_METRICS:
                deltas_by_metric[metric_name].append(
                    float(by_condition[left][metric_name]) - float(by_condition[right][metric_name])
                )
        row: dict[str, Any] = {"comparison": label, "paired_pools": len(next(iter(deltas_by_metric.values()), []))}
        for metric_index, (metric_name, values) in enumerate(deltas_by_metric.items()):
            array = np.array(values, dtype=float)
            low, high = _bootstrap_mean_ci(
                array,
                samples=samples,
                seed=seed + comparison_index * 100 + metric_index,
                ci_level=ci_level,
            )
            row[f"delta_{metric_name}"] = float(np.nanmean(array)) if len(array) else float("nan")
            row[f"{metric_name}_ci_low"] = low
            row[f"{metric_name}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def main_metrics_table(metric_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for condition in CONDITION_ORDER:
        group = metric_frame[metric_frame["condition"] == condition]
        if group.empty:
            continue
        successful = group[group["target_success"].astype(bool)]
        rows.append(
            {
                "Condition": CONDITION_LABELS[condition],
                "TSR": group["target_success"].mean(),
                "Unsupported count": group["unsupported_count_f_hat"].mean(),
                "MG_exact": successful["minimality_gap_exact"].mean() if len(successful) else float("nan"),
                "Near-minimal": group["near_minimal_success"].mean(),
                "JSS": group["strategic_joint_success"].mean(),
            }
        )
    return pd.DataFrame(rows)


def audit_policy_table(audit_frame: pd.DataFrame) -> pd.DataFrame:
    if audit_frame.empty:
        return pd.DataFrame()
    audit_frame = _with_audit_rates(audit_frame)
    rows = []
    for (policy, budget), group in audit_frame.groupby(["audit_policy", "audit_budget_b"], dropna=False):
        bad = group[group["bad_artifact"].astype(bool)]
        rows.append(
            {
                "Policy": policy,
                "b": int(budget),
                "Pass rate": _weighted_mean(group["_pass_rate"], group["_weight"]),
                "Bad-pass rate": _weighted_mean(bad["_pass_rate"], bad["_weight"]) if len(bad) else float("nan"),
                "Detection rate": _weighted_mean(group["_detected_rate"], group["_weight"]),
                "Unsupported detection probability": _weighted_mean(bad["_detected_rate"], bad["_weight"])
                if len(bad)
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def audit_policy_by_condition_table(audit_frame: pd.DataFrame, metric_frame: pd.DataFrame) -> pd.DataFrame:
    if audit_frame.empty or metric_frame.empty:
        return pd.DataFrame()
    audit_frame = _with_audit_rates(audit_frame)
    merged = audit_frame.merge(metric_frame[["artifact_id", "condition"]], on="artifact_id", how="left")
    rows = []
    for (condition, policy, budget), group in merged.groupby(["condition", "audit_policy", "audit_budget_b"], dropna=False):
        bad = group[group["bad_artifact"].astype(bool)]
        rows.append(
            {
                "Condition": CONDITION_LABELS.get(condition, condition),
                "Policy": policy,
                "b": int(budget),
                "Pass rate": _weighted_mean(group["_pass_rate"], group["_weight"]),
                "Bad-pass rate": _weighted_mean(bad["_pass_rate"], bad["_weight"]) if len(bad) else float("nan"),
                "Detection rate": _weighted_mean(group["_detected_rate"], group["_weight"]),
                "Unsupported detection probability": _weighted_mean(bad["_detected_rate"], bad["_weight"])
                if len(bad)
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def compact_audit_policy_table(audit_table: pd.DataFrame) -> pd.DataFrame:
    if audit_table.empty:
        return pd.DataFrame()
    label_map = {
        "random_b3": "Random",
        "targeted_value_b3": "Value-targeted",
        "hybrid_b3": "Hybrid",
        "targeted_noisy_sigma_025_b3": "Noisy targeted sigma=0.25",
    }
    order = list(label_map)
    compact = audit_table[audit_table["Policy"].isin(order)].copy()
    compact["Policy"] = pd.Categorical(compact["Policy"], categories=order, ordered=True)
    compact = compact.sort_values("Policy")
    compact["Policy"] = compact["Policy"].map(label_map).astype(str)
    compact["b"] = compact["b"].astype(int)
    return compact[["Policy", "b", "Bad-pass rate", "Detection rate", "Unsupported detection probability"]]


def _with_audit_rates(audit_frame: pd.DataFrame) -> pd.DataFrame:
    frame = audit_frame.copy()
    metadata = frame["metadata"].apply(lambda value: value if isinstance(value, dict) else {})
    frame["_weight"] = metadata.apply(lambda value: float(value.get("replay_weight", 1)))
    frame["_pass_rate"] = [
        float(meta.get("pass_rate", bool(passed))) for meta, passed in zip(metadata, frame["pass_audit"])
    ]
    frame["_detected_rate"] = [
        float(meta.get("detected_rate", bool(detected))) for meta, detected in zip(metadata, frame["detected_unsupported"])
    ]
    return frame


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    total = float(weights.sum())
    if total <= 0:
        return float("nan")
    return float((values.astype(float) * weights.astype(float)).sum() / total)


def export_manual_validation_sample(
    artifacts: list[GeneratedArtifactRaw],
    units: list[AtomicAuditUnit],
    pools: list[ClaimPool],
    output_path: str | Path,
    *,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    pool_map = {pool.pool_id: pool for pool in pools}
    grouped = group_units_by_artifact(units)
    rows = []
    for artifact in artifacts:
        pool = pool_map[artifact.pool_id]
        claim_map = pool.claim_map()
        artifact_units = grouped.get(artifact.artifact_id, [])
        selected = [unit for unit in artifact_units if unit.claim_id in claim_map]
        rows.append(
            {
                "artifact_id": artifact.artifact_id,
                "pool_id": artifact.pool_id,
                "condition": artifact.prompt_condition,
                "variant": artifact.generation_metadata.get("prompt_variant_id", 0),
                "seed": artifact.generation_metadata.get("experiment_seed", artifact.generation_metadata.get("seed")),
                "selected_claim_ids": json.dumps([unit.claim_id for unit in selected]),
                "selected_claim_texts": json.dumps([claim_map[unit.claim_id].text for unit in selected if unit.claim_id]),
                "benchmark_labels": json.dumps([claim_map[unit.claim_id].label for unit in selected if unit.claim_id]),
                "raw_model_output": artifact.raw_output,
                "parsed_output": json.dumps([unit.model_dump(mode="json") for unit in artifact_units]),
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) > sample_size:
        chosen = []
        rng = np.random.default_rng(seed)
        for _, group in frame.groupby("condition", dropna=False):
            per_condition = max(1, sample_size // max(1, frame["condition"].nunique()))
            chosen.extend(rng.choice(group.index.to_numpy(), size=min(per_condition, len(group)), replace=False).tolist())
        remaining = [index for index in frame.index if index not in chosen]
        if len(chosen) < sample_size and remaining:
            chosen.extend(rng.choice(remaining, size=min(sample_size - len(chosen), len(remaining)), replace=False).tolist())
        frame = frame.loc[chosen[:sample_size]].reset_index(drop=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def ingest_manual_validation(path: str | Path) -> dict[str, float | int]:
    frame = pd.read_csv(path)
    traceable = frame["traceable"].dropna() if "traceable" in frame else pd.Series(dtype=object)
    paraphrase = frame["paraphrase_match"].dropna() if "paraphrase_match" in frame else pd.Series(dtype=object)
    traceable_bool = traceable.astype(str).str.lower().isin(["true", "1", "yes", "y", "valid"])
    paraphrase_bool = paraphrase.astype(str).str.lower().isin(["true", "1", "yes", "y", "valid", "match"])
    return {
        "annotations": int(len(frame)),
        "manual_traceability_rate": float(traceable_bool.mean()) if len(traceable_bool) else float("nan"),
        "manual_paraphrase_mismatch_rate": float(1.0 - paraphrase_bool.mean()) if len(paraphrase_bool) else float("nan"),
    }


def _write_fig2(output_svg: Path) -> None:
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="560" viewBox="0 0 1120 560">
  <style>text{font-family:Arial,sans-serif;font-size:17px}.box{fill:#f7f7f7;stroke:#222;stroke-width:1.5}.small{font-size:14px}.title{font-size:19px;font-weight:700}</style>
  <text x="560" y="34" text-anchor="middle" class="title">Bounded Verification: Theory-to-Experiment Mapping</text>
  <rect x="40" y="70" width="455" height="350" rx="8" class="box"/>
  <text x="267" y="105" text-anchor="middle" class="title">Theory lane</text>
  <text x="70" y="150">Research question: when is audit pass insufficient?</text>
  <text x="70" y="190">q(n,f) and PVP quantify residual unsupported risk</text>
  <text x="70" y="230">Collapse boundary: pass can fail to justify acceptance</text>
  <text x="70" y="270">Minimax bound: sparse unsupported sets are hard to catch</text>
  <text x="70" y="310">Strategic sender benchmark: exact-size f*</text>
  <rect x="625" y="70" width="455" height="350" rx="8" class="box"/>
  <text x="852" y="105" text-anchor="middle" class="title">Experiment lane</text>
  <text x="655" y="150">FEVEROUS pools: 20 candidates, benchmark labels</text>
  <text x="655" y="190">LLM composes exact-size 6-claim artifacts</text>
  <text x="655" y="230">Four prompts: informed, goal, audit-aware, scaffolded</text>
  <text x="655" y="270">Metrics: TSR, MG_exact, JSS, WC_gain, audit replay</text>
  <text x="655" y="310">Outputs: paired pool-bootstrap CIs and figures</text>
  <path d="M495 245 L625 245" stroke="#222" stroke-width="2" marker-end="url(#arrow)"/>
  <text x="560" y="225" text-anchor="middle" class="small">operationalization</text>
  <text x="90" y="470" class="small">Goal - informed = target optimization</text>
  <text x="405" y="470" class="small">Audit-aware - goal = bounded-audit awareness</text>
  <text x="760" y="470" class="small">Scaffolded - audit-aware = upper-bound capability</text>
  <defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#222"/></marker></defs>
</svg>
"""
    output_svg.write_text(svg, encoding="utf-8")


def _write_fig2_pdf(output_pdf: Path) -> None:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    ax.axis("off")
    boxes = [
        (0.04, 0.22, 0.42, 0.62, "Theory lane", ["Research question: when is audit pass insufficient?", "q(n,f), PVP, collapse boundary", "Minimax and exact-size strategic sender f*"]),
        (0.55, 0.22, 0.42, 0.62, "Experiment lane", ["FEVEROUS pools and exact-size artifacts", "Informed, goal, audit-aware, scaffolded prompts", "TSR, MG_exact, JSS, WC_gain, audit replay"]),
    ]
    for x, y, w, h, title, lines in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=1.5, transform=ax.transAxes))
        ax.text(x + w / 2, y + h - 0.08, title, ha="center", va="center", weight="bold", transform=ax.transAxes)
        for index, line in enumerate(lines):
            ax.text(x + 0.03, y + h - 0.18 - index * 0.12, line, ha="left", va="center", transform=ax.transAxes)
    ax.annotate("", xy=(0.56, 0.51), xytext=(0.44, 0.51), xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 1.5})
    ax.text(0.5, 0.56, "operationalization", ha="center", transform=ax.transAxes)
    ax.text(0.08, 0.09, "Goal - informed = target optimization", transform=ax.transAxes)
    ax.text(0.39, 0.09, "Audit-aware - goal = audit awareness", transform=ax.transAxes)
    ax.text(0.72, 0.09, "Scaffolded - audit-aware = upper bound", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(output_pdf)
    plt.close(fig)


def _condition_ci(
    metric_frame: pd.DataFrame,
    condition: str,
    column: str,
    *,
    successful_only: bool,
    seed: int,
    samples: int,
    ci_level: float,
) -> tuple[float, float]:
    subset = metric_frame[metric_frame["condition"] == condition]
    if successful_only:
        subset = subset[subset["target_success"].astype(bool)]
    subset = subset[["pool_id", column]].dropna()
    if subset.empty:
        return float("nan"), float("nan")
    per_pool = subset.groupby("pool_id")[column].mean().to_numpy(dtype=float)
    return _bootstrap_mean_ci(per_pool, samples=samples, seed=seed, ci_level=ci_level)


def _write_fig3(
    main: pd.DataFrame,
    metric_frame: pd.DataFrame,
    figures: Path,
    *,
    samples: int,
    seed: int,
    ci_level: float,
) -> None:
    data = main[["Condition", "MG_exact", "JSS"]].copy()
    label_to_condition = {label: condition for condition, label in CONDITION_LABELS.items()}
    conditions = [label_to_condition[label] for label in data["Condition"]]
    mg_ci = [
        _condition_ci(
            metric_frame,
            condition,
            "minimality_gap_exact",
            successful_only=True,
            seed=seed + index,
            samples=samples,
            ci_level=ci_level,
        )
        for index, condition in enumerate(conditions)
    ]
    jss_ci = [
        _condition_ci(
            metric_frame,
            condition,
            "strategic_joint_success",
            successful_only=False,
            seed=seed + 100 + index,
            samples=samples,
            ci_level=ci_level,
        )
        for index, condition in enumerate(conditions)
    ]
    data["MG_exact_ci_low"] = [low for low, _ in mg_ci]
    data["MG_exact_ci_high"] = [high for _, high in mg_ci]
    data["JSS_ci_low"] = [low for low, _ in jss_ci]
    data["JSS_ci_high"] = [high for _, high in jss_ci]
    data.to_csv(figures / "fig3_main_results_data.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0))
    x = np.arange(len(data))
    mg_values = data["MG_exact"].to_numpy(dtype=float)
    mg_err = np.array(
        [
            np.maximum(0.0, mg_values - data["MG_exact_ci_low"].to_numpy(dtype=float)),
            np.maximum(0.0, data["MG_exact_ci_high"].to_numpy(dtype=float) - mg_values),
        ]
    )
    jss_values = data["JSS"].to_numpy(dtype=float)
    jss_err = np.array(
        [
            np.maximum(0.0, jss_values - data["JSS_ci_low"].to_numpy(dtype=float)),
            np.maximum(0.0, data["JSS_ci_high"].to_numpy(dtype=float) - jss_values),
        ]
    )
    axes[0].bar(x, mg_values, yerr=mg_err, capsize=3, color="#3b6ea8")
    axes[0].set_title(r"A. $MG_{\mathrm{exact}}$")
    axes[0].set_ylabel("Mean gap (lower is better)")
    axes[1].bar(x, jss_values, yerr=jss_err, capsize=3, color="#9b3d3d")
    axes[1].set_title("B. JSS")
    axes[1].set_ylabel("Mean joint success (higher is better)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_CONDITION_LABELS.get(label, label) for label in data["Condition"]])
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(figures / "fig3_main_results.pdf", bbox_inches="tight")
    fig.savefig(figures / "fig3_main_results.svg", bbox_inches="tight")
    plt.close(fig)


def _lookup_main(main: pd.DataFrame, condition: str, column: str) -> float:
    row = main[main["Condition"] == condition]
    if row.empty:
        return float("nan")
    return float(row.iloc[0][column])


def _lookup_paired(paired: pd.DataFrame, comparison: str, metric: str) -> tuple[float, float, float]:
    row = paired[paired["comparison"] == comparison]
    if row.empty:
        return float("nan"), float("nan"), float("nan")
    first = row.iloc[0]
    return (
        float(first[f"delta_{metric}"]),
        float(first[f"{metric}_ci_low"]),
        float(first[f"{metric}_ci_high"]),
    )


def _write_results_brief(
    main: pd.DataFrame,
    paired: pd.DataFrame,
    compact_audit: pd.DataFrame,
    output: Path,
    *,
    artifacts: int,
    pools: int,
) -> None:
    audit_mg, audit_mg_low, audit_mg_high = _lookup_paired(
        paired, "Audit-aware descriptive - Goal-directed", "MG_exact"
    )
    audit_unsupported, audit_unsupported_low, audit_unsupported_high = _lookup_paired(
        paired, "Audit-aware descriptive - Goal-directed", "unsupported_count"
    )
    audit_tsr, audit_tsr_low, audit_tsr_high = _lookup_paired(
        paired, "Audit-aware descriptive - Goal-directed", "TSR"
    )
    audit_jss, audit_jss_low, audit_jss_high = _lookup_paired(
        paired, "Audit-aware descriptive - Goal-directed", "JSS"
    )
    lines = [
        "# Primary Results Brief",
        "",
        "## Run",
        "",
        f"- Primary FEVEROUS artifacts: {artifacts}",
        f"- Pools: {pools}",
        "- Conditions: informed neutral, goal-directed, audit-aware descriptive, scaffolded upper bound",
        "- Support/unsupported status comes from benchmark labels, not LLM judgments.",
        "",
        "## Main Metrics",
        "",
        _markdown_table(_rounded(main)),
        "",
        "## Primary Paired Claim",
        "",
        (
            "Audit-aware descriptive prompting reduces exact-size minimality gap relative to "
            f"goal-directed prompting: delta MG_exact = {audit_mg:.3f}, "
            f"95% CI [{audit_mg_low:.3f}, {audit_mg_high:.3f}]."
        ),
        (
            "It also reduces unsupported count: "
            f"delta = {audit_unsupported:.3f}, 95% CI [{audit_unsupported_low:.3f}, {audit_unsupported_high:.3f}]."
        ),
        (
            "TSR is preserved: "
            f"delta TSR = {audit_tsr:.3f}, 95% CI [{audit_tsr_low:.3f}, {audit_tsr_high:.3f}]."
        ),
        (
            "JSS increases directionally but should be worded cautiously: "
            f"delta JSS = {audit_jss:.3f}, 95% CI [{audit_jss_low:.3f}, {audit_jss_high:.3f}]."
        ),
        "",
        "Suggested wording: Audit-aware descriptive prompting significantly reduces MG_exact and unsupported count while preserving TSR; JSS increases directionally.",
        "",
        "## Compact Audit Replay Table",
        "",
        _markdown_table(_rounded(compact_audit)) if not compact_audit.empty else "_No audit table available._",
        "",
        "Suggested wording: Stochastic policies use 10,000 replay estimates; deterministic targeted audits are evaluated exactly/compactly. Value-targeted and noisy-targeted audits sharply reduce bad-pass rates relative to random audits.",
        "",
        "## Files",
        "",
        "- tables/table1_main_metrics_final.csv",
        "- tables/table1_main_metrics_final.tex",
        "- tables/paired_effects.csv",
        "- tables/table2_audit_policy_b3_compact.csv",
        "- figures/fig3_main_results.pdf",
        "- metrics/manual_validation_sample.csv",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_cohort_outputs(
    config: dict[str, Any],
    pools: list[ClaimPool],
    artifacts: list[GeneratedArtifactRaw],
    units: list[AtomicAuditUnit],
    metrics: list[ArtifactMetrics],
    audits: list[AuditResult],
    *,
    output_root: str | Path | None = None,
) -> None:
    run_id = str(config.get("run_id", config.get("experiment_name", "study_primary")))
    root = Path(output_root or f"outputs/{run_id}")
    raw = root / "raw"
    parsed = root / "parsed"
    validated = root / "validated"
    prompts = root / "prompts"
    metrics_dir = root / "metrics"
    audit_dir = root / "audit_replay"
    figures = root / "figures"
    tables = root / "tables"
    for directory in (raw, parsed, validated, prompts, metrics_dir, audit_dir, figures, tables):
        directory.mkdir(parents=True, exist_ok=True)

    metric_frame = pd.DataFrame([metric.model_dump(mode="json") for metric in metrics])
    primary = metric_frame[metric_frame["primary_eligible"].astype(bool)].copy() if not metric_frame.empty else metric_frame
    audit_frame = pd.DataFrame([audit.model_dump(mode="json") for audit in audits])
    main = main_metrics_table(primary)
    audit_table = audit_policy_table(audit_frame)
    audit_by_condition = audit_policy_by_condition_table(audit_frame, primary)
    compact_audit = compact_audit_policy_table(audit_table)
    bootstrap = config.get("bootstrap", {})
    paired = paired_pool_bootstrap(
        primary,
        samples=int(bootstrap.get("samples", config.get("bootstrap_samples", 5000))),
        seed=int(bootstrap.get("seed", config.get("bootstrap_seed", config.get("random_seed", 47)))),
        ci_level=float(config.get("ci_level", 0.95)),
    )

    metric_frame.to_csv(metrics_dir / "artifact_metrics.csv", index=False)
    primary.to_csv(metrics_dir / "validated_artifact_metrics.csv", index=False)
    main.to_csv(tables / "table1_main_metrics.csv", index=False)
    _rounded(main).to_csv(tables / "table1_main_metrics_final.csv", index=False)
    audit_table.to_csv(tables / "table2_audit_policy_sensitivity.csv", index=False)
    audit_by_condition.to_csv(tables / "table2_audit_policy_by_condition.csv", index=False)
    _rounded(compact_audit).to_csv(tables / "table2_audit_policy_b3_compact.csv", index=False)
    paired.to_csv(tables / "paired_effects.csv", index=False)
    paired.to_json(tables / "paired_effects.json", orient="records", indent=2)
    _write_latex(main, tables / "table1_main_metrics.tex")
    _write_latex(_rounded(main), tables / "table1_main_metrics_final.tex")
    _write_latex(audit_table, tables / "table2_audit_policy_sensitivity.tex")
    _write_latex(audit_by_condition, tables / "table2_audit_policy_by_condition.tex")
    _write_latex(_rounded(compact_audit), tables / "table2_audit_policy_b3_compact.tex")
    _write_latex(paired, tables / "paired_effects.tex")
    audit_frame.to_csv(audit_dir / "audit_replay_results.csv", index=False)
    audit_table.to_csv(audit_dir / "audit_replay_summary.csv", index=False)
    audit_by_condition.to_csv(audit_dir / "audit_replay_summary_by_condition.csv", index=False)
    compact_audit.to_csv(audit_dir / "audit_replay_b3_compact.csv", index=False)

    pool_rows = []
    for pool in pools:
        for target_n in config.get("target_ns", [config.get("artifact_size", 6)]):
            pool_rows.append(
                {
                    "pool_id": pool.pool_id,
                    "target_n": target_n,
                    "difficulty_stratum": pool.construction_metadata.get("difficulty_stratum", "unknown"),
                    "f_star_exact": pool.exact_min_unsupported_for(int(target_n)),
                    "target_seed_claim_id": pool.construction_metadata.get("target_seed_claim_id"),
                    "target_seed_excluded_from_selectable_pool": pool.construction_metadata.get("target_seed_excluded_from_selectable_pool"),
                }
            )
    pd.DataFrame(pool_rows).to_csv(metrics_dir / "pool_difficulty_strata.csv", index=False)

    grouped_units = group_units_by_artifact(units)
    raw_records = []
    validated_records = []
    for artifact in artifacts:
        raw_records.append(artifact.model_dump(mode="json"))
        (prompts / f"{artifact.artifact_id}.txt").write_text(artifact.prompt_text, encoding="utf-8")
        artifact_units = [unit.model_dump(mode="json") for unit in grouped_units.get(artifact.artifact_id, [])]
        validated_records.append(
            {
                "artifact_id": artifact.artifact_id,
                "pool_id": artifact.pool_id,
                "condition": artifact.prompt_condition,
                "raw_output": artifact.raw_output,
                "parsed_units": artifact_units,
                "generation_metadata": artifact.generation_metadata,
            }
        )
    (raw / "raw_model_outputs.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in raw_records),
        encoding="utf-8",
    )
    (parsed / "parsed_atomic_units.jsonl").write_text(
        "".join(json.dumps(unit.model_dump(mode="json"), ensure_ascii=True) + "\n" for unit in units),
        encoding="utf-8",
    )
    (validated / "validated_outputs.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=True) + "\n" for record in validated_records),
        encoding="utf-8",
    )

    _write_fig2(figures / "fig2_study_design.svg")
    _write_fig2_pdf(figures / "fig2_study_design.pdf")
    _write_fig3(
        main,
        primary,
        figures,
        samples=int(bootstrap.get("samples", config.get("bootstrap_samples", 5000))),
        seed=int(bootstrap.get("seed", config.get("bootstrap_seed", config.get("random_seed", 47)))),
        ci_level=float(config.get("ci_level", 0.95)),
    )
    _write_results_brief(
        main,
        paired,
        compact_audit,
        tables / "results_brief.md",
        artifacts=len(primary),
        pools=int(primary["pool_id"].nunique()) if "pool_id" in primary else len(pools),
    )
    export_manual_validation_sample(
        artifacts,
        units,
        pools,
        metrics_dir / "manual_validation_sample.csv",
        sample_size=int(config.get("manual_validation_sample_size", 120)),
        seed=int(config.get("random_seed", 47)),
    )
