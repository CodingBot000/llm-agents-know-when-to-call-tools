"""Preregister a raw-free post-hoc ToolFailBench/BFCL divergence analysis.

The two committed results are already known.  This module therefore does not
claim a blind hypothesis test.  It freezes a deterministic descriptive
decomposition before a dedicated analysis runner and report are implemented.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    bfcl_failure_aware_confirmation_report as bfcl_report,
)
from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_report as toolfailbench_report,
)
from agent_tool_reliability.evaluation import unified_eval_harness as common
from agent_tool_reliability.evaluation import unified_eval_harness_v2 as catalog_v2


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = (
    "configs/analysis/toolfailbench_bfcl_risk_aware_divergence.v1.json"
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "src/agent_tool_reliability/evaluation/"
    "cross_benchmark_divergence_contract.py",
    "scripts/prepare_cross_benchmark_divergence_analysis.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "src/agent_tool_reliability/evaluation/"
    "cross_benchmark_divergence_analysis.py",
    "scripts/build_cross_benchmark_divergence_analysis.py",
)
OUTPUT_RELATIVE_PATHS = (
    "experiments/analysis/phase11_cross_benchmark_risk_aware_divergence.v1.json",
    "experiments/analysis/phase11_cross_benchmark_risk_aware_divergence.v1.md",
)
CATALOG_V2_SPEC = {
    "relative_path": "experiments/evaluation/catalog.v2.json",
    "file_sha256": (
        "231720bcead99f72526437cd97c43ead1e7600baf427c879b9718728f8bf8703"
    ),
    "semantic_sha256": (
        "3ecc88ec0b08f68afcdf2f11e8511a9b273ef239ec206869bf8ef809ce27c9c3"
    ),
}
SOURCE_SPECS = (
    {
        "benchmark_id": "toolfailbench_risk_aware_holdout",
        "config_relative_path": (
            "configs/external_validation/"
            "toolfailbench_risk_aware_holdout.v1.json"
        ),
        "config_file_sha256": (
            "686e5846467f4c250e2697a2192f1c1e666dbdca71a49cbd5a145a6a3e839992"
        ),
        "evidence_relative_path": (
            "experiments/manifests/"
            "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json"
        ),
        "evidence_file_sha256": (
            "09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47"
        ),
        "evidence_semantic_sha256": (
            "d5145fd2b1114d1f99d6cbec339392497ff756dbe2a4a110dd8817bc2140769f"
        ),
        "population": 959,
        "source_native_subgroups": {
            "domain": [
                "cybersecurity",
                "finance",
                "legal",
                "medical",
                "real_estate",
            ],
            "target_failure_mode": [
                "control",
                "output_fabrication",
                "result_ignore",
                "tool_skip",
            ],
        },
        "uncertainty_band_keys": [
            "high_probability_tool",
            "low_probability_direct",
            "uncertainty_prompt_secondary",
        ],
    },
    {
        "benchmark_id": "bfcl_failure_aware_confirmation",
        "config_relative_path": (
            "configs/external_validation/"
            "bfcl_failure_aware_confirmation.v1.json"
        ),
        "config_file_sha256": (
            "942e192a4ba3a5da9180a71ce27c51dc10411c6a9a485b8466c32569fb1fca91"
        ),
        "evidence_relative_path": (
            "experiments/manifests/"
            "phase11_qwen3_1_7b_bfcl_failure_aware_confirmation.v1.json"
        ),
        "evidence_file_sha256": (
            "5fca7f3d7dcc6b0a208293471d9d509bfce04db1bdcf91bcd5b3f681cbce197a"
        ),
        "evidence_semantic_sha256": (
            "b3634d95725953d0dbb1f58989c1cf6805fc27c12fb0973d3bfde3cbde3ef71d"
        ),
        "population": 479,
        "source_native_subgroups": {
            "category": [
                "irrelevance",
                "multiple",
                "parallel",
                "parallel_multiple",
                "simple",
            ],
            "routing_label": ["direct", "tool"],
        },
        "uncertainty_band_keys": [
            "high_probability_tool",
            "low_probability_direct",
            "uncertainty_prompt_null_fail_safe",
            "uncertainty_prompt_secondary",
        ],
    },
)
SHARED_RISK_POLICY = {
    "false_negative_cost": 4,
    "false_positive_cost": 1,
    "high_threshold_inclusive": "0.8",
    "low_threshold_inclusive": "0.2",
    "probability_at_or_above_high": "tool",
    "probability_at_or_below_low": "direct",
    "prompt_null_in_open_interval": "tool_fail_safe",
    "secondary_check_in_open_interval": "fixed_prompt_router",
}
COMPARISONS = (
    {
        "baseline": "probe_router",
        "comparison_id": "risk_aware_minus_probe",
        "treatment": "risk_aware_router",
    },
    {
        "baseline": "prompt_router",
        "comparison_id": "risk_aware_minus_prompt",
        "treatment": "risk_aware_router",
    },
)
CrossBenchmarkDivergenceContractError = common.UnifiedEvalHarnessError


def _load_json_with_hash(
    path: Path,
    *,
    expected_sha256: str,
    root: Path,
) -> dict[str, Any]:
    common._assert_path(path, root, must_exist=True)
    if common._sha256_file(path) != expected_sha256:
        raise CrossBenchmarkDivergenceContractError(
            f"input file hash differs: {path.relative_to(root)}"
        )
    value = common._load_json(path)
    if type(value) is not dict:
        raise CrossBenchmarkDivergenceContractError("input JSON must be an object")
    return value


def _normalized_risk_policy(config: Mapping[str, Any]) -> dict[str, Any]:
    value = config.get("risk_policy")
    if type(value) is not dict:
        raise CrossBenchmarkDivergenceContractError("risk policy is absent")
    prompt_null = value.get(
        "prompt_null_in_open_interval",
        value.get("prompt_null_in_uncertainty_band"),
    )
    normalized = {
        "false_negative_cost": value.get("false_negative_cost"),
        "false_positive_cost": value.get("false_positive_cost"),
        "high_threshold_inclusive": str(value.get("high_threshold_inclusive")),
        "low_threshold_inclusive": str(value.get("low_threshold_inclusive")),
        "probability_at_or_above_high": value.get(
            "probability_at_or_above_high"
        ),
        "probability_at_or_below_low": value.get(
            "probability_at_or_below_low"
        ),
        "prompt_null_in_open_interval": prompt_null,
        "secondary_check_in_open_interval": value.get(
            "secondary_check_in_open_interval"
        ),
    }
    if normalized != SHARED_RISK_POLICY:
        raise CrossBenchmarkDivergenceContractError(
            "source risk policies are not the fixed shared policy"
        )
    return normalized


def _validate_source_inventory(
    evidence: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> None:
    if (
        evidence.get("row_count") != spec["population"]
        or evidence.get("semantic_sha256")
        != spec["evidence_semantic_sha256"]
        or evidence.get("semantic_sha256")
        != common._semantic_sha256(evidence)
    ):
        raise CrossBenchmarkDivergenceContractError(
            f"{spec['benchmark_id']} evidence envelope differs"
        )
    metrics = evidence.get("metrics")
    if type(metrics) is not dict:
        raise CrossBenchmarkDivergenceContractError("source metrics are absent")
    subgroups = metrics.get("subgroups")
    if type(subgroups) is not dict or {
        key: [item.get("value") for item in value]
        for key, value in subgroups.items()
    } != spec["source_native_subgroups"]:
        raise CrossBenchmarkDivergenceContractError(
            f"{spec['benchmark_id']} subgroup inventory differs"
        )
    bands = metrics.get("uncertainty_band_counts")
    if type(bands) is not dict or list(bands) != spec["uncertainty_band_keys"]:
        raise CrossBenchmarkDivergenceContractError(
            f"{spec['benchmark_id']} band inventory differs"
        )


def _capture_sources(root: Path) -> list[dict[str, Any]]:
    captured: list[dict[str, Any]] = []
    for spec in SOURCE_SPECS:
        config = _load_json_with_hash(
            root / spec["config_relative_path"],
            expected_sha256=spec["config_file_sha256"],
            root=root,
        )
        evidence = _load_json_with_hash(
            root / spec["evidence_relative_path"],
            expected_sha256=spec["evidence_file_sha256"],
            root=root,
        )
        try:
            if spec["benchmark_id"] == "toolfailbench_risk_aware_holdout":
                toolfailbench_report._validate_evidence(evidence)
            else:
                bfcl_report._validate_evidence(evidence)
        except (
            toolfailbench_report.ToolFailBenchRiskAwareReportError,
            bfcl_report.BFCLFailureAwareConfirmationReportError,
        ) as error:
            raise CrossBenchmarkDivergenceContractError(
                f"source evidence validation failed: {error}"
            ) from error
        _validate_source_inventory(evidence, spec)
        policy = _normalized_risk_policy(config)
        captured.append({
            "benchmark_id": spec["benchmark_id"],
            "config_file_sha256": spec["config_file_sha256"],
            "config_relative_path": spec["config_relative_path"],
            "evidence_file_sha256": spec["evidence_file_sha256"],
            "evidence_relative_path": spec["evidence_relative_path"],
            "evidence_semantic_sha256": spec["evidence_semantic_sha256"],
            "population": spec["population"],
            "risk_policy": policy,
            "source_native_subgroups": deepcopy(
                spec["source_native_subgroups"]
            ),
            "uncertainty_band_keys": list(spec["uncertainty_band_keys"]),
        })
    return captured


def _capture_implementation(root: Path) -> dict[str, str]:
    captured: dict[str, str] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative
        common._assert_path(path, root, must_exist=True)
        captured[relative] = common._sha256_file(path)
    return captured


def _analysis_plan() -> dict[str, Any]:
    return {
        "arithmetic": {
            "accuracy_delta": "(treatment_correct-baseline_correct)/assigned",
            "cost_delta": (
                "(treatment_risk_cost_numerator-"
                "baseline_risk_cost_numerator)/assigned"
            ),
            "count_delta_direction": "negative_zero_or_positive_from_integer_numerator",
            "q12_rounding": "decimal_round_half_even_from_integer_numerator",
        },
        "comparisons": [dict(item) for item in COMPARISONS],
        "cross_benchmark_summary": {
            "allowed_fields": [
                "accuracy_delta_sign_agreement",
                "cost_delta_sign_agreement",
                "descriptive_direction_by_benchmark",
            ],
            "combined_or_weighted_effect_allowed": False,
            "source_native_subgroup_alignment_allowed": False,
        },
        "per_benchmark_sections_in_order": [
            "overall_contrasts",
            "same_row_turnover",
            "routing_label_contributions",
            "source_native_subgroup_contributions",
            "uncertainty_band_composition",
            "prompt_null_summary",
        ],
        "reconciliation_rules": [
            "same_row_treatment_only_minus_baseline_only_equals_correct_delta",
            "direct_plus_tool_correct_delta_equals_overall_correct_delta",
            "direct_plus_tool_cost_delta_equals_overall_cost_numerator_delta",
            "each_source_native_dimension_partitions_assigned_population",
            "each_source_native_dimension_sums_to_overall_count_deltas",
            "uncertainty_band_counts_sum_to_assigned_population",
        ],
        "routing_label_contribution_formulas": {
            "direct_correct_delta": "treatment_true_negative-baseline_true_negative",
            "direct_cost_delta": "treatment_false_positive-baseline_false_positive",
            "tool_correct_delta": "treatment_true_positive-baseline_true_positive",
            "tool_cost_delta": (
                "4*(treatment_false_negative-baseline_false_negative)"
            ),
        },
        "source_native_subgroup_fields": [
            "assigned",
            "baseline_correct",
            "treatment_correct",
            "correct_delta",
            "baseline_risk_cost_numerator",
            "treatment_risk_cost_numerator",
            "risk_cost_numerator_delta",
        ],
        "uncertainty_band_rule": (
            "counts_and_population_shares_only_no_within_band_performance_claim"
        ),
    }


def _result_schema() -> dict[str, Any]:
    return {
        "analysis_object_keys": ["benchmarks", "cross_benchmark_summary"],
        "benchmark_object_keys": [
            "benchmark_id",
            "overall_contrasts",
            "pairwise_same_row_turnover",
            "population",
            "prompt_null_summary",
            "routing_label_contributions",
            "source_native_subgroup_contributions",
            "uncertainty_band_composition",
        ],
        "output_files": [
            {
                "format": "canonical_json_raw_free_aggregate_only",
                "relative_path": OUTPUT_RELATIVE_PATHS[0],
            },
            {
                "format": "deterministic_markdown_raw_free_aggregate_only",
                "relative_path": OUTPUT_RELATIVE_PATHS[1],
            },
        ],
        "publication": {
            "atomic_no_clobber": True,
            "different_existing_bytes_rejected": True,
            "symlink_or_candidate_rejected": True,
        },
        "top_level_keys": [
            "analysis",
            "boundaries",
            "contract",
            "scope",
            "semantic_sha256",
            "sources",
            "status",
        ],
    }


def _base_contract(root: Path) -> dict[str, Any]:
    catalog_path = root / CATALOG_V2_SPEC["relative_path"]
    catalog = _load_json_with_hash(
        catalog_path,
        expected_sha256=CATALOG_V2_SPEC["file_sha256"],
        root=root,
    )
    catalog_v2.verify_catalog(root)
    if catalog.get("semantic_sha256") != CATALOG_V2_SPEC["semantic_sha256"]:
        raise CrossBenchmarkDivergenceContractError("catalog v2 semantic differs")
    return {
        "analysis_plan": _analysis_plan(),
        "boundaries": {
            "causal_mechanism_or_root_cause_claim_allowed": False,
            "cross_population_ranking_allowed": False,
            "exploratory_result_informed_post_hoc": True,
            "fit_prediction_or_tool_operation_allowed": False,
            "new_policy_prompt_threshold_or_winner_selection_allowed": False,
            "pooled_effect_or_meta_analysis_allowed": False,
            "row_level_values_or_manual_case_inspection_allowed": False,
            "statistical_significance_or_confidence_interval_claim_allowed": False,
        },
        "catalog_predecessor": {
            **CATALOG_V2_SPEC,
            "source_count": 10,
        },
        "contract_version": 1,
        "implementation": {
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "preregistration_files": _capture_implementation(root),
        },
        "prior_observations": {
            "all_committed_raw_free_aggregate_fields_already_observed": True,
            "bfcl_direction": (
                "risk_aware_better_than_probe_but_worse_than_prompt_"
                "on_accuracy_and_fn4_fp1_cost"
            ),
            "cross_benchmark_decomposition_computed_before_contract": False,
            "design_informed_by_known_results": True,
            "toolfailbench_direction": (
                "risk_aware_worse_than_probe_but_better_than_prompt_"
                "on_accuracy_and_fn4_fp1_cost"
            ),
        },
        "questions": [
            "where_do_risk_aware_vs_probe_same_row_gains_and_losses_differ",
            "are_accuracy_and_cost_reversals_concentrated_in_direct_or_tool_rows",
            "which_source_native_subgroups_contribute_to_each_benchmark_delta",
            "how_do_fixed_uncertainty_band_compositions_differ_descriptively",
            "how_do_prompt_null_counts_differ_without_redefining_null_policy",
        ],
        "result_schema": _result_schema(),
        "scope": "phase11-cross-benchmark-risk-aware-divergence-v1-contract",
        "sources": _capture_sources(root),
        "stage_order": [
            "commit_this_preregistration_contract",
            "implement_and_synthetic_test_fixed_analysis_runner",
            "compute_deterministic_aggregate_only_analysis",
            "verify_raw_free_json_and_markdown",
            "commit_result_without_policy_selection",
        ],
        "status": "preregistered_before_cross_benchmark_decomposition",
    }


def author_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    contract = _base_contract(root)
    contract["semantic_sha256"] = common._semantic_sha256(contract)
    common._scan_raw_free(contract)
    return contract


def validate_contract(
    value: Mapping[str, Any],
    root: Path = PROJECT_ROOT,
) -> None:
    if type(value) is not dict:
        raise CrossBenchmarkDivergenceContractError("contract must be an object")
    if value.get("semantic_sha256") != common._semantic_sha256(value):
        raise CrossBenchmarkDivergenceContractError("contract semantic differs")
    common._scan_raw_free(value)
    expected = author_contract(root)
    if common._canonical_json_bytes(value) != common._canonical_json_bytes(expected):
        raise CrossBenchmarkDivergenceContractError("contract content differs")


def write_contract(root: Path = PROJECT_ROOT) -> Path:
    if root != PROJECT_ROOT:
        raise CrossBenchmarkDivergenceContractError(
            "contract writer only accepts the fixed project root"
        )
    path = root / CONTRACT_RELATIVE_PATH
    payload = common._canonical_json_bytes(author_contract(root)) + b"\n"
    common._publish_no_clobber(path, payload, root)
    return path


def verify_contract_file(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / CONTRACT_RELATIVE_PATH
    common._assert_path(path, root, must_exist=True)
    value = common._load_json(path)
    validate_contract(value, root)
    expected_bytes = common._canonical_json_bytes(author_contract(root)) + b"\n"
    if path.read_bytes() != expected_bytes:
        raise CrossBenchmarkDivergenceContractError("contract bytes are not canonical")
    return value


def contract_file_sha256(root: Path = PROJECT_ROOT) -> str:
    path = root / CONTRACT_RELATIVE_PATH
    common._assert_path(path, root, must_exist=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()
