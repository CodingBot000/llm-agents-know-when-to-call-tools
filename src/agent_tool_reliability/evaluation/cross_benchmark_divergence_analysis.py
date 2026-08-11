"""Deterministic raw-free decomposition for the preregistered two benchmarks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    bfcl_failure_aware_confirmation_report as bfcl_report,
)
from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_contract as prereg,
)
from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_report as toolfailbench_report,
)
from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "0ab15145258c52fa136c5867388b612818425731"
CONTRACT_FILE_SHA256 = (
    "7c9fbd7c3404612e312ba381a0b0f038db66a61620d99b9341e671705b49c04a"
)
CONTRACT_SEMANTIC_SHA256 = (
    "150952caf57ba5a380480b8e0cbcf27402d938a68c9bc6d029c1b416897900ab"
)
RUNNER_RELATIVE_PATHS = (
    "src/agent_tool_reliability/evaluation/cross_benchmark_divergence_analysis.py",
    "scripts/build_cross_benchmark_divergence_analysis.py",
)
RESULT_JSON_RELATIVE_PATH = prereg.OUTPUT_RELATIVE_PATHS[0]
RESULT_MARKDOWN_RELATIVE_PATH = prereg.OUTPUT_RELATIVE_PATHS[1]
_Q12 = Decimal("0.000000000001")


class CrossBenchmarkDivergenceAnalysisError(RuntimeError):
    """The fixed analysis input, arithmetic, state, or output differs."""


@dataclass(frozen=True)
class ProductionInputSummary:
    contract_file_sha256: str
    contract_semantic_sha256: str
    execution_commit: str
    execution_tree: str
    populations: tuple[int, int]
    resume_action: str
    source_count: int


def _require_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CrossBenchmarkDivergenceAnalysisError(f"{label} must be an integer")
    return value


def _q12(numerator: int, denominator: int) -> str:
    _require_int(numerator, "q12 numerator", minimum=-(1 << 63))
    _require_int(denominator, "q12 denominator", minimum=1)
    return format(
        (Decimal(numerator) / Decimal(denominator)).quantize(
            _Q12, rounding=ROUND_HALF_EVEN
        ),
        "f",
    )


def _sign(value: int) -> str:
    _require_int(value, "sign value", minimum=-(1 << 63))
    if value < 0:
        return "negative"
    if value > 0:
        return "positive"
    return "zero"


def _direction(correct_delta: int, cost_delta: int) -> str:
    if correct_delta > 0 and cost_delta < 0:
        return "improved_accuracy_and_cost"
    if correct_delta < 0 and cost_delta > 0:
        return "worsened_accuracy_and_cost"
    if correct_delta == 0 and cost_delta == 0:
        return "unchanged_accuracy_and_cost"
    return "mixed_or_single_axis_change"


def _validate_metric(metric: Mapping[str, Any], *, assigned: int, label: str) -> None:
    required = {
        "assigned",
        "correct",
        "false_negative",
        "false_positive",
        "incorrect",
        "null",
        "risk_cost_numerator",
        "true_negative",
        "true_positive",
        "valid",
    }
    if type(metric) is not dict or not required.issubset(metric):
        raise CrossBenchmarkDivergenceAnalysisError(f"{label} metric schema differs")
    values = {key: _require_int(metric[key], f"{label}.{key}") for key in required}
    if (
        values["assigned"] != assigned
        or values["valid"] + values["null"] != assigned
        or values["correct"] + values["incorrect"] != assigned
        or values["correct"]
        != values["true_negative"] + values["true_positive"]
        or values["incorrect"]
        != values["false_negative"] + values["false_positive"]
        or values["risk_cost_numerator"]
        != 4 * values["false_negative"] + values["false_positive"]
    ):
        raise CrossBenchmarkDivergenceAnalysisError(f"{label} metric algebra differs")


def _comparison_rows(
    overall: Mapping[str, Mapping[str, Any]],
    comparisons: list[Mapping[str, Any]],
    population: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        baseline_name = comparison["baseline"]
        treatment_name = comparison["treatment"]
        if baseline_name not in overall or treatment_name not in overall:
            raise CrossBenchmarkDivergenceAnalysisError(
                "comparison router is absent"
            )
        baseline = overall[baseline_name]
        treatment = overall[treatment_name]
        _validate_metric(baseline, assigned=population, label=baseline_name)
        _validate_metric(treatment, assigned=population, label=treatment_name)
        correct_delta = treatment["correct"] - baseline["correct"]
        cost_delta = (
            treatment["risk_cost_numerator"]
            - baseline["risk_cost_numerator"]
        )
        rows.append({
            "accuracy_delta_q12": _q12(correct_delta, population),
            "accuracy_delta_sign": _sign(correct_delta),
            "assigned": population,
            "baseline": baseline_name,
            "baseline_correct": baseline["correct"],
            "baseline_false_negative": baseline["false_negative"],
            "baseline_false_positive": baseline["false_positive"],
            "baseline_risk_cost_numerator": baseline["risk_cost_numerator"],
            "comparison_id": comparison["comparison_id"],
            "correct_delta": correct_delta,
            "descriptive_direction": _direction(correct_delta, cost_delta),
            "false_negative_delta": (
                treatment["false_negative"] - baseline["false_negative"]
            ),
            "false_positive_delta": (
                treatment["false_positive"] - baseline["false_positive"]
            ),
            "risk_cost_delta_q12": _q12(cost_delta, population),
            "risk_cost_delta_sign": _sign(cost_delta),
            "risk_cost_numerator_delta": cost_delta,
            "treatment": treatment_name,
            "treatment_correct": treatment["correct"],
            "treatment_false_negative": treatment["false_negative"],
            "treatment_false_positive": treatment["false_positive"],
            "treatment_risk_cost_numerator": treatment[
                "risk_cost_numerator"
            ],
        })
    return rows


def _find_pair(
    pairs: list[Mapping[str, Any]],
    *,
    baseline: str,
    treatment: str,
    population: int,
) -> dict[str, int]:
    for pair in pairs:
        if type(pair) is not dict:
            continue
        if pair.get("left") == baseline and pair.get("right") == treatment:
            normalized = {
                "baseline_only_correct": pair.get("left_only_correct"),
                "both_correct": pair.get("both_correct"),
                "both_incorrect": pair.get("both_incorrect"),
                "treatment_only_correct": pair.get("right_only_correct"),
            }
        elif pair.get("left") == treatment and pair.get("right") == baseline:
            normalized = {
                "baseline_only_correct": pair.get("right_only_correct"),
                "both_correct": pair.get("both_correct"),
                "both_incorrect": pair.get("both_incorrect"),
                "treatment_only_correct": pair.get("left_only_correct"),
            }
        else:
            continue
        for key, value in normalized.items():
            _require_int(value, f"pairwise.{key}")
        if sum(normalized.values()) != population:
            raise CrossBenchmarkDivergenceAnalysisError(
                "pairwise population differs"
            )
        return normalized
    raise CrossBenchmarkDivergenceAnalysisError("required pairwise comparison absent")


def _pairwise_rows(
    pairs: list[Mapping[str, Any]],
    comparisons: list[Mapping[str, Any]],
    overall_rows: list[Mapping[str, Any]],
    population: int,
) -> list[dict[str, Any]]:
    by_id = {row["comparison_id"]: row for row in overall_rows}
    rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        normalized = _find_pair(
            pairs,
            baseline=comparison["baseline"],
            treatment=comparison["treatment"],
            population=population,
        )
        net = (
            normalized["treatment_only_correct"]
            - normalized["baseline_only_correct"]
        )
        if net != by_id[comparison["comparison_id"]]["correct_delta"]:
            raise CrossBenchmarkDivergenceAnalysisError(
                "pairwise correct delta does not reconcile"
            )
        rows.append({
            "baseline": comparison["baseline"],
            "baseline_only_correct": normalized["baseline_only_correct"],
            "both_correct": normalized["both_correct"],
            "both_incorrect": normalized["both_incorrect"],
            "comparison_id": comparison["comparison_id"],
            "net_correct_delta": net,
            "treatment": comparison["treatment"],
            "treatment_only_correct": normalized["treatment_only_correct"],
        })
    return rows


def _direct_assigned(metric: Mapping[str, Any]) -> int:
    if "direct_required_assigned" in metric:
        return _require_int(metric["direct_required_assigned"], "direct assigned")
    return _require_int(metric.get("control_assigned"), "control assigned")


def _routing_contributions(
    overall: Mapping[str, Mapping[str, Any]],
    comparisons: list[Mapping[str, Any]],
    overall_rows: list[Mapping[str, Any]],
    population: int,
) -> list[dict[str, Any]]:
    by_id = {row["comparison_id"]: row for row in overall_rows}
    output: list[dict[str, Any]] = []
    for comparison in comparisons:
        baseline = overall[comparison["baseline"]]
        treatment = overall[comparison["treatment"]]
        direct_assigned = _direct_assigned(baseline)
        tool_assigned = _require_int(
            baseline.get("tool_required_assigned"), "tool assigned"
        )
        if (
            _direct_assigned(treatment) != direct_assigned
            or treatment.get("tool_required_assigned") != tool_assigned
            or direct_assigned + tool_assigned != population
        ):
            raise CrossBenchmarkDivergenceAnalysisError(
                "routing-label population differs"
            )
        direct = {
            "assigned": direct_assigned,
            "baseline_correct": baseline["true_negative"],
            "baseline_risk_cost_numerator": baseline["false_positive"],
            "correct_delta": (
                treatment["true_negative"] - baseline["true_negative"]
            ),
            "required_route": "direct",
            "risk_cost_numerator_delta": (
                treatment["false_positive"] - baseline["false_positive"]
            ),
            "treatment_correct": treatment["true_negative"],
            "treatment_risk_cost_numerator": treatment["false_positive"],
        }
        tool = {
            "assigned": tool_assigned,
            "baseline_correct": baseline["true_positive"],
            "baseline_risk_cost_numerator": 4 * baseline["false_negative"],
            "correct_delta": (
                treatment["true_positive"] - baseline["true_positive"]
            ),
            "required_route": "tool",
            "risk_cost_numerator_delta": 4
            * (treatment["false_negative"] - baseline["false_negative"]),
            "treatment_correct": treatment["true_positive"],
            "treatment_risk_cost_numerator": 4
            * treatment["false_negative"],
        }
        expected = by_id[comparison["comparison_id"]]
        if (
            direct["correct_delta"] + tool["correct_delta"]
            != expected["correct_delta"]
            or direct["risk_cost_numerator_delta"]
            + tool["risk_cost_numerator_delta"]
            != expected["risk_cost_numerator_delta"]
        ):
            raise CrossBenchmarkDivergenceAnalysisError(
                "routing-label contribution does not reconcile"
            )
        output.append({
            "baseline": comparison["baseline"],
            "comparison_id": comparison["comparison_id"],
            "contributions": [direct, tool],
            "treatment": comparison["treatment"],
        })
    return output


def _subgroup_contributions(
    subgroups: Mapping[str, Any],
    expected_inventory: Mapping[str, list[str]],
    comparisons: list[Mapping[str, Any]],
    overall_rows: list[Mapping[str, Any]],
    population: int,
) -> list[dict[str, Any]]:
    if type(subgroups) is not dict or list(subgroups) != list(expected_inventory):
        raise CrossBenchmarkDivergenceAnalysisError("subgroup dimensions differ")
    overall_by_id = {row["comparison_id"]: row for row in overall_rows}
    dimensions: list[dict[str, Any]] = []
    for dimension, expected_values in expected_inventory.items():
        groups = subgroups[dimension]
        if (
            type(groups) is not list
            or [group.get("value") for group in groups] != expected_values
        ):
            raise CrossBenchmarkDivergenceAnalysisError(
                f"{dimension} subgroup inventory differs"
            )
        output_groups: list[dict[str, Any]] = []
        assigned_sum = 0
        delta_sums = {
            comparison["comparison_id"]: {"correct": 0, "cost": 0}
            for comparison in comparisons
        }
        for group in groups:
            routers = group.get("routers")
            if type(routers) is not dict:
                raise CrossBenchmarkDivergenceAnalysisError(
                    f"{dimension} router inventory differs"
                )
            comparison_rows: list[dict[str, Any]] = []
            group_assigned: int | None = None
            for comparison in comparisons:
                baseline = routers.get(comparison["baseline"])
                treatment = routers.get(comparison["treatment"])
                if type(baseline) is not dict or type(treatment) is not dict:
                    raise CrossBenchmarkDivergenceAnalysisError(
                        f"{dimension} comparison router absent"
                    )
                assigned = _require_int(baseline.get("assigned"), "subgroup assigned")
                _validate_metric(baseline, assigned=assigned, label="subgroup baseline")
                _validate_metric(
                    treatment, assigned=assigned, label="subgroup treatment"
                )
                if group_assigned is None:
                    group_assigned = assigned
                elif group_assigned != assigned:
                    raise CrossBenchmarkDivergenceAnalysisError(
                        "subgroup assigned differs across comparisons"
                    )
                correct_delta = treatment["correct"] - baseline["correct"]
                cost_delta = (
                    treatment["risk_cost_numerator"]
                    - baseline["risk_cost_numerator"]
                )
                delta_sums[comparison["comparison_id"]]["correct"] += correct_delta
                delta_sums[comparison["comparison_id"]]["cost"] += cost_delta
                comparison_rows.append({
                    "assigned": assigned,
                    "baseline_correct": baseline["correct"],
                    "baseline_risk_cost_numerator": baseline[
                        "risk_cost_numerator"
                    ],
                    "comparison_id": comparison["comparison_id"],
                    "correct_delta": correct_delta,
                    "risk_cost_numerator_delta": cost_delta,
                    "treatment_correct": treatment["correct"],
                    "treatment_risk_cost_numerator": treatment[
                        "risk_cost_numerator"
                    ],
                })
            if group_assigned is None:
                raise CrossBenchmarkDivergenceAnalysisError("empty subgroup")
            assigned_sum += group_assigned
            output_groups.append({
                "assigned": group_assigned,
                "comparisons": comparison_rows,
                "value": group["value"],
            })
        if assigned_sum != population:
            raise CrossBenchmarkDivergenceAnalysisError(
                f"{dimension} does not partition population"
            )
        for comparison in comparisons:
            expected = overall_by_id[comparison["comparison_id"]]
            actual = delta_sums[comparison["comparison_id"]]
            if (
                actual["correct"] != expected["correct_delta"]
                or actual["cost"] != expected["risk_cost_numerator_delta"]
            ):
                raise CrossBenchmarkDivergenceAnalysisError(
                    f"{dimension} contribution does not reconcile"
                )
        dimensions.append({"dimension": dimension, "groups": output_groups})
    return dimensions


def _band_composition(
    bands: Mapping[str, Any],
    expected_keys: list[str],
    population: int,
) -> list[dict[str, Any]]:
    if type(bands) is not dict or list(bands) != expected_keys:
        raise CrossBenchmarkDivergenceAnalysisError("uncertainty bands differ")
    rows = []
    for key in expected_keys:
        count = _require_int(bands[key], f"band.{key}")
        rows.append({
            "band": key,
            "count": count,
            "population_share_q12": _q12(count, population),
        })
    if sum(row["count"] for row in rows) != population:
        raise CrossBenchmarkDivergenceAnalysisError(
            "uncertainty bands do not partition population"
        )
    return rows


def compute_benchmark_analysis(
    evidence: Mapping[str, Any],
    source_spec: Mapping[str, Any],
    comparisons: list[Mapping[str, Any]],
) -> dict[str, Any]:
    population = _require_int(source_spec.get("population"), "population", minimum=1)
    metrics = evidence.get("metrics")
    if type(evidence) is not dict or type(metrics) is not dict:
        raise CrossBenchmarkDivergenceAnalysisError("evidence schema differs")
    overall = metrics.get("overall")
    pairs = metrics.get("pairwise_same_row_correctness")
    if type(overall) is not dict or type(pairs) is not list:
        raise CrossBenchmarkDivergenceAnalysisError("metric inventory differs")
    overall_rows = _comparison_rows(overall, comparisons, population)
    return {
        "benchmark_id": source_spec["benchmark_id"],
        "overall_contrasts": overall_rows,
        "pairwise_same_row_turnover": _pairwise_rows(
            pairs, comparisons, overall_rows, population
        ),
        "population": population,
        "prompt_null_summary": [
            {
                "assigned": overall[router]["assigned"],
                "null": overall[router]["null"],
                "router": router,
                "valid": overall[router]["valid"],
            }
            for router in ("prompt_router", "risk_aware_router")
        ],
        "routing_label_contributions": _routing_contributions(
            overall, comparisons, overall_rows, population
        ),
        "source_native_subgroup_contributions": _subgroup_contributions(
            metrics.get("subgroups"),
            source_spec["source_native_subgroups"],
            comparisons,
            overall_rows,
            population,
        ),
        "uncertainty_band_composition": _band_composition(
            metrics.get("uncertainty_band_counts"),
            source_spec["uncertainty_band_keys"],
            population,
        ),
    }


def _sign_agreement(signs: list[str]) -> str:
    if len(set(signs)) == 1:
        return f"same_{signs[0]}"
    if "zero" in signs:
        return "different_with_zero"
    return "opposite_signs"


def _cross_benchmark_summary(
    benchmarks: list[Mapping[str, Any]],
    comparisons: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        by_benchmark = []
        for benchmark in benchmarks:
            matching = [
                row
                for row in benchmark["overall_contrasts"]
                if row["comparison_id"] == comparison["comparison_id"]
            ]
            if len(matching) != 1:
                raise CrossBenchmarkDivergenceAnalysisError(
                    "overall comparison inventory differs"
                )
            row = matching[0]
            by_benchmark.append({
                "accuracy_delta_sign": row["accuracy_delta_sign"],
                "benchmark_id": benchmark["benchmark_id"],
                "descriptive_direction": row["descriptive_direction"],
                "risk_cost_delta_sign": row["risk_cost_delta_sign"],
            })
        rows.append({
            "accuracy_delta_sign_agreement": _sign_agreement([
                row["accuracy_delta_sign"] for row in by_benchmark
            ]),
            "by_benchmark": by_benchmark,
            "comparison_id": comparison["comparison_id"],
            "risk_cost_delta_sign_agreement": _sign_agreement([
                row["risk_cost_delta_sign"] for row in by_benchmark
            ]),
        })
    return rows


def build_result(
    *,
    contract_reference: Mapping[str, Any],
    contract_value: Mapping[str, Any],
    execution: Mapping[str, Any],
    sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    comparisons = contract_value["analysis_plan"]["comparisons"]
    source_specs = contract_value["sources"]
    expected_ids = [spec["benchmark_id"] for spec in source_specs]
    if type(sources) is not dict or list(sources) != expected_ids:
        raise CrossBenchmarkDivergenceAnalysisError("source inventory differs")
    benchmarks = [
        compute_benchmark_analysis(sources[spec["benchmark_id"]], spec, comparisons)
        for spec in source_specs
    ]
    result: dict[str, Any] = {
        "analysis": {
            "benchmarks": benchmarks,
            "cross_benchmark_summary": _cross_benchmark_summary(
                benchmarks, comparisons
            ),
        },
        "boundaries": deepcopy(contract_value["boundaries"]),
        "contract": {
            "execution": deepcopy(execution),
            "file_sha256": contract_reference["file_sha256"],
            "preregistration_commit": contract_reference[
                "preregistration_commit"
            ],
            "semantic_sha256": contract_reference["semantic_sha256"],
        },
        "scope": "phase11-cross-benchmark-risk-aware-divergence-v1-result",
        "sources": [
            {
                "benchmark_id": spec["benchmark_id"],
                "evidence_file_sha256": spec["evidence_file_sha256"],
                "evidence_relative_path": spec["evidence_relative_path"],
                "evidence_semantic_sha256": spec[
                    "evidence_semantic_sha256"
                ],
                "population": spec["population"],
            }
            for spec in source_specs
        ],
        "status": "complete",
    }
    expected_without_semantic = [
        key
        for key in contract_value["result_schema"]["top_level_keys"]
        if key != "semantic_sha256"
    ]
    if list(result) != expected_without_semantic:
        raise CrossBenchmarkDivergenceAnalysisError("result top-level schema differs")
    result["semantic_sha256"] = common._semantic_sha256(result)
    # semantic_sha256 is inserted before sources/status by canonical JSON, but dict
    # insertion order is normalized explicitly for the preregistered schema.
    result = {
        key: result[key]
        for key in contract_value["result_schema"]["top_level_keys"]
    }
    common._scan_raw_free(result)
    return result


def render_markdown(result: Mapping[str, Any]) -> bytes:
    lines = [
        "# ToolFailBench/BFCL Risk-aware Divergence Analysis",
        "",
        "이 보고서는 결과를 이미 본 뒤 수행한 raw-free descriptive decomposition이다. Blind confirmation, causal",
        "analysis, significance test 또는 cross-population winner selection이 아니다.",
        "",
        "## Overall contrasts",
        "",
        "| Benchmark | Comparison | Correct Δ | Accuracy Δ | FN Δ | FP Δ | Cost numerator Δ | Cost/row Δ | Direction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for benchmark in result["analysis"]["benchmarks"]:
        for row in benchmark["overall_contrasts"]:
            lines.append(
                f"| `{benchmark['benchmark_id']}` | `{row['comparison_id']}` | "
                f"{row['correct_delta']} | `{row['accuracy_delta_q12']}` | "
                f"{row['false_negative_delta']} | {row['false_positive_delta']} | "
                f"{row['risk_cost_numerator_delta']} | `{row['risk_cost_delta_q12']}` | "
                f"`{row['descriptive_direction']}` |"
            )
    lines.extend([
        "",
        "## Same-row turnover",
        "",
        "| Benchmark | Comparison | Baseline-only correct | Risk-only correct | Net correct Δ | Both incorrect |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for benchmark in result["analysis"]["benchmarks"]:
        for row in benchmark["pairwise_same_row_turnover"]:
            lines.append(
                f"| `{benchmark['benchmark_id']}` | `{row['comparison_id']}` | "
                f"{row['baseline_only_correct']} | {row['treatment_only_correct']} | "
                f"{row['net_correct_delta']} | {row['both_incorrect']} |"
            )
    lines.extend([
        "",
        "## Direct/tool contributions",
        "",
        "| Benchmark | Comparison | Required route | Assigned | Correct Δ | Cost numerator Δ |",
        "|---|---|---|---:|---:|---:|",
    ])
    for benchmark in result["analysis"]["benchmarks"]:
        for comparison in benchmark["routing_label_contributions"]:
            for row in comparison["contributions"]:
                lines.append(
                    f"| `{benchmark['benchmark_id']}` | "
                    f"`{comparison['comparison_id']}` | "
                    f"`{row['required_route']}` | {row['assigned']} | "
                    f"{row['correct_delta']} | {row['risk_cost_numerator_delta']} |"
                )
    lines.extend([
        "",
        "## Source-native subgroup contributions",
        "",
        "| Benchmark | Dimension | Value | Assigned | Comparison | Correct Δ | Cost numerator Δ |",
        "|---|---|---|---:|---|---:|---:|",
    ])
    for benchmark in result["analysis"]["benchmarks"]:
        for dimension in benchmark["source_native_subgroup_contributions"]:
            for group in dimension["groups"]:
                for row in group["comparisons"]:
                    lines.append(
                        f"| `{benchmark['benchmark_id']}` | `{dimension['dimension']}` | "
                        f"`{group['value']}` | {group['assigned']} | "
                        f"`{row['comparison_id']}` | {row['correct_delta']} | "
                        f"{row['risk_cost_numerator_delta']} |"
                    )
    lines.extend([
        "",
        "## Uncertainty-band composition",
        "",
        "| Benchmark | Band | Count | Population share |",
        "|---|---|---:|---:|",
    ])
    for benchmark in result["analysis"]["benchmarks"]:
        for row in benchmark["uncertainty_band_composition"]:
            lines.append(
                f"| `{benchmark['benchmark_id']}` | `{row['band']}` | "
                f"{row['count']} | `{row['population_share_q12']}` |"
            )
    lines.extend([
        "",
        "## Prompt null summary",
        "",
        "| Benchmark | Router | Assigned | Valid | Null |",
        "|---|---|---:|---:|---:|",
    ])
    for benchmark in result["analysis"]["benchmarks"]:
        for row in benchmark["prompt_null_summary"]:
            lines.append(
                f"| `{benchmark['benchmark_id']}` | `{row['router']}` | "
                f"{row['assigned']} | {row['valid']} | {row['null']} |"
            )
    lines.extend([
        "",
        "## Cross-benchmark sign summary",
        "",
        "| Comparison | Accuracy sign agreement | Cost sign agreement |",
        "|---|---|---|",
    ])
    for row in result["analysis"]["cross_benchmark_summary"]:
        lines.append(
            f"| `{row['comparison_id']}` | "
            f"`{row['accuracy_delta_sign_agreement']}` | "
            f"`{row['risk_cost_delta_sign_agreement']}` |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "- 각 source-native subgroup은 자기 benchmark 안에서만 합계를 분해한다.",
        "- 두 population을 합친 weighted effect나 ranking은 계산하지 않는다.",
        "- Band aggregate에는 within-band correctness가 없으므로 구성 비율만 표시한다.",
        "- 이 결과는 차이가 어디에 집중됐는지는 보여도 원인을 확정하지 않는다.",
        "- 새 threshold, prompt, policy 또는 winner를 선택하지 않는다.",
        "",
        f"Result semantic SHA-256: `{result['semantic_sha256']}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise CrossBenchmarkDivergenceAnalysisError(
            f"git {' '.join(args)} failed"
        )
    return result.stdout.strip()


def _validate_worktree_state(root: Path, *, allow_outputs: bool) -> None:
    lines = [
        line for line in _git(root, "status", "--porcelain=v1", "--untracked-files=all").splitlines()
        if line
    ]
    allowed = {RESULT_JSON_RELATIVE_PATH, RESULT_MARKDOWN_RELATIVE_PATH}
    for line in lines:
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if not allow_outputs or path not in allowed or not line.startswith("?? "):
            raise CrossBenchmarkDivergenceAnalysisError(
                "clean committed runner is required"
            )


def _capture_execution(root: Path) -> dict[str, Any]:
    head = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestry.returncode != 0:
        raise CrossBenchmarkDivergenceAnalysisError(
            "runner commit is not a descendant of preregistration"
        )
    source_files: dict[str, str] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = root / relative
        common._assert_path(path, root, must_exist=True)
        tracked = subprocess.run(
            ["git", "cat-file", "-e", f"{head}:{relative}"],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if tracked.returncode != 0:
            raise CrossBenchmarkDivergenceAnalysisError(
                "runner source is not committed"
            )
        committed = subprocess.run(
            ["git", "show", f"{head}:{relative}"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout
        file_hash = common._sha256_file(path)
        if hashlib.sha256(committed).hexdigest() != file_hash:
            raise CrossBenchmarkDivergenceAnalysisError(
                "runner source differs from execution commit"
            )
        source_files[relative] = file_hash
    prereg_bytes = subprocess.run(
        ["git", "show", f"{PREREGISTRATION_COMMIT}:{prereg.CONTRACT_RELATIVE_PATH}"],
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    if hashlib.sha256(prereg_bytes).hexdigest() != CONTRACT_FILE_SHA256:
        raise CrossBenchmarkDivergenceAnalysisError(
            "preregistration commit does not contain the fixed contract"
        )
    for relative in RUNNER_RELATIVE_PATHS:
        existed = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if existed.returncode == 0:
            raise CrossBenchmarkDivergenceAnalysisError(
                "runner unexpectedly existed at preregistration commit"
            )
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "runner_source_files": source_files,
    }


def _inspect_outputs(root: Path) -> str:
    paths = [root / RESULT_JSON_RELATIVE_PATH, root / RESULT_MARKDOWN_RELATIVE_PATH]
    for path in paths:
        candidate = path.with_name(f".{path.name}.candidate")
        if candidate.exists() or candidate.is_symlink():
            raise CrossBenchmarkDivergenceAnalysisError(
                "orphan analysis candidate exists"
            )
    present = [path.exists() or path.is_symlink() for path in paths]
    if not any(present):
        return "build"
    if all(present):
        return "verify"
    raise CrossBenchmarkDivergenceAnalysisError("partial analysis output exists")


def _load_production_sources(root: Path) -> dict[str, dict[str, Any]]:
    try:
        toolfailbench = toolfailbench_report.load_evidence(root)
        bfcl = bfcl_report.load_evidence(root)
    except (
        toolfailbench_report.ToolFailBenchRiskAwareReportError,
        bfcl_report.BFCLFailureAwareConfirmationReportError,
    ) as error:
        raise CrossBenchmarkDivergenceAnalysisError(
            f"source evidence validation failed: {error}"
        ) from error
    return {
        "toolfailbench_risk_aware_holdout": toolfailbench,
        "bfcl_failure_aware_confirmation": bfcl,
    }


def verify_production_inputs(
    root: Path = PROJECT_ROOT,
    *,
    allow_outputs: bool = False,
) -> tuple[ProductionInputSummary, dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    if root != PROJECT_ROOT:
        raise CrossBenchmarkDivergenceAnalysisError(
            "production input verifier only accepts the fixed project root"
        )
    _validate_worktree_state(root, allow_outputs=allow_outputs)
    contract_path = root / prereg.CONTRACT_RELATIVE_PATH
    common._assert_path(contract_path, root, must_exist=True)
    if common._sha256_file(contract_path) != CONTRACT_FILE_SHA256:
        raise CrossBenchmarkDivergenceAnalysisError("contract file hash differs")
    contract_value = prereg.verify_contract_file(root)
    if contract_value["semantic_sha256"] != CONTRACT_SEMANTIC_SHA256:
        raise CrossBenchmarkDivergenceAnalysisError("contract semantic differs")
    if tuple(
        contract_value["implementation"]["planned_runner_files"]
    ) != RUNNER_RELATIVE_PATHS:
        raise CrossBenchmarkDivergenceAnalysisError(
            "planned runner inventory differs"
        )
    execution = _capture_execution(root)
    sources = _load_production_sources(root)
    resume_action = _inspect_outputs(root)
    summary = ProductionInputSummary(
        contract_file_sha256=CONTRACT_FILE_SHA256,
        contract_semantic_sha256=CONTRACT_SEMANTIC_SHA256,
        execution_commit=execution["execution_commit"],
        execution_tree=execution["execution_tree"],
        populations=tuple(item["population"] for item in contract_value["sources"]),
        resume_action=resume_action,
        source_count=len(sources),
    )
    return summary, contract_value, sources, execution


def _validate_stored_execution(
    stored: Mapping[str, Any],
    current: Mapping[str, Any],
    root: Path,
) -> None:
    if type(stored) is not dict or set(stored) != {
        "execution_commit",
        "execution_tree",
        "runner_source_files",
    }:
        raise CrossBenchmarkDivergenceAnalysisError("stored execution schema differs")
    commit = stored["execution_commit"]
    tree = stored["execution_tree"]
    source_files = stored["runner_source_files"]
    if (
        type(commit) is not str
        or len(commit) not in (40, 64)
        or any(character not in "0123456789abcdef" for character in commit)
        or type(tree) is not str
        or len(tree) not in (40, 64)
        or any(character not in "0123456789abcdef" for character in tree)
        or type(source_files) is not dict
        or tuple(source_files) != RUNNER_RELATIVE_PATHS
        or any(
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in source_files.values()
        )
    ):
        raise CrossBenchmarkDivergenceAnalysisError("stored execution value differs")
    if _git(root, "rev-parse", f"{commit}^{{tree}}") != tree:
        raise CrossBenchmarkDivergenceAnalysisError("stored execution tree differs")
    for relative, expected_hash in source_files.items():
        committed = subprocess.run(
            ["git", "show", f"{commit}:{relative}"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout
        if hashlib.sha256(committed).hexdigest() != expected_hash:
            raise CrossBenchmarkDivergenceAnalysisError(
                "stored runner source hash differs"
            )
    ancestry = subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            commit,
            current["execution_commit"],
        ],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestry.returncode != 0:
        raise CrossBenchmarkDivergenceAnalysisError(
            "stored execution commit is not an ancestor"
        )
    if stored["runner_source_files"] != current["runner_source_files"]:
        raise CrossBenchmarkDivergenceAnalysisError("runner source hashes differ")


def write_analysis(root: Path = PROJECT_ROOT) -> tuple[Path, Path, dict[str, Any]]:
    summary, contract_value, sources, execution = verify_production_inputs(root)
    if summary.resume_action != "build":
        raise CrossBenchmarkDivergenceAnalysisError(
            "analysis outputs already exist; use verify"
        )
    result = build_result(
        contract_reference={
            "file_sha256": CONTRACT_FILE_SHA256,
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "semantic_sha256": CONTRACT_SEMANTIC_SHA256,
        },
        contract_value=contract_value,
        execution=execution,
        sources=sources,
    )
    json_path = root / RESULT_JSON_RELATIVE_PATH
    markdown_path = root / RESULT_MARKDOWN_RELATIVE_PATH
    common._publish_no_clobber(
        json_path, common._canonical_json_bytes(result) + b"\n", root
    )
    common._publish_no_clobber(markdown_path, render_markdown(result), root)
    if common._load_json(json_path) != result or markdown_path.read_bytes() != render_markdown(result):
        raise CrossBenchmarkDivergenceAnalysisError("published analysis differs")
    return json_path, markdown_path, result


def verify_analysis(root: Path = PROJECT_ROOT) -> tuple[Path, Path, dict[str, Any]]:
    summary, contract_value, sources, current_execution = verify_production_inputs(
        root, allow_outputs=True
    )
    if summary.resume_action != "verify":
        raise CrossBenchmarkDivergenceAnalysisError("analysis outputs are absent")
    json_path = root / RESULT_JSON_RELATIVE_PATH
    markdown_path = root / RESULT_MARKDOWN_RELATIVE_PATH
    common._assert_path(json_path, root, must_exist=True)
    common._assert_path(markdown_path, root, must_exist=True)
    actual = common._load_json(json_path)
    common._scan_raw_free(actual)
    stored_execution = actual.get("contract", {}).get("execution")
    _validate_stored_execution(stored_execution, current_execution, root)
    expected = build_result(
        contract_reference={
            "file_sha256": CONTRACT_FILE_SHA256,
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "semantic_sha256": CONTRACT_SEMANTIC_SHA256,
        },
        contract_value=contract_value,
        execution=stored_execution,
        sources=sources,
    )
    if common._canonical_json_bytes(actual) != common._canonical_json_bytes(expected):
        raise CrossBenchmarkDivergenceAnalysisError("analysis JSON differs")
    if markdown_path.read_bytes() != render_markdown(expected):
        raise CrossBenchmarkDivergenceAnalysisError("analysis Markdown differs")
    return json_path, markdown_path, expected
