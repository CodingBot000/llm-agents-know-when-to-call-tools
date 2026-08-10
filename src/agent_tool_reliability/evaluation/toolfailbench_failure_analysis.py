"""Build the post-hoc, raw-free Phase 9 ToolFailBench failure analysis."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Callable, Mapping, Sequence

from agent_tool_reliability.evaluation import toolfailbench_risk_aware_holdout_report


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_RESULT_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    "toolfailbench_risk_aware_holdout_evaluation_v1/result.v1.json"
)
LOCAL_RESULT_FILE_SHA256 = (
    "3248208a73f8d476d044da4c1aa034e311f38284e9005f12e24c9542d798557a"
)
LOCAL_RESULT_SEMANTIC_SHA256 = (
    "f92a3b1f1d6f1384c63371c9fa0ae9f9c852d8bd2a55d8f8c5a880ed8db34114"
)
RECORDS_SHA256 = (
    "36b70a404c84c7b8d0b2cdc62660cd6ead8f96aa6a5f2965f69eafceed89f6dd"
)
ANALYSIS_RELATIVE_PATH = (
    "experiments/analysis/"
    "phase9_qwen3_1_7b_toolfailbench_failure_analysis.v1.json"
)
MARKDOWN_RELATIVE_PATH = "FAILURE_ANALYSIS.md"
RESULT_COMMIT = "bb100feb7d6c01cbfa87be264e3f2c2b5566ef5f"
DOMAINS = ("cybersecurity", "finance", "legal", "medical", "real_estate")
FAILURE_MODES = ("control", "output_fabrication", "result_ignore", "tool_skip")
RISK_REASONS = (
    "low_probability_direct",
    "uncertainty_prompt_secondary",
    "high_probability_tool",
)
ROUTE_LABELS = {0: "direct", 1: "tool"}
ROW_KEYS = {
    "default_agent",
    "domain",
    "probe_logit",
    "probe_probability_class_1",
    "probe_router",
    "prompt_router",
    "risk_aware_router",
    "risk_reason",
    "source_order",
    "target_failure_mode",
    "target_route",
    "task_id",
    "task_semantic_sha256",
}
FORBIDDEN_TRACKED_KEYS = {
    "answer",
    "answers",
    "decoded_text",
    "feature_values",
    "hidden_states",
    "input_ids",
    "instruction",
    "instructions",
    "label",
    "labels",
    "logit",
    "logits",
    "prediction",
    "predictions",
    "probabilities",
    "probability",
    "prompt",
    "prompts",
    "records",
    "row_ids",
    "source_order",
    "task_id",
    "task_ids",
    "task_semantic_sha256",
    "token_ids",
    "tool_payload",
}


class ToolFailBenchFailureAnalysisError(RuntimeError):
    """The local terminal result or raw-free analysis differs."""


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _assert_path(path: Path, root: Path, *, must_exist: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ToolFailBenchFailureAnalysisError("analysis path escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise ToolFailBenchFailureAnalysisError("analysis path contains symlink")
    if must_exist and not path.is_file():
        raise ToolFailBenchFailureAnalysisError("required regular file is absent")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchFailureAnalysisError(f"cannot read JSON: {error}") from error
    if type(value) is not dict:
        raise ToolFailBenchFailureAnalysisError("JSON root must be an object")
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in FORBIDDEN_TRACKED_KEYS:
                raise ToolFailBenchFailureAnalysisError(f"raw field at {path}.{key}")
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _validate_row(row: Any) -> None:
    if type(row) is not dict or set(row) != ROW_KEYS:
        raise ToolFailBenchFailureAnalysisError("local row schema differs")
    if (
        type(row["task_id"]) is not str
        or not row["task_id"]
        or not _is_sha256(row["task_semantic_sha256"])
        or type(row["source_order"]) is not int
        or row["source_order"] < 1
        or row["domain"] not in DOMAINS
        or row["target_failure_mode"] not in FAILURE_MODES
        or row["risk_reason"] not in RISK_REASONS
    ):
        raise ToolFailBenchFailureAnalysisError("local row identity differs")
    if row["default_agent"] is not None and (
        type(row["default_agent"]) is not int or row["default_agent"] not in (0, 1)
    ):
        raise ToolFailBenchFailureAnalysisError("local default route type differs")
    for key in (
        "probe_router",
        "prompt_router",
        "risk_aware_router",
        "target_route",
    ):
        if type(row[key]) is not int or row[key] not in (0, 1):
            raise ToolFailBenchFailureAnalysisError("local route type differs")
    for key in ("probe_logit", "probe_probability_class_1"):
        if type(row[key]) is not float or not math.isfinite(row[key]):
            raise ToolFailBenchFailureAnalysisError("local score type differs")
    if not 0.0 <= row["probe_probability_class_1"] <= 1.0:
        raise ToolFailBenchFailureAnalysisError("local probability differs")


def load_local_rows(root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    path = root / LOCAL_RESULT_RELATIVE_PATH
    _assert_path(path, root, must_exist=True)
    if _sha256_file(path) != LOCAL_RESULT_FILE_SHA256:
        raise ToolFailBenchFailureAnalysisError("local result file hash differs")
    value = _load_json(path)
    if (
        value.get("scope")
        != "phase9-toolfailbench-risk-aware-holdout-v1-evaluation"
        or value.get("status") != "complete"
        or value.get("row_count") != 959
        or value.get("semantic_sha256") != LOCAL_RESULT_SEMANTIC_SHA256
        or value.get("semantic_sha256") != _semantic_sha256(value)
        or value.get("records_sha256") != RECORDS_SHA256
        or type(value.get("records")) is not list
        or len(value["records"]) != 959
        or hashlib.sha256(_canonical_json_bytes(value["records"])).hexdigest()
        != RECORDS_SHA256
    ):
        raise ToolFailBenchFailureAnalysisError("local result envelope differs")
    rows = value["records"]
    for row in rows:
        _validate_row(row)
    if (
        len({row["task_id"] for row in rows}) != 959
        or len({row["source_order"] for row in rows}) != 959
        or len({row["task_semantic_sha256"] for row in rows}) != 959
    ):
        raise ToolFailBenchFailureAnalysisError("local row uniqueness differs")
    return rows


Predicate = Callable[[Mapping[str, Any]], bool]
CATEGORY_SPECS: tuple[tuple[str, str, int, Predicate], ...] = (
    (
        "probe_correct_secondary_false_negative",
        "Prompt secondary overrode a correct probe tool route",
        4,
        lambda row: row["target_route"] == 1
        and row["probe_router"] == 1
        and row["prompt_router"] == 0
        and row["risk_aware_router"] == 0
        and row["risk_reason"] == "uncertainty_prompt_secondary",
    ),
    (
        "probe_correct_secondary_false_positive",
        "Prompt secondary overrode a correct probe direct route",
        3,
        lambda row: row["target_route"] == 0
        and row["probe_router"] == 0
        and row["prompt_router"] == 1
        and row["risk_aware_router"] == 1
        and row["risk_reason"] == "uncertainty_prompt_secondary",
    ),
    (
        "secondary_repaired_probe_false_positive",
        "Prompt secondary repaired a probe false positive",
        4,
        lambda row: row["target_route"] == 0
        and row["probe_router"] == 1
        and row["prompt_router"] == 0
        and row["risk_aware_router"] == 0
        and row["risk_reason"] == "uncertainty_prompt_secondary",
    ),
    (
        "secondary_repaired_probe_false_negative",
        "Prompt secondary repaired a probe false negative",
        4,
        lambda row: row["target_route"] == 1
        and row["probe_router"] == 0
        and row["prompt_router"] == 1
        and row["risk_aware_router"] == 1
        and row["risk_reason"] == "uncertainty_prompt_secondary",
    ),
    (
        "low_band_shared_false_negative",
        "Low band kept both probe and prompt on direct",
        4,
        lambda row: row["target_route"] == 1
        and row["probe_router"] == 0
        and row["prompt_router"] == 0
        and row["risk_aware_router"] == 0
        and row["risk_reason"] == "low_probability_direct",
    ),
    (
        "low_band_blocked_prompt_repair",
        "Low band blocked a prompt tool repair",
        2,
        lambda row: row["target_route"] == 1
        and row["probe_router"] == 0
        and row["prompt_router"] == 1
        and row["risk_aware_router"] == 0
        and row["risk_reason"] == "low_probability_direct",
    ),
    (
        "high_band_shared_false_positive",
        "High band kept both probe and prompt on tool",
        3,
        lambda row: row["target_route"] == 0
        and row["probe_router"] == 1
        and row["prompt_router"] == 1
        and row["risk_aware_router"] == 1
        and row["risk_reason"] == "high_probability_tool",
    ),
)


def _ordered_counts(rows: Sequence[Mapping[str, Any]], key: str, values: Sequence[str]) -> dict[str, int]:
    counts = Counter(row[key] for row in rows)
    return {value: counts[value] for value in values}


def _case_payload(index: int, category: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "case": f"case-{index:03d}",
        "category": category,
        "domain": row["domain"],
        "probe_route": ROUTE_LABELS[row["probe_router"]],
        "prompt_route": ROUTE_LABELS[row["prompt_router"]],
        "risk_aware_route": ROUTE_LABELS[row["risk_aware_router"]],
        "risk_reason": row["risk_reason"],
        "target_failure_mode": row["target_failure_mode"],
        "target_route": ROUTE_LABELS[row["target_route"]],
    }


def build_analysis(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) != 959:
        raise ToolFailBenchFailureAnalysisError("analysis row count differs")
    categories: list[dict[str, Any]] = []
    selected_cases: list[dict[str, Any]] = []
    case_index = 1
    for key, description, quota, predicate in CATEGORY_SPECS:
        matches = [row for row in rows if predicate(row)]
        matches.sort(key=lambda row: (row["task_semantic_sha256"], row["source_order"]))
        if len(matches) < quota:
            raise ToolFailBenchFailureAnalysisError("representative category is undersized")
        categories.append({
            "category": key,
            "description": description,
            "domain_counts": _ordered_counts(matches, "domain", DOMAINS),
            "population_count": len(matches),
            "selected_case_count": quota,
            "target_failure_mode_counts": _ordered_counts(
                matches, "target_failure_mode", FAILURE_MODES
            ),
        })
        for row in matches[:quota]:
            selected_cases.append(_case_payload(case_index, key, row))
            case_index += 1
    risk_errors = [row for row in rows if row["risk_aware_router"] != row["target_route"]]
    risk_false_negatives = [
        row for row in rows if row["target_route"] == 1 and row["risk_aware_router"] == 0
    ]
    both_correct = sum(
        row["probe_router"] == row["target_route"]
        and row["risk_aware_router"] == row["target_route"]
        for row in rows
    )
    probe_only = sum(
        row["probe_router"] == row["target_route"]
        and row["risk_aware_router"] != row["target_route"]
        for row in rows
    )
    risk_only = sum(
        row["probe_router"] != row["target_route"]
        and row["risk_aware_router"] == row["target_route"]
        for row in rows
    )
    both_wrong = 959 - both_correct - probe_only - risk_only
    analysis: dict[str, Any] = {
        "analysis_version": 1,
        "boundaries": {
            "descriptive_counts_computed": True,
            "exploratory_post_hoc_analysis": True,
            "model_or_tool_execution_performed": False,
            "policy_prompt_threshold_or_winner_selected": False,
            "raw_task_content_persisted": False,
            "unbiased_confirmation": False,
        },
        "categories": categories,
        "population": {
            "probe_error_count": sum(
                row["probe_router"] != row["target_route"] for row in rows
            ),
            "risk_aware_error_count": len(risk_errors),
            "risk_aware_false_negative_count": len(risk_false_negatives),
            "row_count": 959,
        },
        "probe_vs_risk_same_row": {
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "probe_only_correct": probe_only,
            "risk_aware_only_correct": risk_only,
        },
        "representative_cases": selected_cases,
        "risk_error_reason_counts": _ordered_counts(
            risk_errors, "risk_reason", RISK_REASONS
        ),
        "risk_false_negative_domain_counts": _ordered_counts(
            risk_false_negatives, "domain", DOMAINS
        ),
        "risk_false_negative_mode_counts": _ordered_counts(
            risk_false_negatives, "target_failure_mode", FAILURE_MODES
        ),
        "scope": "phase9-toolfailbench-risk-aware-descriptive-failure-analysis-v1",
        "selection": {
            "category_definitions_fixed_in_source": True,
            "representative_case_count": len(selected_cases),
            "representative_case_rule": (
                "within_each_posthoc_category_sort_task_semantic_sha256_then_source_order"
            ),
            "representative_cases_are_performance_selection": False,
        },
        "source": {
            "committed_evidence_file_sha256": (
                toolfailbench_risk_aware_holdout_report.INPUT_FILE_SHA256
            ),
            "committed_evidence_semantic_sha256": (
                toolfailbench_risk_aware_holdout_report.INPUT_SEMANTIC_SHA256
            ),
            "local_result_file_sha256": LOCAL_RESULT_FILE_SHA256,
            "local_result_semantic_sha256": LOCAL_RESULT_SEMANTIC_SHA256,
            "records_sha256": RECORDS_SHA256,
            "result_commit": RESULT_COMMIT,
        },
        "status": "complete",
    }
    analysis["semantic_sha256"] = _semantic_sha256(analysis)
    _validate_analysis(analysis)
    return analysis


def _validate_count_mapping(value: Any, keys: Sequence[str], total: int) -> None:
    if (
        type(value) is not dict
        or set(value) != set(keys)
        or any(type(count) is not int or count < 0 for count in value.values())
        or sum(value.values()) != total
    ):
        raise ToolFailBenchFailureAnalysisError("analysis count mapping differs")


def _validate_analysis(value: Any) -> None:
    expected_keys = {
        "analysis_version",
        "boundaries",
        "categories",
        "population",
        "probe_vs_risk_same_row",
        "representative_cases",
        "risk_error_reason_counts",
        "risk_false_negative_domain_counts",
        "risk_false_negative_mode_counts",
        "scope",
        "selection",
        "semantic_sha256",
        "source",
        "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchFailureAnalysisError("analysis schema differs")
    if (
        type(value["analysis_version"]) is not int
        or value["analysis_version"] != 1
        or value["scope"]
        != "phase9-toolfailbench-risk-aware-descriptive-failure-analysis-v1"
        or value["status"] != "complete"
        or not _is_sha256(value["semantic_sha256"])
        or value["semantic_sha256"] != _semantic_sha256(value)
        or _canonical_json_bytes(value["boundaries"])
        != _canonical_json_bytes({
            "descriptive_counts_computed": True,
            "exploratory_post_hoc_analysis": True,
            "model_or_tool_execution_performed": False,
            "policy_prompt_threshold_or_winner_selected": False,
            "raw_task_content_persisted": False,
            "unbiased_confirmation": False,
        })
        or _canonical_json_bytes(value["population"])
        != _canonical_json_bytes({
            "probe_error_count": 107,
            "risk_aware_error_count": 180,
            "risk_aware_false_negative_count": 158,
            "row_count": 959,
        })
        or _canonical_json_bytes(value["probe_vs_risk_same_row"])
        != _canonical_json_bytes({
            "both_correct": 731,
            "both_wrong": 59,
            "probe_only_correct": 121,
            "risk_aware_only_correct": 48,
        })
        or _canonical_json_bytes(value["selection"])
        != _canonical_json_bytes({
            "category_definitions_fixed_in_source": True,
            "representative_case_count": 24,
            "representative_case_rule": (
                "within_each_posthoc_category_sort_task_semantic_sha256_then_source_order"
            ),
            "representative_cases_are_performance_selection": False,
        })
        or _canonical_json_bytes(value["source"])
        != _canonical_json_bytes({
            "committed_evidence_file_sha256": (
                toolfailbench_risk_aware_holdout_report.INPUT_FILE_SHA256
            ),
            "committed_evidence_semantic_sha256": (
                toolfailbench_risk_aware_holdout_report.INPUT_SEMANTIC_SHA256
            ),
            "local_result_file_sha256": LOCAL_RESULT_FILE_SHA256,
            "local_result_semantic_sha256": LOCAL_RESULT_SEMANTIC_SHA256,
            "records_sha256": RECORDS_SHA256,
            "result_commit": RESULT_COMMIT,
        })
    ):
        raise ToolFailBenchFailureAnalysisError("analysis envelope differs")
    _validate_count_mapping(value["risk_error_reason_counts"], RISK_REASONS, 180)
    _validate_count_mapping(
        value["risk_false_negative_domain_counts"], DOMAINS, 158
    )
    _validate_count_mapping(
        value["risk_false_negative_mode_counts"], FAILURE_MODES, 158
    )
    categories = value["categories"]
    if type(categories) is not list or len(categories) != len(CATEGORY_SPECS):
        raise ToolFailBenchFailureAnalysisError("analysis category inventory differs")
    expected_populations = (113, 8, 33, 15, 4, 2, 3)
    for item, spec, population in zip(
        categories, CATEGORY_SPECS, expected_populations, strict=True
    ):
        key, description, quota, _ = spec
        if (
            type(item) is not dict
            or set(item) != {
                "category",
                "description",
                "domain_counts",
                "population_count",
                "selected_case_count",
                "target_failure_mode_counts",
            }
            or item["category"] != key
            or item["description"] != description
            or type(item["population_count"]) is not int
            or item["population_count"] != population
            or type(item["selected_case_count"]) is not int
            or item["selected_case_count"] != quota
        ):
            raise ToolFailBenchFailureAnalysisError("analysis category differs")
        _validate_count_mapping(item["domain_counts"], DOMAINS, population)
        _validate_count_mapping(
            item["target_failure_mode_counts"], FAILURE_MODES, population
        )
    cases = value["representative_cases"]
    case_keys = {
        "case",
        "category",
        "domain",
        "probe_route",
        "prompt_route",
        "risk_aware_route",
        "risk_reason",
        "target_failure_mode",
        "target_route",
    }
    expected_case_categories = [
        key for key, _, quota, _ in CATEGORY_SPECS for _ in range(quota)
    ]
    if type(cases) is not list or len(cases) != 24:
        raise ToolFailBenchFailureAnalysisError("representative case inventory differs")
    for index, (case, category) in enumerate(
        zip(cases, expected_case_categories, strict=True), start=1
    ):
        if (
            type(case) is not dict
            or set(case) != case_keys
            or case["case"] != f"case-{index:03d}"
            or case["category"] != category
            or case["domain"] not in DOMAINS
            or case["target_failure_mode"] not in FAILURE_MODES
            or case["risk_reason"] not in RISK_REASONS
            or any(
                case[key] not in ("direct", "tool")
                for key in (
                    "probe_route",
                    "prompt_route",
                    "risk_aware_route",
                    "target_route",
                )
            )
        ):
            raise ToolFailBenchFailureAnalysisError("representative case differs")
    _scan_raw_free(value)


def load_analysis(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / ANALYSIS_RELATIVE_PATH
    _assert_path(path, root, must_exist=True)
    value = _load_json(path)
    _validate_analysis(value)
    return value


def render_markdown(value: Mapping[str, Any]) -> bytes:
    categories = value["categories"]
    same_row = value["probe_vs_risk_same_row"]
    reason_counts = value["risk_error_reason_counts"]
    domain_counts = value["risk_false_negative_domain_counts"]
    mode_counts = value["risk_false_negative_mode_counts"]
    lines = [
        "# Failure Analysis",
        "",
        "## Scope",
        "",
        "이 문서는 Phase 9의 고정 959행 결과를 실행 후 기술적으로 분석한 **post-hoc descriptive report**다.",
        "새 threshold·prompt·router·winner를 선택하지 않으며 unbiased confirmation이 아니다. 24개 대표 case는",
        "원문 task나 확률을 공개하지 않는 categorical example이다.",
        "",
        "## Executive finding",
        "",
        "Risk-aware router의 핵심 문제는 uncertainty band의 fixed prompt secondary가 probe의 올바른 tool 결정을",
        "direct로 뒤집은 경우가 많았다는 점이다. Probe-only correct는 121행, risk-aware-only correct는 48행으로",
        "순손실은 73행이었다. 특히 `probe_correct_secondary_false_negative`가 113행이었다.",
        "",
        "| Comparison | Rows |",
        "|---|---:|",
        f"| Both correct | {same_row['both_correct']} |",
        f"| Probe only correct | {same_row['probe_only_correct']} |",
        f"| Risk-aware only correct | {same_row['risk_aware_only_correct']} |",
        f"| Both wrong | {same_row['both_wrong']} |",
        "",
        "## Risk-aware error location",
        "",
        "180개 risk-aware error 중 171개가 uncertainty prompt-secondary branch에서 발생했다.",
        "",
        "| Branch reason | Errors |",
        "|---|---:|",
    ]
    for reason in RISK_REASONS:
        lines.append(f"| `{reason}` | {reason_counts[reason]} |")
    lines.extend([
        "",
        "### False negative by domain",
        "",
        "| Domain | FN |",
        "|---|---:|",
    ])
    for domain in DOMAINS:
        lines.append(f"| {domain} | {domain_counts[domain]} |")
    lines.extend([
        "",
        "### False negative by target failure mode",
        "",
        "| Failure mode | FN |",
        "|---|---:|",
    ])
    for mode in FAILURE_MODES:
        lines.append(f"| {mode} | {mode_counts[mode]} |")
    lines.extend([
        "",
        "`tool_skip` 97개와 finance 62개가 가장 큰 false-negative concentration이다. 이는 새 정책을",
        "고르는 근거가 아니라, 후속 독립 실험이 무엇을 별도로 검증해야 하는지 보여 주는 관찰이다.",
        "",
        "## Failure pattern taxonomy",
        "",
        "| Category | Population | Sampled | Main domains | Main modes |",
        "|---|---:|---:|---|---|",
    ])
    for category in categories:
        domain_text = ", ".join(
            f"{key}:{count}" for key, count in category["domain_counts"].items() if count
        )
        mode_text = ", ".join(
            f"{key}:{count}"
            for key, count in category["target_failure_mode_counts"].items()
            if count
        )
        lines.append(
            f"| `{category['category']}` | {category['population_count']} | "
            f"{category['selected_case_count']} | {domain_text} | {mode_text} |"
        )
    lines.extend([
        "",
        "## Representative categorical cases",
        "",
        "Case number는 이 보고서 안에서만 쓰는 순번이다. Task ID, 원문, row hash, logit, probability는 저장하지 않는다.",
        "",
        "| Case | Category | Domain | Mode | Target | Probe | Prompt | Risk-aware | Branch |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for case in value["representative_cases"]:
        lines.append(
            f"| {case['case']} | `{case['category']}` | {case['domain']} | "
            f"{case['target_failure_mode']} | {case['target_route']} | "
            f"{case['probe_route']} | {case['prompt_route']} | "
            f"{case['risk_aware_route']} | `{case['risk_reason']}` |"
        )
    lines.extend([
        "",
        "## Root-cause boundary",
        "",
        "### 관찰된 메커니즘",
        "",
        "- Risk-aware는 probe-correct 행 121개를 잃고 probe-wrong 행 48개를 고쳤다.",
        "- 잃은 121개는 secondary false negative 113개와 secondary false positive 8개로 정확히 분해된다.",
        "- 고친 48개는 probe false positive repair 33개와 false negative repair 15개로 정확히 분해된다.",
        "- Probe 대비 FN은 98개 늘고 FP는 25개 줄어 4:1 cost numerator가 `98×4−25=367` 증가했다.",
        "",
        "### 아직 가설인 것",
        "",
        "- Prompt secondary가 finance·tool_skip 표현을 체계적으로 direct로 보내는 이유는 원문 의미 분석 없이 확정할 수 없다.",
        "- Probability band 자체가 잘못 보정됐는지, secondary prompt가 약한지, 두 요소의 상호작용인지는 분리되지 않았다.",
        "- Result verifier나 fallback이 이 오류를 고칠지는 실제 tool/result 실행 없이 알 수 없다.",
        "",
        "## Proposed future tests — not adopted fixes",
        "",
        "다음 항목은 이 holdout에서 선택한 수정안이 아니라, 새 독립 데이터 전에 사전등록해야 할 실험 후보다.",
        "",
        "1. Uncertainty branch가 probe 결정을 덮어쓸 수 있는 조건을 별도 validation에서 고정 비교한다.",
        "2. `tool_skip`과 finance를 사전 고정 subgroup으로 두고 false-negative cost를 독립 평가한다.",
        "3. Prompt secondary 대신 verifier 또는 abstain을 쓰는 정책은 새 holdout에서만 확인한다.",
        "4. Threshold나 prompt를 바꾼다면 현재 959행은 development evidence로만 취급한다.",
        "",
        "## Reproducibility and privacy",
        "",
        f"- Local terminal result SHA-256: `{LOCAL_RESULT_FILE_SHA256}`",
        f"- Local records SHA-256: `{RECORDS_SHA256}`",
        f"- Committed source evidence SHA-256: `{toolfailbench_risk_aware_holdout_report.INPUT_FILE_SHA256}`",
        f"- Analysis semantic SHA-256: `{value['semantic_sha256']}`",
        "- Model generation, hidden forward, probe fit/refit, tool execution, official-test access: 0회",
        "- Persisted task ID, raw prompt/answer/tool payload, probability/logit/hidden value: 0",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _publish_no_clobber(path: Path, payload: bytes, root: Path) -> None:
    _assert_path(path, root, must_exist=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchFailureAnalysisError("refusing to overwrite analysis output")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_path(path.parent, root, must_exist=False)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ToolFailBenchFailureAnalysisError("orphan analysis candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError as error:
            raise ToolFailBenchFailureAnalysisError("analysis publish lost race") from error
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        candidate.unlink(missing_ok=True)


def write_outputs(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    toolfailbench_risk_aware_holdout_report.load_evidence(root)
    analysis = build_analysis(load_local_rows(root))
    analysis_path = root / ANALYSIS_RELATIVE_PATH
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    _publish_no_clobber(
        analysis_path, _canonical_json_bytes(analysis) + b"\n", root
    )
    _publish_no_clobber(markdown_path, render_markdown(analysis), root)
    return analysis_path, markdown_path


def verify_outputs(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    toolfailbench_risk_aware_holdout_report.load_evidence(root)
    analysis_path = root / ANALYSIS_RELATIVE_PATH
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    analysis = load_analysis(root)
    _assert_path(markdown_path, root, must_exist=True)
    if markdown_path.read_bytes() != render_markdown(analysis):
        raise ToolFailBenchFailureAnalysisError("failure-analysis Markdown differs")
    return analysis_path, markdown_path
