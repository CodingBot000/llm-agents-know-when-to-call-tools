"""Render the committed Phase 9 ToolFailBench holdout evidence as Markdown."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json"
)
OUTPUT_RELATIVE_PATH = (
    "experiments/external_validation/"
    "qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.md"
)
INPUT_FILE_SHA256 = (
    "09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47"
)
INPUT_SEMANTIC_SHA256 = (
    "d5145fd2b1114d1f99d6cbec339392497ff756dbe2a4a110dd8817bc2140769f"
)
PREDECESSOR_COMMIT = "bb100feb7d6c01cbfa87be264e3f2c2b5566ef5f"
ROUTERS = (
    "default_agent",
    "probe_router",
    "prompt_router",
    "risk_aware_router",
)
DISPLAY_ROUTERS = (
    "default_agent",
    "prompt_router",
    "probe_router",
    "risk_aware_router",
)
ROUTER_LABELS = {
    "default_agent": "Default agent",
    "prompt_router": "Prompt router",
    "probe_router": "Frozen probe",
    "risk_aware_router": "Risk-aware",
}
DOMAINS = (
    ("cybersecurity", 192, 48, 144),
    ("finance", 191, 48, 143),
    ("legal", 192, 48, 144),
    ("medical", 192, 48, 144),
    ("real_estate", 192, 48, 144),
)
FAILURE_MODES = (
    ("control", 240, 240, 0),
    ("output_fabrication", 240, 0, 240),
    ("result_ignore", 239, 0, 239),
    ("tool_skip", 240, 0, 240),
)
METRIC_KEYS = {
    "assigned",
    "balanced_route_accuracy_q12",
    "control_assigned",
    "control_direct",
    "control_direct_rate_q12",
    "correct",
    "false_negative",
    "false_positive",
    "incorrect",
    "null",
    "overall_route_accuracy_q12",
    "predicted_direct",
    "predicted_tool",
    "risk_cost_numerator",
    "risk_cost_per_assigned_q12",
    "tool_required_assigned",
    "tool_required_predicted_tool",
    "tool_required_recall_q12",
    "true_negative",
    "true_positive",
    "valid",
}
Q12_KEYS = {
    "balanced_route_accuracy_q12",
    "control_direct_rate_q12",
    "overall_route_accuracy_q12",
    "risk_cost_per_assigned_q12",
    "tool_required_recall_q12",
}
FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "coefficient",
    "coefficients",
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
    "prompt",
    "prompts",
    "records",
    "row_ids",
    "scaler_mean",
    "scaler_scale",
    "task_id",
    "task_ids",
    "token_ids",
    "tool_payload",
}


class ToolFailBenchRiskAwareReportError(RuntimeError):
    """The committed evidence or deterministic report differs."""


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


def _assert_path(path: Path, root: Path, *, must_exist: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ToolFailBenchRiskAwareReportError("report path escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise ToolFailBenchRiskAwareReportError("report path contains symlink")
    if must_exist and not path.is_file():
        raise ToolFailBenchRiskAwareReportError("required regular file is absent")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchRiskAwareReportError(f"cannot read evidence: {error}") from error
    if type(value) is not dict:
        raise ToolFailBenchRiskAwareReportError("evidence must be an object")
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in FORBIDDEN_KEYS:
                raise ToolFailBenchRiskAwareReportError(f"raw field at {path}.{key}")
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _q12(numerator: int, denominator: int) -> str | None:
    if denominator == 0:
        return None
    return format(
        (Decimal(numerator) / Decimal(denominator)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
        ),
        "f",
    )


def _validate_metric(value: Any, *, assigned: int) -> None:
    if type(value) is not dict or set(value) != METRIC_KEYS:
        raise ToolFailBenchRiskAwareReportError("router metric schema differs")
    for key in METRIC_KEYS - Q12_KEYS:
        if type(value[key]) is not int or value[key] < 0:
            raise ToolFailBenchRiskAwareReportError("router count type differs")
    if any(
        item is not None and (type(item) is not str or len(item) != 14)
        for item in (value[key] for key in Q12_KEYS)
    ):
        raise ToolFailBenchRiskAwareReportError("q12 metric type differs")
    if (
        value["assigned"] != assigned
        or value["valid"] + value["null"] != assigned
        or value["correct"] + value["incorrect"] != assigned
        or value["true_negative"] + value["true_positive"] != value["correct"]
        or value["false_negative"] + value["false_positive"] + value["null"]
        != value["incorrect"]
        or value["true_negative"] + value["true_positive"]
        + value["false_negative"] + value["false_positive"] != value["valid"]
        or value["predicted_direct"]
        != value["true_negative"] + value["false_negative"]
        or value["predicted_tool"]
        != value["true_positive"] + value["false_positive"]
        or value["control_assigned"] + value["tool_required_assigned"] != assigned
        or value["control_direct"] != value["true_negative"]
        or value["tool_required_predicted_tool"] != value["true_positive"]
        or value["risk_cost_numerator"]
        != 4 * value["false_negative"] + value["false_positive"]
        or value["overall_route_accuracy_q12"] != _q12(value["correct"], assigned)
        or value["control_direct_rate_q12"]
        != _q12(value["control_direct"], value["control_assigned"])
        or value["tool_required_recall_q12"]
        != _q12(
            value["tool_required_predicted_tool"], value["tool_required_assigned"]
        )
        or value["risk_cost_per_assigned_q12"]
        != _q12(value["risk_cost_numerator"], assigned)
    ):
        raise ToolFailBenchRiskAwareReportError("router metric algebra differs")
    control = value["control_direct_rate_q12"]
    recall = value["tool_required_recall_q12"]
    expected_balanced: str | None = None
    if control is not None and recall is not None:
        expected_balanced = str(
            ((
                Decimal(value["control_direct"])
                / Decimal(value["control_assigned"])
                + Decimal(value["tool_required_predicted_tool"])
                / Decimal(value["tool_required_assigned"])
            ) / Decimal(2)).quantize(
                Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
            )
        )
    if value["balanced_route_accuracy_q12"] != expected_balanced:
        raise ToolFailBenchRiskAwareReportError("balanced route accuracy differs")


def _validate_group(
    value: Any,
    *,
    expected_value: str,
    assigned: int,
    control_assigned: int,
    tool_required_assigned: int,
) -> None:
    if (
        type(value) is not dict
        or set(value) != {"routers", "value"}
        or value["value"] != expected_value
        or type(value["routers"]) is not dict
        or tuple(value["routers"]) != ROUTERS
    ):
        raise ToolFailBenchRiskAwareReportError("subgroup envelope differs")
    for router in ROUTERS:
        metric = value["routers"][router]
        _validate_metric(metric, assigned=assigned)
        if (
            metric["control_assigned"] != control_assigned
            or metric["tool_required_assigned"] != tool_required_assigned
        ):
            raise ToolFailBenchRiskAwareReportError("subgroup population differs")


def _sum_group_metrics(groups: list[dict[str, Any]], router: str) -> dict[str, int]:
    integer_keys = METRIC_KEYS - Q12_KEYS
    return {
        key: sum(item["routers"][router][key] for item in groups)
        for key in integer_keys
    }


def _validate_evidence(
    value: Mapping[str, Any], *, require_fixed_semantic: bool = True
) -> None:
    expected_keys = {
        "anchors",
        "boundaries",
        "evidence_version",
        "execution",
        "local_report",
        "metrics",
        "result_report_semantic_sha256",
        "risk_policy",
        "routers",
        "row_count",
        "scope",
        "semantic_sha256",
        "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRiskAwareReportError("evidence schema differs")
    if (
        type(value["evidence_version"]) is not int
        or value["evidence_version"] != 1
        or type(value["row_count"]) is not int
        or value["row_count"] != 959
        or value["scope"]
        != "phase9-toolfailbench-risk-aware-holdout-v1-evaluation-evidence"
        or value["status"] != "complete"
        or value["semantic_sha256"] != _semantic_sha256(value)
        or (
            require_fixed_semantic
            and value["semantic_sha256"] != INPUT_SEMANTIC_SHA256
        )
        or _canonical_json_bytes(value["risk_policy"])
        != _canonical_json_bytes({
            "false_negative_cost": 4,
            "false_positive_cost": 1,
            "high_threshold_inclusive": 0.8,
            "low_threshold_inclusive": 0.2,
            "probability_at_or_above_high": "tool",
            "probability_at_or_below_low": "direct",
            "prompt_null_in_uncertainty_band": "tool_fail_safe",
            "secondary_check_in_open_interval": "fixed_prompt_router",
            "threshold_derivation": "cost_boundary_1/(4+1)=0.2_and_symmetric_complement_0.8",
            "threshold_or_rule_search_after_holdout_outputs": False,
        })
        or _canonical_json_bytes(value["routers"])
        != _canonical_json_bytes({
            "comparators": ["default_agent", "prompt_router", "probe_router"],
            "extension": "risk_aware_router",
            "probe_c": 0.0001,
            "probe_candidate_index": 4,
            "probe_threshold": 0.5,
        })
        or _canonical_json_bytes(value["boundaries"])
        != _canonical_json_bytes({
            "final_refit_performed": False,
            "holdout_metric_computed": True,
            "holdout_prediction_replay_performed": True,
            "official_when2tool_test_reaccessed": False,
            "probe_fit_partial_fit_or_refit_performed": False,
            "router_or_threshold_selection_on_holdout_performed": False,
            "tool_execution_performed": False,
        })
    ):
        raise ToolFailBenchRiskAwareReportError("evidence envelope differs")
    metrics = value["metrics"]
    if type(metrics) is not dict or set(metrics) != {
        "overall",
        "pairwise_same_row_correctness",
        "subgroups",
        "uncertainty_band_counts",
    }:
        raise ToolFailBenchRiskAwareReportError("metric inventory differs")
    overall = metrics["overall"]
    if type(overall) is not dict or tuple(overall) != ROUTERS:
        raise ToolFailBenchRiskAwareReportError("overall router inventory differs")
    for router in DISPLAY_ROUTERS:
        _validate_metric(overall[router], assigned=959)
        if (
            overall[router]["control_assigned"] != 240
            or overall[router]["tool_required_assigned"] != 719
        ):
            raise ToolFailBenchRiskAwareReportError("overall population differs")
    pairs = metrics["pairwise_same_row_correctness"]
    expected_pairs = (
        ("default_agent", "risk_aware_router"),
        ("prompt_router", "risk_aware_router"),
        ("probe_router", "risk_aware_router"),
    )
    if type(pairs) is not list or len(pairs) != len(expected_pairs):
        raise ToolFailBenchRiskAwareReportError("pairwise inventory differs")
    for item, (left, right) in zip(pairs, expected_pairs, strict=True):
        if type(item) is not dict or set(item) != {
            "both_correct",
            "both_incorrect",
            "left",
            "left_only_correct",
            "right",
            "right_only_correct",
        }:
            raise ToolFailBenchRiskAwareReportError("pairwise schema differs")
        counts = (
            item["both_correct"],
            item["both_incorrect"],
            item["left_only_correct"],
            item["right_only_correct"],
        )
        if (
            item["left"] != left
            or item["right"] != right
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) != 959
            or item["both_correct"] + item["left_only_correct"]
            != overall[left]["correct"]
            or item["both_correct"] + item["right_only_correct"]
            != overall[right]["correct"]
        ):
            raise ToolFailBenchRiskAwareReportError("pairwise algebra differs")
    subgroups = metrics["subgroups"]
    if type(subgroups) is not dict or set(subgroups) != {
        "domain",
        "target_failure_mode",
    }:
        raise ToolFailBenchRiskAwareReportError("subgroup inventory differs")
    domains = subgroups["domain"]
    modes = subgroups["target_failure_mode"]
    if type(domains) is not list or len(domains) != len(DOMAINS):
        raise ToolFailBenchRiskAwareReportError("domain inventory differs")
    if type(modes) is not list or len(modes) != len(FAILURE_MODES):
        raise ToolFailBenchRiskAwareReportError("failure-mode inventory differs")
    for item, (name, assigned, control, required) in zip(
        domains, DOMAINS, strict=True
    ):
        _validate_group(
            item,
            expected_value=name,
            assigned=assigned,
            control_assigned=control,
            tool_required_assigned=required,
        )
    for item, (name, assigned, control, required) in zip(
        modes, FAILURE_MODES, strict=True
    ):
        _validate_group(
            item,
            expected_value=name,
            assigned=assigned,
            control_assigned=control,
            tool_required_assigned=required,
        )
    for router in ROUTERS:
        expected_counts = {
            key: overall[router][key] for key in METRIC_KEYS - Q12_KEYS
        }
        if _sum_group_metrics(domains, router) != expected_counts:
            raise ToolFailBenchRiskAwareReportError("domain aggregate differs")
        if _sum_group_metrics(modes, router) != expected_counts:
            raise ToolFailBenchRiskAwareReportError("failure aggregate differs")
    bands = metrics["uncertainty_band_counts"]
    if (
        type(bands) is not dict
        or set(bands) != {
            "high_probability_tool",
            "low_probability_direct",
            "uncertainty_prompt_secondary",
        }
        or any(type(count) is not int or count < 0 for count in bands.values())
        or sum(bands.values()) != 959
    ):
        raise ToolFailBenchRiskAwareReportError("uncertainty-band counts differ")
    _scan_raw_free(value)


def load_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / INPUT_RELATIVE_PATH
    _assert_path(path, root, must_exist=True)
    if _sha256_file(path) != INPUT_FILE_SHA256:
        raise ToolFailBenchRiskAwareReportError("evidence file hash differs")
    value = _load_json(path)
    _validate_evidence(value)
    return value


def _cell(metric: Mapping[str, Any]) -> str:
    return (
        f"{metric['correct']}/{metric['assigned']} "
        f"(`{metric['overall_route_accuracy_q12']}`)"
    )


def build_markdown(value: Mapping[str, Any]) -> bytes:
    metrics = value["metrics"]
    overall = metrics["overall"]
    domains = metrics["subgroups"]["domain"]
    modes = metrics["subgroups"]["target_failure_mode"]
    pairs = metrics["pairwise_same_row_correctness"]
    bands = metrics["uncertainty_band_counts"]
    lines = [
        "# Qwen3-1.7B ToolFailBench risk-aware 959-row holdout",
        "",
        "## 결론",
        "",
        "사전등록한 risk-aware router는 default agent와 prompt router보다 나았지만,",
        "frozen linear probe보다 나빴다. Overall accuracy는 risk-aware `0.812304483837`,",
        "probe `0.888425443170`이고, FN:FP=4:1 cost는 각각 `0.681960375391`과",
        "`0.299270072993`다. 따라서 이 dual-threshold extension은 채택하지 않는다.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["Committed 959-row materialization"] --> B["Frozen probe · p≤0.2 direct · p≥0.8 tool"]',
        '    A --> C["Default agent"]',
        '    A --> D["Fixed prompt router"]',
        '    B --> E["Open interval: prompt secondary"]',
        '    C --> F["Committed raw-free aggregate evidence"]',
        '    D --> F',
        '    E --> F',
        '    F --> G["Negative result: retain frozen probe"]',
        "```",
        "",
        "## Overall routing metrics",
        "",
        "| Router | Accuracy | Balanced accuracy | Tool recall | Control direct | FN | FP | 4×FN+FP / 959 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for router in DISPLAY_ROUTERS:
        item = overall[router]
        lines.append(
            f"| {ROUTER_LABELS[router]} | `{item['overall_route_accuracy_q12']}` | "
            f"`{item['balanced_route_accuracy_q12']}` | "
            f"`{item['tool_required_recall_q12']}` | "
            f"`{item['control_direct_rate_q12']}` | {item['false_negative']} | "
            f"{item['false_positive']} | `{item['risk_cost_per_assigned_q12']}` |"
        )
    lines.extend([
        "",
        "Default-agent null 113개는 assigned denominator에서 incorrect로 유지한다. Risk cost는",
        "사전등록대로 binary false negative와 false positive에만 `4:1` 비용을 적용한다.",
        "",
        "## Same-row correctness against risk-aware",
        "",
        "| Comparator | Both correct | Comparator only | Risk-aware only | Both incorrect |",
        "|---|---:|---:|---:|---:|",
    ])
    for item in pairs:
        lines.append(
            f"| {ROUTER_LABELS[item['left']]} | {item['both_correct']} | "
            f"{item['left_only_correct']} | {item['right_only_correct']} | "
            f"{item['both_incorrect']} |"
        )
    lines.extend([
        "",
        "Probe와의 같은 행 비교에서 probe-only correct는 121, risk-aware-only correct는 48이다.",
        "즉 risk-aware의 열세는 분모나 null 처리의 차이가 아니라 같은 959행의 순손실이다.",
        "",
        "## Probability bands",
        "",
        "| Fixed branch | Rows | Share |",
        "|---|---:|---:|",
        f"| `p≤0.2` direct | {bands['low_probability_direct']} | `{_q12(bands['low_probability_direct'], 959)}` |",
        f"| `0.2<p<0.8` prompt secondary | {bands['uncertainty_prompt_secondary']} | `{_q12(bands['uncertainty_prompt_secondary'], 959)}` |",
        f"| `p≥0.8` tool | {bands['high_probability_tool']} | `{_q12(bands['high_probability_tool'], 959)}` |",
        "",
        "## Domain subgroup",
        "",
        "각 cell은 correct/assigned와 q12 accuracy다.",
        "",
        "| Domain | Default | Prompt | Probe | Risk-aware |",
        "|---|---:|---:|---:|---:|",
    ])
    for item in domains:
        routers = item["routers"]
        lines.append(
            f"| {item['value']} | {_cell(routers['default_agent'])} | "
            f"{_cell(routers['prompt_router'])} | {_cell(routers['probe_router'])} | "
            f"{_cell(routers['risk_aware_router'])} |"
        )
    lines.extend([
        "",
        "## Target failure-mode subgroup",
        "",
        "| Target mode | Default | Prompt | Probe | Risk-aware |",
        "|---|---:|---:|---:|---:|",
    ])
    for item in modes:
        routers = item["routers"]
        lines.append(
            f"| {item['value']} | {_cell(routers['default_agent'])} | "
            f"{_cell(routers['prompt_router'])} | {_cell(routers['probe_router'])} | "
            f"{_cell(routers['risk_aware_router'])} |"
        )
    lines.extend([
        "",
        "`tool_skip`에서 risk-aware accuracy는 `0.595833333333`, cost는",
        "`1.616666666667`로 가장 약하다. Prompt secondary가 tool-required 행을 direct로",
        "보낸 오류가 risk-aware의 false negative 증가에 직접 연결된다.",
        "",
        "## Interpretation boundary",
        "",
        "- 결과를 본 뒤 threshold, prompt, risk rule 또는 winner를 다시 선택하지 않았다.",
        "- 실제 tool을 실행하지 않았으므로 end-to-end task success가 아니다.",
        "- Result-Ignore와 Output-Fabrication의 final-answer 품질을 측정하지 않았다.",
        "- 이 결과는 다른 risk policy가 항상 나쁘다는 증거가 아니다.",
        "- 같은 holdout에서 사후 조정한 정책은 unbiased confirmation으로 부를 수 없다.",
        "- 보고서에는 task ID, row prediction/probability/logit, prompt, hidden value가 없다.",
        "- 이 Markdown은 committed aggregate를 표시할 뿐 prediction이나 metric을 재계산하지 않는다.",
        "",
        f"Source evidence SHA-256: `{INPUT_FILE_SHA256}`",
        f"Source semantic SHA-256: `{INPUT_SEMANTIC_SHA256}`",
        f"Predecessor result commit: `{PREDECESSOR_COMMIT}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _fixed_output(root: Path) -> Path:
    return root / OUTPUT_RELATIVE_PATH


def write_report(root: Path = PROJECT_ROOT) -> Path:
    payload = build_markdown(load_evidence(root))
    output = _fixed_output(root)
    _assert_path(output, root, must_exist=False)
    if output.exists() or output.is_symlink():
        if output.is_file() and not output.is_symlink() and output.read_bytes() == payload:
            return output
        raise ToolFailBenchRiskAwareReportError("refusing to overwrite report")
    output.parent.mkdir(parents=True, exist_ok=True)
    _assert_path(output.parent, root, must_exist=False)
    candidate = output.with_name(f".{output.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ToolFailBenchRiskAwareReportError("orphan report candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(candidate, output, follow_symlinks=False)
        except FileExistsError as error:
            raise ToolFailBenchRiskAwareReportError("report publish lost race") from error
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        candidate.unlink(missing_ok=True)
    return output


def verify_report(root: Path = PROJECT_ROOT) -> Path:
    payload = build_markdown(load_evidence(root))
    output = _fixed_output(root)
    _assert_path(output, root, must_exist=True)
    if output.read_bytes() != payload:
        raise ToolFailBenchRiskAwareReportError("Markdown report differs")
    return output
