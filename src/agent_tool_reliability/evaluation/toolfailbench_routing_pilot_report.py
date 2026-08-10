"""Render the committed ToolFailBench routing-only pilot as fixed Markdown."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot.v2.json"
)
OUTPUT_RELATIVE_PATH = (
    "experiments/external_validation/"
    "qwen3_1_7b_toolfailbench_routing_pilot.v2.md"
)
INPUT_FILE_SHA256 = (
    "bbf1610c5f0ace9e81860801d5d4adda4be505b013cc942584c0677d1c7634d9"
)
INPUT_SEMANTIC_SHA256 = (
    "073d9059b04f1a96bea0fdc2347b424d157104e5260edfbee0d55de93d5caaac"
)
PREDECESSOR_COMMIT = "123f6c37eed52e79057d9448bfc176e6a13f4ccc"
ROUTERS = ("default_agent", "probe_router", "prompt_router")
ROUTER_LABELS = {
    "default_agent": "Default agent",
    "probe_router": "Frozen probe",
    "prompt_router": "Prompt router",
}
DOMAINS = ("cybersecurity", "finance", "legal", "medical", "real_estate")
FAILURE_MODES = ("control", "output_fabrication", "result_ignore", "tool_skip")
METRIC_KEYS = {
    "assigned", "balanced_route_accuracy_q12", "control_assigned",
    "control_direct", "control_direct_rate_q12", "correct", "incorrect",
    "null", "overall_route_accuracy_q12", "predicted_direct",
    "predicted_tool", "tool_required_assigned",
    "tool_required_predicted_tool", "tool_required_recall_q12", "valid",
}
FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "prediction", "predictions", "probabilities", "prompt",
    "prompts", "records", "row_ids", "task_id", "task_ids", "token_ids",
    "tool_payload",
}


class ToolFailBenchRoutingPilotReportError(RuntimeError):
    """The committed evidence or deterministic Markdown differs."""


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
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
        raise ToolFailBenchRoutingPilotReportError("report path escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise ToolFailBenchRoutingPilotReportError("report path contains symlink")
    if must_exist and not path.is_file():
        raise ToolFailBenchRoutingPilotReportError("required regular file is absent")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchRoutingPilotReportError(f"cannot read evidence: {error}") from error
    if type(value) is not dict:
        raise ToolFailBenchRoutingPilotReportError("evidence must be an object")
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in FORBIDDEN_KEYS:
                raise ToolFailBenchRoutingPilotReportError(f"raw field at {path}.{key}")
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _q12(numerator: int, denominator: int) -> str | None:
    if denominator == 0:
        return None
    return str(
        (Decimal(numerator) / Decimal(denominator)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
        )
    )


def _validate_router_metric(value: Any, *, assigned: int) -> None:
    if type(value) is not dict or set(value) != METRIC_KEYS:
        raise ToolFailBenchRoutingPilotReportError("router metric schema differs")
    integer_keys = METRIC_KEYS - {
        "balanced_route_accuracy_q12", "control_direct_rate_q12",
        "overall_route_accuracy_q12", "tool_required_recall_q12",
    }
    if any(type(value[key]) is not int or value[key] < 0 for key in integer_keys):
        raise ToolFailBenchRoutingPilotReportError("router count type differs")
    if (
        value["assigned"] != assigned
        or value["valid"] + value["null"] != assigned
        or value["predicted_tool"] + value["predicted_direct"] != value["valid"]
        or value["correct"] + value["incorrect"] != assigned
        or value["control_assigned"] + value["tool_required_assigned"] != assigned
        or value["control_direct"] > value["control_assigned"]
        or value["tool_required_predicted_tool"] > value["tool_required_assigned"]
        or value["overall_route_accuracy_q12"] != _q12(value["correct"], assigned)
        or value["control_direct_rate_q12"]
        != _q12(value["control_direct"], value["control_assigned"])
        or value["tool_required_recall_q12"]
        != _q12(
            value["tool_required_predicted_tool"], value["tool_required_assigned"]
        )
    ):
        raise ToolFailBenchRoutingPilotReportError("router metric algebra differs")
    control = value["control_direct_rate_q12"]
    recall = value["tool_required_recall_q12"]
    expected_balanced: str | None = None
    if control is not None and recall is not None:
        balanced = (
            Decimal(value["control_direct"]) / Decimal(value["control_assigned"])
            + Decimal(value["tool_required_predicted_tool"])
            / Decimal(value["tool_required_assigned"])
        ) / Decimal(2)
        expected_balanced = str(
            balanced.quantize(
                Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
            )
        )
    if value["balanced_route_accuracy_q12"] != expected_balanced:
        raise ToolFailBenchRoutingPilotReportError("balanced route accuracy differs")


def _validate_group(
    value: Any, *, expected_value: str, assigned: int,
    control_assigned: int, tool_required_assigned: int,
) -> None:
    if (
        type(value) is not dict
        or set(value) != {"routers", "value"}
        or value["value"] != expected_value
        or type(value["routers"]) is not dict
        or tuple(value["routers"]) != ROUTERS
    ):
        raise ToolFailBenchRoutingPilotReportError("subgroup envelope differs")
    for router in ROUTERS:
        metric = value["routers"][router]
        _validate_router_metric(metric, assigned=assigned)
        if (
            metric["control_assigned"] != control_assigned
            or metric["tool_required_assigned"] != tool_required_assigned
        ):
            raise ToolFailBenchRoutingPilotReportError("subgroup population differs")


def _validate_evidence(
    value: Mapping[str, Any], *, require_fixed_semantic: bool = True
) -> None:
    expected_keys = {
        "anchors", "boundaries", "evidence_version", "execution", "metrics",
        "population", "report", "report_semantic_sha256", "scope", "selection",
        "semantic_sha256", "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRoutingPilotReportError("evidence schema differs")
    if (
        type(value["evidence_version"]) is not int
        or value["evidence_version"] != 1
        or value["scope"] != "phase8-toolfailbench-routing-pilot-evaluation-v2-evidence"
        or value["status"] != "complete"
        or value["semantic_sha256"] != _semantic_sha256(value)
        or (require_fixed_semantic and value["semantic_sha256"] != INPUT_SEMANTIC_SHA256)
        or _canonical_json_bytes(value["population"])
        != _canonical_json_bytes({
            "control_rows": 10, "pilot_rows": 40, "tool_required_rows": 30,
        })
        or _canonical_json_bytes(value["selection"])
        != _canonical_json_bytes({
            "probe_c": 0.0001, "probe_candidate_index": 4,
            "probe_threshold": 0.5, "winner_selected": False,
        })
        or _canonical_json_bytes(value["boundaries"])
        != _canonical_json_bytes({
            "descriptive_pilot_only": True,
            "full_999_row_external_result": False,
            "metric_computed": True,
            "prediction_replay_performed": True,
            "probe_fit_or_refit_performed": False,
            "result_ignore_or_output_fabrication_final_answer_detection": False,
            "router_or_threshold_selection_performed": False,
            "tool_execution_performed": False,
        })
    ):
        raise ToolFailBenchRoutingPilotReportError("evidence envelope differs")
    metrics = value["metrics"]
    if type(metrics) is not dict or set(metrics) != {
        "overall", "pairwise_same_row_correctness", "subgroups"
    }:
        raise ToolFailBenchRoutingPilotReportError("metric inventory differs")
    overall = metrics["overall"]
    if type(overall) is not dict or tuple(overall) != ROUTERS:
        raise ToolFailBenchRoutingPilotReportError("overall router inventory differs")
    for router in ROUTERS:
        _validate_router_metric(overall[router], assigned=40)
        if (
            overall[router]["control_assigned"] != 10
            or overall[router]["tool_required_assigned"] != 30
        ):
            raise ToolFailBenchRoutingPilotReportError("overall population differs")
    pairs = metrics["pairwise_same_row_correctness"]
    expected_pairs = (
        ("default_agent", "probe_router"),
        ("default_agent", "prompt_router"),
        ("probe_router", "prompt_router"),
    )
    if type(pairs) is not list or len(pairs) != len(expected_pairs):
        raise ToolFailBenchRoutingPilotReportError("pairwise inventory differs")
    for item, (left, right) in zip(pairs, expected_pairs, strict=True):
        if type(item) is not dict or set(item) != {
            "both_correct", "both_incorrect", "left", "left_only_correct",
            "right", "right_only_correct",
        }:
            raise ToolFailBenchRoutingPilotReportError("pairwise schema differs")
        counts = (
            item["both_correct"], item["both_incorrect"],
            item["left_only_correct"], item["right_only_correct"],
        )
        if (
            item["left"] != left
            or item["right"] != right
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) != 40
            or item["both_correct"] + item["left_only_correct"]
            != overall[left]["correct"]
            or item["both_correct"] + item["right_only_correct"]
            != overall[right]["correct"]
        ):
            raise ToolFailBenchRoutingPilotReportError("pairwise algebra differs")
    subgroups = metrics["subgroups"]
    if type(subgroups) is not dict or set(subgroups) != {"domain", "target_failure_mode"}:
        raise ToolFailBenchRoutingPilotReportError("subgroup inventory differs")
    domains = subgroups["domain"]
    modes = subgroups["target_failure_mode"]
    if type(domains) is not list or len(domains) != 5 or type(modes) is not list or len(modes) != 4:
        raise ToolFailBenchRoutingPilotReportError("subgroup population differs")
    for item, domain in zip(domains, DOMAINS, strict=True):
        _validate_group(
            item, expected_value=domain, assigned=8,
            control_assigned=2, tool_required_assigned=6,
        )
    for item, mode in zip(modes, FAILURE_MODES, strict=True):
        control = 10 if mode == "control" else 0
        _validate_group(
            item, expected_value=mode, assigned=10,
            control_assigned=control, tool_required_assigned=10 - control,
        )
    _scan_raw_free(value)


def load_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / INPUT_RELATIVE_PATH
    _assert_path(path, root, must_exist=True)
    if _sha256_file(path) != INPUT_FILE_SHA256:
        raise ToolFailBenchRoutingPilotReportError("evidence file hash differs")
    value = _load_json(path)
    _validate_evidence(value)
    return value


def _router_metric_cell(metric: Mapping[str, Any]) -> str:
    return f"{metric['correct']}/{metric['assigned']} (`{metric['overall_route_accuracy_q12']}`)"


def build_markdown(value: Mapping[str, Any]) -> bytes:
    metrics = value["metrics"]
    overall = metrics["overall"]
    domains = metrics["subgroups"]["domain"]
    modes = metrics["subgroups"]["target_failure_mode"]
    pairs = metrics["pairwise_same_row_correctness"]
    lines = [
        "# Qwen3-1.7B ToolFailBench routing-only pilot v2",
        "",
        "## 결론",
        "",
        "사전 고정한 40행에서 frozen linear probe의 overall route accuracy는 **35/40 (`0.875000000000`)**였다.",
        "같은 행의 default agent는 **26/40 (`0.650000000000`)**, prompt router는",
        "**29/40 (`0.725000000000`)**였다. 이는 descriptive routing-only pilot이며 winner 선택이 아니다.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["Recovered 40-row materialization"] --> B["Frozen probe candidate 4 · C=0.0001 · threshold=0.5"]',
        '    A --> C["Default-agent route"]',
        '    A --> D["Prompt-router route"]',
        '    B --> E["No-fit same-row routing metrics"]',
        '    C --> E',
        '    D --> E',
        '    E --> F["Raw-free aggregate evidence"]',
        "```",
        "",
        "## Overall routing metrics",
        "",
        "| Router | Correct / assigned | Balanced route accuracy | Tool-required recall | Control direct rate | Valid | Null |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for router in ROUTERS:
        item = overall[router]
        lines.append(
            f"| {ROUTER_LABELS[router]} | {item['correct']}/{item['assigned']} (`{item['overall_route_accuracy_q12']}`) | "
            f"`{item['balanced_route_accuracy_q12']}` | `{item['tool_required_recall_q12']}` | "
            f"`{item['control_direct_rate_q12']}` | {item['valid']} | {item['null']} |"
        )
    lines.extend([
        "",
        "Assigned denominator 40에는 null도 incorrect로 남는다. 따라서 default agent의 valid 36행만으로 분모를",
        "줄이지 않았다.",
        "",
        "## Same-row correctness",
        "",
        "| Left | Right | Both correct | Left only | Right only | Both incorrect |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for item in pairs:
        lines.append(
            f"| {ROUTER_LABELS[item['left']]} | {ROUTER_LABELS[item['right']]} | "
            f"{item['both_correct']} | {item['left_only_correct']} | "
            f"{item['right_only_correct']} | {item['both_incorrect']} |"
        )
    lines.extend([
        "",
        "## Domain subgroup",
        "",
        "각 cell은 correct/assigned와 q12 overall route accuracy다.",
        "",
        "| Domain | Default agent | Frozen probe | Prompt router |",
        "|---|---:|---:|---:|",
    ])
    for item in domains:
        routers = item["routers"]
        lines.append(
            f"| {item['value']} | {_router_metric_cell(routers['default_agent'])} | "
            f"{_router_metric_cell(routers['probe_router'])} | "
            f"{_router_metric_cell(routers['prompt_router'])} |"
        )
    lines.extend([
        "",
        "## Target failure-mode subgroup",
        "",
        "| Target mode | Default agent | Frozen probe | Prompt router |",
        "|---|---:|---:|---:|",
    ])
    for item in modes:
        routers = item["routers"]
        lines.append(
            f"| {item['value']} | {_router_metric_cell(routers['default_agent'])} | "
            f"{_router_metric_cell(routers['probe_router'])} | "
            f"{_router_metric_cell(routers['prompt_router'])} |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "- 40행은 deterministic stratified pilot이며 full 999-row population-weighted estimate가 아니다.",
        "- Tool을 실행하지 않았으므로 route adequacy만 측정했고 end-to-end task success를 측정하지 않았다.",
        "- Result-Ignore와 Output-Fabrication의 실제 final answer를 판정하지 않았다.",
        "- Frozen probe는 train-only scaler와 candidate 4를 그대로 사용했고 fit/refit/threshold search는 0회다.",
        "- 세 router를 모두 보고하며 이 결과로 winner를 선택하거나 policy를 변경하지 않는다.",
        "- 보고서와 source evidence에는 task ID, row prediction, probability, logit, prompt, hidden value가 없다.",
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
        raise ToolFailBenchRoutingPilotReportError("refusing to overwrite report")
    output.parent.mkdir(parents=True, exist_ok=True)
    _assert_path(output.parent, root, must_exist=False)
    candidate = output.with_name(f".{output.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ToolFailBenchRoutingPilotReportError("orphan report candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(candidate, output, follow_symlinks=False)
        except FileExistsError as error:
            raise ToolFailBenchRoutingPilotReportError("report publish lost race") from error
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
        raise ToolFailBenchRoutingPilotReportError("Markdown report differs")
    return output
