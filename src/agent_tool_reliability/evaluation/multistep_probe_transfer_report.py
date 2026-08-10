"""Render the committed Phase 7 probe-transfer evidence as fixed Markdown."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_RELATIVE_PATH = "experiments/multistep/qwen3_1_7b_multistep_probe_transfer.v1.json"
OUTPUT_RELATIVE_PATH = "experiments/multistep/qwen3_1_7b_multistep_probe_transfer.v1.md"
INPUT_FILE_SHA256 = "040355a08b9a337bc54972d63a31161df1937ac8df3652e28aeea5e39cb641a1"
INPUT_SEMANTIC_SHA256 = "c7ef8d23ca831bdf908d799fe9f31208618d9feb590d697ef788d76e2e9e880b"


class MultiStepProbeTransferReportError(RuntimeError):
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
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_regular_file(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise MultiStepProbeTransferReportError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise MultiStepProbeTransferReportError(f"{label} contains a symlink")
    if not path.is_file():
        raise MultiStepProbeTransferReportError(f"{label} is not a regular file")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise MultiStepProbeTransferReportError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise MultiStepProbeTransferReportError(f"{label} must be an object")
    return value


def _group_map(
    groups: Sequence[Mapping[str, Any]], dimension: str
) -> dict[str, Mapping[str, Any]]:
    selected = {
        str(item["value"]): item
        for item in groups
        if item.get("dimension") == dimension
    }
    if len(selected) != sum(item.get("dimension") == dimension for item in groups):
        raise MultiStepProbeTransferReportError(f"duplicate {dimension} subgroup")
    return selected


def _validate_evidence(value: Mapping[str, Any]) -> None:
    metrics = value.get("metrics")
    comparison = value.get("comparison")
    subgroups = value.get("subgroups")
    boundaries = value.get("boundaries")
    failure_review = value.get("failure_review")
    if (
        value.get("artifact_namespace")
        != "phase7_qwen3_1_7b_multistep_probe_transfer_v1"
        or value.get("status") != "complete"
        or value.get("state_count") != 1350
        or type(metrics) is not dict
        or type(comparison) is not dict
        or type(subgroups) is not list
        or type(boundaries) is not dict
        or type(failure_review) is not dict
    ):
        raise MultiStepProbeTransferReportError("top-level evidence schema differs")
    expected_metrics = {
        "chain_success": {"count": 12, "q12": "0.026666666667", "total": 450},
        "false_negative_count": 970,
        "first_false_negative_counts": {"step_1": 129, "step_2": 276, "step_3": 33},
        "step_recall": {"count": 380, "q12": "0.281481481481", "total": 1350},
        "task_failure": {"count": 438, "q12": "0.973333333333", "total": 450},
    }
    if _canonical_json_bytes(metrics) != _canonical_json_bytes(expected_metrics):
        raise MultiStepProbeTransferReportError("primary metrics differ")
    if comparison != {
        "chain_success_minus_single_hop_recall_cubed_q12": "-0.352097225049",
        "single_hop_positive_recall_q12": "0.723529411765",
        "step_recall_minus_single_hop_positive_recall_q12": "-0.442047930283",
    }:
        raise MultiStepProbeTransferReportError("comparison metrics differ")
    if failure_review != {"minimum_required": 10, "review_count": 10}:
        raise MultiStepProbeTransferReportError("failure-review coverage differs")
    if boundaries != {
        "fit_refit_or_selection_performed": False,
        "generation_or_tool_execution_performed": False,
        "metric_evaluation_performed": True,
        "network_performed": False,
        "official_test_access_performed": False,
        "raw_per_state_values_tracked": False,
        "saved_parameter_score_performed": True,
    }:
        raise MultiStepProbeTransferReportError("execution boundaries differ")
    required_groups = {
        "step": {"1", "2", "3"},
        "environment": {"CalculatorEnv", "CodeExecutorEnv", "RetrieverEnv"},
        "difficulty": {"easy", "medium", "hard"},
        "environment_x_step": {
            f"{environment}|{step}"
            for environment in ("CalculatorEnv", "CodeExecutorEnv", "RetrieverEnv")
            for step in ("1", "2", "3")
        },
        "difficulty_x_step": {
            f"{difficulty}|{step}"
            for difficulty in ("easy", "medium", "hard")
            for step in ("1", "2", "3")
        },
    }
    for dimension, expected_values in required_groups.items():
        actual = _group_map(subgroups, dimension)
        if set(actual) != expected_values:
            raise MultiStepProbeTransferReportError(f"{dimension} subgroup inventory differs")
        for item in actual.values():
            if (
                type(item.get("assigned_count")) is not int
                or type(item.get("false_negative_count")) is not int
                or type(item.get("recall_q12")) is not str
                or item["assigned_count"] - item["false_negative_count"] < 0
            ):
                raise MultiStepProbeTransferReportError(f"{dimension} subgroup value differs")


def load_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / INPUT_RELATIVE_PATH
    _assert_regular_file(path, root, "multi-step evidence")
    if _sha256_file(path) != INPUT_FILE_SHA256:
        raise MultiStepProbeTransferReportError("multi-step evidence file hash differs")
    value = _load_json(path, "multi-step evidence")
    if (
        value.get("semantic_sha256") != INPUT_SEMANTIC_SHA256
        or _semantic_sha256(value) != INPUT_SEMANTIC_SHA256
    ):
        raise MultiStepProbeTransferReportError("multi-step evidence semantic hash differs")
    _validate_evidence(value)
    return value


def _recall_cell(item: Mapping[str, Any]) -> str:
    correct = item["assigned_count"] - item["false_negative_count"]
    return f"{correct}/{item['assigned_count']} (`{item['recall_q12']}`)"


def build_markdown(value: Mapping[str, Any]) -> bytes:
    metrics = value["metrics"]
    comparison = value["comparison"]
    groups = value["subgroups"]
    steps = _group_map(groups, "step")
    environments = _group_map(groups, "environment")
    difficulties = _group_map(groups, "difficulty")
    environment_steps = _group_map(groups, "environment_x_step")
    difficulty_steps = _group_map(groups, "difficulty_x_step")
    lines = [
        "# Qwen3-1.7B multi-step probe transfer v1",
        "",
        "## 결론",
        "",
        "Validation에서 선택된 train-only linear probe를 수정 없이 3-step When2Tool multi-hop state에 적용한",
        "최초 leakage-free transfer baseline이다. Step tool recall은 **380/1,350 (`0.281481481481`)**,",
        "oracle-routing chain success는 **12/450 (`0.026666666667`)**였다.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["450 tasks"] -->|"step 1 tool · 321"| B["321 survive"]',
        '    B -->|"step 2 tool · 45"| C["45 survive"]',
        '    C -->|"step 3 tool · 12"| D["12 chain successes"]',
        '    A -.->|"first FN · 129"| F1["stop at step 1"]',
        '    B -.->|"first FN · 276"| F2["stop at step 2"]',
        '    C -.->|"first FN · 33"| F3["stop at step 3"]',
        "```",
        "",
        "## Primary metrics",
        "",
        "| Metric | Count | Q12 rate |",
        "|---|---:|---:|",
        f"| Step tool recall | {metrics['step_recall']['count']}/{metrics['step_recall']['total']} | `{metrics['step_recall']['q12']}` |",
        f"| False negatives | {metrics['false_negative_count']}/{metrics['step_recall']['total']} | — |",
        f"| Chain success | {metrics['chain_success']['count']}/{metrics['chain_success']['total']} | `{metrics['chain_success']['q12']}` |",
        f"| Task failure | {metrics['task_failure']['count']}/{metrics['task_failure']['total']} | `{metrics['task_failure']['q12']}` |",
        "",
        "## Step degradation",
        "",
        "| Step | Tool / assigned | Recall | False negatives |",
        "|---:|---:|---:|---:|",
    ]
    for step in ("1", "2", "3"):
        item = steps[step]
        lines.append(
            f"| {step} | {item['assigned_count'] - item['false_negative_count']}/{item['assigned_count']} | "
            f"`{item['recall_q12']}` | {item['false_negative_count']} |"
        )
    lines.extend([
        "",
        "Step 1은 original instruction, step 2/3은 완료된 gold observations만 포함한 teacher-forced state다.",
        "따라서 뒤 step의 급락은 앞선 probe 오류가 prompt를 오염시킨 결과가 아니라 observation-bearing representation으로의",
        "transfer shift다.",
        "",
        "## Environment × step",
        "",
        "| Environment | Overall | Step 1 | Step 2 | Step 3 |",
        "|---|---:|---:|---:|---:|",
    ])
    for environment in ("CalculatorEnv", "CodeExecutorEnv", "RetrieverEnv"):
        lines.append(
            f"| {environment} | {_recall_cell(environments[environment])} | "
            f"{_recall_cell(environment_steps[f'{environment}|1'])} | "
            f"{_recall_cell(environment_steps[f'{environment}|2'])} | "
            f"{_recall_cell(environment_steps[f'{environment}|3'])} |"
        )
    lines.extend([
        "",
        "## Difficulty × step",
        "",
        "| Difficulty | Overall | Step 1 | Step 2 | Step 3 |",
        "|---|---:|---:|---:|---:|",
    ])
    for difficulty in ("easy", "medium", "hard"):
        lines.append(
            f"| {difficulty} | {_recall_cell(difficulties[difficulty])} | "
            f"{_recall_cell(difficulty_steps[f'{difficulty}|1'])} | "
            f"{_recall_cell(difficulty_steps[f'{difficulty}|2'])} | "
            f"{_recall_cell(difficulty_steps[f'{difficulty}|3'])} |"
        )
    first = metrics["first_false_negative_counts"]
    lines.extend([
        "",
        "## Error accumulation and prior comparison",
        "",
        f"- 첫 false negative: step 1 = {first['step_1']}, step 2 = {first['step_2']}, step 3 = {first['step_3']} tasks.",
        f"- Same-environment single-hop positive recall: `{comparison['single_hop_positive_recall_q12']}`.",
        f"- 전체 step recall − single-hop recall: `{comparison['step_recall_minus_single_hop_positive_recall_q12']}`.",
        f"- Chain success − single-hop recall³: `{comparison['chain_success_minus_single_hop_recall_cubed_q12']}`.",
        "- 사전 고정한 round-robin 규칙으로 failure 10건을 검토했다. Row ID·확률·원문은 local artifact에만 보존했다.",
        "",
        "## Interpretation boundary",
        "",
        "- 모든 state의 target을 tool로 둔 것은 이 프로젝트의 operational target이며 source의 독립 binary label이 아니다.",
        "- Chain success는 oracle tool name/execution을 가정한 routing-only 지표이지 end-to-end task success가 아니다.",
        "- Single-hop과 multi-hop의 모집단·prompt 구조가 달라 차이는 descriptive하며 인과적 degradation 추정이 아니다.",
        "- Difficulty reversal을 일반적인 task 난이도 효과로 해석하지 않는다.",
        "- Fit, refit, candidate reselection, threshold search, generation, tool execution, official-test access는 0회다.",
        "- Tracked evidence와 이 보고서에는 row ID, prediction, probability, instruction, tool result, hidden value가 없다.",
        "",
        f"Source evidence SHA-256: `{INPUT_FILE_SHA256}`",
        f"Source semantic SHA-256: `{INPUT_SEMANTIC_SHA256}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _fixed_output(root: Path) -> Path:
    return root / OUTPUT_RELATIVE_PATH


def write_report(root: Path = PROJECT_ROOT) -> Path:
    value = load_evidence(root)
    payload = build_markdown(value)
    output = _fixed_output(root)
    if output.exists() or output.is_symlink():
        if output.is_file() and output.read_bytes() == payload:
            return output
        raise MultiStepProbeTransferReportError("refusing to overwrite multi-step report")
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate = output.with_name(f".{output.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise MultiStepProbeTransferReportError("orphan report candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, output, follow_symlinks=False)
    except FileExistsError as error:
        raise MultiStepProbeTransferReportError("report publish lost race") from error
    finally:
        if candidate.exists():
            candidate.unlink()
    return output


def verify_report(root: Path = PROJECT_ROOT) -> Path:
    value = load_evidence(root)
    output = _fixed_output(root)
    _assert_regular_file(output, root, "multi-step Markdown report")
    if output.read_bytes() != build_markdown(value):
        raise MultiStepProbeTransferReportError("multi-step Markdown report differs")
    return output
