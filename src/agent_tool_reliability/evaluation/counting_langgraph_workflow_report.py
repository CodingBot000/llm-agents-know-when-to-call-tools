"""Deterministically render the committed workflow evidence as Markdown."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from agent_tool_reliability.evaluation.counting_langgraph_workflow_contract import (
    canonical_json_bytes,
    semantic_sha256,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_RELATIVE_PATH = "experiments/workflows/counting_env_langgraph_replay.v1.json"
OUTPUT_RELATIVE_PATH = "experiments/workflows/counting_env_langgraph_replay.v1.md"
INPUT_FILE_SHA256 = "f45e3d771f9b4038ed8359e5cfe069be7f21c6a0b94478ee9503454ac963a4b1"
INPUT_SEMANTIC_SHA256 = "a43703098c1a3a761e7b45fc75ba74385a385713d2173087df1c3e6f182e3a9f"


class CountingLangGraphWorkflowReportError(RuntimeError):
    """The committed evidence or deterministic report differs."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_file(path: Path, root: Path, label: str) -> None:
    relative = path.absolute().relative_to(root.absolute())
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingLangGraphWorkflowReportError(f"{label} contains a symlink")
    if not path.is_file():
        raise CountingLangGraphWorkflowReportError(f"{label} is not a file")


def load_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / INPUT_RELATIVE_PATH
    _assert_file(path, root, "workflow evidence")
    if _sha256_file(path) != INPUT_FILE_SHA256:
        raise CountingLangGraphWorkflowReportError("workflow evidence file hash differs")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        type(value) is not dict
        or value.get("semantic_sha256") != INPUT_SEMANTIC_SHA256
        or semantic_sha256(value) != INPUT_SEMANTIC_SHA256
    ):
        raise CountingLangGraphWorkflowReportError("workflow evidence semantic hash differs")
    metrics = value.get("metrics")
    if type(metrics) is not dict or metrics.get("assigned_count") != 55:
        raise CountingLangGraphWorkflowReportError("workflow metrics differ")
    if metrics.get("route_counts") != {"direct": 42, "tool": 13}:
        raise CountingLangGraphWorkflowReportError("workflow route counts differ")
    if metrics.get("success_count") != 48 or metrics.get("failure_count") != 7:
        raise CountingLangGraphWorkflowReportError("workflow success counts differ")
    if metrics.get("outcome_counts") != {
        "direct-failure": 7, "direct-success": 35, "tool-success": 13,
    }:
        raise CountingLangGraphWorkflowReportError("workflow outcomes differ")
    return value


def build_markdown(value: Mapping[str, Any]) -> bytes:
    metrics = value["metrics"]
    difficulty = {item["value"]: item for item in metrics["difficulty"]}
    lines = [
        "# CountingEnv LangGraph workflow replay v1",
        "",
        "이 보고서는 committed raw-free evidence를 결정적으로 렌더링한다. Threshold나 model을 다시 선택하지",
        "않고, 기존 threshold `0.5` decision과 frozen action outcome을 LangGraph state transition으로 replay한",
        "integration 결과다. 새 unbiased performance estimate 또는 live end-to-end agent 결과가 아니다.",
        "",
        "```mermaid",
        "flowchart TD",
        '    S["START"] --> V["validate_input"]',
        '    V --> R["route"]',
        '    R -->|"probe=0 · 42"| D["direct_answer"]',
        '    R -->|"probe=1 · 13"| T["tool_result"]',
        '    T -->|"success · 13"| F["finalize"]',
        '    T -->|"failure · 0"| A["fallback_abstain"]',
        '    A --> F',
        '    D --> F',
        '    F --> E["END"]',
        "```",
        "",
        "## Aggregate",
        "",
        "| assigned | success | failure | direct | tool | retries |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {metrics['assigned_count']} | {metrics['success_count']} | {metrics['failure_count']} | {metrics['route_counts']['direct']} | {metrics['route_counts']['tool']} | 0 |",
        "",
        "| outcome | count |",
        "|---|---:|",
    ]
    for name in ("direct-success", "direct-failure", "tool-success", "tool-failure-abstain"):
        lines.append(f"| `{name}` | {metrics['outcome_counts'].get(name, 0)} |")
    lines.extend(["", "## Difficulty", "", "| difficulty | assigned | success | failure | direct | tool |", "|---|---:|---:|---:|---:|---:|"])
    for name in ("easy", "medium", "hard"):
        item = difficulty[name]
        lines.append(
            f"| {name} | {item['assigned_count']} | {item['success_count']} | {item['failure_count']} | "
            f"{item['route_counts'].get('direct', 0)} | {item['route_counts'].get('tool', 0)} |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "- `direct-failure=7`을 결과를 본 뒤 tool route로 바꾸지 않았다.",
        "- Production tool route 13개는 모두 frozen pilot observation에서 success였으므로 fallback은 0회였다.",
        "- Fallback path 자체는 사전등록 후 synthetic test에서 검증했다.",
        "- Model generation, tool execution, threshold/model selection, official-test access는 이 replay에서 0회다.",
        "- Tracked evidence에는 row ID, label, node trace, prompt/answer/tool result가 없다.",
        "",
        f"Source evidence SHA-256: `{INPUT_FILE_SHA256}`",
        f"Source semantic SHA-256: `{INPUT_SEMANTIC_SHA256}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def write_report(root: Path = PROJECT_ROOT) -> Path:
    value = load_evidence(root)
    payload = build_markdown(value)
    output = root / OUTPUT_RELATIVE_PATH
    if output.exists() or output.is_symlink():
        if output.is_file() and output.read_bytes() == payload:
            return output
        raise CountingLangGraphWorkflowReportError("refusing to overwrite workflow report")
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate = output.with_name(f".{output.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise CountingLangGraphWorkflowReportError("orphan report candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, output, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingLangGraphWorkflowReportError("report publish lost race") from error
    finally:
        if candidate.exists():
            candidate.unlink()
    return output


def verify_report(root: Path = PROJECT_ROOT) -> Path:
    value = load_evidence(root)
    output = root / OUTPUT_RELATIVE_PATH
    _assert_file(output, root, "workflow Markdown report")
    if output.read_bytes() != build_markdown(value):
        raise CountingLangGraphWorkflowReportError("workflow Markdown report differs")
    return output
