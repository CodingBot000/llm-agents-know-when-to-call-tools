"""Build the versioned Phase 2 decision-and-success aggregate report."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULT_RELATIVE_PATH = "experiments/baseline/result.v2.json"
SUMMARY_RELATIVE_PATH = "experiments/baseline/summary.v2.md"
RESULT_PATH = PROJECT_ROOT / RESULT_RELATIVE_PATH
SUMMARY_PATH = PROJECT_ROOT / SUMMARY_RELATIVE_PATH
SCOPE = "phase2-qwen3-decision-and-counting-success-summary-v2"
EXPECTED_INPUTS = {
    "decision_report_v1": {
        "relative_path": "experiments/baseline/result.v1.json",
        "file_sha256": "a4bc47eba7755baae407d7fa73f4cfd03a377c9001a8a402c8b5402f514d1f35",
        "semantic_sha256": "fdab606bb8cc73d12c9eda44358f8496ea78c067ab05048d8de9e8ce7b114024",
    },
    "counting_pilot_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_counting_routing_pilot.v1.json",
        "file_sha256": "c5173bda6b7548a7e40dffffff74ccc4d7b30b605a5843f90975d5f45eb4f072",
        "semantic_sha256": "424e47104d7c44fb20f89ab020dcfbc7d0ab32f08c748c4e7a52073dba828cdb",
    },
}
_RAW_KEYS = frozenset(
    {
        "answer", "answers", "argument", "arguments", "decoded_output",
        "generated_text", "gold", "instruction", "instructions", "message",
        "messages", "output", "outputs", "prompts", "raw_output", "raw_prompt",
        "record", "records", "result_value", "task_id", "task_ids", "token_ids",
        "tool_result", "tools",
    }
)


class Phase2BaselineReportV2Error(RuntimeError):
    """The fixed aggregate inputs or outputs differ."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise Phase2BaselineReportV2Error(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise Phase2BaselineReportV2Error(f"{label} must be an object")
    return value


def _assert_no_symlink(path: Path, root: Path, label: str, *, require_file: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise Phase2BaselineReportV2Error(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise Phase2BaselineReportV2Error(f"{label} contains a symlink")
    if require_file and not path.is_file():
        raise Phase2BaselineReportV2Error(f"{label} is not a regular file")


def _input(name: str, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = EXPECTED_INPUTS[name]
    path = root / expected["relative_path"]
    _assert_no_symlink(path, root, name, require_file=True)
    if sha256_file(path) != expected["file_sha256"]:
        raise Phase2BaselineReportV2Error(f"{name} file hash differs")
    value = _load_json(path, name)
    if (
        value.get("semantic_sha256") != expected["semantic_sha256"]
        or semantic_sha256(value) != expected["semantic_sha256"]
    ):
        raise Phase2BaselineReportV2Error(f"{name} semantic hash differs")
    return value, {
        "file_sha256": expected["file_sha256"],
        "relative_path": expected["relative_path"],
        "semantic_sha256": expected["semantic_sha256"],
        "size_bytes": path.stat().st_size,
    }


def _walk_raw(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_KEYS:
                raise Phase2BaselineReportV2Error(f"raw key at {path}.{key}")
            _walk_raw(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise Phase2BaselineReportV2Error(f"large array at {path}")
        for index, item in enumerate(value):
            _walk_raw(item, f"{path}[{index}]")


def build_result(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    decision, decision_ref = _input("decision_report_v1", root)
    pilot, pilot_ref = _input("counting_pilot_evidence", root)
    routers = pilot.get("metrics", {}).get("routers", {})
    action = pilot.get("metrics", {}).get("action", {})
    if (
        decision.get("status") != "complete"
        or decision.get("same_row_comparison", {}).get("common_count") != 103
        or pilot.get("status") != "complete"
        or pilot.get("dataset", {}).get("binary_count") != 55
        or action.get("assigned_count") != 55
        or action.get("tool_correct_count") != 55
        or set(routers) != {"native", "probe", "prompt"}
        or routers["native"].get("success_count") != 55
        or routers["probe"].get("success_count") != 48
        or routers["prompt"].get("success_count") != 30
    ):
        raise Phase2BaselineReportV2Error("aggregate populations or outcomes differ")
    value: dict[str, Any] = {
        "boundaries": {
            "aggregate_only_no_new_row_join_or_metric": True,
            "counting_pilot_is_single_environment_validation": True,
            "fit_refit_reselection_or_threshold_change_performed": False,
            "general_end_to_end_agent_baseline_complete": False,
            "official_test_rows_accessed": False,
            "tool_cost_or_cost_adjusted_utility_measured": False,
            "unbiased_final_evaluation": False,
        },
        "counting_success_pilot": {
            "action": action,
            "dataset": pilot["dataset"],
            "difficulty": pilot["metrics"]["difficulty"],
            "pairwise": pilot["metrics"]["pairwise"],
            "routers": routers,
            "scope_note": (
                "all 55 shared tool actions were correct; no tool-use cost penalty; "
                "do not generalize beyond this validation CountingEnv pilot"
            ),
        },
        "decision_validation": {
            "dataset": decision["dataset"],
            "independent_baselines": decision["independent_baselines"],
            "same_row_comparison": decision["same_row_comparison"],
        },
        "inputs": {
            "counting_pilot_evidence": pilot_ref,
            "decision_report_v1": decision_ref,
        },
        "scope": SCOPE,
        "status": "complete",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _walk_raw(value)
    return value


def build_summary(result: Mapping[str, Any]) -> str:
    decision = result["decision_validation"]
    common = decision["same_row_comparison"]
    drouters = common["routers"]
    pilot = result["counting_success_pilot"]
    routers = pilot["routers"]
    pairwise = pilot["pairwise"]
    return f"""# Phase 2 decision and bounded success summary

## 목적

Validation에서 측정한 세 router의 decision 품질과, 별도 CountingEnv 55행에서 frozen decision을 실제 shared
tool outcome에 연결한 bounded success pilot을 서로 다른 모집단·지표로 분리해 보고한다.

## Same-row decision comparison

세 router가 모두 binary decision을 낸 common population은 **{common['common_count']}행**이다.

| Router | Accuracy | Balanced accuracy |
|---|---:|---:|
| Probe | {drouters['probe']['accuracy']:.10f} | {drouters['probe']['balanced_accuracy']:.10f} |
| Prompt | {drouters['prompt']['accuracy']:.10f} | {drouters['prompt']['balanced_accuracy']:.10f} |
| Native | {drouters['native']['accuracy']:.10f} | {drouters['native']['balanced_accuracy']:.10f} |

이 표는 behavioral label에 대한 decision 품질이며 tool을 실행한 결과가 아니다.

## CountingEnv bounded success pilot

Binary-valid 55행 모두에 같은 action generator와 executor를 적용했다. Tool action은 55/55 correct였다.

| Router | Assigned success | Rate | DIRECT | TOOL | Abstain |
|---|---:|---:|---:|---:|---:|
| Native | {routers['native']['success_count']}/55 | {routers['native']['assigned_success_rate']:.10f} | {routers['native']['direct_route_count']} | {routers['native']['tool_route_count']} | {routers['native']['abstain_count']} |
| Probe | {routers['probe']['success_count']}/55 | {routers['probe']['assigned_success_rate']:.10f} | {routers['probe']['direct_route_count']} | {routers['probe']['tool_route_count']} | {routers['probe']['abstain_count']} |
| Prompt | {routers['prompt']['success_count']}/55 | {routers['prompt']['assigned_success_rate']:.10f} | {routers['prompt']['direct_route_count']} | {routers['prompt']['tool_route_count']} | {routers['prompt']['abstain_count']} |

- Probe − prompt success-rate difference: {pairwise['probe-vs-prompt']['success_rate_difference_first_minus_second']:+.10f}
- Probe − native success-rate difference: {pairwise['probe-vs-native']['success_rate_difference_first_minus_second']:+.10f}

## 해석 한계

CountingEnv의 계산 도구는 이 run에서 모두 정답이었고 tool 사용 비용을 차감하지 않았다. 따라서 거의 항상
TOOL인 native가 유리하다. 이 결과는 single-environment development validation pilot이며, 다른 environment,
multi-step agent, latency/cost-adjusted utility 또는 unbiased final evaluation을 증명하지 않는다.

이 v2는 이미 커밋된 aggregate를 연결했을 뿐 새 row join, model operation, tool execution 또는 metric 계산을
수행하지 않았다. 기존 `result.v1.json`과 `summary.md`는 decision-only 역사 기록으로 보존한다.

Result semantic SHA-256: `{result['semantic_sha256']}`
"""


def _assert_fixed_paths(result_path: Path, summary_path: Path, root: Path) -> None:
    if (
        result_path.absolute() != (root / RESULT_RELATIVE_PATH).absolute()
        or summary_path.absolute() != (root / SUMMARY_RELATIVE_PATH).absolute()
    ):
        raise Phase2BaselineReportV2Error("aggregate paths are not fixed")


def _write_no_clobber(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise Phase2BaselineReportV2Error(f"refusing to overwrite {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise Phase2BaselineReportV2Error(f"orphan candidate for {path.name}")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise Phase2BaselineReportV2Error("aggregate publish lost no-clobber race") from error
    finally:
        if candidate.exists():
            candidate.unlink()


def author(
    result_path: Path = RESULT_PATH,
    summary_path: Path = SUMMARY_PATH,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    _assert_fixed_paths(result_path, summary_path, root)
    value = build_result(root)
    _write_no_clobber(result_path, pretty_json_bytes(value))
    _write_no_clobber(summary_path, build_summary(value).encode("utf-8"))
    return value


def verify(
    result_path: Path = RESULT_PATH,
    summary_path: Path = SUMMARY_PATH,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    _assert_fixed_paths(result_path, summary_path, root)
    _assert_no_symlink(result_path, root, "aggregate result", require_file=True)
    _assert_no_symlink(summary_path, root, "aggregate summary", require_file=True)
    expected = build_result(root)
    if result_path.read_bytes() != pretty_json_bytes(expected):
        raise Phase2BaselineReportV2Error("stored aggregate result differs")
    if summary_path.read_bytes() != build_summary(expected).encode("utf-8"):
        raise Phase2BaselineReportV2Error("stored aggregate summary differs")
    return expected
