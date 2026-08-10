"""Preregister the frozen CountingEnv LangGraph workflow replay.

This module is deliberately standard-library only.  It fixes the workflow
semantics and artifact boundaries before a graph is constructed or invoked.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = "configs/workflows/qwen3_1_7b_counting_langgraph_replay.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase6-qwen3-counting-langgraph-replay-contract-v1"
ARTIFACT_NAMESPACE = "phase6-counting-langgraph-replay-v1"
EXPECTED_REFERENCES = {
    "routing_pilot_report": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/counting_routing_pilot_v1/result.v1.json",
        "file_sha256": "5bfd35d536ee06f9fc2503561e65985885765529810c3729121825467ef02125",
        "semantic_sha256": "0e7cd945dac1a8335d6ff96dbbde93ba655ca6e195f244e79674f27bd4549c50",
    },
    "routing_pilot_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_counting_routing_pilot.v1.json",
        "file_sha256": "c5173bda6b7548a7e40dffffff74ccc4d7b30b605a5843f90975d5f45eb4f072",
        "semantic_sha256": "424e47104d7c44fb20f89ab020dcfbc7d0ab32f08c748c4e7a52073dba828cdb",
    },
    "threshold_sweep_result": {
        "relative_path": "experiments/threshold/counting_env_threshold_sweep.v2.json",
        "file_sha256": "c362de86db1413124c4c1bc5f682ccdc8964dbebd80c9d46a8d925d534ed28ca",
        "semantic_sha256": "45faab2ee9bd08a70763a8697e1b9a9e0fc0d8603a3de86822a201be052a0490",
    },
}
EXPECTED_ENVIRONMENT = {
    "python_pin": {
        "relative_path": "environments/workflow/.python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
    },
    "project": {
        "relative_path": "environments/workflow/pyproject.toml",
        "file_sha256": "940e6efb9a72613b422e0eee48b05d9f236d60e95d4ccc730e6094b87e93301a",
    },
    "lock": {
        "relative_path": "environments/workflow/uv.lock",
        "file_sha256": "028fcafc1b73972ba931dff0ab8eab51166fe3dc819ef645186eafe288eb1e35",
    },
}
PLANNED_EXECUTION_FILES = (
    "scripts/run_counting_langgraph_workflow.py",
    "src/agent_tool_reliability/agent/counting_langgraph_workflow.py",
    "src/agent_tool_reliability/evaluation/counting_langgraph_workflow_artifacts.py",
)
_RAW_KEYS = frozenset(
    {
        "answer", "answers", "argument", "arguments", "decoded_output",
        "generated_text", "gold", "instruction", "instructions", "message",
        "messages", "output", "outputs", "prompt", "prompts", "query",
        "raw_prompt", "raw_output", "record", "records", "result_value",
        "task_id", "task_ids", "tool_result",
    }
)


class CountingLangGraphWorkflowContractError(RuntimeError):
    """The fixed workflow preregistration differs from current bytes."""


def canonical_json_bytes(value: Any) -> bytes:
    def reject(item: Any) -> None:
        if type(item) is float and not math.isfinite(item):
            raise CountingLangGraphWorkflowContractError("non-finite JSON number")
        if type(item) is dict:
            for child in item.values():
                reject(child)
        elif type(item) is list:
            for child in item:
                reject(child)

    reject(value)
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_regular_file(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingLangGraphWorkflowContractError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingLangGraphWorkflowContractError(f"{label} contains a symlink")
    if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise CountingLangGraphWorkflowContractError(f"{label} is not a regular file")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingLangGraphWorkflowContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingLangGraphWorkflowContractError(f"{label} must be an object")
    return value


def _capture_reference(root: Path, expected: Mapping[str, str], label: str) -> dict[str, Any]:
    path = root / expected["relative_path"]
    _assert_regular_file(path, root, label)
    if sha256_file(path) != expected["file_sha256"]:
        raise CountingLangGraphWorkflowContractError(f"{label} file hash differs")
    result: dict[str, Any] = {
        "file_sha256": expected["file_sha256"],
        "relative_path": expected["relative_path"],
        "size_bytes": path.stat().st_size,
    }
    if "semantic_sha256" in expected:
        value = _load_json(path, label)
        if (
            value.get("semantic_sha256") != expected["semantic_sha256"]
            or semantic_sha256(value) != expected["semantic_sha256"]
        ):
            raise CountingLangGraphWorkflowContractError(f"{label} semantic hash differs")
        result["semantic_sha256"] = expected["semantic_sha256"]
    return result


def _walk_raw(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key.lower() in _RAW_KEYS:
                raise CountingLangGraphWorkflowContractError(f"raw field at {path}.{key}")
            _walk_raw(child, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise CountingLangGraphWorkflowContractError(f"large array at {path}")
        for index, child in enumerate(value):
            _walk_raw(child, f"{path}[{index}]")


def build_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    references = {
        name: _capture_reference(root, expected, name)
        for name, expected in EXPECTED_REFERENCES.items()
    }
    environment = {
        name: _capture_reference(root, expected, f"workflow environment {name}")
        for name, expected in EXPECTED_ENVIRONMENT.items()
    }
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "assigned_workflow_rows_executed": 0,
            "graph_constructed_or_invoked": False,
            "langgraph_import_compatibility_check_performed": True,
            "model_generation_performed": False,
            "new_metric_evaluation_performed": False,
            "official_test_rows_accessed": False,
            "threshold_or_model_selection_performed": False,
            "tool_execution_performed": False,
        },
        "dependency_policy": {
            "langgraph_version": "1.2.9",
            "official_api": "langgraph.graph.StateGraph with START and END",
            "official_docs": "https://docs.langchain.com/oss/python/langgraph/graph-api",
            "package_index": "https://pypi.org/project/langgraph/1.2.9/",
            "package_install_isolated_from_root_and_probe_locks": True,
            "python_version": "3.11.15",
            "uv_version": "0.11.19",
            "wheel_only_no_build": True,
        },
        "fixed_environment": environment,
        "fixed_inputs": references,
        "implementation_plan": {
            "planned_execution_files": list(PLANNED_EXECUTION_FILES),
            "runner_commit_must_descend_from_contract_commit": True,
            "synthetic_graph_tests_before_fixed_replay": True,
        },
        "population": {
            "assigned_count": 55,
            "difficulty_counts": {"easy": 20, "hard": 15, "medium": 20},
            "environment": "CountingEnv",
            "frozen_direct_route_count": 42,
            "frozen_tool_route_count": 13,
            "label_one_count": 15,
            "label_zero_count": 40,
            "source": "frozen binary-valid validation rows from routing pilot v1",
        },
        "prior_observations": {
            "known_assigned_success_at_threshold_0_5": 48,
            "known_direct_failure_count_at_threshold_0_5": 7,
            "known_tool_success_count_at_threshold_0_5": 13,
            "performance_blind_preregistration": False,
            "purpose": "workflow transition and artifact integration, not a new performance estimate",
            "threshold_sweep_observed_before_authoring": True,
            "threshold_sweep_selected_no_winner": True,
        },
        "routing_policy": {
            "decision_source": "routing pilot v1 frozen probe_prediction",
            "direct_route_value": 0,
            "posthoc_threshold_choice_forbidden": True,
            "threshold": "0.5",
            "tool_route_value": 1,
        },
        "scope": SCOPE,
        "state_schema": {
            "internal_fields": [
                "task_id", "difficulty", "label", "probe_prediction", "route",
                "frozen_tool_correct", "final_success", "outcome", "retry_count",
                "status", "trace",
            ],
            "raw_query_or_answer_persistence_forbidden": True,
            "retry_count_initial": 0,
        },
        "status": "preregistered-before-langgraph-construction-or-invocation",
        "transition_policy": {
            "direct_path": ["validate_input", "route", "direct_answer", "finalize"],
            "direct_success_iff_frozen_label_zero": True,
            "fallback_outcome": "tool-failure-abstain",
            "fallback_path": [
                "validate_input", "route", "tool_result", "fallback_abstain", "finalize",
            ],
            "hindsight_route_flip_forbidden": True,
            "maximum_retries": 0,
            "second_model_call_forbidden": True,
            "tool_outcome_source": "frozen routing-pilot tool_correct observation; no re-execution",
            "tool_success_path": ["validate_input", "route", "tool_result", "finalize"],
        },
        "output_policy": {
            "candidate_directory": "experiments/local/phase6/qwen3_1_7b/.counting_langgraph_replay_v1.candidate",
            "local_report": "experiments/local/phase6/qwen3_1_7b/counting_langgraph_replay_v1/result.v1.json",
            "raw_free_tracked_evidence": "experiments/workflows/counting_env_langgraph_replay.v1.json",
            "tracked_per_row_ids_or_traces_forbidden": True,
        },
        "persistence_policy": {
            "durable_marker_before_first_graph_invoke": True,
            "existing_orphan_or_distinct_output_blocks": True,
            "final_without_evidence_allows_nonnumeric_evidence_finalize": True,
            "one_shot_no_automatic_retry": True,
            "report_verified_before_atomic_directory_publish": True,
            "tracked_evidence_published_last": True,
        },
        "verification_policy": {
            "exact_55_row_inventory_and_order": True,
            "exact_node_trace_per_allowed_path": True,
            "graph_output_recomputed_in_strict_replay": True,
            "metrics": [
                "assigned_count", "route_counts", "success_count", "outcome_counts",
                "difficulty_route_and_success_counts", "transition_counts",
            ],
            "no_new_claim_of_unbiased_or_end_to_end_performance": True,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _walk_raw(value)
    return value


def validate_contract(value: Mapping[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    expected = build_contract(root)
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise CountingLangGraphWorkflowContractError("workflow contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise CountingLangGraphWorkflowContractError("workflow contract semantic hash differs")
    return dict(value)


def _assert_contract_path(path: Path, root: Path) -> None:
    if path.absolute() != (root / CONTRACT_RELATIVE_PATH).absolute():
        raise CountingLangGraphWorkflowContractError("contract path is not fixed")


def write_contract_atomic(
    value: Mapping[str, Any], path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> None:
    _assert_contract_path(path, root)
    payload = pretty_json_bytes(validate_contract(value, root))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise CountingLangGraphWorkflowContractError("refusing to overwrite workflow contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise CountingLangGraphWorkflowContractError("orphan workflow contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingLangGraphWorkflowContractError("contract publish lost no-clobber race") from error
    finally:
        if candidate.exists():
            candidate.unlink()


def author() -> dict[str, Any]:
    value = build_contract()
    write_contract_atomic(value)
    return value


def verify() -> dict[str, Any]:
    _assert_contract_path(CONTRACT_PATH, PROJECT_ROOT)
    _assert_regular_file(CONTRACT_PATH, PROJECT_ROOT, "workflow contract")
    return validate_contract(_load_json(CONTRACT_PATH, "workflow contract"))
