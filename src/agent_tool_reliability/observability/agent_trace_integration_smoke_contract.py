"""Preregister the bounded Phase 13 workflow-to-trace integration proof.

This standard-library-only contract fixes three synthetic workflow paths and
their one-shot persistence boundary before a LangGraph runner exists.  It does
not invoke a workflow, tool, adapter, metric, or production trace store.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from .agent_trace_contract import PROJECT_ROOT, canonical_json_bytes, pretty_json_bytes


CONTRACT_RELATIVE_PATH = "configs/observability/agent_trace_integration_smoke.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase13-agent-trace-integration-smoke-contract-v1"
ARTIFACT_NAMESPACE = "phase13-agent-trace-integration-smoke-v1"
ADAPTER_CONTRACT_SEMANTIC_SHA256 = (
    "3bddd840113fd74601e76bf2db44a609ad7cd66410e78c09b11b9f4f8ab33a5a"
)
ADAPTER_IMPLEMENTATION_COMMIT = "4438d14348a9d76bdddd3a25d68f7e5150c84fc5"
ANCHOR_FILES = {
    "configs/observability/agent_trace.v1.json": (
        "63fc9fb8554d8d96f88a53ed846366e5f19dc61101a1a2a7313b77509f4eb3d5"
    ),
    "configs/observability/agent_trace_adapter.v1.json": (
        "7970d3834b826d7f54420370a2634030565bc4d301c327c35fd1ede0946ebb7c"
    ),
    "src/agent_tool_reliability/observability/agent_trace.py": (
        "164e7b2555bfbed9e94d6ef557232488075b8e5a0a1f32d3739d31680f39bc54"
    ),
    "src/agent_tool_reliability/observability/agent_trace_adapter.py": (
        "0fe9aaacd6fcad92f22f9d0ece3da24babc5b30ee3123c2d1b8e90fefb824014"
    ),
    "uv.lock": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
}
PLANNED_IMPLEMENTATION_FILES = (
    "scripts/run_agent_trace_integration_smoke.py",
    "src/agent_tool_reliability/agent/agent_trace_integration_smoke.py",
)
CASE_ROLES = ("direct_success", "tool_success", "tool_failure_abstain")
LOCAL_ROOT_RELATIVE_PATH = "experiments/local/phase13/agent_trace_integration_smoke_v1"
ATTEMPT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/attempt.v1.json"
RESULT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/result.v1.json"
TRACE_ROOT_RELATIVE_PATH = "experiments/local/phase13/agent_traces_v1"
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase13_agent_trace_integration_smoke.v1.json"
)


class AgentTraceIntegrationSmokeContractError(RuntimeError):
    """The fixed integration-smoke contract or one of its anchors differs."""


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _assert_below_root(path: Path, label: str) -> None:
    root = PROJECT_ROOT.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise AgentTraceIntegrationSmokeContractError(
            f"{label} escapes project root"
        ) from None
    cursor = root
    if cursor.is_symlink():
        raise AgentTraceIntegrationSmokeContractError("project root cannot be a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise AgentTraceIntegrationSmokeContractError(f"{label} contains a symlink")


def _file_sha256(path: Path) -> str:
    _assert_below_root(path, "integration-smoke anchor")
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise AgentTraceIntegrationSmokeContractError("integration-smoke anchor is not regular")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_below_root(path, label)
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise AgentTraceIntegrationSmokeContractError(f"{label} is not a regular file")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise AgentTraceIntegrationSmokeContractError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise AgentTraceIntegrationSmokeContractError(f"{label} must be an object")
    return value


def build_contract() -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "adapter_invoked": False,
            "existing_local_trace_rows_read": 0,
            "langgraph_imported_or_invoked": False,
            "model_or_probe_invoked": False,
            "performance_metric_computed": False,
            "production_trace_written": False,
            "tool_executed": False,
        },
        "case_plan": [
            {
                "expected_final_status": "success",
                "expected_route": "direct",
                "expected_verifier": "not_run",
                "probe_probability": 0.1,
                "role": "direct_success",
                "tool_invocation_expected": False,
            },
            {
                "expected_final_status": "success",
                "expected_route": "tool",
                "expected_verifier": "passed",
                "probe_probability": 0.9,
                "role": "tool_success",
                "tool_invocation_expected": True,
            },
            {
                "expected_final_status": "abstained",
                "expected_route": "tool",
                "expected_verifier": "failed",
                "probe_probability": 0.9,
                "role": "tool_failure_abstain",
                "tool_invocation_expected": True,
            },
        ],
        "contract_version": 1,
        "fixed_anchors": {
            "adapter_contract_semantic_sha256": ADAPTER_CONTRACT_SEMANTIC_SHA256,
            "adapter_implementation_commit": ADAPTER_IMPLEMENTATION_COMMIT,
            "files": dict(ANCHOR_FILES),
        },
        "implementation_plan": {
            "implementation_commit_must_descend_from_contract_commit": True,
            "planned_files": list(PLANNED_IMPLEMENTATION_FILES),
            "planned_files_absent_at_preregistration": True,
            "runner_tests_are_synthetic_and_outside_production_namespace": True,
        },
        "interpretation": {
            "engineering_integration_proof_only": True,
            "model_or_probe_performance_claim_allowed": False,
            "task_success_or_reliability_metric_allowed": False,
            "token_counts_are_synthetic_whitespace_units_not_model_tokens": True,
        },
        "persistence": {
            "attempt_marker_before_first_workflow_or_tool_operation": True,
            "attempt_relative_path": ATTEMPT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "existing_bytes_never_overwritten": True,
            "result_relative_path": RESULT_RELATIVE_PATH,
            "same_version_retry_after_marker": False,
            "trace_root_relative_path": TRACE_ROOT_RELATIVE_PATH,
            "tracked_evidence_contains_no_query_task_id_trace_id_or_tool_result": True,
        },
        "runtime_policy": {
            "adapter_and_store_are_explicit_workflow_dependencies": True,
            "bounded_add_is_the_only_tool": True,
            "case_order": list(CASE_ROLES),
            "external_side_effects_allowed": False,
            "network_allowed": False,
            "retry_count": 0,
            "tool_latency_uses_caller_monotonic_ns": True,
            "trace_id_formula": "sha256(contract_semantic_sha256 + ':' + role)[:32]",
            "workflow_nodes": [
                "validate_input",
                "route",
                "direct_answer",
                "bounded_add",
                "fallback_abstain",
                "adapt_trace",
                "store_trace",
                "finalize",
            ],
        },
        "scientific_role": "synthetic-engineering-integration-proof-not-performance-evidence",
        "scope": SCOPE,
        "status": "preregistered-before-integration-smoke-runner-or-runtime",
        "verification": {
            "offline_structural_verify_required": True,
            "strict_replay_reexecutes_only_synthetic_pure_tool": True,
            "trace_file_hash_and_private_permissions_required": True,
            "workflow_path_and_expected_case_outcome_required": True,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(
        expected
    ):
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace integration-smoke contract differs"
        )
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace integration-smoke semantic differs"
        )
    return dict(value)


def verify_anchors() -> None:
    adapter_contract = _load_json(
        PROJECT_ROOT / "configs/observability/agent_trace_adapter.v1.json",
        "agent trace adapter contract",
    )
    if adapter_contract.get("semantic_sha256") != ADAPTER_CONTRACT_SEMANTIC_SHA256:
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace adapter semantic anchor differs"
        )
    for relative, expected in ANCHOR_FILES.items():
        if _file_sha256(PROJECT_ROOT / relative) != expected:
            raise AgentTraceIntegrationSmokeContractError(
                "agent trace integration-smoke file anchor differs"
            )


def _assert_contract_path(path: Path) -> None:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace integration-smoke contract path is not fixed"
        )


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    _assert_contract_path(path)
    _assert_below_root(path, "agent trace integration-smoke contract")
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise AgentTraceIntegrationSmokeContractError(
            "refusing to overwrite agent trace integration-smoke contract"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace integration-smoke contract candidate exists"
        )
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError:
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace integration-smoke no-clobber publish lost race"
        ) from None
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    verify_anchors()
    for relative in PLANNED_IMPLEMENTATION_FILES:
        path = PROJECT_ROOT / relative
        if path.exists() or path.is_symlink():
            raise AgentTraceIntegrationSmokeContractError(
                f"planned integration-smoke implementation already exists: {relative}"
            )
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    verify_anchors()
    _assert_contract_path(CONTRACT_PATH)
    value = _load_json(CONTRACT_PATH, "agent trace integration-smoke contract")
    if CONTRACT_PATH.read_bytes() != pretty_json_bytes(build_contract()):
        raise AgentTraceIntegrationSmokeContractError(
            "agent trace integration-smoke contract formatting differs"
        )
    return validate_contract(value)
