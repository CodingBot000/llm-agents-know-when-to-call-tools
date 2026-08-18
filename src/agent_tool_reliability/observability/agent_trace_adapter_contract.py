"""Preregister the Phase 13 agent-event to trace adapter boundary.

The adapter contract is deliberately standard-library only.  It freezes the
event fields and deterministic mapping into the existing 13-field trace before
the adapter implementation exists.  It does not inspect local traces, invoke a
workflow, execute a tool, measure a metric, or persist a runtime trace.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from .agent_trace_contract import (
    CONTRACT_RELATIVE_PATH as BASE_CONTRACT_RELATIVE_PATH,
    PROJECT_ROOT,
    TRACE_FIELDS,
    canonical_json_bytes,
    pretty_json_bytes,
    verify as verify_base_contract,
)


CONTRACT_RELATIVE_PATH = "configs/observability/agent_trace_adapter.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase13-agent-event-to-trace-adapter-contract-v1"
ARTIFACT_NAMESPACE = "phase13-agent-trace-adapter-v1"
BASE_TRACE_CONTRACT_SEMANTIC_SHA256 = (
    "3876bb0b98dac40949196930f78ae3696f56d0f627014e3b6c685c89ca8a4f16"
)
BASE_TRACE_CONTRACT_FILE_SHA256 = (
    "63fc9fb8554d8d96f88a53ed846366e5f19dc61101a1a2a7313b77509f4eb3d5"
)
BASE_TRACE_RUNTIME_COMMIT = "e96f7c5d959a41fceb0a2393bae7b04267dc8de3"
BASE_TRACE_RUNTIME_TREE = "142de7640fcbdbabebc6ba5b45d18655f546906b"
BASE_RUNTIME_FILE_SHA256 = {
    "src/agent_tool_reliability/observability/agent_trace.py": (
        "164e7b2555bfbed9e94d6ef557232488075b8e5a0a1f32d3739d31680f39bc54"
    ),
    "src/agent_tool_reliability/observability/agent_trace_contract.py": (
        "bce872d51d487d4252fa1602513c4f0db5ecbf4b12bb954411674dc3a82c40df"
    ),
}
PLANNED_IMPLEMENTATION_FILES = (
    "src/agent_tool_reliability/observability/agent_trace_adapter.py",
)
EVENT_FIELDS = (
    "adapter_schema_version",
    "trace_id",
    "task_id",
    "query",
    "probe_probability",
    "route",
    "tool",
    "tool_started_monotonic_ns",
    "tool_finished_monotonic_ns",
    "tool_result",
    "verifier",
    "retry_count",
    "final_status",
    "input_tokens",
    "output_tokens",
)
PASSTHROUGH_FIELDS = (
    "trace_id",
    "task_id",
    "query",
    "probe_probability",
    "route",
    "tool",
    "tool_result",
    "verifier",
    "retry_count",
    "final_status",
)
MAX_EXACT_COUNTER = 9_223_372_036_854_775_807


class AgentTraceAdapterContractError(RuntimeError):
    """The fixed Phase 13 adapter contract or its anchors differ."""


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _assert_below_root(path: Path, root: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise AgentTraceAdapterContractError(f"{label} escapes project root") from None
    cursor = root
    if cursor.is_symlink():
        raise AgentTraceAdapterContractError("project root cannot be a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise AgentTraceAdapterContractError(f"{label} contains a symlink")


def _file_sha256(path: Path) -> str:
    _assert_below_root(path, PROJECT_ROOT, "adapter contract anchor")
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise AgentTraceAdapterContractError("adapter contract anchor is not regular")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_below_root(path, PROJECT_ROOT, label)
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise AgentTraceAdapterContractError(f"{label} is not a regular file")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise AgentTraceAdapterContractError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise AgentTraceAdapterContractError(f"{label} must be an object")
    return value


def build_contract() -> dict[str, Any]:
    value: dict[str, Any] = {
        "adapter_boundary": {
            "caller_provides_monotonic_timestamps": True,
            "caller_provides_trace_id": True,
            "event_input_is_not_mutated": True,
            "external_telemetry_enabled": False,
            "filesystem_or_trace_persistence_performed": False,
            "randomness_clock_or_uuid_calls_allowed": False,
            "runtime_adapter_imports_agent_or_workflow_module": False,
        },
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "existing_local_trace_rows_read": 0,
            "model_or_agent_invoked": False,
            "performance_metric_computed": False,
            "production_trace_written": False,
            "result_or_policy_selection_performed": False,
            "tool_executed": False,
            "workflow_invoked": False,
        },
        "base_trace_boundary": {
            "contract_file_sha256": BASE_TRACE_CONTRACT_FILE_SHA256,
            "contract_relative_path": BASE_CONTRACT_RELATIVE_PATH,
            "contract_semantic_sha256": BASE_TRACE_CONTRACT_SEMANTIC_SHA256,
            "runtime_commit": BASE_TRACE_RUNTIME_COMMIT,
            "runtime_file_sha256": dict(BASE_RUNTIME_FILE_SHA256),
            "runtime_tree": BASE_TRACE_RUNTIME_TREE,
        },
        "contract_version": 1,
        "event_schema": {
            "exact_fields": list(EVENT_FIELDS),
            "fields": {
                "adapter_schema_version": {"constant": 1, "type": "integer"},
                "final_status": {
                    "allowed": ["abstained", "failed", "success"],
                    "type": "string",
                },
                "input_tokens": {
                    "maximum": MAX_EXACT_COUNTER,
                    "minimum": 0,
                    "type": "integer",
                },
                "output_tokens": {
                    "maximum": MAX_EXACT_COUNTER,
                    "minimum": 0,
                    "type": "integer",
                },
                "probe_probability": {
                    "maximum": 1.0,
                    "minimum": 0.0,
                    "nullable": True,
                    "type": "finite-number",
                },
                "query": {"base_trace_field": True, "type": "string"},
                "retry_count": {"minimum": 0, "type": "integer"},
                "route": {"allowed": ["direct", "tool"], "type": "string"},
                "task_id": {"base_trace_field": True, "type": "string"},
                "tool": {"nullable": True, "type": "string"},
                "tool_finished_monotonic_ns": {
                    "maximum": MAX_EXACT_COUNTER,
                    "minimum": 0,
                    "nullable": True,
                    "type": "integer",
                },
                "tool_result": {
                    "base_trace_privacy_validation_required": True,
                    "nullable": True,
                    "type": "object",
                },
                "tool_started_monotonic_ns": {
                    "maximum": MAX_EXACT_COUNTER,
                    "minimum": 0,
                    "nullable": True,
                    "type": "integer",
                },
                "trace_id": {
                    "base_trace_field": True,
                    "format": "lowercase-32-hex",
                    "type": "string",
                },
                "verifier": {
                    "allowed": ["failed", "not_run", "passed"],
                    "type": "string",
                },
            },
        },
        "implementation_plan": {
            "implementation_commit_must_descend_from_contract_commit": True,
            "planned_files": list(PLANNED_IMPLEMENTATION_FILES),
            "planned_files_absent_at_preregistration": True,
            "production_trace_requires_a_separate_preregistered_run_contract": True,
            "synthetic_only_tests_before_any_production_trace": True,
        },
        "mapping_policy": {
            "fallback_representation": {
                "abstention_uses_final_status_abstained": True,
                "fallback_does_not_create_a_new_route_enum": True,
                "route_preserves_the_attempted_direct_or_tool_decision": True,
            },
            "output_exact_fields": list(TRACE_FIELDS),
            "output_schema_version": 1,
            "output_validation_uses_base_trace_validator": True,
            "passthrough_fields": list(PASSTHROUGH_FIELDS),
            "tokens": {
                "formula": "input_tokens + output_tokens",
                "maximum": MAX_EXACT_COUNTER,
                "overflow_rejected": True,
            },
            "tool_latency_ms": {
                "direct_route_output": None,
                "formula": "(tool_finished_monotonic_ns - tool_started_monotonic_ns) / 1000000",
                "tool_finish_must_not_precede_start": True,
                "tool_route_requires_both_timestamps": True,
            },
        },
        "privacy_policy": {
            "event_or_output_may_not_be_written_by_adapter": True,
            "exceptions_may_not_echo_event_values": True,
            "local_sensitive_fields": ["query", "task_id", "tool_result", "trace_id"],
            "raw_event_or_trace_in_git_forbidden": True,
            "tracked_per_event_or_trace_record_forbidden": True,
        },
        "relation_policy": {
            "base_trace_cross_field_validation_required": True,
            "direct_route": {
                "tool_must_be_null": True,
                "tool_result_must_be_null": True,
                "tool_timestamps_must_be_null": True,
            },
            "tool_route": {
                "tool_must_be_nonempty": True,
                "tool_result_object_required": True,
                "tool_timestamps_required": True,
            },
        },
        "scientific_role": "operational-adapter-contract-not-performance-evidence",
        "scope": SCOPE,
        "status": "preregistered-before-agent-trace-adapter-implementation",
        "verification_policy": {
            "bool_is_not_integer_or_number": True,
            "exact_event_key_set_required": True,
            "nonfinite_number_rejected": True,
            "strict_base_trace_validation_required": True,
            "unknown_enum_value_rejected": True,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(
        expected
    ):
        raise AgentTraceAdapterContractError("agent trace adapter contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise AgentTraceAdapterContractError("agent trace adapter semantic differs")
    return dict(value)


def _assert_contract_path(path: Path) -> None:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise AgentTraceAdapterContractError(
            "agent trace adapter contract path is not fixed"
        )


def verify_base_anchors() -> None:
    base = verify_base_contract()
    if base["semantic_sha256"] != BASE_TRACE_CONTRACT_SEMANTIC_SHA256:
        raise AgentTraceAdapterContractError("base trace contract semantic differs")
    if _file_sha256(PROJECT_ROOT / BASE_CONTRACT_RELATIVE_PATH) != (
        BASE_TRACE_CONTRACT_FILE_SHA256
    ):
        raise AgentTraceAdapterContractError("base trace contract file differs")
    for relative, expected in BASE_RUNTIME_FILE_SHA256.items():
        if _file_sha256(PROJECT_ROOT / relative) != expected:
            raise AgentTraceAdapterContractError("base trace runtime file differs")


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    _assert_contract_path(path)
    _assert_below_root(path, PROJECT_ROOT, "agent trace adapter contract")
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise AgentTraceAdapterContractError(
            "refusing to overwrite agent trace adapter contract"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise AgentTraceAdapterContractError(
            "agent trace adapter contract candidate exists"
        )
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError:
        raise AgentTraceAdapterContractError(
            "agent trace adapter contract no-clobber publish lost race"
        ) from None
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    verify_base_anchors()
    for relative in PLANNED_IMPLEMENTATION_FILES:
        path = PROJECT_ROOT / relative
        if path.exists() or path.is_symlink():
            raise AgentTraceAdapterContractError(
                f"planned agent trace adapter implementation already exists: {relative}"
            )
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    verify_base_anchors()
    _assert_contract_path(CONTRACT_PATH)
    value = _load_json(CONTRACT_PATH, "agent trace adapter contract")
    if CONTRACT_PATH.read_bytes() != pretty_json_bytes(build_contract()):
        raise AgentTraceAdapterContractError(
            "agent trace adapter contract formatting differs"
        )
    return validate_contract(value)
