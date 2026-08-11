"""Preregister the Phase 13 local agent-trace schema and privacy boundary.

This module is deliberately standard-library only.  It defines trace shape,
cross-field invariants, and local-versus-tracked persistence before a runtime
trace serializer or adapter exists.  It does not inspect existing row data,
invoke an agent, execute a tool, or emit a runtime trace.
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
CONTRACT_RELATIVE_PATH = "configs/observability/agent_trace.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase13-agent-trace-schema-and-privacy-contract-v1"
ARTIFACT_NAMESPACE = "phase13-agent-trace-v1"
PLANNED_IMPLEMENTATION_FILES = (
    "scripts/validate_agent_trace.py",
    "src/agent_tool_reliability/observability/agent_trace.py",
)
TRACE_FIELDS = (
    "schema_version",
    "trace_id",
    "task_id",
    "query",
    "probe_probability",
    "route",
    "tool",
    "tool_latency_ms",
    "tool_result",
    "verifier",
    "retry_count",
    "final_status",
    "tokens",
)


class AgentTraceContractError(RuntimeError):
    """The fixed Phase 13 trace contract differs."""


def canonical_json_bytes(value: Any) -> bytes:
    def reject_nonfinite(item: Any) -> None:
        if type(item) is float and not math.isfinite(item):
            raise AgentTraceContractError("non-finite JSON number")
        if type(item) is dict:
            for child in item.values():
                reject_nonfinite(child)
        elif type(item) is list:
            for child in item:
                reject_nonfinite(child)

    reject_nonfinite(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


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
        raise AgentTraceContractError(f"{label} escapes project root") from None
    cursor = root
    if cursor.is_symlink():
        raise AgentTraceContractError("project root cannot be a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise AgentTraceContractError(f"{label} contains a symlink")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_below_root(path, PROJECT_ROOT, label)
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise AgentTraceContractError(f"{label} is not a regular file")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise AgentTraceContractError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise AgentTraceContractError(f"{label} must be an object")
    return value


def build_contract() -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "existing_local_trace_rows_read": 0,
            "model_or_agent_invoked": False,
            "performance_metric_computed": False,
            "production_trace_written": False,
            "result_or_policy_selection_performed": False,
            "tool_executed": False,
        },
        "contract_version": 1,
        "field_schema": {
            "exact_fields": list(TRACE_FIELDS),
            "fields": {
                "final_status": {
                    "allowed": ["abstained", "failed", "success"],
                    "type": "string",
                },
                "probe_probability": {
                    "maximum": 1.0,
                    "minimum": 0.0,
                    "nullable": True,
                    "type": "finite-number",
                },
                "query": {
                    "local_sensitive": True,
                    "maximum_utf8_bytes": 65536,
                    "type": "string",
                },
                "retry_count": {"minimum": 0, "type": "integer"},
                "route": {"allowed": ["direct", "tool"], "type": "string"},
                "schema_version": {"constant": 1, "type": "integer"},
                "task_id": {
                    "local_sensitive": True,
                    "maximum_utf8_bytes": 1024,
                    "type": "string",
                },
                "tokens": {"minimum": 0, "type": "integer"},
                "tool": {
                    "maximum_utf8_bytes": 1024,
                    "nullable": True,
                    "type": "string",
                },
                "tool_latency_ms": {
                    "minimum": 0.0,
                    "nullable": True,
                    "type": "finite-number",
                },
                "tool_result": {
                    "local_sensitive": True,
                    "maximum_canonical_json_bytes": 1048576,
                    "nullable": True,
                    "type": "object",
                },
                "trace_id": {
                    "format": "lowercase-32-hex",
                    "local_sensitive": True,
                    "type": "string",
                },
                "verifier": {
                    "allowed": ["failed", "not_run", "passed"],
                    "type": "string",
                },
            },
        },
        "implementation_plan": {
            "planned_files": list(PLANNED_IMPLEMENTATION_FILES),
            "planned_files_absent_at_preregistration": True,
            "runner_commit_must_descend_from_contract_commit": True,
            "synthetic_only_tests_before_any_runtime_adapter": True,
        },
        "privacy_policy": {
            "credential_key_matching": "case-insensitive exact key or suffix after underscore",
            "forbidden_credential_keys": [
                "access_token",
                "api_key",
                "authorization",
                "cookie",
                "password",
                "private_key",
                "refresh_token",
                "secret",
                "session_token",
            ],
            "local_only_fields": ["query", "task_id", "tool_result", "trace_id"],
            "raw_query_or_tool_result_in_git_forbidden": True,
            "tracked_per_trace_record_forbidden": True,
            "tracked_summary_may_contain_only_counts_latency_aggregates_and_hashes": True,
        },
        "relation_policy": {
            "direct_route": {
                "tool_latency_ms": None,
                "tool_must_be_null": True,
                "tool_result_must_be_null": True,
            },
            "failed_or_abstained_requires_nonpassed_verifier": True,
            "success_requires_verifier_passed_or_not_run": True,
            "tool_route": {
                "tool_latency_ms_required": True,
                "tool_must_be_nonempty": True,
                "tool_result_object_required": True,
            },
        },
        "scope": SCOPE,
        "scientific_role": "operational-observability-schema-not-performance-evidence",
        "storage_policy": {
            "exclusive_no_clobber_per_trace_file": True,
            "local_directory": "experiments/local/phase13/agent_traces_v1",
            "one_trace_per_pretty_json_file": True,
            "partial_candidate_blocks_same_trace_id_retry": True,
            "tracked_runtime_trace_path": None,
        },
        "telemetry_backend_policy": {
            "external_backend_enabled": False,
            "network_access_required": False,
            "optional_backend_deferred": True,
        },
        "verification_policy": {
            "bool_is_not_integer_or_number": True,
            "exact_key_set_required": True,
            "nonfinite_number_rejected": True,
            "recursive_tool_result_credential_scan_required": True,
            "strict_json_no_nan_or_infinity": True,
            "unknown_enum_value_rejected": True,
        },
        "status": "preregistered-before-agent-trace-implementation-or-runtime-write",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(
        expected
    ):
        raise AgentTraceContractError("agent trace contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise AgentTraceContractError("agent trace contract semantic differs")
    return dict(value)


def _assert_contract_path(path: Path) -> None:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise AgentTraceContractError("agent trace contract path is not fixed")


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    _assert_contract_path(path)
    _assert_below_root(path, PROJECT_ROOT, "agent trace contract")
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise AgentTraceContractError("refusing to overwrite agent trace contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise AgentTraceContractError("agent trace contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError:
        raise AgentTraceContractError(
            "agent trace contract no-clobber publish lost race"
        ) from None
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    for relative in PLANNED_IMPLEMENTATION_FILES:
        path = PROJECT_ROOT / relative
        if path.exists() or path.is_symlink():
            raise AgentTraceContractError(
                f"planned agent trace implementation already exists: {relative}"
            )
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    _assert_contract_path(CONTRACT_PATH)
    value = _load_json(CONTRACT_PATH, "agent trace contract")
    expected_bytes = pretty_json_bytes(build_contract())
    if CONTRACT_PATH.read_bytes() != expected_bytes:
        raise AgentTraceContractError("agent trace contract formatting differs")
    return validate_contract(value)
