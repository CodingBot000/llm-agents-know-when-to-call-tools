"""Validate and persist local Phase 13 agent traces.

The implementation consumes the preregistered v1 contract.  Per-trace data is
written only below the ignored local trace directory, one private JSON file per
trace ID.  Tests may use a root outside the repository; arbitrary paths inside
the repository are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping

from .agent_trace_contract import (
    CONTRACT_RELATIVE_PATH,
    PROJECT_ROOT,
    TRACE_FIELDS,
    canonical_json_bytes,
    pretty_json_bytes,
    verify as verify_contract,
)


PREREGISTRATION_COMMIT = "d37e0b2f06857ffbee3af3b30b1c55dbed2107d6"
LOCAL_TRACE_RELATIVE_ROOT = "experiments/local/phase13/agent_traces_v1"
LOCAL_TRACE_ROOT = PROJECT_ROOT / LOCAL_TRACE_RELATIVE_ROOT
MAX_TRACE_FILE_BYTES = 1_200_000
MAX_QUERY_UTF8_BYTES = 65_536
MAX_IDENTIFIER_UTF8_BYTES = 1_024
MAX_TOOL_RESULT_CANONICAL_BYTES = 1_048_576
TRACE_ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")
FORBIDDEN_CREDENTIAL_KEYS = (
    "access_token",
    "api_key",
    "authorization",
    "cookie",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "session_token",
)


class AgentTraceError(RuntimeError):
    """A trace or its local persistence state violates the v1 contract."""


@dataclass(frozen=True)
class TracePaths:
    root: Path
    candidate: Path
    final: Path


def _is_below(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _assert_no_project_symlink(path: Path, label: str) -> None:
    project = PROJECT_ROOT.absolute()
    absolute = path.absolute()
    try:
        relative = absolute.relative_to(project)
    except ValueError:
        return
    cursor = project
    if cursor.is_symlink():
        raise AgentTraceError("project root cannot be a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise AgentTraceError(f"{label} contains a symlink")


def _assert_allowed_root(root: Path, *, create: bool) -> Path:
    root = root.absolute()
    project = PROJECT_ROOT.absolute()
    production = LOCAL_TRACE_ROOT.absolute()
    try:
        resolved = root.resolve(strict=False)
    except (OSError, RuntimeError):
        raise AgentTraceError("trace root cannot be resolved safely") from None
    resolved_project = project.resolve(strict=False)
    inside_raw_project = _is_below(root, project)
    inside_resolved_project = _is_below(resolved, resolved_project)
    if inside_raw_project or inside_resolved_project:
        if root != production or resolved != production.resolve(strict=False):
            raise AgentTraceError("trace root inside repository is not the fixed local root")
        _assert_no_project_symlink(root, "trace root")
    elif root.exists() and root.is_symlink():
        raise AgentTraceError("synthetic trace root cannot be a symlink")

    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.exists():
        if root.is_symlink() or not root.is_dir():
            raise AgentTraceError("trace root is not a regular directory")
        if stat.S_IMODE(root.stat().st_mode) & 0o077:
            raise AgentTraceError("trace root permissions expose trace IDs")
        _assert_no_project_symlink(root, "trace root")
    return root


def _utf8_size(value: str, label: str) -> int:
    try:
        return len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise AgentTraceError(f"{label} is not valid UTF-8 text") from None


def _require_string(value: Any, label: str, maximum: int) -> str:
    if type(value) is not str:
        raise AgentTraceError(f"{label} must be a string")
    if _utf8_size(value, label) > maximum:
        raise AgentTraceError(f"{label} exceeds the UTF-8 byte limit")
    return value


def _require_nonnegative_integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise AgentTraceError(f"{label} must be a nonnegative integer")
    return value


def _finite_number(value: Any, label: str) -> int | float:
    if type(value) not in (int, float):
        raise AgentTraceError(f"{label} must be a finite number")
    if type(value) is float and not math.isfinite(value):
        raise AgentTraceError(f"{label} must be a finite number")
    return value


def _credential_key_forbidden(key: str) -> bool:
    lowered = key.casefold()
    return any(
        lowered == forbidden or lowered.endswith(f"_{forbidden}")
        for forbidden in FORBIDDEN_CREDENTIAL_KEYS
    )


def _validate_json_tree(value: Any, label: str) -> None:
    stack: list[tuple[Any, str]] = [(value, label)]
    while stack:
        item, current = stack.pop()
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    raise AgentTraceError(f"{current} contains a non-string object key")
                if _credential_key_forbidden(key):
                    raise AgentTraceError(
                        f"{current} contains a forbidden credential-like key"
                    )
                stack.append((child, current))
        elif type(item) is list:
            stack.extend((child, current) for child in item)
        elif item is None or type(item) in (bool, int, str):
            continue
        elif type(item) is float:
            if not math.isfinite(item):
                raise AgentTraceError(f"{current} contains a non-finite number")
        else:
            raise AgentTraceError(f"{current} contains a non-JSON value")


def validate_trace(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one in-memory trace without writing or executing anything."""

    contract = verify_contract()
    if contract["implementation_plan"]["planned_files"] != [
        "scripts/validate_agent_trace.py",
        "src/agent_tool_reliability/observability/agent_trace.py",
    ]:
        raise AgentTraceError("agent trace implementation plan differs")
    if type(value) is not dict:
        raise AgentTraceError("agent trace must be a JSON object")
    if set(value) != set(TRACE_FIELDS):
        raise AgentTraceError("agent trace field set differs")

    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise AgentTraceError("schema_version must be integer 1")
    trace_id = _require_string(value["trace_id"], "trace_id", 32)
    if TRACE_ID_PATTERN.fullmatch(trace_id) is None:
        raise AgentTraceError("trace_id must be lowercase 32-hex")
    _require_string(value["task_id"], "task_id", MAX_IDENTIFIER_UTF8_BYTES)
    _require_string(value["query"], "query", MAX_QUERY_UTF8_BYTES)

    probability = value["probe_probability"]
    if probability is not None:
        numeric_probability = _finite_number(probability, "probe_probability")
        if numeric_probability < 0.0 or numeric_probability > 1.0:
            raise AgentTraceError("probe_probability must be between 0 and 1")

    route = value["route"]
    if type(route) is not str or route not in ("direct", "tool"):
        raise AgentTraceError("route must be direct or tool")

    tool = value["tool"]
    if tool is not None:
        _require_string(tool, "tool", MAX_IDENTIFIER_UTF8_BYTES)
    latency = value["tool_latency_ms"]
    if latency is not None and _finite_number(latency, "tool_latency_ms") < 0.0:
        raise AgentTraceError("tool_latency_ms must be nonnegative")

    tool_result = value["tool_result"]
    if tool_result is not None:
        if type(tool_result) is not dict:
            raise AgentTraceError("tool_result must be an object or null")
        _validate_json_tree(tool_result, "tool_result")
        try:
            tool_result_size = len(canonical_json_bytes(tool_result))
        except (RecursionError, UnicodeEncodeError, ValueError):
            raise AgentTraceError("tool_result cannot be encoded as canonical JSON") from None
        if tool_result_size > MAX_TOOL_RESULT_CANONICAL_BYTES:
            raise AgentTraceError("tool_result exceeds the canonical JSON byte limit")

    verifier = value["verifier"]
    if type(verifier) is not str or verifier not in ("failed", "not_run", "passed"):
        raise AgentTraceError("verifier value differs")
    _require_nonnegative_integer(value["retry_count"], "retry_count")
    final_status = value["final_status"]
    if type(final_status) is not str or final_status not in (
        "abstained",
        "failed",
        "success",
    ):
        raise AgentTraceError("final_status value differs")
    _require_nonnegative_integer(value["tokens"], "tokens")

    if route == "direct":
        if tool is not None or latency is not None or tool_result is not None:
            raise AgentTraceError("direct route cannot contain tool fields")
    else:
        if tool == "":
            raise AgentTraceError("tool route requires a nonempty tool")
        if tool is None or latency is None or tool_result is None:
            raise AgentTraceError("tool route requires tool, latency, and result")

    if final_status == "success" and verifier not in ("passed", "not_run"):
        raise AgentTraceError("success requires passed or not_run verifier")
    if final_status in ("failed", "abstained") and verifier == "passed":
        raise AgentTraceError("failed or abstained trace cannot have passed verifier")

    try:
        payload = pretty_json_bytes(value)
    except (RecursionError, UnicodeEncodeError, ValueError):
        raise AgentTraceError("agent trace cannot be encoded as strict JSON") from None
    if len(payload) > MAX_TRACE_FILE_BYTES:
        raise AgentTraceError("agent trace exceeds the file byte limit")
    return dict(value)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise AgentTraceError("strict JSON contains a duplicate object key")
        value[key] = child
    return value


def load_trace_bytes(payload: bytes) -> dict[str, Any]:
    """Decode strict UTF-8 JSON and validate the resulting trace."""

    if type(payload) is not bytes or not payload:
        raise AgentTraceError("agent trace input must be nonempty bytes")
    if len(payload) > MAX_TRACE_FILE_BYTES:
        raise AgentTraceError("agent trace input exceeds the file byte limit")
    try:
        text = payload.decode("utf-8")
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except AgentTraceError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        raise AgentTraceError("agent trace input is not strict JSON") from None
    return validate_trace(value)


def trace_json_bytes(value: Mapping[str, Any]) -> bytes:
    return pretty_json_bytes(validate_trace(value))


def trace_file_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(trace_json_bytes(value)).hexdigest()


def trace_paths(trace_id: str, *, root: Path = LOCAL_TRACE_ROOT) -> TracePaths:
    if type(trace_id) is not str or TRACE_ID_PATTERN.fullmatch(trace_id) is None:
        raise AgentTraceError("trace_id must be lowercase 32-hex")
    checked_root = _assert_allowed_root(Path(root), create=False)
    return TracePaths(
        root=checked_root,
        candidate=checked_root / f".{trace_id}.json.candidate",
        final=checked_root / f"{trace_id}.json",
    )


def inspect_trace_state(trace_id: str, *, root: Path = LOCAL_TRACE_ROOT) -> str:
    paths = trace_paths(trace_id, root=root)
    if not paths.root.exists():
        return "absent"
    for path, label in ((paths.candidate, "candidate"), (paths.final, "final")):
        if path.is_symlink():
            raise AgentTraceError(f"trace {label} cannot be a symlink")
        if path.exists() and not path.is_file():
            raise AgentTraceError(f"trace {label} is not a regular file")
    candidate_exists = paths.candidate.exists()
    final_exists = paths.final.exists()
    if candidate_exists and final_exists:
        return "candidate-and-final"
    if candidate_exists:
        return "candidate"
    if final_exists:
        return "final"
    return "absent"


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_trace_file(path: Path, *, root: Path, require_pretty: bool) -> dict[str, Any]:
    checked_root = _assert_allowed_root(root, create=False)
    absolute = path.absolute()
    if absolute.parent != checked_root:
        raise AgentTraceError("trace file is not a direct child of trace root")
    if absolute.is_symlink():
        raise AgentTraceError("trace file cannot be a symlink")
    try:
        metadata = absolute.stat()
    except FileNotFoundError:
        raise AgentTraceError("trace file is absent") from None
    if not stat.S_ISREG(metadata.st_mode):
        raise AgentTraceError("trace file is not regular")
    if stat.S_IMODE(metadata.st_mode) & 0o077:
        raise AgentTraceError("trace file permissions expose local-sensitive data")
    if metadata.st_size <= 0 or metadata.st_size > MAX_TRACE_FILE_BYTES:
        raise AgentTraceError("trace file size is outside the allowed range")
    try:
        payload = absolute.read_bytes()
    except OSError as error:
        raise AgentTraceError(f"trace file read failed: {type(error).__name__}") from None
    if len(payload) != metadata.st_size:
        raise AgentTraceError("trace file changed during read")
    value = load_trace_bytes(payload)
    if require_pretty and payload != pretty_json_bytes(value):
        raise AgentTraceError("stored trace formatting differs")
    return value


def store_trace(
    value: Mapping[str, Any],
    *,
    root: Path = LOCAL_TRACE_ROOT,
) -> Path:
    """Exclusively persist one validated trace and preserve partial failures."""

    trace = validate_trace(value)
    payload = pretty_json_bytes(trace)
    trace_id = trace["trace_id"]
    checked_root = _assert_allowed_root(Path(root), create=True)
    paths = trace_paths(trace_id, root=checked_root)
    state = inspect_trace_state(trace_id, root=checked_root)
    if state != "absent":
        raise AgentTraceError(f"trace state blocks no-clobber store: {state}")

    try:
        descriptor = os.open(
            paths.candidate,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        raise AgentTraceError("trace candidate already exists") from None
    try:
        os.fchmod(descriptor, 0o600)
        handle = os.fdopen(descriptor, "wb", closefd=True)
        descriptor = -1
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        # A partial candidate is terminal for this trace ID and remains for inspection.
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)

    candidate = _read_trace_file(
        paths.candidate,
        root=checked_root,
        require_pretty=True,
    )
    if pretty_json_bytes(candidate) != payload:
        raise AgentTraceError("trace candidate differs after write")
    try:
        os.link(paths.candidate, paths.final, follow_symlinks=False)
    except FileExistsError:
        raise AgentTraceError("trace final no-clobber publish lost race") from None
    _fsync_directory(checked_root)
    final = _read_trace_file(paths.final, root=checked_root, require_pretty=True)
    if pretty_json_bytes(final) != payload:
        raise AgentTraceError("trace final differs after publish")
    paths.candidate.unlink()
    _fsync_directory(checked_root)
    return paths.final


def verify_stored_trace(
    trace_id: str,
    *,
    root: Path = LOCAL_TRACE_ROOT,
) -> dict[str, Any]:
    """Verify one final trace without changing it."""

    paths = trace_paths(trace_id, root=root)
    state = inspect_trace_state(trace_id, root=paths.root)
    if state != "final":
        raise AgentTraceError(f"trace is not in final state: {state}")
    value = _read_trace_file(paths.final, root=paths.root, require_pretty=True)
    if value["trace_id"] != trace_id:
        raise AgentTraceError("trace filename and trace_id differ")
    return value


__all__ = [
    "AgentTraceError",
    "CONTRACT_RELATIVE_PATH",
    "LOCAL_TRACE_RELATIVE_ROOT",
    "LOCAL_TRACE_ROOT",
    "MAX_TRACE_FILE_BYTES",
    "PREREGISTRATION_COMMIT",
    "TracePaths",
    "inspect_trace_state",
    "load_trace_bytes",
    "store_trace",
    "trace_file_sha256",
    "trace_json_bytes",
    "trace_paths",
    "validate_trace",
    "verify_stored_trace",
]
