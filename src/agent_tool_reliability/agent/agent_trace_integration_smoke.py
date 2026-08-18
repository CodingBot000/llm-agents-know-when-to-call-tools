"""Bounded LangGraph-to-trace integration proof with v2 persistence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time
from typing import Any, Callable, Literal, Mapping, TypedDict
import warnings

from langgraph.graph import END, START, StateGraph

from agent_tool_reliability.observability.agent_trace import (
    AgentTraceError,
    LOCAL_TRACE_ROOT,
    store_trace,
    trace_file_sha256,
    verify_stored_trace,
)
from agent_tool_reliability.observability.agent_trace_adapter import adapt_agent_event
from agent_tool_reliability.observability import (
    agent_trace_integration_smoke_contract_v2 as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "8aaaf0f9876cc54ea42ee6a4e9f0a5fabf6f168b"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_agent_trace_integration_smoke.py",
    "src/agent_tool_reliability/agent/agent_trace_integration_smoke.py",
)
ATTEMPT_SCOPE = "phase13-agent-trace-integration-smoke-attempt-v2"
RESULT_SCOPE = "phase13-agent-trace-integration-smoke-result-v2"
EVIDENCE_SCOPE = "phase13-agent-trace-integration-smoke-evidence-v2"
EXPECTED_PATHS = {
    "direct_success": (
        "validate_input", "route", "direct_answer", "adapt_trace", "store_trace", "finalize",
    ),
    "tool_success": (
        "validate_input", "route", "bounded_add", "adapt_trace", "store_trace", "finalize",
    ),
    "tool_failure_abstain": (
        "validate_input", "route", "bounded_add", "fallback_abstain",
        "adapt_trace", "store_trace", "finalize",
    ),
}


class AgentTraceIntegrationSmokeError(RuntimeError):
    """The integration proof or durable state violates its v2 contract."""


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    commit: str
    tree: str
    files: Mapping[str, str]

    def value(self) -> dict[str, Any]:
        return {
            "commit": self.commit,
            "files": dict(self.files),
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "tree": self.tree,
        }


@dataclass(frozen=True, slots=True)
class SmokePaths:
    project_root: Path
    attempt: Path
    result: Path
    evidence: Path
    trace_root: Path
    production: bool

    @classmethod
    def production_paths(cls) -> "SmokePaths":
        return cls(
            project_root=PROJECT_ROOT,
            attempt=PROJECT_ROOT / contract.ATTEMPT_RELATIVE_PATH,
            result=PROJECT_ROOT / contract.RESULT_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATH,
            trace_root=LOCAL_TRACE_ROOT,
            production=True,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "SmokePaths":
        root = root.resolve()
        return cls(
            project_root=root,
            attempt=root / "local/attempt.v2.json",
            result=root / "local/result.v2.json",
            evidence=root / "tracked/evidence.v2.json",
            trace_root=root / "traces",
            production=False,
        )


class SmokeState(TypedDict):
    role: str
    query: str
    task_id: str
    trace_id: str
    probe_probability: float
    route: str | None
    tool: str | None
    tool_started_monotonic_ns: int | None
    tool_finished_monotonic_ns: int | None
    tool_result: dict[str, Any] | None
    verifier: str | None
    final_status: str | None
    input_tokens: int
    output_tokens: int
    retry_count: int
    trace_value: dict[str, Any] | None
    trace_sha256: str | None
    trace_mode: int | None
    status: str
    path: tuple[str, ...]


def canonical_json_bytes(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def pretty_json_bytes(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _git(root: Path, *arguments: str) -> bytes:
    result = subprocess.run(["git", *arguments], cwd=root, capture_output=True, check=False)
    if result.returncode != 0:
        raise AgentTraceIntegrationSmokeError("Git provenance command failed")
    return result.stdout


def capture_execution_context() -> ExecutionContext:
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if dirty.returncode != 0 or dirty.stdout:
        raise AgentTraceIntegrationSmokeError("execution requires a clean Git tree")
    commit = _git(PROJECT_ROOT, "rev-parse", "HEAD").decode().strip()
    tree = _git(PROJECT_ROOT, "rev-parse", "HEAD^{tree}").decode().strip()
    files = {relative: sha256_file(PROJECT_ROOT / relative) for relative in EXECUTION_RELATIVE_PATHS}
    return ExecutionContext(commit=commit, tree=tree, files=files)


def verify_execution_context(value: Mapping[str, Any], *, production: bool) -> None:
    if set(value) != {"commit", "files", "preregistration_commit", "tree"}:
        raise AgentTraceIntegrationSmokeError("execution context fields differ")
    if value["preregistration_commit"] != PREREGISTRATION_COMMIT:
        raise AgentTraceIntegrationSmokeError("preregistration commit differs")
    if not production:
        return
    commit, tree, files = value["commit"], value["tree"], value["files"]
    if type(commit) is not str or type(tree) is not str or type(files) is not dict:
        raise AgentTraceIntegrationSmokeError("execution context types differ")
    if set(files) != set(EXECUTION_RELATIVE_PATHS):
        raise AgentTraceIntegrationSmokeError("execution file inventory differs")
    historical_tree = _git(PROJECT_ROOT, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    if historical_tree != tree:
        raise AgentTraceIntegrationSmokeError("stored execution tree differs")
    for relative in EXECUTION_RELATIVE_PATHS:
        blob = _git(PROJECT_ROOT, "cat-file", "blob", f"{commit}:{relative}")
        if sha256_bytes(blob) != files[relative]:
            raise AgentTraceIntegrationSmokeError("stored execution file differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, commit],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    ).returncode != 0:
        raise AgentTraceIntegrationSmokeError("execution does not descend from contract")


def _assert_paths(paths: SmokePaths) -> None:
    if paths.production:
        if paths != SmokePaths.production_paths():
            raise AgentTraceIntegrationSmokeError("production paths differ")
    elif paths.project_root.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        raise AgentTraceIntegrationSmokeError("synthetic root cannot be inside project")
    for path in (paths.attempt, paths.result, paths.evidence, paths.trace_root):
        if path.is_symlink():
            raise AgentTraceIntegrationSmokeError("integration-smoke path cannot be symlink")


def _write_exclusive(
    path: Path, payload: bytes, mode: int, *, private_parent: bool
) -> None:
    if private_parent:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(path.parent, 0o700)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    directory_descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


def trace_id_for_role(role: str, semantic: str) -> str:
    if role not in contract.CASE_ROLES:
        raise AgentTraceIntegrationSmokeError("case role differs")
    return sha256_bytes(f"{semantic}:{role}".encode("utf-8"))[:32]


def bounded_add(left: int, right: int, *, fail: bool = False) -> dict[str, Any]:
    if type(left) is not int or type(right) is not int:
        raise AgentTraceIntegrationSmokeError("bounded_add inputs differ")
    if abs(left) > 1_000_000 or abs(right) > 1_000_000:
        raise AgentTraceIntegrationSmokeError("bounded_add input exceeds bound")
    if fail:
        return {"code": "synthetic_failure", "status": "error"}
    return {"status": "ok", "value": left + right}


def _words(value: str) -> int:
    return len(value.split())


def _append(state: Mapping[str, Any], node: str) -> tuple[str, ...]:
    path = state.get("path")
    if type(path) is not tuple:
        raise AgentTraceIntegrationSmokeError("workflow path differs")
    return (*path, node)


def initial_state(role: str, semantic: str) -> SmokeState:
    cases = {item["role"]: item for item in contract.build_contract()["case_plan"]}
    if role not in cases:
        raise AgentTraceIntegrationSmokeError("case role differs")
    query = f"synthetic integration case {role.replace('_', ' ')}"
    return {
        "role": role,
        "query": query,
        "task_id": f"synthetic-{role}",
        "trace_id": trace_id_for_role(role, semantic),
        "probe_probability": cases[role]["probe_probability"],
        "route": None,
        "tool": None,
        "tool_started_monotonic_ns": None,
        "tool_finished_monotonic_ns": None,
        "tool_result": None,
        "verifier": None,
        "final_status": None,
        "input_tokens": _words(query),
        "output_tokens": 0,
        "retry_count": 0,
        "trace_value": None,
        "trace_sha256": None,
        "trace_mode": None,
        "status": "initialized",
        "path": (),
    }


def build_graph(
    paths: SmokePaths,
    *,
    clock: Callable[[], int] = time.monotonic_ns,
    store: Callable[..., Path] = store_trace,
) -> Any:
    def validate_input(state: SmokeState) -> dict[str, Any]:
        if state["status"] != "initialized" or state["retry_count"] != 0:
            raise AgentTraceIntegrationSmokeError("initial state differs")
        return {"status": "validated", "path": _append(state, "validate_input")}

    def route(state: SmokeState) -> dict[str, Any]:
        selected = "tool" if state["probe_probability"] >= 0.5 else "direct"
        return {"route": selected, "status": "routed", "path": _append(state, "route")}

    def route_edge(state: SmokeState) -> Literal["direct_answer", "bounded_add"]:
        return "direct_answer" if state["route"] == "direct" else "bounded_add"

    def direct_answer(state: SmokeState) -> dict[str, Any]:
        output = "synthetic direct complete"
        return {
            "final_status": "success",
            "output_tokens": _words(output),
            "status": "resolved",
            "verifier": "not_run",
            "path": _append(state, "direct_answer"),
        }

    def tool_node(state: SmokeState) -> dict[str, Any]:
        started = clock()
        failed = state["role"] == "tool_failure_abstain"
        result = bounded_add(2, 3, fail=failed)
        finished = clock()
        if type(started) is not int or type(finished) is not int:
            raise AgentTraceIntegrationSmokeError("clock must return integer nanoseconds")
        return {
            "tool": "bounded_add",
            "tool_started_monotonic_ns": started,
            "tool_finished_monotonic_ns": finished,
            "tool_result": result,
            "verifier": "failed" if failed else "passed",
            "final_status": None if failed else "success",
            "output_tokens": _words("abstained" if failed else str(result["value"])),
            "status": "tool_failed" if failed else "resolved",
            "path": _append(state, "bounded_add"),
        }

    def tool_edge(state: SmokeState) -> Literal["fallback_abstain", "adapt_trace"]:
        return "fallback_abstain" if state["status"] == "tool_failed" else "adapt_trace"

    def fallback(state: SmokeState) -> dict[str, Any]:
        return {
            "final_status": "abstained",
            "status": "resolved",
            "path": _append(state, "fallback_abstain"),
        }

    def adapt(state: SmokeState) -> dict[str, Any]:
        event = {
            "adapter_schema_version": 1,
            "trace_id": state["trace_id"],
            "task_id": state["task_id"],
            "query": state["query"],
            "probe_probability": state["probe_probability"],
            "route": state["route"],
            "tool": state["tool"],
            "tool_started_monotonic_ns": state["tool_started_monotonic_ns"],
            "tool_finished_monotonic_ns": state["tool_finished_monotonic_ns"],
            "tool_result": state["tool_result"],
            "verifier": state["verifier"],
            "retry_count": state["retry_count"],
            "final_status": state["final_status"],
            "input_tokens": state["input_tokens"],
            "output_tokens": state["output_tokens"],
        }
        return {
            "trace_value": adapt_agent_event(event),
            "status": "adapted",
            "path": _append(state, "adapt_trace"),
        }

    def store_node(state: SmokeState) -> dict[str, Any]:
        trace = state["trace_value"]
        if type(trace) is not dict:
            raise AgentTraceIntegrationSmokeError("adapted trace is missing")
        path = store(trace, root=paths.trace_root)
        return {
            "trace_sha256": trace_file_sha256(trace),
            "trace_mode": stat.S_IMODE(path.stat().st_mode),
            "status": "stored",
            "path": _append(state, "store_trace"),
        }

    def finalize(state: SmokeState) -> dict[str, Any]:
        if state["status"] != "stored":
            raise AgentTraceIntegrationSmokeError("finalize received unstored state")
        return {"status": "completed", "path": _append(state, "finalize")}

    builder = StateGraph(SmokeState)
    for name, node in (
        ("validate_input", validate_input), ("route", route),
        ("direct_answer", direct_answer), ("bounded_add", tool_node),
        ("fallback_abstain", fallback), ("adapt_trace", adapt),
        ("store_trace", store_node), ("finalize", finalize),
    ):
        builder.add_node(name, node)
    builder.add_edge(START, "validate_input")
    builder.add_edge("validate_input", "route")
    builder.add_conditional_edges(
        "route", route_edge, {"direct_answer": "direct_answer", "bounded_add": "bounded_add"}
    )
    builder.add_edge("direct_answer", "adapt_trace")
    builder.add_conditional_edges(
        "bounded_add", tool_edge,
        {"fallback_abstain": "fallback_abstain", "adapt_trace": "adapt_trace"},
    )
    builder.add_edge("fallback_abstain", "adapt_trace")
    builder.add_edge("adapt_trace", "store_trace")
    builder.add_edge("store_trace", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


def _case_record(state: Mapping[str, Any]) -> dict[str, Any]:
    role = state["role"]
    if tuple(state["path"]) != EXPECTED_PATHS[role] or state["status"] != "completed":
        raise AgentTraceIntegrationSmokeError("workflow outcome path differs")
    trace = state["trace_value"]
    if type(trace) is not dict:
        raise AgentTraceIntegrationSmokeError("workflow trace differs")
    return {
        "final_status": trace["final_status"],
        "path": list(state["path"]),
        "role": role,
        "route": trace["route"],
        "tokens": trace["tokens"],
        "tool_invoked": trace["tool"] is not None,
        "tool_latency_ms": trace["tool_latency_ms"],
        "trace_id": trace["trace_id"],
        "trace_mode": state["trace_mode"],
        "trace_sha256": state["trace_sha256"],
        "verifier": trace["verifier"],
    }


def execute_cases(paths: SmokePaths, semantic: str) -> tuple[dict[str, Any], ...]:
    graph = build_graph(paths)
    records = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for role in contract.CASE_ROLES:
            records.append(_case_record(graph.invoke(initial_state(role, semantic))))
    if caught:
        raise AgentTraceIntegrationSmokeError("warning during integration-smoke execution")
    return tuple(records)


def _aggregate(records: tuple[Mapping[str, Any], ...]) -> dict[str, Any]:
    latencies = [item["tool_latency_ms"] for item in records if item["tool_latency_ms"] is not None]
    return {
        "abstained_count": sum(item["final_status"] == "abstained" for item in records),
        "case_count": len(records),
        "direct_count": sum(item["route"] == "direct" for item in records),
        "success_count": sum(item["final_status"] == "success" for item in records),
        "tool_count": sum(bool(item["tool_invoked"]) for item in records),
        "tool_latency_ms_max": max(latencies),
        "tool_latency_ms_min": min(latencies),
        "tool_latency_ms_sum": sum(latencies),
        "trace_sha256_inventory": sha256_bytes(
            canonical_json_bytes([item["trace_sha256"] for item in records])
        ),
    }


def _result_value(records: tuple[Mapping[str, Any], ...], context: ExecutionContext) -> dict[str, Any]:
    return with_semantic(
        {
            "aggregate": _aggregate(records),
            "cases": [dict(item) for item in records],
            "contract_semantic_sha256": contract.verify()["semantic_sha256"],
            "execution": context.value(),
            "scope": RESULT_SCOPE,
            "status": "complete",
        }
    )


def _evidence_value(result: Mapping[str, Any], result_sha256: str) -> dict[str, Any]:
    cases = [
        {
            "final_status": item["final_status"], "role": item["role"],
            "route": item["route"], "tool_invoked": item["tool_invoked"],
            "trace_sha256": item["trace_sha256"], "verifier": item["verifier"],
        }
        for item in result["cases"]
    ]
    return with_semantic(
        {
            "aggregate": dict(result["aggregate"]),
            "boundaries": {
                "engineering_integration_proof_only": True,
                "model_or_probe_invoked": False,
                "network_performed": False,
                "performance_metric_computed": False,
                "raw_query_task_trace_or_tool_result_tracked": False,
            },
            "cases": cases,
            "contract_semantic_sha256": result["contract_semantic_sha256"],
            "execution": dict(result["execution"]),
            "local_result_sha256": result_sha256,
            "scope": EVIDENCE_SCOPE,
            "status": "verified",
        }
    )


def _load_strict(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise AgentTraceIntegrationSmokeError("integration-smoke artifact is missing")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        raise AgentTraceIntegrationSmokeError("integration-smoke artifact is invalid") from None
    if type(value) is not dict or value.get("semantic_sha256") != semantic_sha256(value):
        raise AgentTraceIntegrationSmokeError("integration-smoke artifact semantic differs")
    return value


def inspect_state(paths: SmokePaths) -> str:
    _assert_paths(paths)
    present = tuple(path.exists() or path.is_symlink() for path in (paths.attempt, paths.result, paths.evidence))
    if present == (False, False, False):
        return "start"
    if present == (True, True, True):
        return "complete"
    return "terminal-incomplete"


def verify_input() -> dict[str, Any]:
    value = contract.verify()
    paths = SmokePaths.production_paths()
    return {
        "case_count": len(contract.CASE_ROLES),
        "contract_semantic_sha256": value["semantic_sha256"],
        "integration_or_tool_performed": False,
        "production_state": inspect_state(paths),
    }


def run_once(paths: SmokePaths, *, context: ExecutionContext) -> dict[str, Any]:
    _assert_paths(paths)
    contract_value = contract.verify()
    if inspect_state(paths) != "start":
        raise AgentTraceIntegrationSmokeError("integration-smoke version cannot be retried")
    marker = {
        "contract_semantic_sha256": contract_value["semantic_sha256"],
        "execution": context.value(),
        "scope": ATTEMPT_SCOPE,
        "same_version_retry_allowed": False,
    }
    _write_exclusive(paths.attempt, pretty_json_bytes(marker), 0o600, private_parent=True)
    records = execute_cases(paths, contract_value["semantic_sha256"])
    result = _result_value(records, context)
    result_payload = pretty_json_bytes(result)
    _write_exclusive(paths.result, result_payload, 0o600, private_parent=True)
    evidence = _evidence_value(result, sha256_bytes(result_payload))
    _write_exclusive(paths.evidence, pretty_json_bytes(evidence), 0o644, private_parent=False)
    verify_result(paths, strict_replay=False)
    return result


def _verify_case_records(paths: SmokePaths, result: Mapping[str, Any]) -> None:
    cases = result["cases"]
    if type(cases) is not list or [item["role"] for item in cases] != list(contract.CASE_ROLES):
        raise AgentTraceIntegrationSmokeError("integration-smoke case inventory differs")
    expected_cases = {item["role"]: item for item in contract.build_contract()["case_plan"]}
    for item in cases:
        role, expected = item["role"], expected_cases[item["role"]]
        if (
            item["route"] != expected["expected_route"]
            or item["final_status"] != expected["expected_final_status"]
            or item["verifier"] != expected["expected_verifier"]
            or item["tool_invoked"] is not expected["tool_invocation_expected"]
            or tuple(item["path"]) != EXPECTED_PATHS[role]
            or item["trace_mode"] != 0o600
        ):
            raise AgentTraceIntegrationSmokeError("integration-smoke case outcome differs")
        try:
            trace = verify_stored_trace(item["trace_id"], root=paths.trace_root)
        except AgentTraceError:
            raise AgentTraceIntegrationSmokeError("integration-smoke stored trace invalid") from None
        if trace_file_sha256(trace) != item["trace_sha256"]:
            raise AgentTraceIntegrationSmokeError("integration-smoke trace hash differs")
        if trace["route"] != item["route"] or trace["final_status"] != item["final_status"]:
            raise AgentTraceIntegrationSmokeError("integration-smoke stored trace differs")


def _strict_replay(result: Mapping[str, Any]) -> None:
    for item in result["cases"]:
        role = item["role"]
        if role == "direct_success":
            expected_tool = False
        elif role == "tool_success":
            expected_tool = bounded_add(2, 3) == {"status": "ok", "value": 5}
        else:
            expected_tool = bounded_add(2, 3, fail=True) == {
                "code": "synthetic_failure", "status": "error",
            }
        if bool(item["tool_invoked"]) is not expected_tool:
            raise AgentTraceIntegrationSmokeError("integration-smoke strict replay differs")


def verify_result(paths: SmokePaths, *, strict_replay: bool) -> dict[str, Any]:
    _assert_paths(paths)
    contract_value = contract.verify()
    if inspect_state(paths) != "complete":
        raise AgentTraceIntegrationSmokeError("integration-smoke durable state is incomplete")
    if stat.S_IMODE(paths.attempt.parent.stat().st_mode) != 0o700:
        raise AgentTraceIntegrationSmokeError("integration-smoke local directory is not private")
    if stat.S_IMODE(paths.attempt.stat().st_mode) != 0o600 or stat.S_IMODE(paths.result.stat().st_mode) != 0o600:
        raise AgentTraceIntegrationSmokeError("integration-smoke local file is not private")
    marker = json.loads(paths.attempt.read_text(encoding="utf-8"))
    if marker.get("scope") != ATTEMPT_SCOPE or marker.get("same_version_retry_allowed") is not False:
        raise AgentTraceIntegrationSmokeError("integration-smoke marker differs")
    result = _load_strict(paths.result)
    evidence = _load_strict(paths.evidence)
    if result.get("scope") != RESULT_SCOPE or result.get("status") != "complete":
        raise AgentTraceIntegrationSmokeError("integration-smoke result differs")
    if result.get("contract_semantic_sha256") != contract_value["semantic_sha256"]:
        raise AgentTraceIntegrationSmokeError("integration-smoke contract binding differs")
    if marker.get("execution") != result.get("execution"):
        raise AgentTraceIntegrationSmokeError("integration-smoke marker execution differs")
    verify_execution_context(result["execution"], production=paths.production)
    _verify_case_records(paths, result)
    if result["aggregate"] != _aggregate(tuple(result["cases"])):
        raise AgentTraceIntegrationSmokeError("integration-smoke aggregate differs")
    if canonical_json_bytes(evidence) != canonical_json_bytes(
        _evidence_value(result, sha256_file(paths.result))
    ):
        raise AgentTraceIntegrationSmokeError("integration-smoke evidence differs")
    if strict_replay:
        _strict_replay(result)
    return result
