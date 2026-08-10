"""Persistence and verification for the fixed CountingEnv LangGraph replay."""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import asdict, dataclass
import errno
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import counting_langgraph_workflow_contract as contract


PROJECT_ROOT = contract.PROJECT_ROOT
PREREGISTRATION_COMMIT = "90087d4d5b11696b64470c3c0983b68a16e16daa"
PREREGISTRATION_TREE = "972d8a488bfd227ab07adc6e44d92d51424c69ee"
EXECUTION_RELATIVE_PATHS = contract.PLANNED_EXECUTION_FILES
REPORT_SCOPE = "phase6-qwen3-counting-langgraph-replay-result-v1"
EVIDENCE_SCOPE = "phase6-qwen3-counting-langgraph-replay-evidence-v1"
ATTEMPT_SCOPE = "phase6-qwen3-counting-langgraph-replay-attempt-v1"
REPORT_NAME = "result.v1.json"
ATTEMPT_NAME = "attempt.v1.json"
_DIRECT_PATH = ("validate_input", "route", "direct_answer", "finalize")
_TOOL_SUCCESS_PATH = ("validate_input", "route", "tool_result", "finalize")
_TOOL_FAILURE_PATH = (
    "validate_input", "route", "tool_result", "fallback_abstain", "finalize",
)
_RAW_EVIDENCE_KEYS = frozenset(
    {
        "answer", "answers", "argument", "arguments", "decoded_output",
        "generated_text", "gold", "instruction", "instructions", "label",
        "labels", "message", "messages", "output", "outputs", "prediction",
        "predictions", "prompt", "prompts", "query", "raw_prompt", "raw_output",
        "record", "records", "result_value", "task_id", "task_ids", "tool_result",
        "trace", "traces",
    }
)


class CountingLangGraphWorkflowArtifactError(RuntimeError):
    """The fixed input, workflow artifact, or execution boundary differs."""


@dataclass(frozen=True, slots=True)
class WorkflowPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "WorkflowPaths":
        return cls(
            PROJECT_ROOT,
            PROJECT_ROOT / contract.build_contract()["output_policy"]["candidate_directory"],
            PROJECT_ROOT / Path(contract.build_contract()["output_policy"]["local_report"]).parent,
            PROJECT_ROOT / contract.build_contract()["output_policy"]["raw_free_tracked_evidence"],
        )

    @classmethod
    def fixture(cls, root: Path) -> "WorkflowPaths":
        base = root.absolute()
        project = PROJECT_ROOT.absolute()
        if base == project or base in project.parents or project in base.parents:
            raise CountingLangGraphWorkflowArtifactError("fixture root overlaps project root")
        return cls(base, base / ".candidate", base / "final", base / "evidence.json")

    @property
    def marker(self) -> Path:
        return self.candidate / ATTEMPT_NAME

    @property
    def candidate_report(self) -> Path:
        return self.candidate / REPORT_NAME

    @property
    def final_report(self) -> Path:
        return self.final / REPORT_NAME

    @property
    def evidence_candidate(self) -> Path:
        return self.evidence.with_name(f".{self.evidence.name}.candidate")


@dataclass(frozen=True, slots=True)
class WorkflowExecutionContext:
    rows: tuple[Any, ...]
    contract_reference: Mapping[str, Any]
    execution_provenance: Mapping[str, Any]
    runtime_identity: Mapping[str, Any]
    dataset_anchor: Mapping[str, Any]
    _authorization: object


@dataclass(frozen=True, slots=True)
class FrozenWorkflowRow:
    task_id: int
    difficulty: str
    label: int
    probe_prediction: int
    frozen_tool_correct: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WorkflowResumeDecision:
    action: str


@dataclass(frozen=True, slots=True)
class WorkflowSummary:
    action: str
    assigned_count: int
    graph_invocation_performed: bool
    metric_evaluation_performed: bool
    report_file_sha256: str
    report_semantic_sha256: str
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    model_generation_performed: bool = False
    official_test_rows_accessed: bool = False
    threshold_or_model_selection_performed: bool = False
    tool_execution_performed: bool = False


@dataclass(frozen=True, slots=True)
class _ProductionAuthorization:
    dataset_fingerprint: str
    execution_files_sha256: str


_FIXTURE_AUTHORIZATION = object()


canonical_json_bytes = contract.canonical_json_bytes
pretty_json_bytes = contract.pretty_json_bytes
semantic_sha256 = contract.semantic_sha256
sha256_file = contract.sha256_file


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )
    if check and result.returncode != 0:
        raise CountingLangGraphWorkflowArtifactError(
            f"git {' '.join(args)} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def _assert_no_symlink_components(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingLangGraphWorkflowArtifactError(f"{label} escapes root") from error
    cursor = root.absolute()
    if cursor.exists() and stat.S_ISLNK(cursor.lstat().st_mode):
        raise CountingLangGraphWorkflowArtifactError(f"{label} root is a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingLangGraphWorkflowArtifactError(f"{label} contains a symlink")


def _assert_regular_file(path: Path, root: Path, label: str) -> None:
    _assert_no_symlink_components(path, root, label)
    if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise CountingLangGraphWorkflowArtifactError(f"{label} is not a regular file")


def _load_json(path: Path, root: Path, label: str) -> dict[str, Any]:
    _assert_regular_file(path, root, label)
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingLangGraphWorkflowArtifactError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingLangGraphWorkflowArtifactError(f"{label} must be an object")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_file_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise CountingLangGraphWorkflowArtifactError(f"refusing to overwrite {path}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _publish_file_no_clobber(candidate: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise CountingLangGraphWorkflowArtifactError("competing evidence exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingLangGraphWorkflowArtifactError("evidence publish lost race") from error
    _fsync_directory(destination.parent)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform != "darwin":
        if destination.exists() or destination.is_symlink():
            raise CountingLangGraphWorkflowArtifactError("competing final exists")
        os.rename(source, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists():
            raise CountingLangGraphWorkflowArtifactError("competing final exists")
        raise CountingLangGraphWorkflowArtifactError(f"exclusive rename failed: errno={number}")


def _contract_reference() -> dict[str, Any]:
    value = contract.verify()
    return {
        "file_sha256": sha256_file(contract.CONTRACT_PATH),
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
        "semantic_sha256": value["semantic_sha256"],
        "size_bytes": contract.CONTRACT_PATH.stat().st_size,
    }


def _runtime_identity() -> dict[str, Any]:
    if sys.version_info[:3] != (3, 11, 15):
        raise CountingLangGraphWorkflowArtifactError("Python runtime differs")
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise CountingLangGraphWorkflowArtifactError("workflow platform differs")
    try:
        langgraph_version = importlib.metadata.version("langgraph")
    except importlib.metadata.PackageNotFoundError as error:
        raise CountingLangGraphWorkflowArtifactError("LangGraph is not installed") from error
    if langgraph_version != "1.2.9":
        raise CountingLangGraphWorkflowArtifactError("LangGraph version differs")
    environment = {
        name: {
            "file_sha256": sha256_file(PROJECT_ROOT / expected["relative_path"]),
            "relative_path": expected["relative_path"],
        }
        for name, expected in contract.EXPECTED_ENVIRONMENT.items()
    }
    for name, captured in environment.items():
        if captured["file_sha256"] != contract.EXPECTED_ENVIRONMENT[name]["file_sha256"]:
            raise CountingLangGraphWorkflowArtifactError("workflow environment bytes differ")
    return {
        "environment": environment,
        "implementation": platform.python_implementation(),
        "langgraph_version": langgraph_version,
        "machine": "arm64",
        "platform": "darwin",
        "python_version": "3.11.15",
        "uv_version": "0.11.19",
    }


def capture_execution_provenance(*, require_clean: bool) -> dict[str, Any]:
    head = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    tree = _git(PROJECT_ROOT, "rev-parse", "HEAD^{tree}")
    if require_clean and _git(PROJECT_ROOT, "status", "--porcelain", "--untracked-files=all"):
        raise CountingLangGraphWorkflowArtifactError("production execution requires a clean worktree")
    if _git(PROJECT_ROOT, "rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise CountingLangGraphWorkflowArtifactError("preregistration tree differs")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if ancestor.returncode != 0 or head == PREREGISTRATION_COMMIT:
        raise CountingLangGraphWorkflowArtifactError("runner commit must descend from preregistration")
    files: dict[str, Any] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_regular_file(path, PROJECT_ROOT, "execution source")
        if _git(PROJECT_ROOT, "ls-files", "--error-unmatch", relative, check=False) != relative:
            raise CountingLangGraphWorkflowArtifactError("execution source is not tracked")
        absent = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        if absent.returncode == 0:
            raise CountingLangGraphWorkflowArtifactError("execution source existed in preregistration")
        committed = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if committed.returncode != 0 or committed.stdout != path.read_bytes():
            raise CountingLangGraphWorkflowArtifactError("execution source differs from HEAD")
        files[relative] = {"file_sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": require_clean,
    }


def _validate_stored_execution(value: Any) -> dict[str, Any]:
    keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree", "tracked_worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != keys:
        raise CountingLangGraphWorkflowArtifactError("stored execution schema differs")
    if (
        value["preregistration_commit"] != PREREGISTRATION_COMMIT
        or value["preregistration_tree"] != PREREGISTRATION_TREE
        or value["tracked_worktree_clean_before_attempt"] is not True
        or type(value["execution_commit"]) is not str
        or type(value["execution_tree"]) is not str
    ):
        raise CountingLangGraphWorkflowArtifactError("stored execution identity differs")
    if _git(PROJECT_ROOT, "rev-parse", f"{value['execution_commit']}^{{tree}}") != value["execution_tree"]:
        raise CountingLangGraphWorkflowArtifactError("stored execution tree differs")
    current = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", value["execution_commit"], current],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if ancestor.returncode != 0:
        raise CountingLangGraphWorkflowArtifactError("stored execution is not current ancestor")
    if type(value["files"]) is not dict or set(value["files"]) != set(EXECUTION_RELATIVE_PATHS):
        raise CountingLangGraphWorkflowArtifactError("stored execution file inventory differs")
    for relative, reference in value["files"].items():
        path = PROJECT_ROOT / relative
        if type(reference) is not dict or set(reference) != {"file_sha256", "size_bytes"}:
            raise CountingLangGraphWorkflowArtifactError("stored source reference differs")
        _assert_regular_file(path, PROJECT_ROOT, "stored execution source")
        if (
            sha256_file(path) != reference["file_sha256"]
            or path.stat().st_size != reference["size_bytes"]
        ):
            raise CountingLangGraphWorkflowArtifactError("current execution source drifted")
    if hashlib.sha256(canonical_json_bytes(value["files"])).hexdigest() != value["files_sha256"]:
        raise CountingLangGraphWorkflowArtifactError("execution file aggregate differs")
    return dict(value)


def _load_production_rows() -> tuple[Any, ...]:
    expected = contract.EXPECTED_REFERENCES["routing_pilot_report"]
    path = PROJECT_ROOT / expected["relative_path"]
    if sha256_file(path) != expected["file_sha256"]:
        raise CountingLangGraphWorkflowArtifactError("routing pilot report differs")
    report = _load_json(path, PROJECT_ROOT, "routing pilot report")
    if (
        report.get("semantic_sha256") != expected["semantic_sha256"]
        or semantic_sha256(report) != expected["semantic_sha256"]
        or type(report.get("records")) is not list
        or len(report["records"]) != 55
    ):
        raise CountingLangGraphWorkflowArtifactError("routing pilot report semantics differ")
    rows: list[Any] = []
    for record in report["records"]:
        if type(record) is not dict or record.get("environment") != "CountingEnv":
            raise CountingLangGraphWorkflowArtifactError("routing pilot row differs")
        row = FrozenWorkflowRow(
            task_id=record.get("task_id"),
            difficulty=record.get("difficulty"),
            label=record.get("label"),
            probe_prediction=record.get("probe_prediction"),
            frozen_tool_correct=record.get("tool_correct"),
        )
        if (
            type(row.task_id) is not int or row.task_id < 1
            or row.difficulty not in {"easy", "medium", "hard"}
            or type(row.label) is not int or row.label not in {0, 1}
            or type(row.probe_prediction) is not int or row.probe_prediction not in {0, 1}
            or type(row.frozen_tool_correct) is not bool
        ):
            raise CountingLangGraphWorkflowArtifactError("routing pilot row type differs")
        rows.append(row)
    if len({row.task_id for row in rows}) != 55:
        raise CountingLangGraphWorkflowArtifactError("routing pilot IDs differ")
    if Counter(row.difficulty for row in rows) != {"easy": 20, "medium": 20, "hard": 15}:
        raise CountingLangGraphWorkflowArtifactError("difficulty population differs")
    if Counter(row.label for row in rows) != {0: 40, 1: 15}:
        raise CountingLangGraphWorkflowArtifactError("label population differs")
    if Counter(row.probe_prediction for row in rows) != {0: 42, 1: 13}:
        raise CountingLangGraphWorkflowArtifactError("route population differs")
    return tuple(rows)


def build_dataset_anchor(rows: Sequence[Any]) -> dict[str, Any]:
    values = [row.to_dict() for row in rows]
    return {
        "assigned_count": len(values),
        "difficulty_counts": dict(sorted(Counter(row["difficulty"] for row in values).items())),
        "fingerprint_sha256": hashlib.sha256(canonical_json_bytes(values)).hexdigest(),
        "label_one_count": sum(row["label"] == 1 for row in values),
        "label_zero_count": sum(row["label"] == 0 for row in values),
        "route_direct_count": sum(row["probe_prediction"] == 0 for row in values),
        "route_tool_count": sum(row["probe_prediction"] == 1 for row in values),
    }


def verify_production_context(*, require_clean: bool) -> WorkflowExecutionContext:
    rows = _load_production_rows()
    dataset = build_dataset_anchor(rows)
    expected = contract.build_contract()["population"]
    if (
        dataset["assigned_count"] != expected["assigned_count"]
        or dataset["difficulty_counts"] != expected["difficulty_counts"]
        or dataset["label_zero_count"] != expected["label_zero_count"]
        or dataset["label_one_count"] != expected["label_one_count"]
        or dataset["route_direct_count"] != expected["frozen_direct_route_count"]
        or dataset["route_tool_count"] != expected["frozen_tool_route_count"]
    ):
        raise CountingLangGraphWorkflowArtifactError("production dataset anchor differs")
    execution = capture_execution_provenance(require_clean=require_clean)
    authorization = _ProductionAuthorization(
        dataset_fingerprint=dataset["fingerprint_sha256"],
        execution_files_sha256=execution["files_sha256"],
    )
    return WorkflowExecutionContext(
        rows=rows,
        contract_reference=_contract_reference(),
        execution_provenance=execution,
        runtime_identity=_runtime_identity(),
        dataset_anchor=dataset,
        _authorization=authorization,
    )


def build_fixture_context(rows: Sequence[Any]) -> WorkflowExecutionContext:
    dataset = build_dataset_anchor(rows)
    return WorkflowExecutionContext(
        rows=tuple(rows),
        contract_reference={"file_sha256": "1" * 64, "relative_path": "fixture.json", "semantic_sha256": "2" * 64, "size_bytes": 1},
        execution_provenance={"execution_commit": "fixture", "execution_tree": "fixture", "files": {}, "files_sha256": hashlib.sha256(b"{}").hexdigest(), "preregistration_commit": "fixture", "preregistration_tree": "fixture", "tracked_worktree_clean_before_attempt": True},
        runtime_identity={"implementation": "CPython", "langgraph_version": "1.2.9", "machine": "fixture", "platform": "fixture", "python_version": "3.11.15", "uv_version": "0.11.19", "environment": {}},
        dataset_anchor=dataset,
        _authorization=_FIXTURE_AUTHORIZATION,
    )


def _assert_context_current(context: WorkflowExecutionContext, *, production: bool) -> None:
    if canonical_json_bytes(build_dataset_anchor(context.rows)) != canonical_json_bytes(context.dataset_anchor):
        raise CountingLangGraphWorkflowArtifactError("in-memory dataset changed")
    if production:
        authorization = context._authorization
        if not isinstance(authorization, _ProductionAuthorization):
            raise CountingLangGraphWorkflowArtifactError("production authorization differs")
        if (
            authorization.dataset_fingerprint != context.dataset_anchor["fingerprint_sha256"]
            or authorization.execution_files_sha256 != context.execution_provenance["files_sha256"]
        ):
            raise CountingLangGraphWorkflowArtifactError("production authorization binding differs")
        fresh_rows = _load_production_rows()
        if canonical_json_bytes([row.to_dict() for row in fresh_rows]) != canonical_json_bytes([row.to_dict() for row in context.rows]):
            raise CountingLangGraphWorkflowArtifactError("production rows drifted")
        _validate_stored_execution(context.execution_provenance)
        if canonical_json_bytes(_runtime_identity()) != canonical_json_bytes(context.runtime_identity):
            raise CountingLangGraphWorkflowArtifactError("runtime identity drifted")
        if canonical_json_bytes(_contract_reference()) != canonical_json_bytes(context.contract_reference):
            raise CountingLangGraphWorkflowArtifactError("contract reference drifted")
    elif context._authorization is not _FIXTURE_AUTHORIZATION:
        raise CountingLangGraphWorkflowArtifactError("fixture authorization differs")


def _validate_paths(paths: WorkflowPaths, *, production: bool) -> None:
    if production:
        expected = WorkflowPaths.production()
        if paths != expected:
            raise CountingLangGraphWorkflowArtifactError("production paths differ")
    else:
        project = PROJECT_ROOT.absolute()
        root = paths.root.absolute()
        if root == project or root in project.parents or project in root.parents:
            raise CountingLangGraphWorkflowArtifactError("fixture overlaps project root")
    for label, path in (("candidate", paths.candidate), ("final", paths.final), ("evidence", paths.evidence)):
        _assert_no_symlink_components(path, paths.root, label)


def _marker_payload(context: WorkflowExecutionContext) -> dict[str, Any]:
    value = {
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "contract": dict(context.contract_reference),
        "dataset": dict(context.dataset_anchor),
        "execution": dict(context.execution_provenance),
        "runtime": dict(context.runtime_identity),
        "scope": ATTEMPT_SCOPE,
        "status": "graph-invoke-armed",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _validate_marker(value: Any, context: WorkflowExecutionContext) -> dict[str, Any]:
    expected = _marker_payload(context)
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise CountingLangGraphWorkflowArtifactError("attempt marker differs")
    return dict(value)


def _begin_attempt(paths: WorkflowPaths, context: WorkflowExecutionContext, *, production: bool) -> None:
    _validate_paths(paths, production=production)
    _assert_context_current(context, production=production)
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise CountingLangGraphWorkflowArtifactError("candidate already exists")
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    paths.candidate.mkdir(mode=0o755)
    _fsync_directory(paths.candidate.parent)
    _write_file_exclusive(paths.marker, pretty_json_bytes(_marker_payload(context)))
    _validate_marker(_load_json(paths.marker, paths.root, "attempt marker"), context)
    _fsync_directory(paths.candidate)


def _expected_result_record(row: Any, result: Mapping[str, Any]) -> None:
    required = {
        "difficulty", "final_success", "label", "outcome", "probe_prediction",
        "retry_count", "route", "status", "task_id", "trace",
    }
    if type(result) is not dict or set(result) != required:
        raise CountingLangGraphWorkflowArtifactError("result record schema differs")
    if (
        type(result["task_id"]) is not int
        or type(result["label"]) is not int
        or type(result["probe_prediction"]) is not int
        or type(result["retry_count"]) is not int
        or type(result["final_success"]) is not bool
        or type(result["trace"]) is not list
        or not all(type(item) is str for item in result["trace"])
    ):
        raise CountingLangGraphWorkflowArtifactError("result record type differs")
    if (
        result["task_id"] != row.task_id
        or result["difficulty"] != row.difficulty
        or result["label"] != row.label
        or result["probe_prediction"] != row.probe_prediction
        or result["retry_count"] != 0
        or result["status"] != "completed"
    ):
        raise CountingLangGraphWorkflowArtifactError("result record identity differs")
    if row.probe_prediction == 0:
        success = row.label == 0
        route = "direct"
        outcome = "direct-success" if success else "direct-failure"
        trace = _DIRECT_PATH
    elif row.frozen_tool_correct:
        success = True
        route = "tool"
        outcome = "tool-success"
        trace = _TOOL_SUCCESS_PATH
    else:
        success = False
        route = "tool"
        outcome = "tool-failure-abstain"
        trace = _TOOL_FAILURE_PATH
    if (
        result["final_success"] is not success
        or result["route"] != route
        or result["outcome"] != outcome
        or tuple(result["trace"]) != trace
    ):
        raise CountingLangGraphWorkflowArtifactError("result record semantics differ")


def _metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(record["outcome"] for record in records)
    routes = Counter(record["route"] for record in records)
    paths = Counter(
        "direct" if record["route"] == "direct" else (
            "tool-success" if record["outcome"] == "tool-success" else "tool-failure-abstain"
        )
        for record in records
    )
    transitions: Counter[str] = Counter()
    for record in records:
        trace = list(record["trace"])
        chain = ["START", *trace, "END"]
        transitions.update(f"{left}->{right}" for left, right in zip(chain, chain[1:]))
    difficulty = []
    for name in ("easy", "medium", "hard"):
        subset = [record for record in records if record["difficulty"] == name]
        difficulty.append({
            "assigned_count": len(subset),
            "failure_count": sum(not record["final_success"] for record in subset),
            "route_counts": dict(sorted(Counter(record["route"] for record in subset).items())),
            "success_count": sum(record["final_success"] for record in subset),
            "value": name,
        })
    return {
        "assigned_count": len(records),
        "difficulty": difficulty,
        "failure_count": sum(not record["final_success"] for record in records),
        "outcome_counts": dict(sorted(outcomes.items())),
        "path_counts": {
            "direct": paths.get("direct", 0),
            "tool-failure-abstain": paths.get("tool-failure-abstain", 0),
            "tool-success": paths.get("tool-success", 0),
        },
        "route_counts": {"direct": routes.get("direct", 0), "tool": routes.get("tool", 0)},
        "success_count": sum(record["final_success"] for record in records),
        "transition_counts": dict(sorted(transitions.items())),
    }


def build_report(context: WorkflowExecutionContext, results: Sequence[Any]) -> dict[str, Any]:
    if len(results) != len(context.rows):
        raise CountingLangGraphWorkflowArtifactError("result count differs")
    records = [result.to_dict() for result in results]
    for row, record in zip(context.rows, records):
        _expected_result_record(row, record)
    value: dict[str, Any] = {
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": {
            "frozen_action_reexecuted": False,
            "graph_invocation_performed": True,
            "metric_evaluation_performed": True,
            "model_generation_performed": False,
            "official_test_rows_accessed": False,
            "threshold_or_model_selection_performed": False,
            "tool_execution_performed": False,
        },
        "contract": dict(context.contract_reference),
        "dataset": dict(context.dataset_anchor),
        "execution": dict(context.execution_provenance),
        "graph": {
            "direct_path": list(_DIRECT_PATH),
            "fallback_path": list(_TOOL_FAILURE_PATH),
            "framework": "LangGraph",
            "maximum_retries": 0,
            "tool_success_path": list(_TOOL_SUCCESS_PATH),
            "version": "1.2.9",
        },
        "metrics": _metrics(records),
        "records": records,
        "runtime": dict(context.runtime_identity),
        "scope": REPORT_SCOPE,
        "status": "completed",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def verify_report(
    path: Path, context: WorkflowExecutionContext, *, candidate: bool = False
) -> dict[str, Any]:
    expected_path = (WorkflowPaths.production().candidate_report if candidate else WorkflowPaths.production().final_report)
    production = path.absolute() == expected_path.absolute()
    if production:
        _assert_context_current(context, production=True)
    value = _load_json(path, context_path_root(path, context, production), "workflow report")
    required = {
        "artifact_namespace", "boundaries", "contract", "dataset", "execution", "graph",
        "metrics", "records", "runtime", "scope", "semantic_sha256", "status",
    }
    if type(value) is not dict or set(value) != required:
        raise CountingLangGraphWorkflowArtifactError("report schema differs")
    if (
        value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != REPORT_SCOPE
        or value["status"] != "completed"
        or value["semantic_sha256"] != semantic_sha256(value)
        or canonical_json_bytes(value["contract"]) != canonical_json_bytes(context.contract_reference)
        or canonical_json_bytes(value["dataset"]) != canonical_json_bytes(context.dataset_anchor)
        or canonical_json_bytes(value["runtime"]) != canonical_json_bytes(context.runtime_identity)
    ):
        raise CountingLangGraphWorkflowArtifactError("report identity differs")
    if production:
        _validate_stored_execution(value["execution"])
    elif canonical_json_bytes(value["execution"]) != canonical_json_bytes(context.execution_provenance):
        raise CountingLangGraphWorkflowArtifactError("fixture execution differs")
    records = value["records"]
    if type(records) is not list or len(records) != len(context.rows):
        raise CountingLangGraphWorkflowArtifactError("report record inventory differs")
    for row, record in zip(context.rows, records):
        _expected_result_record(row, record)
    if canonical_json_bytes(value["metrics"]) != canonical_json_bytes(_metrics(records)):
        raise CountingLangGraphWorkflowArtifactError("report metrics differ")
    expected_graph = {
        "direct_path": list(_DIRECT_PATH), "fallback_path": list(_TOOL_FAILURE_PATH),
        "framework": "LangGraph", "maximum_retries": 0,
        "tool_success_path": list(_TOOL_SUCCESS_PATH), "version": "1.2.9",
    }
    expected_boundaries = {
        "frozen_action_reexecuted": False, "graph_invocation_performed": True,
        "metric_evaluation_performed": True, "model_generation_performed": False,
        "official_test_rows_accessed": False, "threshold_or_model_selection_performed": False,
        "tool_execution_performed": False,
    }
    if (
        canonical_json_bytes(value["graph"]) != canonical_json_bytes(expected_graph)
        or canonical_json_bytes(value["boundaries"]) != canonical_json_bytes(expected_boundaries)
    ):
        raise CountingLangGraphWorkflowArtifactError("report graph or boundary differs")
    return value


def context_path_root(path: Path, context: WorkflowExecutionContext, production: bool) -> Path:
    del context
    return PROJECT_ROOT if production else path.parent.parent


def _walk_raw(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key.lower() in _RAW_EVIDENCE_KEYS:
                raise CountingLangGraphWorkflowArtifactError(f"raw evidence field at {path}.{key}")
            _walk_raw(child, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise CountingLangGraphWorkflowArtifactError(f"large evidence array at {path}")
        for index, child in enumerate(value):
            _walk_raw(child, f"{path}[{index}]")


def build_evidence(
    report: Mapping[str, Any], report_path: Path, root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": dict(report["boundaries"]),
        "contract": dict(report["contract"]),
        "dataset": dict(report["dataset"]),
        "execution": dict(report["execution"]),
        "graph": dict(report["graph"]),
        "metrics": dict(report["metrics"]),
        "result": {
            "file_sha256": sha256_file(report_path),
            "relative_path": str(report_path.relative_to(root)),
            "semantic_sha256": report["semantic_sha256"],
            "size_bytes": report_path.stat().st_size,
        },
        "scope": EVIDENCE_SCOPE,
        "status": "completed",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _walk_raw(value)
    return value


def verify_evidence(paths: WorkflowPaths, context: WorkflowExecutionContext) -> dict[str, Any]:
    _validate_paths(paths, production=paths == WorkflowPaths.production())
    report = verify_report(paths.final_report, context)
    value = _load_json(paths.evidence, paths.root, "workflow evidence")
    expected = build_evidence(report, paths.final_report, paths.root)
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise CountingLangGraphWorkflowArtifactError("workflow evidence differs")
    _walk_raw(value)
    return value


def _write_evidence(paths: WorkflowPaths, value: Mapping[str, Any]) -> None:
    payload = pretty_json_bytes(value)
    if paths.evidence.exists() or paths.evidence.is_symlink():
        if paths.evidence.is_file() and paths.evidence.read_bytes() == payload:
            return
        raise CountingLangGraphWorkflowArtifactError("refusing to overwrite evidence")
    if paths.evidence_candidate.exists() or paths.evidence_candidate.is_symlink():
        raise CountingLangGraphWorkflowArtifactError("orphan evidence candidate exists")
    paths.evidence.parent.mkdir(parents=True, exist_ok=True)
    _write_file_exclusive(paths.evidence_candidate, payload)
    try:
        _publish_file_no_clobber(paths.evidence_candidate, paths.evidence)
    finally:
        if paths.evidence_candidate.exists():
            paths.evidence_candidate.unlink()
            _fsync_directory(paths.evidence_candidate.parent)


def inspect_state(paths: WorkflowPaths, context: WorkflowExecutionContext) -> WorkflowResumeDecision:
    production = paths == WorkflowPaths.production()
    _validate_paths(paths, production=production)
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise CountingLangGraphWorkflowArtifactError("candidate/orphan exists; retry forbidden")
    if paths.evidence_candidate.exists() or paths.evidence_candidate.is_symlink():
        raise CountingLangGraphWorkflowArtifactError("evidence orphan exists")
    final_exists = paths.final.exists() or paths.final.is_symlink()
    evidence_exists = paths.evidence.exists() or paths.evidence.is_symlink()
    if not final_exists and not evidence_exists:
        return WorkflowResumeDecision("start")
    if evidence_exists and not final_exists:
        raise CountingLangGraphWorkflowArtifactError("evidence exists without final report")
    if paths.final.is_symlink() or not paths.final.is_dir():
        raise CountingLangGraphWorkflowArtifactError("final directory differs")
    if {entry.name for entry in paths.final.iterdir()} != {REPORT_NAME}:
        raise CountingLangGraphWorkflowArtifactError("final inventory differs")
    verify_report(paths.final_report, context)
    if not evidence_exists:
        return WorkflowResumeDecision("finalize_evidence")
    verify_evidence(paths, context)
    return WorkflowResumeDecision("skip")


def _summary(action: str, paths: WorkflowPaths, context: WorkflowExecutionContext, *, graph: bool, metric: bool) -> WorkflowSummary:
    report = verify_report(paths.final_report, context)
    evidence = verify_evidence(paths, context)
    return WorkflowSummary(
        action=action,
        assigned_count=report["metrics"]["assigned_count"],
        graph_invocation_performed=graph,
        metric_evaluation_performed=metric,
        report_file_sha256=sha256_file(paths.final_report),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_file_sha256=sha256_file(paths.evidence),
        evidence_semantic_sha256=evidence["semantic_sha256"],
    )


def run_transaction(
    paths: WorkflowPaths,
    context: WorkflowExecutionContext,
    *,
    production: bool,
    graph_factory: Callable[[], Any] | None = None,
) -> WorkflowSummary:
    if production and graph_factory is not None:
        raise CountingLangGraphWorkflowArtifactError("production graph factory is fixed")
    _validate_paths(paths, production=production)
    _assert_context_current(context, production=production)
    decision = inspect_state(paths, context)
    if decision.action == "skip":
        return _summary("skip", paths, context, graph=False, metric=False)
    if decision.action == "finalize_evidence":
        report = verify_report(paths.final_report, context)
        _write_evidence(paths, build_evidence(report, paths.final_report, paths.root))
        return _summary("finalize_evidence", paths, context, graph=False, metric=False)
    _begin_attempt(paths, context, production=production)
    _assert_context_current(context, production=production)
    if graph_factory is None:
        from agent_tool_reliability.agent.counting_langgraph_workflow import build_counting_workflow_graph
        graph_factory = build_counting_workflow_graph
    from agent_tool_reliability.agent.counting_langgraph_workflow import invoke_counting_workflow_rows
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = graph_factory()
        results = invoke_counting_workflow_rows(graph, context.rows)
    _assert_context_current(context, production=production)
    report = build_report(context, results)
    _write_file_exclusive(paths.candidate_report, pretty_json_bytes(report))
    verify_report(paths.candidate_report, context, candidate=production)
    paths.marker.unlink()
    _fsync_directory(paths.candidate)
    if {entry.name for entry in paths.candidate.iterdir()} != {REPORT_NAME}:
        raise CountingLangGraphWorkflowArtifactError("candidate inventory differs before publish")
    _rename_directory_no_replace(paths.candidate, paths.final)
    _fsync_directory(paths.final.parent)
    final_report = verify_report(paths.final_report, context)
    _write_evidence(paths, build_evidence(final_report, paths.final_report, paths.root))
    return _summary("run", paths, context, graph=True, metric=True)


def run_production_transaction() -> WorkflowSummary:
    context = verify_production_context(require_clean=True)
    return run_transaction(WorkflowPaths.production(), context, production=True)


def verify_production_input() -> dict[str, Any]:
    context = verify_production_context(require_clean=False)
    decision = inspect_state(WorkflowPaths.production(), context)
    return {
        "assigned_count": len(context.rows),
        "dataset_fingerprint": context.dataset_anchor["fingerprint_sha256"],
        "execution_files_sha256": context.execution_provenance["files_sha256"],
        "resume_action": decision.action,
    }


def verify_production_outputs() -> WorkflowSummary:
    context = verify_production_context(require_clean=False)
    paths = WorkflowPaths.production()
    if inspect_state(paths, context).action != "skip":
        raise CountingLangGraphWorkflowArtifactError("workflow outputs are incomplete")
    return _summary("verify", paths, context, graph=False, metric=False)


def strict_replay(paths: WorkflowPaths, context: WorkflowExecutionContext, *, production: bool) -> WorkflowSummary:
    _validate_paths(paths, production=production)
    if inspect_state(paths, context).action != "skip":
        raise CountingLangGraphWorkflowArtifactError("workflow outputs are incomplete")
    report = verify_report(paths.final_report, context)
    from agent_tool_reliability.agent.counting_langgraph_workflow import (
        build_counting_workflow_graph, invoke_counting_workflow_rows,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = build_counting_workflow_graph()
        results = invoke_counting_workflow_rows(graph, context.rows)
    replay_context = WorkflowExecutionContext(
        rows=context.rows,
        contract_reference=context.contract_reference,
        execution_provenance=report["execution"],
        runtime_identity=context.runtime_identity,
        dataset_anchor=context.dataset_anchor,
        _authorization=context._authorization,
    )
    replay = build_report(replay_context, results)
    if canonical_json_bytes(replay) != canonical_json_bytes(report):
        raise CountingLangGraphWorkflowArtifactError("strict graph replay differs")
    evidence = verify_evidence(paths, context)
    return WorkflowSummary(
        action="strict_replay",
        assigned_count=len(context.rows),
        graph_invocation_performed=True,
        metric_evaluation_performed=True,
        report_file_sha256=sha256_file(paths.final_report),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_file_sha256=sha256_file(paths.evidence),
        evidence_semantic_sha256=evidence["semantic_sha256"],
    )


def strict_replay_production() -> WorkflowSummary:
    context = verify_production_context(require_clean=False)
    return strict_replay(WorkflowPaths.production(), context, production=True)
