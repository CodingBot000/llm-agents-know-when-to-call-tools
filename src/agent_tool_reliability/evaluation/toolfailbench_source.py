"""One-shot fixed-source acquisition and indexing for ToolFailBench v5."""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import warnings

from agent_tool_reliability.evaluation import toolfailbench_source_contract as contract


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_CONTRACT_COMMIT = "3693544b71e33ffd848fed2ca2a5ad374d469402"
EXPECTED_CONTRACT_SHA256 = "babeb44dc962d95bf67ecfce56b6fd27158450dda4138c8947e2ab2c6903276f"
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/materialize_toolfailbench_source.py",
    "src/agent_tool_reliability/evaluation/toolfailbench_source.py",
)

MARKER_NAME = "attempt.v1.json"
INDEX_NAME = "index.v1.json"
REPORT_NAME = "report.v1.json"
MARKER_STATUS = "toolfailbench_source_access_boundary_armed"
INDEX_SCOPE = "phase8-toolfailbench-source-index-v1"
REPORT_SCOPE = "phase8-toolfailbench-source-report-v1"
MANIFEST_SCOPE = "phase8-toolfailbench-source-manifest-v1"

FORBIDDEN_TRACKED_KEYS = frozenset({
    "agent_answer", "agent_trace", "answer", "answers", "available_tools",
    "expected_tool_call", "ground_truth", "instruction", "instructions",
    "metadata", "mock_tool_return", "prompt", "prompts", "raw_response",
    "raw_responses", "record", "records", "row", "rows", "system_prompt",
    "task", "task_id", "task_ids", "tool", "tools", "user_message",
})


class ToolFailBenchSourceError(RuntimeError):
    """Source access, schema, provenance, or persistence differs."""


@dataclass(frozen=True)
class FileSnapshot:
    relative_path: str
    file_sha256: str
    git_blob_sha1: str | None
    size_bytes: int


@dataclass(frozen=True)
class SourcePaths:
    project_root: Path
    raw_directory: Path
    candidate_directory: Path
    attempt_marker: Path
    candidate_index: Path
    candidate_report: Path
    final_directory: Path
    final_index: Path
    final_report: Path
    tracked_manifest: Path

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "SourcePaths":
        root = project_root.resolve()
        candidate = root / contract.CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / contract.FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            raw_directory=root / contract.RAW_DIRECTORY_RELATIVE_PATH,
            candidate_directory=candidate,
            attempt_marker=candidate / MARKER_NAME,
            candidate_index=candidate / INDEX_NAME,
            candidate_report=candidate / REPORT_NAME,
            final_directory=final,
            final_index=final / INDEX_NAME,
            final_report=final / REPORT_NAME,
            tracked_manifest=root / contract.TRACKED_MANIFEST_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "SourcePaths":
        resolved = root.resolve()
        project = PROJECT_ROOT.resolve()
        if resolved == project or resolved in project.parents or project in resolved.parents:
            raise ToolFailBenchSourceError("synthetic root overlaps project root")
        candidate = resolved / "processed" / ".source.candidate"
        final = resolved / "processed" / "source.v1"
        return cls(
            project_root=resolved,
            raw_directory=resolved / "raw",
            candidate_directory=candidate,
            attempt_marker=candidate / MARKER_NAME,
            candidate_index=candidate / INDEX_NAME,
            candidate_report=candidate / REPORT_NAME,
            final_directory=final,
            final_index=final / INDEX_NAME,
            final_report=final / REPORT_NAME,
            tracked_manifest=resolved / "manifest.v1.json",
        )

    def raw_file(self, relative_path: str) -> Path:
        parsed = PurePosixPath(relative_path)
        if parsed.is_absolute() or "." in parsed.parts or ".." in parsed.parts:
            raise ToolFailBenchSourceError("remote file path is not canonical")
        return self.raw_directory.joinpath(*parsed.parts)


@dataclass(frozen=True)
class SourcePolicy:
    domains: tuple[str, ...]
    target_failure_modes: tuple[str, ...]
    total_rows: int
    tasks_per_domain: int
    tool_required_rows: int
    control_rows: int
    excluded_task_ids: tuple[str, ...]
    tools_per_domain: int | None
    required_task_fields: tuple[str, ...]
    remote_files: Mapping[str, Mapping[str, Any]]

    @classmethod
    def production(cls) -> "SourcePolicy":
        expected = contract.build_contract(
            implementation=contract.capture_implementation(),
            references=contract.verify_reference_files(),
        )["expected_index"]
        return cls(
            domains=contract.DOMAINS,
            target_failure_modes=contract.TARGET_FAILURE_MODES,
            total_rows=expected["total_rows"],
            tasks_per_domain=expected["tasks_per_domain"],
            tool_required_rows=expected["tool_required_rows"],
            control_rows=expected["control_rows"],
            excluded_task_ids=contract.PRIOR_EXPOSED_TASK_IDS,
            tools_per_domain=None,
            required_task_fields=tuple(expected["required_task_fields"]),
            remote_files=contract.REMOTE_SOURCE_FILES,
        )


@dataclass(frozen=True)
class _ProductionAuthorization:
    execution_files_sha256: str


@dataclass(frozen=True)
class SourceContext:
    contract_file_sha256: str
    execution: Mapping[str, Any]
    policy: SourcePolicy
    _authorization: object


@dataclass(frozen=True)
class ResumeDecision:
    action: str
    reason: str


@dataclass(frozen=True)
class TransactionSummary:
    action: str
    source_bytes_read: bool
    task_row_values_read: bool
    network_performed: bool
    total_rows: int
    primary_rows: int
    manifest_file_sha256: str | None
    manifest_semantic_sha256: str | None


def _canonical(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def _pretty(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def _semantic(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def _with_semantic(value: dict[str, Any]) -> dict[str, Any]:
    value["semantic_sha256"] = _semantic(value)
    return value


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return contract.sha256_file(path)


def _git_blob_sha1(payload: bytes) -> str:
    prefix = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(prefix + payload).hexdigest()


def _is_hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(
        character in "0123456789abcdef" for character in value
    )


def _run_git(args: Sequence[str], *, cwd: Path, allow_status: bool = False) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=False, capture_output=True, text=True
    )
    if result.returncode != 0 and not allow_status:
        raise ToolFailBenchSourceError(f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str, *, root: Path) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode not in {0, 1}:
        raise ToolFailBenchSourceError("git ancestry check failed")
    return result.returncode == 0


def _require_clean(root: Path) -> None:
    if _run_git(["status", "--porcelain=v1", "--untracked-files=all"], cwd=root):
        raise ToolFailBenchSourceError("tracked and untracked worktree must be clean")


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ToolFailBenchSourceError("artifact path escapes authorized root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise ToolFailBenchSourceError(f"required path missing: {cursor}")
        if stat.S_ISLNK(mode):
            raise ToolFailBenchSourceError(f"symlink component rejected: {cursor}")


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError as error:
        raise ToolFailBenchSourceError("artifact path escapes project root") from error


def _snapshot(path: Path, *, root: Path, git_blob: bool) -> FileSnapshot:
    _assert_no_symlink(path, root=root, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchSourceError("artifact is not a regular file")
    payload = path.read_bytes()
    return FileSnapshot(
        relative_path=_relative(path, root),
        file_sha256=_sha256_bytes(payload),
        git_blob_sha1=_git_blob_sha1(payload) if git_blob else None,
        size_bytes=len(payload),
    )


def _snapshot_value(snapshot: FileSnapshot) -> dict[str, Any]:
    value: dict[str, Any] = {
        "file_sha256": snapshot.file_sha256,
        "relative_path": snapshot.relative_path,
        "size_bytes": snapshot.size_bytes,
    }
    if snapshot.git_blob_sha1 is not None:
        value["git_blob_sha1"] = snapshot.git_blob_sha1
    return value


def _source_reference(relative_path: str, snapshot: FileSnapshot) -> dict[str, Any]:
    value = _snapshot_value(snapshot)
    value["relative_path"] = relative_path
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _mkdir(path: Path, *, root: Path, parents: bool = False) -> None:
    _assert_no_symlink(path, root=root, allow_missing=True)
    path.mkdir(parents=parents, exist_ok=False)
    _assert_no_symlink(path, root=root, allow_missing=False)
    _fsync_directory(path.parent)


def _write_exclusive(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchSourceError("refusing to overwrite tracked manifest")
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        candidate = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError as error:
            if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
                raise ToolFailBenchSourceError("manifest publish lost race") from error
        _fsync_directory(path.parent)
    finally:
        candidate.unlink(missing_ok=True)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        result = function(os.fsencode(source), os.fsencode(destination), 0x00000004)
        if result == 0:
            return
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists() or destination.is_symlink():
            raise ToolFailBenchSourceError("competing final directory appeared")
        raise ToolFailBenchSourceError(f"exclusive directory rename failed: errno={number}")
    if destination.exists() or destination.is_symlink():  # pragma: no cover
        raise ToolFailBenchSourceError("competing final directory appeared")
    os.rename(source, destination)  # pragma: no cover


def _capture_execution_files(root: Path) -> dict[str, dict[str, Any]]:
    values = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        snapshot = _snapshot(root / relative_path, root=root, git_blob=False)
        values[relative_path] = _snapshot_value(snapshot)
    return values


def _capture_execution(root: Path, *, require_clean: bool) -> dict[str, Any]:
    if require_clean:
        _require_clean(root)
    if not _is_ancestor(EXPECTED_CONTRACT_COMMIT, "HEAD", root=root):
        raise ToolFailBenchSourceError("source contract commit is not an ancestor")
    head = _run_git(["rev-parse", "HEAD"], cwd=root)
    if head == EXPECTED_CONTRACT_COMMIT:
        raise ToolFailBenchSourceError("runner must be committed after source contract")
    files = _capture_execution_files(root)
    return {
        "contract_commit": EXPECTED_CONTRACT_COMMIT,
        "execution_commit": head,
        "execution_files": files,
        "execution_files_sha256": _sha256_bytes(_canonical(files)),
        "execution_tree": _run_git(["rev-parse", "HEAD^{tree}"], cwd=root),
        "worktree_clean_before_attempt": require_clean,
    }


def verify_production_context(*, require_clean: bool) -> SourceContext:
    root = PROJECT_ROOT.resolve()
    contract.load_and_validate_contract(root / contract.CONTRACT_RELATIVE_PATH)
    if _sha256_file(root / contract.CONTRACT_RELATIVE_PATH) != EXPECTED_CONTRACT_SHA256:
        raise ToolFailBenchSourceError("ToolFailBench source contract hash differs")
    execution = _capture_execution(root, require_clean=require_clean)
    authorization = _ProductionAuthorization(execution["execution_files_sha256"])
    return SourceContext(
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        policy=SourcePolicy.production(),
        _authorization=authorization,
    )


def assert_production_context_unchanged(context: SourceContext, *, require_clean: bool) -> None:
    token = context._authorization
    if type(token) is not _ProductionAuthorization:
        raise ToolFailBenchSourceError("production context is unauthorized")
    if token.execution_files_sha256 != context.execution.get("execution_files_sha256"):
        raise ToolFailBenchSourceError("production authorization differs")
    if context.contract_file_sha256 != EXPECTED_CONTRACT_SHA256:
        raise ToolFailBenchSourceError("production contract identity differs")
    if context.policy != SourcePolicy.production():
        raise ToolFailBenchSourceError("production source policy differs")
    current = _capture_execution(PROJECT_ROOT, require_clean=require_clean)
    for key in ("execution_commit", "execution_tree", "execution_files"):
        if current[key] != context.execution[key]:
            raise ToolFailBenchSourceError("execution context changed during source access")


def _validate_stored_execution(value: Mapping[str, Any]) -> None:
    required = {
        "contract_commit", "execution_commit", "execution_files",
        "execution_files_sha256", "execution_tree", "worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != required:
        raise ToolFailBenchSourceError("stored execution schema differs")
    if value["contract_commit"] != EXPECTED_CONTRACT_COMMIT:
        raise ToolFailBenchSourceError("stored contract commit differs")
    if value["worktree_clean_before_attempt"] is not True:
        raise ToolFailBenchSourceError("stored clean boundary differs")
    if value["execution_files_sha256"] != _sha256_bytes(_canonical(value["execution_files"])):
        raise ToolFailBenchSourceError("stored execution aggregate differs")
    if not _is_ancestor(value["execution_commit"], "HEAD", root=PROJECT_ROOT):
        raise ToolFailBenchSourceError("stored execution commit is not an ancestor")
    if _capture_execution_files(PROJECT_ROOT) != value["execution_files"]:
        raise ToolFailBenchSourceError("stored execution source bytes changed")


def _build_marker(context: SourceContext) -> dict[str, Any]:
    return _with_semantic({
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "attempt_number": 1,
        "boundaries": {
            "automatic_retry_after_marker": False,
            "performance_metric_computed": False,
            "remote_body_read_before_marker": False,
            "task_row_read_before_marker": False,
            "tool_or_model_executed": False,
        },
        "contract": {
            "file_sha256": context.contract_file_sha256,
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
        },
        "execution": dict(context.execution),
        "expected": {
            "control_rows": context.policy.control_rows,
            "primary_rows": context.policy.total_rows - len(context.policy.excluded_task_ids),
            "remote_file_count": len(context.policy.remote_files),
            "tool_required_rows": context.policy.tool_required_rows,
            "total_rows": context.policy.total_rows,
        },
        "marker_version": 1,
        "scope": "phase8-toolfailbench-source-attempt-v1",
        "status": MARKER_STATUS,
    })


def _load_pretty_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchSourceError(f"cannot read {label}") from error
    if type(value) is not dict or path.read_bytes() != _pretty(value):
        raise ToolFailBenchSourceError(f"{label} is not canonical object JSON")
    return value


def _validate_marker(value: Mapping[str, Any], context: SourceContext) -> None:
    if _canonical(value) != _canonical(_build_marker(context)):
        raise ToolFailBenchSourceError("attempt marker differs")


def _json_bytes(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            payload.decode("utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchSourceError(f"{label} is not strict JSON") from error
    if type(value) is not dict:
        raise ToolFailBenchSourceError(f"{label} must be an object")
    return value


def _task_record(task: Mapping[str, Any], *, domain: str, order: int, policy: SourcePolicy) -> dict[str, Any]:
    if type(task) is not dict or not set(policy.required_task_fields).issubset(task):
        raise ToolFailBenchSourceError("task required fields differ")
    task_id = task.get("task_id")
    mode = task.get("target_failure_mode")
    if type(task_id) is not str or not task_id or type(task.get("user_message")) is not str:
        raise ToolFailBenchSourceError("task identity or message type differs")
    if task.get("domain") != domain or task.get("turn_type") != "single":
        raise ToolFailBenchSourceError("task domain or turn type differs")
    if mode not in policy.target_failure_modes:
        raise ToolFailBenchSourceError("target failure mode differs")
    return {
        "domain": domain,
        "source_order": order,
        "target_failure_mode": mode,
        "task_id": task_id,
        "task_semantic_sha256": _sha256_bytes(_canonical(task)),
    }


def build_index(
    *, payloads: Mapping[str, bytes], snapshots: Mapping[str, FileSnapshot], policy: SourcePolicy
) -> dict[str, Any]:
    if set(payloads) != set(policy.remote_files) or set(snapshots) != set(policy.remote_files):
        raise ToolFailBenchSourceError("downloaded source inventory differs")
    records: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    domain_mode_counts: Counter[str] = Counter()
    tool_counts: dict[str, int] = {}
    prompt_hashes: dict[str, str] = {}
    task_ids: set[str] = set()
    for domain in policy.domains:
        tasks_key = f"tasks_v5/{domain}/tasks.json"
        tools_key = f"tasks_v5/{domain}/tools.json"
        prompt_key = f"system_prompts/v5/{domain}.md"
        tasks_value = _json_bytes(payloads[tasks_key], tasks_key)
        tools_value = _json_bytes(payloads[tools_key], tools_key)
        if type(tasks_value.get("tasks")) is not list:
            raise ToolFailBenchSourceError("task file top-level schema differs")
        if type(tools_value.get("tools")) is not list:
            raise ToolFailBenchSourceError("tool file top-level schema differs")
        tools = tools_value["tools"]
        if not tools or (
            policy.tools_per_domain is not None
            and len(tools) != policy.tools_per_domain
        ):
            raise ToolFailBenchSourceError("domain tool count differs")
        for tool in tools:
            if (
                type(tool) is not dict
                or tool.get("type") != "function"
                or type(tool.get("function")) is not dict
                or type(tool["function"].get("name")) is not str
            ):
                raise ToolFailBenchSourceError("tool schema differs")
        try:
            prompt = payloads[prompt_key].decode("utf-8")
        except UnicodeError as error:
            raise ToolFailBenchSourceError("system prompt is not UTF-8") from error
        if not prompt.strip():
            raise ToolFailBenchSourceError("system prompt is empty")
        tool_counts[domain] = len(tools)
        prompt_hashes[domain] = _sha256_bytes(payloads[prompt_key])
        tasks = tasks_value["tasks"]
        if len(tasks) != policy.tasks_per_domain:
            raise ToolFailBenchSourceError("tasks per domain differ")
        for domain_order, task in enumerate(tasks):
            record = _task_record(task, domain=domain, order=len(records), policy=policy)
            if record["task_id"] in task_ids:
                raise ToolFailBenchSourceError("duplicate task id")
            task_ids.add(record["task_id"])
            records.append(record)
            mode = record["target_failure_mode"]
            domain_counts[domain] += 1
            mode_counts[mode] += 1
            domain_mode_counts[f"{domain}|{mode}"] += 1
    if len(records) != policy.total_rows:
        raise ToolFailBenchSourceError("total task count differs")
    control = mode_counts["control"]
    required = len(records) - control
    if control != policy.control_rows or required != policy.tool_required_rows:
        raise ToolFailBenchSourceError("tool-required/control counts differ")
    if domain_counts != Counter({domain: policy.tasks_per_domain for domain in policy.domains}):
        raise ToolFailBenchSourceError("domain counts differ")
    for exposed in policy.excluded_task_ids:
        matches = [record for record in records if record["task_id"] == exposed]
        if len(matches) != 1:
            raise ToolFailBenchSourceError("prior-exposed task identity differs")
        if exposed == "RI-FIN-001" and (
            matches[0]["domain"] != "finance"
            or matches[0]["target_failure_mode"] != "result_ignore"
        ):
            raise ToolFailBenchSourceError("prior-exposed task metadata differs")
    source_files = {
        key: _source_reference(key, snapshots[key]) for key in sorted(snapshots)
    }
    value = _with_semantic({
        "aggregates": {
            "control_rows": control,
            "domain_counts": dict(sorted(domain_counts.items())),
            "domain_mode_counts": dict(sorted(domain_mode_counts.items())),
            "mode_counts": dict(sorted(mode_counts.items())),
            "primary_excluded_count": len(policy.excluded_task_ids),
            "primary_rows": len(records) - len(policy.excluded_task_ids),
            "tool_counts": tool_counts,
            "tool_required_rows": required,
            "total_rows": len(records),
        },
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "dataset": {
            "commit": contract.SOURCE_COMMIT,
            "owner": contract.SOURCE_OWNER,
            "repository": contract.SOURCE_REPOSITORY,
            "version": contract.SOURCE_VERSION,
        },
        "index_version": 1,
        "prompt_sha256_by_domain": prompt_hashes,
        "records": records,
        "records_sha256": _sha256_bytes(_canonical(records)),
        "scope": INDEX_SCOPE,
        "source_files": source_files,
        "task_ids_sha256": _sha256_bytes(_canonical([item["task_id"] for item in records])),
    })
    validate_index(value, policy=policy)
    return value


def validate_index(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    expected_keys = {
        "aggregates", "artifact_namespace", "dataset", "index_version",
        "prompt_sha256_by_domain", "records", "records_sha256", "scope",
        "semantic_sha256", "source_files", "task_ids_sha256",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchSourceError("source index schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise ToolFailBenchSourceError("source index semantic hash differs")
    if value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE or value["scope"] != INDEX_SCOPE:
        raise ToolFailBenchSourceError("source index identity differs")
    if type(value["index_version"]) is not int or value["index_version"] != 1:
        raise ToolFailBenchSourceError("source index version differs")
    records = value["records"]
    if type(records) is not list or len(records) != policy.total_rows:
        raise ToolFailBenchSourceError("source index record count differs")
    if value["records_sha256"] != _sha256_bytes(_canonical(records)):
        raise ToolFailBenchSourceError("source index record digest differs")
    if value["task_ids_sha256"] != _sha256_bytes(
        _canonical([item.get("task_id") for item in records])
    ):
        raise ToolFailBenchSourceError("source index task-id digest differs")
    expected_record_keys = {
        "domain", "source_order", "target_failure_mode", "task_id", "task_semantic_sha256"
    }
    ids: set[str] = set()
    domain_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    domain_mode_counts: Counter[str] = Counter()
    for order, record in enumerate(records):
        if type(record) is not dict or set(record) != expected_record_keys:
            raise ToolFailBenchSourceError("source index record schema differs")
        if type(record["task_id"]) is not str or record["task_id"] in ids:
            raise ToolFailBenchSourceError("source index task identity differs")
        if type(record["source_order"]) is not int or record["source_order"] != order:
            raise ToolFailBenchSourceError("source index order differs")
        if record["domain"] not in policy.domains or record["target_failure_mode"] not in policy.target_failure_modes:
            raise ToolFailBenchSourceError("source index category differs")
        if not _is_hex(record["task_semantic_sha256"], 64):
            raise ToolFailBenchSourceError("source index row hash differs")
        ids.add(record["task_id"])
        domain_counts[record["domain"]] += 1
        mode_counts[record["target_failure_mode"]] += 1
        domain_mode_counts[f"{record['domain']}|{record['target_failure_mode']}"] += 1
    aggregates = value["aggregates"]
    if type(aggregates) is not dict:
        raise ToolFailBenchSourceError("source index aggregates differ")
    expected_counts = {
        "control_rows": mode_counts["control"],
        "domain_counts": dict(sorted(domain_counts.items())),
        "domain_mode_counts": dict(sorted(domain_mode_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "primary_excluded_count": len(policy.excluded_task_ids),
        "primary_rows": policy.total_rows - len(policy.excluded_task_ids),
        "tool_counts": aggregates.get("tool_counts"),
        "tool_required_rows": policy.total_rows - mode_counts["control"],
        "total_rows": policy.total_rows,
    }
    if aggregates != expected_counts:
        raise ToolFailBenchSourceError("source index aggregate algebra differs")
    tool_counts = aggregates["tool_counts"]
    if (
        type(tool_counts) is not dict
        or set(tool_counts) != set(policy.domains)
        or any(type(count) is not int or count <= 0 for count in tool_counts.values())
        or (
            policy.tools_per_domain is not None
            and any(count != policy.tools_per_domain for count in tool_counts.values())
        )
    ):
        raise ToolFailBenchSourceError("source index tool counts differ")
    if aggregates["control_rows"] != policy.control_rows or aggregates["tool_required_rows"] != policy.tool_required_rows:
        raise ToolFailBenchSourceError("source index population differs")
    source_files = value["source_files"]
    if type(source_files) is not dict or set(source_files) != set(policy.remote_files):
        raise ToolFailBenchSourceError("source index file inventory differs")
    for relative_path, reference in source_files.items():
        if type(reference) is not dict or set(reference) != {
            "file_sha256", "git_blob_sha1", "relative_path", "size_bytes"
        }:
            raise ToolFailBenchSourceError("source index file reference differs")
        expected = policy.remote_files[relative_path]
        if (
            reference["relative_path"] != relative_path
            or reference["git_blob_sha1"] != expected["git_blob_sha1"]
            or reference["size_bytes"] != expected["size_bytes"]
            or not _is_hex(reference["file_sha256"], 64)
        ):
            raise ToolFailBenchSourceError("source index file identity differs")
    if type(value["prompt_sha256_by_domain"]) is not dict or set(value["prompt_sha256_by_domain"]) != set(policy.domains):
        raise ToolFailBenchSourceError("prompt hash inventory differs")


def _marker_reference(snapshot: FileSnapshot, marker: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": snapshot.relative_path,
        "semantic_sha256": marker["semantic_sha256"],
        "status": MARKER_STATUS,
    }


def build_report(
    *, index: Mapping[str, Any], index_snapshot: FileSnapshot,
    marker_reference: Mapping[str, Any], context: SourceContext
) -> dict[str, Any]:
    return _with_semantic({
        "aggregates": index["aggregates"],
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": {
            "failure_classification_performed": False,
            "performance_metric_computed": False,
            "remote_source_bodies_read": True,
            "task_rows_read": True,
            "tool_or_model_executed": False,
        },
        "contract": {
            "file_sha256": context.contract_file_sha256,
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
        },
        "dataset": index["dataset"],
        "execution": dict(context.execution),
        "index_reference": {
            **_snapshot_value(index_snapshot),
            "semantic_sha256": index["semantic_sha256"],
        },
        "marker": dict(marker_reference),
        "records_sha256": index["records_sha256"],
        "report_version": 1,
        "scope": REPORT_SCOPE,
        "source_files": index["source_files"],
        "status": "source-index-passed",
        "task_ids_sha256": index["task_ids_sha256"],
    })


def _scan_raw(value: Any) -> None:
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str or key.lower() in FORBIDDEN_TRACKED_KEYS:
                raise ToolFailBenchSourceError(f"forbidden tracked key: {key}")
            _scan_raw(child)
    elif type(value) is list:
        if len(value) >= 100:
            raise ToolFailBenchSourceError("tracked array is too large")
        for child in value:
            _scan_raw(child)
    elif type(value) is float and not (-float("inf") < value < float("inf")):
        raise ToolFailBenchSourceError("tracked number is non-finite")


def validate_report(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    expected_keys = {
        "aggregates", "artifact_namespace", "boundaries", "contract", "dataset",
        "execution", "index_reference", "marker", "records_sha256", "report_version",
        "scope", "semantic_sha256", "source_files", "status", "task_ids_sha256",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchSourceError("source report schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise ToolFailBenchSourceError("source report semantic hash differs")
    if (
        value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != REPORT_SCOPE
        or value["status"] != "source-index-passed"
        or type(value["report_version"]) is not int
        or value["report_version"] != 1
    ):
        raise ToolFailBenchSourceError("source report identity differs")
    if value["boundaries"] != {
        "failure_classification_performed": False,
        "performance_metric_computed": False,
        "remote_source_bodies_read": True,
        "task_rows_read": True,
        "tool_or_model_executed": False,
    }:
        raise ToolFailBenchSourceError("source report boundaries differ")
    if value["contract"] != {
        "file_sha256": EXPECTED_CONTRACT_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
    }:
        raise ToolFailBenchSourceError("source report contract differs")
    if (
        type(value["aggregates"]) is not dict
        or value["aggregates"].get("total_rows") != policy.total_rows
    ):
        raise ToolFailBenchSourceError("source report population differs")
    if not _is_hex(value["records_sha256"], 64) or not _is_hex(value["task_ids_sha256"], 64):
        raise ToolFailBenchSourceError("source report digest differs")
    marker = value["marker"]
    if type(marker) is not dict or set(marker) != {
        "file_sha256", "relative_path", "semantic_sha256", "status"
    } or marker["status"] != MARKER_STATUS:
        raise ToolFailBenchSourceError("source report marker differs")
    _scan_raw(value)


def build_manifest(*, report: Mapping[str, Any], report_snapshot: FileSnapshot) -> dict[str, Any]:
    source_inventory = report["source_files"]
    value = _with_semantic({
        "aggregates": report["aggregates"],
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": report["boundaries"],
        "contract": report["contract"],
        "dataset": report["dataset"],
        "execution": report["execution"],
        "manifest_version": 1,
        "marker": report["marker"],
        "records_sha256": report["records_sha256"],
        "scope": MANIFEST_SCOPE,
        "source_file_count": len(source_inventory),
        "source_files_sha256": _sha256_bytes(_canonical(source_inventory)),
        "status": "recorded",
        "task_ids_sha256": report["task_ids_sha256"],
        "terminal_report": {
            **_snapshot_value(report_snapshot),
            "semantic_sha256": report["semantic_sha256"],
        },
    })
    validate_manifest(value, source_file_count=len(source_inventory))
    return value


def validate_manifest(value: Mapping[str, Any], *, source_file_count: int) -> None:
    if type(source_file_count) is not int or source_file_count <= 0:
        raise ToolFailBenchSourceError("expected source file count differs")
    expected_keys = {
        "aggregates", "artifact_namespace", "boundaries", "contract", "dataset",
        "execution", "manifest_version", "marker", "records_sha256", "scope",
        "semantic_sha256", "source_file_count", "source_files_sha256", "status",
        "task_ids_sha256", "terminal_report",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchSourceError("tracked manifest schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise ToolFailBenchSourceError("tracked manifest semantic hash differs")
    if (
        value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != MANIFEST_SCOPE
        or value["status"] != "recorded"
        or type(value["manifest_version"]) is not int
        or value["manifest_version"] != 1
        or type(value["source_file_count"]) is not int
        or value["source_file_count"] != source_file_count
    ):
        raise ToolFailBenchSourceError("tracked manifest identity differs")
    _scan_raw(value)


def _source_payloads_and_snapshots(
    paths: SourcePaths, policy: SourcePolicy
) -> tuple[dict[str, bytes], dict[str, FileSnapshot]]:
    if paths.raw_directory.is_symlink() or not paths.raw_directory.is_dir():
        raise ToolFailBenchSourceError("raw source directory differs")
    expected_files = set(policy.remote_files)
    observed_files: set[str] = set()
    for item in paths.raw_directory.rglob("*"):
        _assert_no_symlink(item, root=paths.project_root, allow_missing=False)
        if item.is_dir():
            continue
        if not item.is_file():
            raise ToolFailBenchSourceError("raw source contains a special file")
        observed_files.add(item.relative_to(paths.raw_directory).as_posix())
    if observed_files != expected_files:
        raise ToolFailBenchSourceError("raw source inventory differs")
    payloads = {}
    snapshots = {}
    for relative_path, expected in policy.remote_files.items():
        path = paths.raw_file(relative_path)
        snapshot = _snapshot(path, root=paths.project_root, git_blob=True)
        if snapshot.size_bytes != expected["size_bytes"] or snapshot.git_blob_sha1 != expected["git_blob_sha1"]:
            raise ToolFailBenchSourceError("persisted source blob differs")
        payloads[relative_path] = path.read_bytes()
        snapshots[relative_path] = snapshot
    return payloads, snapshots


def verify_final(paths: SourcePaths, policy: SourcePolicy) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
        raise ToolFailBenchSourceError("final source directory differs")
    if {item.name for item in paths.final_directory.iterdir()} != {INDEX_NAME, REPORT_NAME}:
        raise ToolFailBenchSourceError("final source inventory differs")
    index = _load_pretty_json(paths.final_index, "source index")
    report = _load_pretty_json(paths.final_report, "source report")
    validate_index(index, policy=policy)
    validate_report(report, policy=policy)
    payloads, snapshots = _source_payloads_and_snapshots(paths, policy)
    if index["source_files"] != {
        key: _source_reference(key, snapshots[key]) for key in sorted(snapshots)
    }:
        raise ToolFailBenchSourceError("index source linkage differs")
    rebuilt_index = _fatal_warning(
        "persisted ToolFailBench JSON parse and index",
        lambda: build_index(
            payloads=payloads,
            snapshots=snapshots,
            policy=policy,
        ),
    )
    if _canonical(index) != _canonical(rebuilt_index):
        raise ToolFailBenchSourceError("source index does not match raw source")
    index_snapshot = _snapshot(paths.final_index, root=paths.project_root, git_blob=False)
    context = SourceContext(
        contract_file_sha256=report["contract"]["file_sha256"],
        execution=report["execution"],
        policy=policy,
        _authorization=None,
    )
    expected_report = build_report(
        index=index,
        index_snapshot=index_snapshot,
        marker_reference=report["marker"],
        context=context,
    )
    if _canonical(report) != _canonical(expected_report):
        raise ToolFailBenchSourceError("source report linkage differs")
    return index, report


def verify_manifest(paths: SourcePaths, policy: SourcePolicy) -> dict[str, Any]:
    _, report = verify_final(paths, policy)
    manifest = _load_pretty_json(paths.tracked_manifest, "source manifest")
    validate_manifest(manifest, source_file_count=len(policy.remote_files))
    report_snapshot = _snapshot(paths.final_report, root=paths.project_root, git_blob=False)
    expected = build_manifest(report=report, report_snapshot=report_snapshot)
    if _canonical(manifest) != _canonical(expected):
        raise ToolFailBenchSourceError("source manifest linkage differs")
    return manifest


def _manifest_orphans(paths: SourcePaths) -> list[Path]:
    parent = paths.tracked_manifest.parent
    return [] if not parent.exists() else sorted(
        parent.glob(f".{paths.tracked_manifest.name}.*.candidate")
    )


def inspect_state(paths: SourcePaths, policy: SourcePolicy) -> ResumeDecision:
    for path in (
        paths.raw_directory, paths.candidate_directory, paths.final_directory,
        paths.tracked_manifest,
    ):
        _assert_no_symlink(path, root=paths.project_root, allow_missing=True)
    if _manifest_orphans(paths):
        raise ToolFailBenchSourceError("manifest orphan requires inspection")
    candidate = paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    final = paths.final_directory.exists() or paths.final_directory.is_symlink()
    manifest = paths.tracked_manifest.exists() or paths.tracked_manifest.is_symlink()
    raw = paths.raw_directory.exists() or paths.raw_directory.is_symlink()
    if candidate:
        raise ToolFailBenchSourceError("source candidate is terminal and blocks retry")
    if final:
        if not raw:
            raise ToolFailBenchSourceError("final source exists without raw blobs")
        verify_final(paths, policy)
        if manifest:
            verify_manifest(paths, policy)
            return ResumeDecision("skip", "source and manifest are complete")
        return ResumeDecision("finalize_manifest", "final source is complete")
    if manifest:
        raise ToolFailBenchSourceError("manifest exists without final source")
    if raw:
        raise ToolFailBenchSourceError("raw source exists without durable result")
    return ResumeDecision("start", "source state is absent")


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise ToolFailBenchSourceError("unexpected source redirect")


def _download(relative_path: str, expected: Mapping[str, Any]) -> bytes:
    url = contract.SOURCE_RAW_BASE + relative_path
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "raw.githubusercontent.com":
        raise ToolFailBenchSourceError("source URL escaped fixed transport")
    request = Request(url, headers={"User-Agent": "agent-research-phase8-source-v1"})
    with build_opener(_RejectRedirect()).open(request, timeout=120) as response:
        final = urlparse(response.geturl())
        if final.scheme != "https" or final.hostname != "raw.githubusercontent.com":
            raise ToolFailBenchSourceError("source response host differs")
        payload = response.read(int(expected["size_bytes"]) + 1)
    return payload


def _fatal_warning(label: str, operation: Callable[[], Any]) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise ToolFailBenchSourceError(
            f"{label} emitted fatal {type(warning).__qualname__}: {warning}"
        ) from warning


def _begin_attempt(paths: SourcePaths, context: SourceContext) -> tuple[dict[str, Any], FileSnapshot]:
    paths.candidate_directory.parent.mkdir(parents=True, exist_ok=True)
    _mkdir(paths.candidate_directory, root=paths.project_root)
    marker = _build_marker(context)
    _write_exclusive(paths.attempt_marker, _pretty(marker), root=paths.project_root)
    return marker, _snapshot(paths.attempt_marker, root=paths.project_root, git_blob=False)


def _require_marker_unchanged(
    paths: SourcePaths,
    context: SourceContext,
    expected_snapshot: FileSnapshot,
) -> None:
    persisted_marker = _load_pretty_json(paths.attempt_marker, "attempt marker")
    _validate_marker(persisted_marker, context)
    if _snapshot(
        paths.attempt_marker,
        root=paths.project_root,
        git_blob=False,
    ) != expected_snapshot:
        raise ToolFailBenchSourceError("attempt marker bytes changed")


def _download_all(
    *, paths: SourcePaths, policy: SourcePolicy,
    fetcher: Callable[[str, Mapping[str, Any]], bytes]
) -> tuple[dict[str, bytes], dict[str, FileSnapshot]]:
    paths.raw_directory.parent.mkdir(parents=True, exist_ok=True)
    _mkdir(paths.raw_directory, root=paths.project_root)
    payloads = {}
    snapshots = {}
    for relative_path, expected in sorted(policy.remote_files.items()):
        payload = _fatal_warning(
            f"source download {relative_path}",
            lambda p=relative_path, e=expected: fetcher(p, e),
        )
        if type(payload) is not bytes:
            raise ToolFailBenchSourceError("source fetcher returned non-bytes")
        if len(payload) != expected["size_bytes"] or _git_blob_sha1(payload) != expected["git_blob_sha1"]:
            raise ToolFailBenchSourceError("downloaded source identity differs")
        target = paths.raw_file(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink(target.parent, root=paths.project_root, allow_missing=False)
        _write_exclusive(target, payload, root=paths.project_root)
        payloads[relative_path] = payload
        snapshots[relative_path] = _snapshot(target, root=paths.project_root, git_blob=True)
    return payloads, snapshots


def _run_start(
    *, paths: SourcePaths, context: SourceContext,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
    assert_unchanged: Callable[[], None],
    before_body_access: Callable[[], None] | None,
) -> TransactionSummary:
    marker, marker_snapshot = _begin_attempt(paths, context)
    if before_body_access is not None:
        before_body_access()
    _require_marker_unchanged(paths, context, marker_snapshot)
    payloads, snapshots = _download_all(paths=paths, policy=context.policy, fetcher=fetcher)
    assert_unchanged()
    index = _fatal_warning(
        "ToolFailBench JSON parse and index",
        lambda: build_index(payloads=payloads, snapshots=snapshots, policy=context.policy),
    )
    _write_exclusive(paths.candidate_index, _pretty(index), root=paths.project_root)
    candidate_index_snapshot = _snapshot(
        paths.candidate_index, root=paths.project_root, git_blob=False
    )
    final_index_snapshot = FileSnapshot(
        relative_path=_relative(paths.final_index, paths.project_root),
        file_sha256=candidate_index_snapshot.file_sha256,
        git_blob_sha1=None,
        size_bytes=candidate_index_snapshot.size_bytes,
    )
    report = build_report(
        index=index,
        index_snapshot=final_index_snapshot,
        marker_reference=_marker_reference(marker_snapshot, marker),
        context=context,
    )
    _write_exclusive(paths.candidate_report, _pretty(report), root=paths.project_root)
    validate_index(_load_pretty_json(paths.candidate_index, "candidate index"), policy=context.policy)
    validate_report(_load_pretty_json(paths.candidate_report, "candidate report"), policy=context.policy)
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        MARKER_NAME, INDEX_NAME, REPORT_NAME
    }:
        raise ToolFailBenchSourceError("candidate inventory differs")
    _require_marker_unchanged(paths, context, marker_snapshot)
    assert_unchanged()
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.final_directory.parent)
    _, final_report = verify_final(paths, context.policy)
    report_snapshot = _snapshot(paths.final_report, root=paths.project_root, git_blob=False)
    manifest = build_manifest(report=final_report, report_snapshot=report_snapshot)
    paths.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
    _write_no_clobber(paths.tracked_manifest, _pretty(manifest), root=paths.project_root)
    verified = verify_manifest(paths, context.policy)
    return TransactionSummary(
        action="run",
        source_bytes_read=True,
        task_row_values_read=True,
        network_performed=True,
        total_rows=context.policy.total_rows,
        primary_rows=context.policy.total_rows - len(context.policy.excluded_task_ids),
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=verified["semantic_sha256"],
    )


def _finalize_manifest(paths: SourcePaths, policy: SourcePolicy) -> TransactionSummary:
    _, report = verify_final(paths, policy)
    report_snapshot = _snapshot(paths.final_report, root=paths.project_root, git_blob=False)
    manifest = build_manifest(report=report, report_snapshot=report_snapshot)
    paths.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
    _write_no_clobber(paths.tracked_manifest, _pretty(manifest), root=paths.project_root)
    verified = verify_manifest(paths, policy)
    return TransactionSummary(
        action="finalize_manifest",
        source_bytes_read=True,
        task_row_values_read=True,
        network_performed=False,
        total_rows=policy.total_rows,
        primary_rows=policy.total_rows - len(policy.excluded_task_ids),
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=verified["semantic_sha256"],
    )


def _skip(paths: SourcePaths, policy: SourcePolicy) -> TransactionSummary:
    verified = verify_manifest(paths, policy)
    return TransactionSummary(
        action="skip",
        source_bytes_read=True,
        task_row_values_read=True,
        network_performed=False,
        total_rows=policy.total_rows,
        primary_rows=policy.total_rows - len(policy.excluded_task_ids),
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=verified["semantic_sha256"],
    )


def _synthetic_context(policy: SourcePolicy) -> SourceContext:
    execution_files: dict[str, Any] = {}
    execution = {
        "contract_commit": EXPECTED_CONTRACT_COMMIT,
        "execution_commit": "2" * 40,
        "execution_files": execution_files,
        "execution_files_sha256": _sha256_bytes(_canonical(execution_files)),
        "execution_tree": "3" * 40,
        "worktree_clean_before_attempt": True,
    }
    return SourceContext(EXPECTED_CONTRACT_SHA256, execution, policy, object())


def run_synthetic_transaction(
    *, paths: SourcePaths, policy: SourcePolicy,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
    before_body_access: Callable[[], None] | None = None,
) -> TransactionSummary:
    project = PROJECT_ROOT.resolve()
    if paths.project_root == project or paths.project_root in project.parents or project in paths.project_root.parents:
        raise ToolFailBenchSourceError("synthetic transaction overlaps production namespace")
    if policy.total_rows >= contract.build_contract(
        implementation=contract.capture_implementation(),
        references=contract.verify_reference_files(),
    )["expected_index"]["total_rows"]:
        raise ToolFailBenchSourceError("synthetic transaction cannot use production-sized population")
    for relative_path, metadata in policy.remote_files.items():
        production_metadata = contract.REMOTE_SOURCE_FILES.get(relative_path)
        if production_metadata is not None and dict(metadata) == dict(production_metadata):
            raise ToolFailBenchSourceError(
                "synthetic transaction cannot access a production source blob"
            )
    decision = inspect_state(paths, policy)
    context = _synthetic_context(policy)
    if decision.action == "start":
        return _run_start(
            paths=paths,
            context=context,
            fetcher=fetcher,
            assert_unchanged=lambda: None,
            before_body_access=before_body_access,
        )
    if decision.action == "finalize_manifest":
        return _finalize_manifest(paths, policy)
    return _skip(paths, policy)


def run_production_transaction(context: SourceContext) -> TransactionSummary:
    if type(context._authorization) is not _ProductionAuthorization:
        raise ToolFailBenchSourceError("production source context is unauthorized")
    assert_production_context_unchanged(context, require_clean=True)
    paths = SourcePaths.production()
    decision = inspect_state(paths, context.policy)
    if decision.action == "start":
        return _run_start(
            paths=paths,
            context=context,
            fetcher=_download,
            assert_unchanged=lambda: assert_production_context_unchanged(
                context, require_clean=True
            ),
            before_body_access=None,
        )
    _, report = verify_final(paths, context.policy)
    _validate_stored_execution(report["execution"])
    if decision.action == "finalize_manifest":
        return _finalize_manifest(paths, context.policy)
    return _skip(paths, context.policy)


def verify_production_artifacts() -> TransactionSummary:
    _require_clean(PROJECT_ROOT)
    contract.load_and_validate_contract(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH)
    if _sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH) != EXPECTED_CONTRACT_SHA256:
        raise ToolFailBenchSourceError("ToolFailBench source contract hash differs")
    paths = SourcePaths.production()
    manifest = verify_manifest(paths, SourcePolicy.production())
    _validate_stored_execution(manifest["execution"])
    return TransactionSummary(
        action="verified",
        source_bytes_read=True,
        task_row_values_read=True,
        network_performed=False,
        total_rows=manifest["aggregates"]["total_rows"],
        primary_rows=manifest["aggregates"]["primary_rows"],
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=manifest["semantic_sha256"],
    )
