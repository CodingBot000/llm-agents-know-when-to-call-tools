"""Fixed-path one-shot source acquisition and indexing for Phase 7.

Imports that can download or parse Parquet are intentionally lazy.  The
durable attempt marker is written and fsynced before either capability is
called.  Successful local artifacts are published as one directory and the
raw-free tracked manifest is published last without replacing existing bytes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import ctypes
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

from agent_tool_reliability.evaluation import when2tool_multihop_source_contract as contract


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_CONTRACT_COMMIT = "ad0d77253759c5d42b138f7955b65d60da3b82fa"
EXPECTED_CONTRACT_SHA256 = "9c68ee4aaa3558b40796b5f46a3a058197db394090408c8cf4cb3406ed96a5d7"
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/materialize_when2tool_multihop_source.py",
    "src/agent_tool_reliability/evaluation/when2tool_multihop_source.py",
)

MARKER_FILE_NAME = "attempt.v2.json"
INDEX_FILE_NAME = "index.v2.json"
REPORT_FILE_NAME = "report.v2.json"
MARKER_STATUS = "multihop_source_access_boundary_armed"
INDEX_SCOPE = "phase7-when2tool-multihop-source-index-v2"
REPORT_SCOPE = "phase7-when2tool-multihop-source-report-v2"
MANIFEST_SCOPE = "phase7-when2tool-multihop-source-manifest-v2"

FORBIDDEN_TRACKED_KEYS = {
    "answer",
    "answers",
    "instruction",
    "instructions",
    "parameters",
    "records",
    "row_ids",
    "row_values",
    "steps",
    "tags",
    "task_ids",
    "tools",
}

ParsedSource = tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[tuple[str, str]]],
]


class MultiHopSourceError(RuntimeError):
    """Raised when source acquisition, validation, or persistence fails."""


@dataclass(frozen=True)
class FileSnapshot:
    relative_path: str
    file_sha256: str
    size_bytes: int


@dataclass(frozen=True)
class SourcePaths:
    project_root: Path
    raw_directory: Path
    raw_train: Path
    raw_test: Path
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
        raw = root / contract.RAW_ROOT_RELATIVE_PATH
        candidate = root / contract.CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / contract.PROCESSED_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            raw_directory=raw,
            raw_train=root
            / f"data/raw/when2tool/{contract.SOURCE_REVISION}/"
            "multi_hop/train-00000-of-00001.parquet",
            raw_test=root
            / f"data/raw/when2tool/{contract.SOURCE_REVISION}/"
            "multi_hop/test-00000-of-00001.parquet",
            candidate_directory=candidate,
            attempt_marker=candidate / MARKER_FILE_NAME,
            candidate_index=candidate / INDEX_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_directory=final,
            final_index=final / INDEX_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_manifest=root / contract.TRACKED_MANIFEST_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "SourcePaths":
        resolved = root.resolve()
        project = PROJECT_ROOT.resolve()
        if resolved == project or resolved in project.parents or project in resolved.parents:
            raise MultiHopSourceError("synthetic source root overlaps the project root")
        raw = resolved / "raw" / "multi_hop"
        candidate = resolved / "processed" / ".source.candidate"
        final = resolved / "processed" / "source.v2"
        return cls(
            project_root=resolved,
            raw_directory=raw,
            raw_train=raw / "train.parquet",
            raw_test=raw / "test.parquet",
            candidate_directory=candidate,
            attempt_marker=candidate / MARKER_FILE_NAME,
            candidate_index=candidate / INDEX_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_directory=final,
            final_index=final / INDEX_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_manifest=resolved / "manifest.v2.json",
        )


@dataclass(frozen=True)
class SourcePolicy:
    schema: tuple[tuple[str, str], ...]
    environments: tuple[str, ...]
    difficulties: tuple[str, ...]
    train_rows: int
    test_rows: int
    steps_count: int
    group_size_train: int
    group_size_test: int
    remote_files: Mapping[str, Mapping[str, Any]]

    @classmethod
    def production(cls) -> "SourcePolicy":
        return cls(
            schema=contract.EXPECTED_SCHEMA,
            environments=contract.EXPECTED_ENVIRONMENTS,
            difficulties=contract.EXPECTED_DIFFICULTIES,
            train_rows=180,
            test_rows=450,
            steps_count=3,
            group_size_train=20,
            group_size_test=50,
            remote_files=contract.EXPECTED_REMOTE_FILES,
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
    row_values_read: bool
    network_performed: bool
    train_rows: int
    test_rows: int
    manifest_file_sha256: str | None
    manifest_semantic_sha256: str | None


def _canonical(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def _pretty(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def _semantic(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return contract.sha256_file(path)


def _run_git(args: Sequence[str], *, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise MultiHopSourceError(f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _require_clean_worktree(root: Path) -> None:
    status = _run_git(["status", "--porcelain=v1", "--untracked-files=all"], cwd=root)
    if status:
        raise MultiHopSourceError("tracked and untracked worktree must be clean")


def _assert_no_symlink_components(path: Path, *, root: Path, allow_missing: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise MultiHopSourceError("path escapes its authorized root") from error
    current = root.absolute()
    for part in relative.parts:
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise MultiHopSourceError(f"required path missing: {current}")
        if stat.S_ISLNK(mode):
            raise MultiHopSourceError(f"symlink component rejected: {current}")


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError as error:
        raise MultiHopSourceError("artifact path escapes project root") from error


def _snapshot(path: Path, root: Path, label: str) -> FileSnapshot:
    _assert_no_symlink_components(path, root=root, allow_missing=False)
    if not path.is_file():
        raise MultiHopSourceError(f"{label} is not a regular file")
    return FileSnapshot(
        relative_path=_relative(path, root),
        file_sha256=_sha256_file(path),
        size_bytes=path.stat().st_size,
    )


def _snapshot_mapping(snapshot: FileSnapshot) -> dict[str, Any]:
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": snapshot.relative_path,
        "size_bytes": snapshot.size_bytes,
    }


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink_components(path.parent, root=root, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise MultiHopSourceError("refusing to overwrite distinct tracked manifest")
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
            os.link(candidate, path)
        except FileExistsError:
            if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
                raise MultiHopSourceError("competing manifest bytes won no-clobber race")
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
            raise MultiHopSourceError("competing final source directory appeared")
        raise MultiHopSourceError(f"exclusive directory rename failed: errno={number}")
    if destination.exists() or destination.is_symlink():  # pragma: no cover
        raise MultiHopSourceError("competing final source directory appeared")
    os.rename(source, destination)  # pragma: no cover


def _capture_execution_files(root: Path) -> dict[str, dict[str, Any]]:
    files = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative_path
        snapshot = _snapshot(path, root, "execution source")
        files[relative_path] = _snapshot_mapping(snapshot)
    return files


def _capture_execution(root: Path, *, require_clean: bool) -> dict[str, Any]:
    if require_clean:
        _require_clean_worktree(root)
    if _run_git(["merge-base", "--is-ancestor", EXPECTED_CONTRACT_COMMIT, "HEAD"], cwd=root) != "":
        # git merge-base --is-ancestor prints nothing on success.
        raise MultiHopSourceError("unexpected git ancestry output")
    head = _run_git(["rev-parse", "HEAD"], cwd=root)
    if head == EXPECTED_CONTRACT_COMMIT:
        raise MultiHopSourceError("runner must be committed after the source contract")
    files = _capture_execution_files(root)
    return {
        "contract_commit": EXPECTED_CONTRACT_COMMIT,
        "execution_commit": head,
        "execution_files": files,
        "execution_files_sha256": _sha256_bytes(_canonical(files)),
        "execution_tree": _run_git(["rev-parse", "HEAD^{tree}"], cwd=root),
        "tracked_and_untracked_worktree_clean_before_attempt": require_clean,
    }


def verify_production_context(
    project_root: Path = PROJECT_ROOT,
    *,
    require_clean: bool,
) -> SourceContext:
    root = project_root.resolve()
    if root != PROJECT_ROOT.resolve():
        raise MultiHopSourceError("production project root override is forbidden")
    value = contract.load_and_validate_contract()
    contract_path = root / contract.CONTRACT_RELATIVE_PATH
    if _sha256_file(contract_path) != EXPECTED_CONTRACT_SHA256:
        raise MultiHopSourceError("multi-hop source contract hash differs")
    execution = _capture_execution(root, require_clean=require_clean)
    authorization = _ProductionAuthorization(execution["execution_files_sha256"])
    return SourceContext(
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        policy=SourcePolicy.production(),
        _authorization=authorization,
    )


def assert_production_context_unchanged(
    context: SourceContext,
    *,
    require_clean: bool,
) -> None:
    token = context._authorization
    if type(token) is not _ProductionAuthorization:
        raise MultiHopSourceError("production source context is unauthorized")
    if token.execution_files_sha256 != context.execution["execution_files_sha256"]:
        raise MultiHopSourceError("production source authorization differs")
    if context.contract_file_sha256 != EXPECTED_CONTRACT_SHA256:
        raise MultiHopSourceError("production contract identity differs")
    if context.policy != SourcePolicy.production():
        raise MultiHopSourceError("production source policy differs")
    current = _capture_execution(PROJECT_ROOT, require_clean=require_clean)
    if current["execution_files"] != context.execution["execution_files"]:
        raise MultiHopSourceError("execution source bytes changed")
    if current["execution_commit"] != context.execution["execution_commit"]:
        raise MultiHopSourceError("execution commit changed during transaction")
    if current["execution_tree"] != context.execution["execution_tree"]:
        raise MultiHopSourceError("execution tree changed during transaction")


def _with_semantic(value: dict[str, Any]) -> dict[str, Any]:
    value["semantic_sha256"] = _semantic(value)
    return value


def _build_marker(
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    policy: SourcePolicy,
) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "boundaries": {
                "automatic_retry_after_marker": False,
                "model_or_probe_loaded": False,
                "performance_metric_computed": False,
                "row_read_before_marker": False,
                "tool_or_model_executed": False,
            },
            "contract": {
                "file_sha256": contract_file_sha256,
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "execution": dict(execution),
            "expected": {
                "steps_count": policy.steps_count,
                "test_rows": policy.test_rows,
                "train_rows": policy.train_rows,
            },
            "marker_version": 2,
            "scope": "phase7-when2tool-multihop-source-attempt-v2",
            "status": MARKER_STATUS,
        }
    )


def _validate_marker(
    value: Mapping[str, Any],
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    policy: SourcePolicy,
) -> None:
    expected = _build_marker(
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        policy=policy,
    )
    if _canonical(value) != _canonical(expected):
        raise MultiHopSourceError("source marker differs")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MultiHopSourceError(f"cannot read {label}") from error
    if type(value) is not dict:
        raise MultiHopSourceError(f"{label} must be a JSON object")
    if path.read_bytes() != _pretty(value):
        raise MultiHopSourceError(f"{label} formatting differs")
    return value


def _validate_json_string(value: str, expected_type: type, label: str) -> Any:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as error:
        raise MultiHopSourceError(f"{label} is not strict JSON") from error
    if type(decoded) is not expected_type:
        raise MultiHopSourceError(f"{label} JSON type differs")
    return decoded


def _validate_row(row: Mapping[str, Any], *, policy: SourcePolicy) -> tuple[int, str, str, str]:
    expected_keys = {name for name, _ in policy.schema}
    if type(row) is not dict or set(row) != expected_keys:
        raise MultiHopSourceError("multi-hop row keys differ")
    if type(row["id"]) is not int:
        raise MultiHopSourceError("multi-hop task id must be exact int")
    if type(row["multi_step"]) is not bool or row["multi_step"] is not True:
        raise MultiHopSourceError("multi-hop row must have multi_step=true")
    for key in (
        "difficulty",
        "instruction",
        "env_name",
        "tools",
        "parameters",
        "answer",
        "steps",
        "tags",
    ):
        if type(row[key]) is not str:
            raise MultiHopSourceError(f"multi-hop {key} must be a string")
    difficulty = row["difficulty"]
    environment = row["env_name"]
    if difficulty not in policy.difficulties:
        raise MultiHopSourceError("multi-hop difficulty differs")
    if environment not in policy.environments:
        raise MultiHopSourceError("multi-hop environment differs")
    tools = _validate_json_string(row["tools"], list, "tools")
    parameters = _validate_json_string(row["parameters"], dict, "parameters")
    steps = _validate_json_string(row["steps"], list, "steps")
    tags = _validate_json_string(row["tags"], list, "tags")
    if not tools or any(type(item) is not str for item in tools):
        raise MultiHopSourceError("tool list differs")
    if any(type(key) is not str for key in parameters):
        raise MultiHopSourceError("parameter keys differ")
    if len(steps) != policy.steps_count or any(type(item) is not str for item in steps):
        raise MultiHopSourceError("multi-hop step list differs")
    if any(type(item) is not str for item in tags):
        raise MultiHopSourceError("tag list differs")
    row_sha = _sha256_bytes(_canonical(dict(row)))
    return row["id"], environment, difficulty, row_sha


def _counts(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(record[key]) for record in records).items()))


def build_index(
    *,
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    schemas: Mapping[str, Sequence[tuple[str, str]]],
    source_files: Mapping[str, FileSnapshot],
    policy: SourcePolicy,
) -> dict[str, Any]:
    if set(rows_by_split) != {"train", "test"} or set(schemas) != {"train", "test"}:
        raise MultiHopSourceError("source splits differ")
    expected_counts = {"train": policy.train_rows, "test": policy.test_rows}
    records: list[dict[str, Any]] = []
    seen: dict[str, set[int]] = {"train": set(), "test": set()}
    aggregates: dict[str, Any] = {}
    for split in ("train", "test"):
        if tuple(schemas[split]) != policy.schema:
            raise MultiHopSourceError(f"{split} Parquet schema differs")
        rows = rows_by_split[split]
        if len(rows) != expected_counts[split]:
            raise MultiHopSourceError(f"{split} row count differs")
        split_records = []
        for row in rows:
            task_id, environment, difficulty, row_sha = _validate_row(
                row, policy=policy
            )
            if task_id in seen[split]:
                raise MultiHopSourceError(f"duplicate {split} task id")
            seen[split].add(task_id)
            record = {
                "difficulty": difficulty,
                "environment": environment,
                "row_semantic_sha256": row_sha,
                "split": split,
                "steps_count": policy.steps_count,
                "task_id": task_id,
            }
            split_records.append(record)
            records.append(record)
        group_counts = Counter(
            (record["environment"], record["difficulty"])
            for record in split_records
        )
        expected_group_size = (
            policy.group_size_train if split == "train" else policy.group_size_test
        )
        expected_groups = {
            (environment, difficulty)
            for environment in policy.environments
            for difficulty in policy.difficulties
        }
        if set(group_counts) != expected_groups or any(
            count != expected_group_size for count in group_counts.values()
        ):
            raise MultiHopSourceError(f"{split} environment/difficulty groups differ")
        aggregates[split] = {
            "difficulty_counts": _counts(split_records, "difficulty"),
            "environment_counts": _counts(split_records, "environment"),
            "environment_difficulty_counts": {
                f"{environment}/{difficulty}": group_counts[(environment, difficulty)]
                for environment in policy.environments
                for difficulty in policy.difficulties
            },
            "row_count": len(split_records),
        }
    if seen["train"] & seen["test"]:
        raise MultiHopSourceError("train/test task id overlap")
    records.sort(key=lambda item: (item["split"], item["task_id"]))
    index = _with_semantic(
        {
            "aggregates": aggregates,
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "dataset": {
                "config": contract.SOURCE_CONFIG,
                "repo_id": contract.SOURCE_REPO_ID,
                "revision": contract.SOURCE_REVISION,
            },
            "index_version": 2,
            "records": records,
            "records_sha256": _sha256_bytes(_canonical(records)),
            "schema": [
                {"name": name, "type": type_name} for name, type_name in policy.schema
            ],
            "scope": INDEX_SCOPE,
            "source_files": {
                split: _snapshot_mapping(source_files[split])
                for split in ("train", "test")
            },
            "task_ids_sha256": _sha256_bytes(
                _canonical([record["task_id"] for record in records])
            ),
            "total_rows": len(records),
        }
    )
    validate_index(index, policy=policy)
    return index


def validate_index(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    expected_keys = {
        "aggregates",
        "artifact_namespace",
        "dataset",
        "index_version",
        "records",
        "records_sha256",
        "schema",
        "scope",
        "semantic_sha256",
        "source_files",
        "task_ids_sha256",
        "total_rows",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise MultiHopSourceError("source index schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise MultiHopSourceError("source index semantic hash differs")
    if value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE:
        raise MultiHopSourceError("source index namespace differs")
    if type(value["index_version"]) is not int or value["index_version"] != 2:
        raise MultiHopSourceError("source index version differs")
    if value["scope"] != INDEX_SCOPE:
        raise MultiHopSourceError("source index scope differs")
    if value["dataset"] != {
        "config": contract.SOURCE_CONFIG,
        "repo_id": contract.SOURCE_REPO_ID,
        "revision": contract.SOURCE_REVISION,
    }:
        raise MultiHopSourceError("source index dataset differs")
    expected_schema = [
        {"name": name, "type": type_name} for name, type_name in policy.schema
    ]
    if value["schema"] != expected_schema:
        raise MultiHopSourceError("source index stored schema differs")
    source_files = value["source_files"]
    if type(source_files) is not dict or set(source_files) != {"train", "test"}:
        raise MultiHopSourceError("source index file inventory differs")
    for split, reference in source_files.items():
        if type(reference) is not dict or set(reference) != {
            "file_sha256",
            "relative_path",
            "size_bytes",
        }:
            raise MultiHopSourceError("source index file reference schema differs")
        if not _is_sha256(reference["file_sha256"]):
            raise MultiHopSourceError("source index file hash differs")
        if type(reference["size_bytes"]) is not int or reference["size_bytes"] <= 0:
            raise MultiHopSourceError("source index file size differs")
        relative = PurePosixPath(reference["relative_path"])
        if (
            type(reference["relative_path"]) is not str
            or relative.is_absolute()
            or ".." in relative.parts
            or "." in relative.parts
        ):
            raise MultiHopSourceError("source index file path differs")
    records = value["records"]
    if type(records) is not list or len(records) != policy.train_rows + policy.test_rows:
        raise MultiHopSourceError("source index records differ")
    if value["records_sha256"] != _sha256_bytes(_canonical(records)):
        raise MultiHopSourceError("source index records hash differs")
    if value["task_ids_sha256"] != _sha256_bytes(
        _canonical([record.get("task_id") for record in records])
    ):
        raise MultiHopSourceError("source index task id hash differs")
    expected_record_keys = {
        "difficulty",
        "environment",
        "row_semantic_sha256",
        "split",
        "steps_count",
        "task_id",
    }
    split_counts = Counter()
    split_records: dict[str, list[Mapping[str, Any]]] = {"train": [], "test": []}
    ids: set[int] = set()
    for record in records:
        if type(record) is not dict or set(record) != expected_record_keys:
            raise MultiHopSourceError("source index record schema differs")
        if type(record["task_id"]) is not int or record["task_id"] in ids:
            raise MultiHopSourceError("source index task identity differs")
        ids.add(record["task_id"])
        if record["split"] not in {"train", "test"}:
            raise MultiHopSourceError("source index split differs")
        if record["environment"] not in policy.environments:
            raise MultiHopSourceError("source index environment differs")
        if record["difficulty"] not in policy.difficulties:
            raise MultiHopSourceError("source index difficulty differs")
        if type(record["steps_count"]) is not int or record["steps_count"] != policy.steps_count:
            raise MultiHopSourceError("source index step count differs")
        if not _is_sha256(record["row_semantic_sha256"]):
            raise MultiHopSourceError("source index row hash differs")
        split_counts[record["split"]] += 1
        split_records[record["split"]].append(record)
    if records != sorted(records, key=lambda item: (item["split"], item["task_id"])):
        raise MultiHopSourceError("source index record order differs")
    if split_counts != Counter({"train": policy.train_rows, "test": policy.test_rows}):
        raise MultiHopSourceError("source index split counts differ")
    if type(value["total_rows"]) is not int or value["total_rows"] != len(records):
        raise MultiHopSourceError("source index total differs")
    expected_aggregates: dict[str, Any] = {}
    for split in ("train", "test"):
        current = split_records[split]
        group_counts = Counter(
            (record["environment"], record["difficulty"]) for record in current
        )
        expected_aggregates[split] = {
            "difficulty_counts": _counts(current, "difficulty"),
            "environment_counts": _counts(current, "environment"),
            "environment_difficulty_counts": {
                f"{environment}/{difficulty}": group_counts[(environment, difficulty)]
                for environment in policy.environments
                for difficulty in policy.difficulties
            },
            "row_count": len(current),
        }
    if value["aggregates"] != expected_aggregates:
        raise MultiHopSourceError("source index aggregates differ")


def _is_sha256(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _marker_reference(marker_snapshot: FileSnapshot, marker: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "file_sha256": marker_snapshot.file_sha256,
        "relative_path": marker_snapshot.relative_path,
        "semantic_sha256": marker["semantic_sha256"],
        "status": MARKER_STATUS,
    }


def build_report(
    *,
    index: Mapping[str, Any],
    index_snapshot: FileSnapshot,
    marker_reference: Mapping[str, Any],
    execution: Mapping[str, Any],
    contract_file_sha256: str,
) -> dict[str, Any]:
    return _with_semantic(
        {
            "aggregates": index["aggregates"],
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "model_or_probe_loaded": False,
                "official_multihop_test_source_accessed": True,
                "performance_metric_computed": False,
                "probe_training_or_refit_performed": False,
                "tool_or_model_executed": False,
            },
            "contract": {
                "file_sha256": contract_file_sha256,
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "dataset": index["dataset"],
            "execution": dict(execution),
            "index_reference": {
                **_snapshot_mapping(index_snapshot),
                "semantic_sha256": index["semantic_sha256"],
            },
            "marker": dict(marker_reference),
            "records_sha256": index["records_sha256"],
            "report_version": 2,
            "scope": REPORT_SCOPE,
            "source_files": index["source_files"],
            "status": "source-index-passed",
            "task_ids_sha256": index["task_ids_sha256"],
            "total_rows": index["total_rows"],
        }
    )


def validate_report(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    expected_keys = {
        "aggregates",
        "artifact_namespace",
        "boundaries",
        "contract",
        "dataset",
        "execution",
        "index_reference",
        "marker",
        "records_sha256",
        "report_version",
        "scope",
        "semantic_sha256",
        "source_files",
        "status",
        "task_ids_sha256",
        "total_rows",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise MultiHopSourceError("source report schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise MultiHopSourceError("source report semantic hash differs")
    if value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE:
        raise MultiHopSourceError("source report namespace differs")
    if type(value["report_version"]) is not int or value["report_version"] != 2:
        raise MultiHopSourceError("source report version differs")
    if value["status"] != "source-index-passed" or value["scope"] != REPORT_SCOPE:
        raise MultiHopSourceError("source report status differs")
    if value["dataset"] != {
        "config": contract.SOURCE_CONFIG,
        "repo_id": contract.SOURCE_REPO_ID,
        "revision": contract.SOURCE_REVISION,
    }:
        raise MultiHopSourceError("source report dataset differs")
    if value["boundaries"] != {
        "model_or_probe_loaded": False,
        "official_multihop_test_source_accessed": True,
        "performance_metric_computed": False,
        "probe_training_or_refit_performed": False,
        "tool_or_model_executed": False,
    }:
        raise MultiHopSourceError("source report boundaries differ")
    if value["contract"] != {
        "file_sha256": EXPECTED_CONTRACT_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
    }:
        raise MultiHopSourceError("source report contract differs")
    marker = value["marker"]
    if type(marker) is not dict or set(marker) != {
        "file_sha256",
        "relative_path",
        "semantic_sha256",
        "status",
    }:
        raise MultiHopSourceError("source report marker schema differs")
    if (
        not _is_sha256(marker["file_sha256"])
        or not _is_sha256(marker["semantic_sha256"])
        or marker["status"] != MARKER_STATUS
        or type(marker["relative_path"]) is not str
    ):
        raise MultiHopSourceError("source report marker differs")
    for key in ("records_sha256", "task_ids_sha256"):
        if not _is_sha256(value[key]):
            raise MultiHopSourceError(f"source report {key} differs")
    if type(value["total_rows"]) is not int or value["total_rows"] != policy.train_rows + policy.test_rows:
        raise MultiHopSourceError("source report row count differs")
    _scan_forbidden(value, forbidden=FORBIDDEN_TRACKED_KEYS)


def build_manifest(
    *,
    report: Mapping[str, Any],
    report_snapshot: FileSnapshot,
) -> dict[str, Any]:
    value = {
        key: report[key]
        for key in (
            "aggregates",
            "artifact_namespace",
            "boundaries",
            "contract",
            "dataset",
            "execution",
            "index_reference",
            "marker",
            "records_sha256",
            "source_files",
            "task_ids_sha256",
            "total_rows",
        )
    }
    value.update(
        {
            "manifest_version": 2,
            "scope": MANIFEST_SCOPE,
            "status": "recorded",
            "terminal_report": {
                **_snapshot_mapping(report_snapshot),
                "semantic_sha256": report["semantic_sha256"],
            },
        }
    )
    return _with_semantic(value)


def validate_manifest(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    expected_keys = {
        "aggregates",
        "artifact_namespace",
        "boundaries",
        "contract",
        "dataset",
        "execution",
        "index_reference",
        "manifest_version",
        "marker",
        "records_sha256",
        "scope",
        "semantic_sha256",
        "source_files",
        "status",
        "task_ids_sha256",
        "terminal_report",
        "total_rows",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise MultiHopSourceError("tracked source manifest schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise MultiHopSourceError("tracked source manifest semantic hash differs")
    if type(value["manifest_version"]) is not int or value["manifest_version"] != 2:
        raise MultiHopSourceError("tracked source manifest version differs")
    if value["scope"] != MANIFEST_SCOPE or value["status"] != "recorded":
        raise MultiHopSourceError("tracked source manifest status differs")
    if type(value["total_rows"]) is not int or value["total_rows"] != policy.train_rows + policy.test_rows:
        raise MultiHopSourceError("tracked source manifest row count differs")
    _scan_forbidden(value, forbidden=FORBIDDEN_TRACKED_KEYS)


def _validate_execution_mapping(value: Any) -> None:
    expected_keys = {
        "contract_commit",
        "execution_commit",
        "execution_files",
        "execution_files_sha256",
        "execution_tree",
        "tracked_and_untracked_worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise MultiHopSourceError("stored execution schema differs")
    if value["contract_commit"] != EXPECTED_CONTRACT_COMMIT:
        raise MultiHopSourceError("stored contract commit differs")
    for key in ("execution_commit", "execution_tree"):
        item = value[key]
        if type(item) is not str or len(item) != 40 or any(
            character not in "0123456789abcdef" for character in item
        ):
            raise MultiHopSourceError(f"stored {key} differs")
    files = value["execution_files"]
    if type(files) is not dict or set(files) != set(IMPLEMENTATION_RELATIVE_PATHS):
        raise MultiHopSourceError("stored execution file inventory differs")
    if value["execution_files_sha256"] != _sha256_bytes(_canonical(files)):
        raise MultiHopSourceError("stored execution file aggregate differs")
    if value["tracked_and_untracked_worktree_clean_before_attempt"] is not True:
        raise MultiHopSourceError("stored clean execution boundary differs")


def _validate_completed_production_execution(report: Mapping[str, Any]) -> None:
    execution = report["execution"]
    _validate_execution_mapping(execution)
    current_files = _capture_execution_files(PROJECT_ROOT)
    if current_files != execution["execution_files"]:
        raise MultiHopSourceError("current execution source differs from result")
    _run_git(
        ["merge-base", "--is-ancestor", execution["execution_commit"], "HEAD"],
        cwd=PROJECT_ROOT,
    )


def _scan_forbidden(value: Any, *, forbidden: set[str]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if type(key) is not str:
                raise MultiHopSourceError("JSON object key must be a string")
            if key.lower() in forbidden:
                raise MultiHopSourceError(f"forbidden tracked key: {key}")
            _scan_forbidden(child, forbidden=forbidden)
    elif isinstance(value, list):
        for child in value:
            _scan_forbidden(child, forbidden=forbidden)
    elif isinstance(value, float):
        if not (-float("inf") < value < float("inf")):
            raise MultiHopSourceError("non-finite tracked number")


def _expected_source_snapshots(
    paths: SourcePaths, *, policy: SourcePolicy
) -> dict[str, FileSnapshot]:
    result = {
        "train": _snapshot(paths.raw_train, paths.project_root, "train shard"),
        "test": _snapshot(paths.raw_test, paths.project_root, "test shard"),
    }
    for split, snapshot in result.items():
        remote = policy.remote_files[split]
        if snapshot.file_sha256 != remote["lfs_sha256"] or snapshot.size_bytes != remote["size_bytes"]:
            raise MultiHopSourceError(f"{split} shard bytes differ from fixed source")
    return result


def verify_final_artifacts(
    *,
    paths: SourcePaths,
    policy: SourcePolicy,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
        raise MultiHopSourceError("final source directory differs")
    if {item.name for item in paths.final_directory.iterdir()} != {
        INDEX_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise MultiHopSourceError("final source directory inventory differs")
    index = _load_json(paths.final_index, "source index")
    validate_index(index, policy=policy)
    report = _load_json(paths.final_report, "source report")
    validate_report(report, policy=policy)
    source_snapshots = _expected_source_snapshots(paths, policy=policy)
    if report["source_files"] != {
        split: _snapshot_mapping(source_snapshots[split]) for split in ("train", "test")
    }:
        raise MultiHopSourceError("source report file references differ")
    index_snapshot = _snapshot(paths.final_index, paths.project_root, "source index")
    expected_report = build_report(
        index=index,
        index_snapshot=index_snapshot,
        marker_reference=report["marker"],
        execution=report["execution"],
        contract_file_sha256=report["contract"]["file_sha256"],
    )
    if _canonical(report) != _canonical(expected_report):
        raise MultiHopSourceError("source report linkage differs")
    return index, report


def verify_manifest(
    *,
    paths: SourcePaths,
    policy: SourcePolicy,
) -> dict[str, Any]:
    _, report = verify_final_artifacts(paths=paths, policy=policy)
    manifest = _load_json(paths.tracked_manifest, "tracked source manifest")
    validate_manifest(manifest, policy=policy)
    report_snapshot = _snapshot(paths.final_report, paths.project_root, "source report")
    expected = build_manifest(report=report, report_snapshot=report_snapshot)
    if _canonical(manifest) != _canonical(expected):
        raise MultiHopSourceError("tracked source manifest linkage differs")
    return manifest


def _manifest_orphans(paths: SourcePaths) -> list[Path]:
    parent = paths.tracked_manifest.parent
    if not parent.exists():
        return []
    return sorted(parent.glob(f".{paths.tracked_manifest.name}.*.candidate"))


def inspect_state(*, paths: SourcePaths, policy: SourcePolicy) -> ResumeDecision:
    for path in (
        paths.raw_directory,
        paths.candidate_directory,
        paths.final_directory,
        paths.tracked_manifest,
    ):
        _assert_no_symlink_components(path, root=paths.project_root, allow_missing=True)
    if _manifest_orphans(paths):
        raise MultiHopSourceError("tracked manifest orphan requires inspection")
    candidate = paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    final = paths.final_directory.exists() or paths.final_directory.is_symlink()
    manifest = paths.tracked_manifest.exists() or paths.tracked_manifest.is_symlink()
    raw = paths.raw_directory.exists() or paths.raw_directory.is_symlink()
    if candidate:
        raise MultiHopSourceError("source candidate is terminal and requires inspection")
    if final:
        if not raw:
            raise MultiHopSourceError("final source artifacts exist without raw shards")
        verify_final_artifacts(paths=paths, policy=policy)
        if manifest:
            verify_manifest(paths=paths, policy=policy)
            return ResumeDecision("skip", "source index and manifest are complete")
        return ResumeDecision("finalize_manifest", "final source artifacts are exact")
    if manifest:
        raise MultiHopSourceError("tracked source manifest exists without final artifacts")
    if raw:
        raise MultiHopSourceError("raw multi-hop source exists without durable result")
    return ResumeDecision("start", "multi-hop source state is absent")


class _SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".hf.co"):
            raise MultiHopSourceError("source redirect escaped fixed HTTPS hf.co boundary")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_remote_file(split: str, remote: Mapping[str, Any]) -> bytes:
    relative_path = str(remote["relative_path"])
    PurePosixPath(relative_path)
    url = (
        f"https://huggingface.co/datasets/{contract.SOURCE_REPO_ID}/resolve/"
        f"{contract.SOURCE_REVISION}/{relative_path}?download=true"
    )
    request = Request(url, headers={"User-Agent": "agent-research-phase7-source-v2"})
    opener = build_opener(_SafeRedirectHandler())
    with opener.open(request, timeout=120) as response:
        final = urlparse(response.geturl())
        if final.scheme != "https" or not final.hostname or not (
            final.hostname == "huggingface.co" or final.hostname.endswith(".hf.co")
        ):
            raise MultiHopSourceError("source response host differs")
        payload = response.read(int(remote["size_bytes"]) + 1)
    if len(payload) != remote["size_bytes"]:
        raise MultiHopSourceError(f"{split} source size differs")
    if _sha256_bytes(payload) != remote["lfs_sha256"]:
        raise MultiHopSourceError(f"{split} source hash differs")
    return payload


def _read_parquet(paths: Mapping[str, Path]) -> ParsedSource:
    import pyarrow.parquet as pq

    rows: dict[str, list[dict[str, Any]]] = {}
    schemas: dict[str, list[tuple[str, str]]] = {}
    for split in ("train", "test"):
        table = pq.read_table(paths[split])
        schemas[split] = [(field.name, str(field.type)) for field in table.schema]
        rows[split] = table.to_pylist()
    return rows, schemas


def _fatal_warning_call(label: str, operation: Callable[[], Any]) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise MultiHopSourceError(
            f"{label} emitted fatal {type(warning).__qualname__}: {warning}"
        ) from warning


def _begin_attempt(
    *,
    paths: SourcePaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    policy: SourcePolicy,
) -> tuple[dict[str, Any], FileSnapshot]:
    paths.candidate_directory.parent.mkdir(parents=True, exist_ok=True)
    paths.candidate_directory.mkdir()
    _fsync_directory(paths.candidate_directory.parent)
    marker = _build_marker(
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        policy=policy,
    )
    _write_exclusive(paths.attempt_marker, _pretty(marker))
    snapshot = _snapshot(paths.attempt_marker, paths.project_root, "source marker")
    return marker, snapshot


def _write_raw_shards(
    *,
    paths: SourcePaths,
    policy: SourcePolicy,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
) -> dict[str, FileSnapshot]:
    paths.raw_directory.parent.mkdir(parents=True, exist_ok=True)
    paths.raw_directory.mkdir()
    _fsync_directory(paths.raw_directory.parent)
    targets = {"train": paths.raw_train, "test": paths.raw_test}
    snapshots = {}
    for split in ("train", "test"):
        remote = policy.remote_files[split]
        payload = _fatal_warning_call(
            f"{split} source download", lambda s=split, r=remote: fetcher(s, r)
        )
        if type(payload) is not bytes:
            raise MultiHopSourceError("source fetcher must return exact bytes")
        if len(payload) != remote["size_bytes"] or _sha256_bytes(payload) != remote["lfs_sha256"]:
            raise MultiHopSourceError(f"{split} source bytes differ")
        _write_exclusive(targets[split], payload)
        snapshots[split] = _snapshot(targets[split], paths.project_root, f"{split} shard")
    return snapshots


def _run_start(
    *,
    paths: SourcePaths,
    policy: SourcePolicy,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
    reader: Callable[[Mapping[str, Path]], ParsedSource],
    assert_unchanged: Callable[[], None],
    before_network: Callable[[], None] | None,
) -> TransactionSummary:
    marker, marker_snapshot = _begin_attempt(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        policy=policy,
    )
    if before_network is not None:
        before_network()
    source_snapshots = _write_raw_shards(
        paths=paths, policy=policy, fetcher=fetcher
    )
    assert_unchanged()
    rows_by_split, schemas = _fatal_warning_call(
        "Parquet read and decode",
        lambda: reader({"train": paths.raw_train, "test": paths.raw_test}),
    )
    index = _fatal_warning_call(
        "multi-hop source validation",
        lambda: build_index(
            rows_by_split=rows_by_split,
            schemas=schemas,
            source_files=source_snapshots,
            policy=policy,
        ),
    )
    _write_exclusive(paths.candidate_index, _pretty(index))
    index_snapshot = _snapshot(paths.candidate_index, paths.project_root, "candidate index")
    marker_reference = _marker_reference(marker_snapshot, marker)
    report = build_report(
        index=index,
        index_snapshot=FileSnapshot(
            relative_path=_relative(paths.final_index, paths.project_root),
            file_sha256=index_snapshot.file_sha256,
            size_bytes=index_snapshot.size_bytes,
        ),
        marker_reference=marker_reference,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
    )
    _write_exclusive(paths.candidate_report, _pretty(report))
    validate_index(_load_json(paths.candidate_index, "candidate index"), policy=policy)
    validate_report(_load_json(paths.candidate_report, "candidate report"), policy=policy)
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        MARKER_FILE_NAME,
        INDEX_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise MultiHopSourceError("source candidate inventory differs")
    assert_unchanged()
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.final_directory.parent)
    _, final_report = verify_final_artifacts(paths=paths, policy=policy)
    report_snapshot = _snapshot(paths.final_report, paths.project_root, "source report")
    manifest = build_manifest(report=final_report, report_snapshot=report_snapshot)
    validate_manifest(manifest, policy=policy)
    _write_no_clobber(
        paths.tracked_manifest, _pretty(manifest), root=paths.project_root
    )
    verified = verify_manifest(paths=paths, policy=policy)
    return TransactionSummary(
        action="run",
        row_values_read=True,
        network_performed=True,
        train_rows=policy.train_rows,
        test_rows=policy.test_rows,
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=verified["semantic_sha256"],
    )


def _finalize_manifest(*, paths: SourcePaths, policy: SourcePolicy) -> TransactionSummary:
    _, report = verify_final_artifacts(paths=paths, policy=policy)
    report_snapshot = _snapshot(paths.final_report, paths.project_root, "source report")
    manifest = build_manifest(report=report, report_snapshot=report_snapshot)
    validate_manifest(manifest, policy=policy)
    _write_no_clobber(
        paths.tracked_manifest, _pretty(manifest), root=paths.project_root
    )
    verified = verify_manifest(paths=paths, policy=policy)
    return TransactionSummary(
        action="finalize_manifest",
        row_values_read=False,
        network_performed=False,
        train_rows=policy.train_rows,
        test_rows=policy.test_rows,
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=verified["semantic_sha256"],
    )


def _skip(*, paths: SourcePaths, policy: SourcePolicy) -> TransactionSummary:
    verified = verify_manifest(paths=paths, policy=policy)
    return TransactionSummary(
        action="skip",
        row_values_read=False,
        network_performed=False,
        train_rows=policy.train_rows,
        test_rows=policy.test_rows,
        manifest_file_sha256=_sha256_file(paths.tracked_manifest),
        manifest_semantic_sha256=verified["semantic_sha256"],
    )


def run_synthetic_transaction(
    *,
    paths: SourcePaths,
    policy: SourcePolicy,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
    reader: Callable[[Mapping[str, Path]], ParsedSource],
    before_network: Callable[[], None] | None = None,
) -> TransactionSummary:
    if paths.project_root == PROJECT_ROOT.resolve() or PROJECT_ROOT.resolve() in paths.project_root.parents:
        raise MultiHopSourceError("synthetic transaction cannot target production namespace")
    decision = inspect_state(paths=paths, policy=policy)
    execution = {
        "contract_commit": "1" * 40,
        "execution_commit": "2" * 40,
        "execution_files": {},
        "execution_files_sha256": _sha256_bytes(_canonical({})),
        "execution_tree": "3" * 40,
        "tracked_and_untracked_worktree_clean_before_attempt": True,
    }
    if decision.action == "start":
        return _run_start(
            paths=paths,
            policy=policy,
            execution=execution,
            contract_file_sha256=EXPECTED_CONTRACT_SHA256,
            fetcher=fetcher,
            reader=reader,
            assert_unchanged=lambda: None,
            before_network=before_network,
        )
    if decision.action == "finalize_manifest":
        return _finalize_manifest(paths=paths, policy=policy)
    return _skip(paths=paths, policy=policy)


def run_production_transaction(context: SourceContext) -> TransactionSummary:
    token = context._authorization
    if type(token) is not _ProductionAuthorization:
        raise MultiHopSourceError("production source context is unauthorized")
    paths = SourcePaths.production()
    assert_production_context_unchanged(context, require_clean=True)
    decision = inspect_state(paths=paths, policy=context.policy)
    if decision.action == "start":
        return _run_start(
            paths=paths,
            policy=context.policy,
            execution=context.execution,
            contract_file_sha256=context.contract_file_sha256,
            fetcher=_download_remote_file,
            reader=_read_parquet,
            assert_unchanged=lambda: assert_production_context_unchanged(
                context, require_clean=True
            ),
            before_network=None,
        )
    if decision.action == "finalize_manifest":
        return _finalize_manifest(paths=paths, policy=context.policy)
    return _skip(paths=paths, policy=context.policy)


def verify_production_artifacts() -> TransactionSummary:
    paths = SourcePaths.production()
    decision = inspect_state(paths=paths, policy=SourcePolicy.production())
    if decision.action != "skip":
        raise MultiHopSourceError("multi-hop source artifacts are incomplete")
    report = _load_json(paths.final_report, "source report")
    _validate_completed_production_execution(report)
    return _skip(paths=paths, policy=SourcePolicy.production())
