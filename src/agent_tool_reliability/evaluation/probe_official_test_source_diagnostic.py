"""One-shot warning localization for the official-test source download.

This runner consumes the frozen Phase 1-H-F-D-A contract.  Production access
is fixed to one repository revision and one shard.  A durable marker is fsynced
before importing/calling Hugging Face Hub, the first warning terminates the
current operation immediately, and no Parquet or row parser is imported.

All public verification paths are network-free.  Synthetic tests use injected
metadata/download callables under a disposable root and cannot target the real
project namespace.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from enum import StrEnum
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile
import traceback
from typing import Any, Callable, Literal, Mapping
import warnings

from agent_tool_reliability.evaluation import (
    probe_official_test_source_diagnostic_contract as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "d1a0609378704c9c67ab58e48630133ca60229b2"
PREREGISTRATION_TREE = "5ba63097b7245b614d9059566e4636f1dc1b6034"
EXPECTED_CONTRACT_SHA256 = (
    "379963d8caa8048fa9d724f65960e4835bfd59e42025798a49c047b6465db814"
)
IMPLEMENTATION_RELATIVE_PATHS = tuple(contract.PLANNED_RUNNER_RELATIVE_PATHS)

ATTEMPT_SCOPE = (
    "phase1h-official-test-source-download-diagnostic-attempt-v1"
)
ATTEMPT_STATUS = "download_diagnostic_boundary_armed"
ATTEMPT_FILE_NAME = "attempt.v1.json"
REPORT_FILE_NAME = "diagnostic.v1.json"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_PRODUCTION_CONTEXT_CAPABILITY = object()
_PRODUCTION_ATTEMPT_CAPABILITY = object()
_SYNTHETIC_ATTEMPT_CAPABILITY = object()


class SourceDiagnosticError(RuntimeError):
    """The fixed diagnostic context, operation, or artifact state is unsafe."""


class DiagnosticOperation(StrEnum):
    METADATA_LOOKUP = "metadata_lookup"
    METADATA_VALIDATION = "metadata_validation"
    SHARD_DOWNLOAD = "shard_download"
    DOWNLOADED_FILE_VALIDATION = "downloaded_file_validation"


if tuple(item.value for item in DiagnosticOperation) != tuple(
    contract.DIAGNOSTIC_OPERATION_ORDER
):  # pragma: no cover - frozen-contract import tripwire
    raise RuntimeError("source diagnostic operation enum differs from contract")


@dataclass(frozen=True, slots=True)
class ImmutableFileSnapshot:
    device: int
    inode: int
    mode: int
    size_bytes: int
    mtime_ns: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class SourceDiagnosticPaths:
    project_root: Path
    bundle_parent: Path
    candidate_directory: Path
    final_directory: Path
    attempt_marker: Path
    candidate_report: Path
    final_report: Path
    tracked_evidence: Path
    diagnostic_cache: Path

    @classmethod
    def production(
        cls, project_root: Path = PROJECT_ROOT
    ) -> "SourceDiagnosticPaths":
        root = project_root.expanduser().absolute()
        candidate = root / contract.DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / contract.DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=root / contract.DIAGNOSTIC_MARKER_RELATIVE_PATH,
            candidate_report=(
                root / contract.DIAGNOSTIC_CANDIDATE_REPORT_RELATIVE_PATH
            ),
            final_report=root / contract.DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
            tracked_evidence=root / contract.DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
            diagnostic_cache=root / contract.DIAGNOSTIC_CACHE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic_fixture(cls, project_root: Path) -> "SourceDiagnosticPaths":
        return cls.production(project_root)


@dataclass(frozen=True, slots=True)
class SourceDiagnosticApi:
    metadata_lookup: Callable[[], Mapping[str, Any]]
    shard_download: Callable[[], Path]


@dataclass(frozen=True, slots=True)
class _ProductionAuthorization:
    fingerprint: str


@dataclass(frozen=True, slots=True)
class SourceDiagnosticContext:
    contract_value: Mapping[str, Any]
    contract_file_sha256: str
    execution: Mapping[str, Any]
    predecessor_snapshots: Mapping[str, ImmutableFileSnapshot]
    fingerprint: str
    _authorization: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class SourceDiagnosticExecution:
    outcome: Mapping[str, Any]
    operations_attempted: tuple[str, ...]
    network_operation_entered: bool


@dataclass(frozen=True, slots=True)
class SourceDiagnosticResumeDecision:
    action: Literal["start", "finalize_evidence", "skip"]
    reason: str


@dataclass(frozen=True, slots=True)
class SourceDiagnosticReportSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    outcome_kind: str


@dataclass(frozen=True, slots=True)
class SourceDiagnosticEvidenceSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    report: SourceDiagnosticReportSummary


@dataclass(frozen=True, slots=True)
class SourceDiagnosticTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    report: SourceDiagnosticReportSummary
    evidence: SourceDiagnosticEvidenceSummary
    network_path_executed: bool


class _CapturedWarning(RuntimeError):
    def __init__(self, metadata: Mapping[str, Any]) -> None:
        super().__init__("first source diagnostic warning captured")
        self.metadata = dict(metadata)


def _canonical(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def _semantic(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = _semantic(result)
    return result


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return contract.pretty_json_bytes(value)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise SourceDiagnosticError(f"{label} is missing or is not a regular file")

    def reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SourceDiagnosticError(f"duplicate key in {label}: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SourceDiagnosticError(f"{label} is not strict JSON") from error
    if type(value) is not dict:
        raise SourceDiagnosticError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise SourceDiagnosticError(f"{label} schema differs")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _assert_below_root(root: Path, path: Path, label: str) -> None:
    root = root.expanduser().absolute()
    path = path.expanduser().absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise SourceDiagnosticError(f"{label} escapes its fixed root") from None
    current = root
    if current.is_symlink():
        raise SourceDiagnosticError(f"{label} root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise SourceDiagnosticError(f"{label} contains a symlink component")


def validate_source_diagnostic_paths(
    paths: SourceDiagnosticPaths, *, require_production: bool
) -> SourceDiagnosticPaths:
    expected = SourceDiagnosticPaths.production(paths.project_root)
    for field_name in paths.__dataclass_fields__:
        if getattr(paths, field_name).absolute() != getattr(
            expected, field_name
        ).absolute():
            raise SourceDiagnosticError(
                f"source diagnostic path differs: {field_name}"
            )
    production_root = PROJECT_ROOT.resolve(strict=False)
    actual_root = paths.project_root.resolve(strict=False)
    if require_production:
        if actual_root != production_root:
            raise SourceDiagnosticError("production diagnostic requires project root")
    elif (
        actual_root == production_root
        or actual_root in production_root.parents
        or production_root in actual_root.parents
    ):
        raise SourceDiagnosticError(
            "synthetic diagnostic root must be disjoint from the repository"
        )
    for field_name in paths.__dataclass_fields__:
        _assert_below_root(
            paths.project_root,
            getattr(paths, field_name),
            f"source diagnostic {field_name}",
        )
    leaves = {
        paths.candidate_directory,
        paths.final_directory,
        paths.attempt_marker,
        paths.candidate_report,
        paths.final_report,
        paths.tracked_evidence,
        paths.diagnostic_cache,
    }
    if len(leaves) != 7:
        raise SourceDiagnosticError("source diagnostic artifact paths collide")
    if (
        paths.attempt_marker.parent != paths.candidate_directory
        or paths.candidate_report.parent != paths.candidate_directory
        or paths.final_report.parent != paths.final_directory
    ):
        raise SourceDiagnosticError("source diagnostic leaf parents differ")
    return paths


def _read_regular_snapshot(path: Path, label: str) -> ImmutableFileSnapshot:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise SourceDiagnosticError(
            f"{label} is missing, unreadable, or symlinked"
        ) from error
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise SourceDiagnosticError(f"{label} is not a regular file")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        return ImmutableFileSnapshot(
            device=details.st_dev,
            inode=details.st_ino,
            mode=stat.S_IMODE(details.st_mode),
            size_bytes=details.st_size,
            mtime_ns=details.st_mtime_ns,
            file_sha256=digest.hexdigest(),
        )
    finally:
        os.close(descriptor)


def _git(project_root: Path, *arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise SourceDiagnosticError(
            f"Git command failed: git {' '.join(arguments)}"
        )
    return result.stdout.strip()


def _execution_files(project_root: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        path = project_root / relative_path
        _assert_below_root(project_root, path, f"runner {relative_path}")
        snapshot = _read_regular_snapshot(path, f"runner {relative_path}")
        files[relative_path] = {
            "file_sha256": snapshot.file_sha256,
            "relative_path": relative_path,
            "size_bytes": snapshot.size_bytes,
        }
    return files


def _validate_preregistration_git(project_root: Path) -> None:
    if _git(project_root, "rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != (
        PREREGISTRATION_TREE
    ):
        raise SourceDiagnosticError("diagnostic preregistration tree differs")
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative_path}"],
            cwd=project_root,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            raise SourceDiagnosticError(
                f"runner existed in preregistration commit: {relative_path}"
            )


def capture_source_diagnostic_execution(
    project_root: Path = PROJECT_ROOT, *, require_clean: bool
) -> dict[str, Any]:
    root = project_root.absolute()
    _validate_preregistration_git(root)
    head = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    if head == PREREGISTRATION_COMMIT:
        raise SourceDiagnosticError(
            "diagnostic runner must be committed after preregistration"
        )
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise SourceDiagnosticError(
            "diagnostic runner commit is not a preregistration descendant"
        )
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    if require_clean and status:
        raise SourceDiagnosticError(
            "diagnostic execution requires a completely clean worktree"
        )
    files = _execution_files(root)
    for relative_path, reference in files.items():
        result = subprocess.run(
            ["git", "show", f"{head}:{relative_path}"],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if (
            result.returncode != 0
            or len(result.stdout) != reference["size_bytes"]
            or hashlib.sha256(result.stdout).hexdigest()
            != reference["file_sha256"]
        ):
            raise SourceDiagnosticError(
                f"runner is not exact in execution commit: {relative_path}"
            )
    return {
        "contract_commit": PREREGISTRATION_COMMIT,
        "contract_tree": PREREGISTRATION_TREE,
        "execution_commit": head,
        "execution_files": files,
        "execution_files_sha256": contract.sha256_bytes(_canonical(files)),
        "execution_tree": tree,
        "tracked_worktree_clean_before_attempt": True,
    }


def _validate_stored_execution(
    project_root: Path, execution: Mapping[str, Any]
) -> None:
    # The contract result validator performs exact JSON type/schema checks.
    if (
        execution.get("contract_commit") != PREREGISTRATION_COMMIT
        or execution.get("contract_tree") != PREREGISTRATION_TREE
    ):
        raise SourceDiagnosticError("stored preregistration provenance differs")
    execution_commit = execution.get("execution_commit")
    execution_tree = execution.get("execution_tree")
    if (
        type(execution_commit) is not str
        or _SHA1.fullmatch(execution_commit) is None
        or type(execution_tree) is not str
        or _SHA1.fullmatch(execution_tree) is None
    ):
        raise SourceDiagnosticError("stored execution Git identity differs")
    _validate_preregistration_git(project_root)
    if _git(project_root, "rev-parse", f"{execution_commit}^{{tree}}") != execution_tree:
        raise SourceDiagnosticError("stored execution tree differs")
    head = _git(project_root, "rev-parse", "HEAD")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", execution_commit, head],
        cwd=project_root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise SourceDiagnosticError("stored execution commit is not current ancestry")
    current = _execution_files(project_root)
    if _canonical(current) != _canonical(execution.get("execution_files")):
        raise SourceDiagnosticError("stored runner bytes differ from current bytes")
    if execution.get("execution_files_sha256") != contract.sha256_bytes(
        _canonical(current)
    ):
        raise SourceDiagnosticError("stored runner aggregate differs")
    for relative_path, reference in current.items():
        result = subprocess.run(
            ["git", "show", f"{execution_commit}:{relative_path}"],
            cwd=project_root,
            capture_output=True,
            check=False,
        )
        if (
            result.returncode != 0
            or len(result.stdout) != reference["size_bytes"]
            or hashlib.sha256(result.stdout).hexdigest()
            != reference["file_sha256"]
        ):
            raise SourceDiagnosticError(
                f"stored runner commit bytes differ: {relative_path}"
            )


def _verify_contract_file(project_root: Path) -> dict[str, Any]:
    path = project_root / contract.CONTRACT_RELATIVE_PATH
    snapshot = _read_regular_snapshot(path, "source diagnostic contract")
    if snapshot.file_sha256 != EXPECTED_CONTRACT_SHA256:
        raise SourceDiagnosticError("source diagnostic contract hash differs")
    value = _load_json(path, "source diagnostic contract")
    try:
        contract.validate_source_diagnostic_contract(value)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    return value


def _verify_predecessor_state(
    project_root: Path,
) -> dict[str, ImmutableFileSnapshot]:
    try:
        contract._validate_v1_marker(project_root)
        contract._validate_failure_evidence(project_root)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    for relative_path in contract.V1_SUCCESS_AND_DOWNSTREAM_RELATIVE_PATHS:
        path = project_root / relative_path
        _assert_below_root(project_root, path, relative_path)
        if path.exists() or path.is_symlink():
            raise SourceDiagnosticError(
                f"v1 successful/downstream output must remain absent: {relative_path}"
            )
    incomplete = project_root / contract.V1_INCOMPLETE_CACHE_RELATIVE_PATH
    incomplete_snapshot = _read_regular_snapshot(
        incomplete, "preserved v1 incomplete cache"
    )
    if incomplete_snapshot.size_bytes != 0:
        raise SourceDiagnosticError("preserved v1 incomplete cache is not empty")
    return {
        "failure_evidence": _read_regular_snapshot(
            project_root / contract.V1_FAILURE_EVIDENCE_RELATIVE_PATH,
            "preserved failure evidence",
        ),
        "incomplete_cache": incomplete_snapshot,
        "v1_marker": _read_regular_snapshot(
            project_root / contract.V1_MARKER_RELATIVE_PATH,
            "preserved v1 marker",
        ),
    }


def _context_fingerprint(
    *,
    contract_file_sha256: str,
    execution: Mapping[str, Any],
    snapshots: Mapping[str, ImmutableFileSnapshot],
) -> str:
    snapshot_value = {
        key: {
            "device": value.device,
            "file_sha256": value.file_sha256,
            "inode": value.inode,
            "mode": value.mode,
            "mtime_ns": value.mtime_ns,
            "size_bytes": value.size_bytes,
        }
        for key, value in snapshots.items()
    }
    return contract.sha256_bytes(
        _canonical(
            {
                "contract_file_sha256": contract_file_sha256,
                "execution": execution,
                "predecessor_snapshots": snapshot_value,
            }
        )
    )


def _report_execution_if_complete(paths: SourceDiagnosticPaths) -> Mapping[str, Any] | None:
    if paths.candidate_directory.exists() or paths.candidate_directory.is_symlink():
        return None
    if not paths.final_directory.exists() and not paths.final_directory.is_symlink():
        return None
    report = _load_json(paths.final_report, "source diagnostic final report")
    try:
        contract.validate_source_diagnostic_local_report(report)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    execution = report.get("execution")
    if not isinstance(execution, Mapping):
        raise SourceDiagnosticError("final report execution provenance is absent")
    return execution


def verify_production_source_diagnostic_context(
    project_root: Path = PROJECT_ROOT,
) -> SourceDiagnosticContext:
    root = project_root.expanduser().absolute()
    paths = validate_source_diagnostic_paths(
        SourceDiagnosticPaths.production(root), require_production=True
    )
    contract_value = _verify_contract_file(root)
    snapshots = _verify_predecessor_state(root)
    stored = _report_execution_if_complete(paths)
    if stored is None:
        execution = capture_source_diagnostic_execution(root, require_clean=True)
    else:
        execution = dict(stored)
        _validate_stored_execution(root, execution)
    fingerprint = _context_fingerprint(
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        snapshots=snapshots,
    )
    return SourceDiagnosticContext(
        contract_value=contract_value,
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        predecessor_snapshots=snapshots,
        fingerprint=fingerprint,
        _authorization=_ProductionAuthorization(fingerprint),
    )


def assert_source_diagnostic_context_unchanged(
    context: SourceDiagnosticContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> None:
    authorization = context._authorization
    if type(authorization) is not _ProductionAuthorization:
        raise SourceDiagnosticError("production diagnostic context is unauthorized")
    if authorization.fingerprint != context.fingerprint:
        raise SourceDiagnosticError("production context authorization differs")
    root = project_root.expanduser().absolute()
    if _verify_contract_file(root) != context.contract_value:
        raise SourceDiagnosticError("source diagnostic contract changed")
    snapshots = _verify_predecessor_state(root)
    if snapshots != context.predecessor_snapshots:
        raise SourceDiagnosticError("preserved v1 state changed")
    _validate_stored_execution(root, context.execution)
    if _context_fingerprint(
        contract_file_sha256=context.contract_file_sha256,
        execution=context.execution,
        snapshots=snapshots,
    ) != context.fingerprint:
        raise SourceDiagnosticError("production context fingerprint differs")


def _normalize_source_path(path_text: str, project_root: Path) -> str:
    if path_text.startswith("<") and path_text.endswith(">"):
        return path_text
    path = Path(path_text)
    try:
        return path.resolve(strict=False).relative_to(
            project_root.resolve(strict=False)
        ).as_posix()
    except (OSError, ValueError):
        pass
    normalized = path_text.replace("\\", "/")
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in normalized:
            return normalized.split(marker, 1)[1]
    for root_text in {
        sysconfig.get_path("stdlib"),
        sysconfig.get_path("platstdlib"),
    }:
        if root_text:
            try:
                relative = path.resolve(strict=False).relative_to(
                    Path(root_text).resolve(strict=False)
                )
                return f"python-stdlib/{relative.as_posix()}"
            except (OSError, ValueError):
                pass
    name = PurePosixPath(normalized).name
    return f"external/{name or 'unknown'}"


def _sanitized_stack(
    frames: list[traceback.FrameSummary], project_root: Path
) -> list[dict[str, Any]]:
    selected = frames[-24:]
    if not selected:
        selected = [
            traceback.FrameSummary("<runtime>", 1, "unknown")
        ]
    return [
        {
            "function": frame.name or "unknown",
            "line": max(1, int(frame.lineno)),
            "path_normalized": _normalize_source_path(
                frame.filename, project_root
            ),
        }
        for frame in selected
    ]


def _display_warning_metadata(
    *,
    operation: DiagnosticOperation,
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    project_root: Path,
) -> dict[str, Any]:
    text = str(message)
    frames = traceback.extract_stack()[:-1]
    return {
        "category": f"{category.__module__}.{category.__qualname__}",
        "message_exact": text,
        "message_sha256": contract.sha256_bytes(text.encode("utf-8")),
        "operation": operation.value,
        "sanitized_trace": _sanitized_stack(frames, project_root),
        "source_line": max(1, int(lineno)),
        "source_path_normalized": _normalize_source_path(filename, project_root),
    }


def _exception_metadata(
    *, operation: DiagnosticOperation, error: Exception, project_root: Path
) -> dict[str, Any]:
    frames = traceback.extract_tb(error.__traceback__)
    last = frames[-1] if frames else traceback.FrameSummary("<runtime>", 1, "unknown")
    message = str(error)
    category = type(error)
    return {
        "category": f"{category.__module__}.{category.__qualname__}",
        "message_sha256": contract.sha256_bytes(message.encode("utf-8")),
        "operation": operation.value,
        "sanitized_trace": _sanitized_stack(list(frames), project_root),
        "source_line": max(1, int(last.lineno)),
        "source_path_normalized": _normalize_source_path(
            last.filename, project_root
        ),
    }


def _execute_operation(
    operation: DiagnosticOperation,
    callback: Callable[[], Any],
    *,
    project_root: Path,
    observer: Callable[[DiagnosticOperation], None] | None,
) -> Any:
    with warnings.catch_warnings():
        previous = warnings.showwarning

        def terminal_showwarning(
            message: Warning | str,
            category: type[Warning],
            filename: str,
            lineno: int,
            file: Any = None,
            line: str | None = None,
        ) -> None:
            del file, line
            metadata = _display_warning_metadata(
                operation=operation,
                message=message,
                category=category,
                filename=filename,
                lineno=lineno,
                project_root=project_root,
            )
            raise _CapturedWarning(metadata)

        warnings.showwarning = terminal_showwarning
        warnings.simplefilter("always")
        try:
            if observer is not None:
                observer(operation)
            return callback()
        finally:
            warnings.showwarning = previous


def _validate_and_normalize_metadata(info: Any) -> dict[str, Any]:
    if getattr(info, "id", None) != contract.SOURCE_REPO_ID:
        raise SourceDiagnosticError("pinned source repository differs")
    if getattr(info, "sha", None) != contract.SOURCE_REVISION:
        raise SourceDiagnosticError("pinned source revision differs")
    siblings = tuple(getattr(info, "siblings", ()) or ())
    if len(siblings) != contract.EXPECTED_REPOSITORY_TREE_FILE_COUNT:
        raise SourceDiagnosticError("pinned source tree file count differs")
    by_name = {getattr(item, "rfilename", None): item for item in siblings}
    sibling = by_name.get(contract.SOURCE_FILE)
    if sibling is None:
        raise SourceDiagnosticError("pinned source shard is absent")
    lfs = getattr(sibling, "lfs", None)
    lfs_sha = getattr(lfs, "sha256", None)
    blob_id = getattr(sibling, "blob_id", None)
    size = getattr(sibling, "size", None)
    value = {
        "file": contract.SOURCE_FILE,
        "git_blob_sha1": blob_id,
        "lfs_sha256": lfs_sha,
        "repo_id": contract.SOURCE_REPO_ID,
        "repo_type": contract.SOURCE_REPO_TYPE,
        "repository_tree_file_count": len(siblings),
        "revision": contract.SOURCE_REVISION,
        "size_bytes": size,
    }
    try:
        contract._validate_remote_metadata(value)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    return value


def _validate_downloaded_file(path: Path, metadata: Mapping[str, Any]) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise SourceDiagnosticError("download did not return a regular file")
    snapshot = _read_regular_snapshot(path, "downloaded diagnostic shard")
    if snapshot.file_sha256 != metadata["lfs_sha256"]:
        raise SourceDiagnosticError("downloaded shard SHA-256 differs")
    if snapshot.size_bytes != metadata["size_bytes"]:
        raise SourceDiagnosticError("downloaded shard size differs")
    return {
        "cache_role": "ignored-diagnostic-cache",
        "file_sha256": snapshot.file_sha256,
        "size_bytes": snapshot.size_bytes,
        "upstream_relative_path": contract.SOURCE_FILE,
    }


def run_source_diagnostic_operations(
    *,
    source_api: SourceDiagnosticApi,
    project_root: Path,
    before_first_operation: Callable[[], None],
    observer: Callable[[DiagnosticOperation], None] | None = None,
) -> SourceDiagnosticExecution:
    """Run the fixed four-operation path and return one terminal outcome."""

    operations: list[str] = []
    remote_metadata: dict[str, Any] | None = None
    before_first_operation()
    for operation, callback in (
        (
            DiagnosticOperation.METADATA_LOOKUP,
            lambda: _validate_and_normalize_metadata(
                source_api.metadata_lookup()
            ),
        ),
        (
            DiagnosticOperation.METADATA_VALIDATION,
            lambda: _validate_and_normalize_metadata(
                _MetadataFixture.from_mapping(remote_metadata)
            ),
        ),
        (DiagnosticOperation.SHARD_DOWNLOAD, source_api.shard_download),
        (
            DiagnosticOperation.DOWNLOADED_FILE_VALIDATION,
            lambda: _validate_downloaded_file(
                downloaded_path, remote_metadata or {}
            ),
        ),
    ):
        operations.append(operation.value)
        try:
            result = _execute_operation(
                operation,
                callback,
                project_root=project_root,
                observer=observer,
            )
        except _CapturedWarning as captured:
            outcome = {
                "kind": "warning-captured",
                "remote_metadata": (
                    None
                    if operation is DiagnosticOperation.METADATA_LOOKUP
                    else remote_metadata
                ),
                "warning": captured.metadata,
            }
            return SourceDiagnosticExecution(
                outcome=outcome,
                operations_attempted=tuple(operations),
                network_operation_entered=any(
                    item
                    in {
                        DiagnosticOperation.METADATA_LOOKUP.value,
                        DiagnosticOperation.SHARD_DOWNLOAD.value,
                    }
                    for item in operations
                ),
            )
        except Exception as error:
            outcome = {
                "failure": _exception_metadata(
                    operation=operation,
                    error=error,
                    project_root=project_root,
                ),
                "kind": "operation-failed-without-warning",
                "remote_metadata": (
                    None
                    if operation is DiagnosticOperation.METADATA_LOOKUP
                    else remote_metadata
                ),
            }
            return SourceDiagnosticExecution(
                outcome=outcome,
                operations_attempted=tuple(operations),
                network_operation_entered=any(
                    item
                    in {
                        DiagnosticOperation.METADATA_LOOKUP.value,
                        DiagnosticOperation.SHARD_DOWNLOAD.value,
                    }
                    for item in operations
                ),
            )
        if operation is DiagnosticOperation.METADATA_LOOKUP:
            remote_metadata = dict(result)
        elif operation is DiagnosticOperation.SHARD_DOWNLOAD:
            downloaded_path = Path(result)
        elif operation is DiagnosticOperation.DOWNLOADED_FILE_VALIDATION:
            local_file = dict(result)
    outcome = {
        "checks": dict(contract.NO_WARNING_CHECKS),
        "kind": "no-warning-download-complete",
        "local_file": local_file,
        "remote_metadata": remote_metadata,
    }
    return SourceDiagnosticExecution(
        outcome=outcome,
        operations_attempted=tuple(operations),
        network_operation_entered=True,
    )


class _MetadataFixture:
    """Attribute-compatible immutable adapter for the validation operation."""

    @dataclass(frozen=True, slots=True)
    class _Lfs:
        sha256: str

    @dataclass(frozen=True, slots=True)
    class _Sibling:
        rfilename: str
        blob_id: str
        size: int
        lfs: Any

    def __init__(self, value: Mapping[str, Any]) -> None:
        self.id = value["repo_id"]
        self.sha = value["revision"]
        target = self._Sibling(
            rfilename=value["file"],
            blob_id=value["git_blob_sha1"],
            size=value["size_bytes"],
            lfs=self._Lfs(value["lfs_sha256"]),
        )
        fillers = tuple(
            self._Sibling(
                rfilename=f"metadata-{index}",
                blob_id="0" * 40,
                size=1,
                lfs=self._Lfs("0" * 64),
            )
            for index in range(contract.EXPECTED_REPOSITORY_TREE_FILE_COUNT - 1)
        )
        self.siblings = (target, *fillers)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "_MetadataFixture":
        if value is None:
            raise SourceDiagnosticError("remote metadata is absent")
        return cls(value)


def _marker_value(
    *, execution: Mapping[str, Any], contract_file_sha256: str
) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "contract": {
                "file_sha256": contract_file_sha256,
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "execution": dict(execution),
            "marker_version": 1,
            "scope": ATTEMPT_SCOPE,
            "source_identity": {
                "file": contract.SOURCE_FILE,
                "repo_id": contract.SOURCE_REPO_ID,
                "repo_type": contract.SOURCE_REPO_TYPE,
                "revision": contract.SOURCE_REVISION,
            },
            "status": ATTEMPT_STATUS,
        }
    )


def validate_source_diagnostic_marker(
    value: Any,
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
) -> None:
    if type(value) is not dict:
        raise SourceDiagnosticError("source diagnostic marker must be an object")
    expected = _marker_value(
        execution=execution, contract_file_sha256=contract_file_sha256
    )
    if _canonical(value) != _canonical(expected):
        raise SourceDiagnosticError("source diagnostic marker differs")


def _begin_attempt(
    *,
    paths: SourceDiagnosticPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    require_production: bool,
    capability: object,
) -> dict[str, Any]:
    expected_capability = (
        _PRODUCTION_ATTEMPT_CAPABILITY
        if require_production
        else _SYNTHETIC_ATTEMPT_CAPABILITY
    )
    if capability is not expected_capability:
        raise SourceDiagnosticError("source diagnostic attempt is unauthorized")
    validate_source_diagnostic_paths(paths, require_production=require_production)
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.bundle_parent, "bundle parent")
    if (
        paths.candidate_directory.exists()
        or paths.candidate_directory.is_symlink()
        or paths.final_directory.exists()
        or paths.final_directory.is_symlink()
        or paths.tracked_evidence.exists()
        or paths.tracked_evidence.is_symlink()
    ):
        raise SourceDiagnosticError("diagnostic state is not absent before attempt")
    try:
        paths.candidate_directory.mkdir(mode=0o700)
    except FileExistsError:
        raise SourceDiagnosticError("competing diagnostic candidate appeared") from None
    _fsync_directory(paths.bundle_parent)
    marker = _marker_value(
        execution=execution, contract_file_sha256=contract_file_sha256
    )
    descriptor = os.open(
        paths.attempt_marker,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(marker))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    _fsync_directory(paths.bundle_parent)
    loaded = _load_json(paths.attempt_marker, "source diagnostic marker")
    validate_source_diagnostic_marker(
        loaded,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
    )
    return loaded


def _marker_reference(
    paths: SourceDiagnosticPaths, marker: Mapping[str, Any]
) -> dict[str, Any]:
    snapshot = _read_regular_snapshot(paths.attempt_marker, "attempt marker")
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": contract.DIAGNOSTIC_MARKER_RELATIVE_PATH,
        "semantic_sha256": marker["semantic_sha256"],
        "status": ATTEMPT_STATUS,
    }


def build_source_diagnostic_report(
    *,
    marker_reference: Mapping[str, Any],
    execution: Mapping[str, Any],
    outcome: Mapping[str, Any],
    contract_file_sha256: str,
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "boundaries": dict(contract.RESULT_BOUNDARIES),
            "contract": {
                "file_sha256": contract_file_sha256,
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "diagnostic_version": 1,
            "execution": dict(execution),
            "marker": dict(marker_reference),
            "outcome": dict(outcome),
            "scope": contract.LOCAL_REPORT_SCOPE,
            "status": "complete",
        }
    )
    try:
        contract.validate_source_diagnostic_local_report(value)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    return value


def _report_summary(
    path: Path, report: Mapping[str, Any]
) -> SourceDiagnosticReportSummary:
    snapshot = _read_regular_snapshot(path, "source diagnostic report")
    return SourceDiagnosticReportSummary(
        file_sha256=snapshot.file_sha256,
        semantic_sha256=str(report["semantic_sha256"]),
        size_bytes=snapshot.size_bytes,
        outcome_kind=str(report["outcome"]["kind"]),
    )


def verify_source_diagnostic_report(
    *,
    path: Path,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
) -> SourceDiagnosticReportSummary:
    report = _load_json(path, "source diagnostic report")
    try:
        contract.validate_source_diagnostic_local_report(report)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    if _canonical(report.get("execution")) != _canonical(expected_execution):
        raise SourceDiagnosticError("source diagnostic report execution differs")
    if report.get("contract", {}).get("file_sha256") != contract_file_sha256:
        raise SourceDiagnosticError("source diagnostic report contract differs")
    if path.read_bytes() != _json_bytes(report):
        raise SourceDiagnosticError("source diagnostic report formatting differs")
    return _report_summary(path, report)


def build_source_diagnostic_evidence(
    *, report: Mapping[str, Any], final_report: Path
) -> dict[str, Any]:
    snapshot = _read_regular_snapshot(final_report, "source diagnostic final report")
    value = _with_semantic(
        {
            "artifact_namespace": report["artifact_namespace"],
            "attempt_number": report["attempt_number"],
            "boundaries": report["boundaries"],
            "contract": report["contract"],
            "evidence_version": 1,
            "execution": report["execution"],
            "marker": report["marker"],
            "outcome": report["outcome"],
            "scope": contract.TRACKED_EVIDENCE_SCOPE,
            "status": "recorded",
            "terminal_report": {
                "file_sha256": snapshot.file_sha256,
                "relative_path": contract.DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": snapshot.size_bytes,
            },
        }
    )
    try:
        contract.validate_source_diagnostic_tracked_evidence(value)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    return value


def verify_source_diagnostic_evidence(
    *,
    paths: SourceDiagnosticPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
) -> SourceDiagnosticEvidenceSummary:
    report_summary = verify_source_diagnostic_report(
        path=paths.final_report,
        expected_execution=expected_execution,
        contract_file_sha256=contract_file_sha256,
    )
    report = _load_json(paths.final_report, "source diagnostic final report")
    evidence = _load_json(paths.tracked_evidence, "source diagnostic evidence")
    try:
        contract.validate_source_diagnostic_tracked_evidence(evidence)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    expected = build_source_diagnostic_evidence(
        report=report, final_report=paths.final_report
    )
    if _canonical(evidence) != _canonical(expected):
        raise SourceDiagnosticError("source diagnostic evidence linkage differs")
    if paths.tracked_evidence.read_bytes() != _json_bytes(evidence):
        raise SourceDiagnosticError("source diagnostic evidence formatting differs")
    snapshot = _read_regular_snapshot(
        paths.tracked_evidence, "source diagnostic evidence"
    )
    return SourceDiagnosticEvidenceSummary(
        file_sha256=snapshot.file_sha256,
        semantic_sha256=str(evidence["semantic_sha256"]),
        size_bytes=snapshot.size_bytes,
        report=report_summary,
    )


def _evidence_orphans(paths: SourceDiagnosticPaths) -> list[Path]:
    if not paths.tracked_evidence.parent.exists():
        return []
    return sorted(
        paths.tracked_evidence.parent.glob(
            f".{paths.tracked_evidence.name}.*.candidate"
        )
    )


def inspect_source_diagnostic_state(
    *,
    paths: SourceDiagnosticPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    require_production: bool,
) -> SourceDiagnosticResumeDecision:
    validate_source_diagnostic_paths(paths, require_production=require_production)
    orphans = _evidence_orphans(paths)
    if orphans:
        raise SourceDiagnosticError("source diagnostic evidence orphan exists")
    candidate_present = (
        paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    )
    final_present = paths.final_directory.exists() or paths.final_directory.is_symlink()
    evidence_present = (
        paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    )
    if candidate_present:
        raise SourceDiagnosticError(
            "source diagnostic candidate is terminal and requires inspection"
        )
    if final_present:
        if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
            raise SourceDiagnosticError("source diagnostic final is not a directory")
        if {item.name for item in paths.final_directory.iterdir()} != {REPORT_FILE_NAME}:
            raise SourceDiagnosticError("source diagnostic final inventory differs")
        verify_source_diagnostic_report(
            path=paths.final_report,
            expected_execution=expected_execution,
            contract_file_sha256=contract_file_sha256,
        )
        if evidence_present:
            verify_source_diagnostic_evidence(
                paths=paths,
                expected_execution=expected_execution,
                contract_file_sha256=contract_file_sha256,
            )
            return SourceDiagnosticResumeDecision(
                "skip", "terminal report and evidence are exact"
            )
        return SourceDiagnosticResumeDecision(
            "finalize_evidence", "terminal report is exact and evidence is absent"
        )
    if evidence_present:
        raise SourceDiagnosticError("source diagnostic evidence exists without report")
    return SourceDiagnosticResumeDecision("start", "diagnostic state is absent")


def _write_candidate_report(
    *, paths: SourceDiagnosticPaths, report: Mapping[str, Any]
) -> SourceDiagnosticReportSummary:
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        ATTEMPT_FILE_NAME
    }:
        raise SourceDiagnosticError("candidate inventory differs before report")
    descriptor = os.open(
        paths.candidate_report,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(report))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    return verify_source_diagnostic_report(
        path=paths.candidate_report,
        expected_execution=report["execution"],
        contract_file_sha256=report["contract"]["file_sha256"],
    )


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform != "darwin":  # pragma: no cover - production is Darwin
        raise SourceDiagnosticError("exclusive directory rename requires Darwin")
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    result = function(
        os.fsencode(source), os.fsencode(destination), 0x00000004
    )
    if result != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists():
            raise SourceDiagnosticError(
                "competing final diagnostic directory appeared"
            )
        raise SourceDiagnosticError(
            f"exclusive diagnostic directory rename failed: errno={number}"
        )


def _publish_candidate(
    *,
    paths: SourceDiagnosticPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    before_publish: Callable[[], None] | None,
) -> SourceDiagnosticReportSummary:
    inventory = {item.name for item in paths.candidate_directory.iterdir()}
    if inventory != {ATTEMPT_FILE_NAME, REPORT_FILE_NAME}:
        raise SourceDiagnosticError("candidate inventory is not publishable")
    marker = _load_json(paths.attempt_marker, "source diagnostic marker")
    validate_source_diagnostic_marker(
        marker,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
    )
    report = _load_json(paths.candidate_report, "source diagnostic candidate report")
    if report.get("marker") != _marker_reference(paths, marker):
        raise SourceDiagnosticError("candidate report marker reference differs")
    summary = verify_source_diagnostic_report(
        path=paths.candidate_report,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
    )
    if before_publish is not None:
        before_publish()
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    if paths.final_directory.exists() or paths.final_directory.is_symlink():
        raise SourceDiagnosticError("final diagnostic directory appeared")
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.bundle_parent)
    verified = verify_source_diagnostic_report(
        path=paths.final_report,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
    )
    if verified != summary:
        raise SourceDiagnosticError("published report summary changed")
    return verified


def _write_evidence_no_clobber(
    *,
    paths: SourceDiagnosticPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    before_evidence_publish: Callable[[], None] | None,
) -> SourceDiagnosticEvidenceSummary:
    report = _load_json(paths.final_report, "source diagnostic final report")
    evidence = build_source_diagnostic_evidence(
        report=report, final_report=paths.final_report
    )
    payload = _json_bytes(evidence)
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.tracked_evidence.parent, "evidence parent")
    if _evidence_orphans(paths):
        raise SourceDiagnosticError("source diagnostic evidence orphan exists")
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        existing = verify_source_diagnostic_evidence(
            paths=paths,
            expected_execution=execution,
            contract_file_sha256=contract_file_sha256,
        )
        if paths.tracked_evidence.read_bytes() != payload:
            raise SourceDiagnosticError("existing diagnostic evidence differs")
        return existing
    with NamedTemporaryFile(
        mode="wb",
        dir=paths.tracked_evidence.parent,
        prefix=f".{paths.tracked_evidence.name}.",
        suffix=".candidate",
        delete=False,
    ) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        candidate = Path(temporary.name)
    candidate_value = _load_json(candidate, "source diagnostic evidence candidate")
    try:
        contract.validate_source_diagnostic_tracked_evidence(candidate_value)
    except contract.OfficialTestSourceDiagnosticContractError as error:
        raise SourceDiagnosticError(str(error)) from error
    if before_evidence_publish is not None:
        before_evidence_publish()
    try:
        os.link(candidate, paths.tracked_evidence, follow_symlinks=False)
    except FileExistsError:
        raise SourceDiagnosticError("competing source diagnostic evidence appeared") from None
    _fsync_directory(paths.tracked_evidence.parent)
    candidate.unlink()
    _fsync_directory(paths.tracked_evidence.parent)
    return verify_source_diagnostic_evidence(
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
    )


def _run_transaction(
    *,
    paths: SourceDiagnosticPaths,
    source_api_factory: Callable[[], SourceDiagnosticApi],
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    require_production: bool,
    assert_unchanged: Callable[[], None],
    observer: Callable[[DiagnosticOperation], None] | None,
    after_report_published: Callable[[], None] | None,
    before_publish: Callable[[], None] | None,
    before_evidence_publish: Callable[[], None] | None,
) -> SourceDiagnosticTransactionSummary:
    decision = inspect_source_diagnostic_state(
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        require_production=require_production,
    )
    if decision.action == "skip":
        assert_unchanged()
        evidence = verify_source_diagnostic_evidence(
            paths=paths,
            expected_execution=execution,
            contract_file_sha256=contract_file_sha256,
        )
        assert_unchanged()
        return SourceDiagnosticTransactionSummary(
            "skip", evidence.report, evidence, False
        )
    if decision.action == "finalize_evidence":
        assert_unchanged()
        evidence = _write_evidence_no_clobber(
            paths=paths,
            execution=execution,
            contract_file_sha256=contract_file_sha256,
            before_evidence_publish=before_evidence_publish,
        )
        assert_unchanged()
        return SourceDiagnosticTransactionSummary(
            "finalize_evidence", evidence.report, evidence, False
        )

    armed = False

    def arm() -> None:
        nonlocal armed
        if armed:
            raise SourceDiagnosticError("source diagnostic boundary armed twice")
        assert_unchanged()
        _begin_attempt(
            paths=paths,
            execution=execution,
            contract_file_sha256=contract_file_sha256,
            require_production=require_production,
            capability=(
                _PRODUCTION_ATTEMPT_CAPABILITY
                if require_production
                else _SYNTHETIC_ATTEMPT_CAPABILITY
            ),
        )
        armed = True

    execution_result = run_source_diagnostic_operations(
        source_api=source_api_factory(),
        project_root=paths.project_root,
        before_first_operation=arm,
        observer=observer,
    )
    if not armed:
        raise SourceDiagnosticError("diagnostic returned without durable marker")
    assert_unchanged()
    marker = _load_json(paths.attempt_marker, "source diagnostic marker")
    validate_source_diagnostic_marker(
        marker,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
    )
    report = build_source_diagnostic_report(
        marker_reference=_marker_reference(paths, marker),
        execution=execution,
        outcome=execution_result.outcome,
        contract_file_sha256=contract_file_sha256,
    )
    _write_candidate_report(paths=paths, report=report)
    assert_unchanged()
    report_summary = _publish_candidate(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        before_publish=before_publish,
    )
    assert_unchanged()
    if after_report_published is not None:
        after_report_published()
    assert_unchanged()
    evidence = _write_evidence_no_clobber(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        before_evidence_publish=before_evidence_publish,
    )
    assert_unchanged()
    return SourceDiagnosticTransactionSummary(
        "run", report_summary, evidence, True
    )


def synthetic_execution_fixture() -> dict[str, Any]:
    files = {
        relative_path: {
            "file_sha256": str(index + 1) * 64,
            "relative_path": relative_path,
            "size_bytes": 100 + index,
        }
        for index, relative_path in enumerate(IMPLEMENTATION_RELATIVE_PATHS)
    }
    return {
        "contract_commit": "1" * 40,
        "contract_tree": "2" * 40,
        "execution_commit": "3" * 40,
        "execution_files": files,
        "execution_files_sha256": contract.sha256_bytes(_canonical(files)),
        "execution_tree": "4" * 40,
        "tracked_worktree_clean_before_attempt": True,
    }


def run_synthetic_source_diagnostic_transaction(
    *,
    paths: SourceDiagnosticPaths,
    source_api_factory: Callable[[], SourceDiagnosticApi],
    execution: Mapping[str, Any] | None = None,
    assert_unchanged: Callable[[], None] = lambda: None,
    observer: Callable[[DiagnosticOperation], None] | None = None,
    after_report_published: Callable[[], None] | None = None,
    before_publish: Callable[[], None] | None = None,
    before_evidence_publish: Callable[[], None] | None = None,
) -> SourceDiagnosticTransactionSummary:
    validate_source_diagnostic_paths(paths, require_production=False)
    return _run_transaction(
        paths=paths,
        source_api_factory=source_api_factory,
        execution=execution or synthetic_execution_fixture(),
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        require_production=False,
        assert_unchanged=assert_unchanged,
        observer=observer,
        after_report_published=after_report_published,
        before_publish=before_publish,
        before_evidence_publish=before_evidence_publish,
    )


def _production_source_api(paths: SourceDiagnosticPaths) -> SourceDiagnosticApi:
    def metadata_lookup() -> Any:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(
            contract.SOURCE_REPO_ID,
            revision=contract.SOURCE_REVISION,
            files_metadata=True,
        )

    def shard_download() -> Path:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=contract.SOURCE_REPO_ID,
                repo_type=contract.SOURCE_REPO_TYPE,
                revision=contract.SOURCE_REVISION,
                filename=contract.SOURCE_FILE,
                cache_dir=paths.diagnostic_cache,
                local_files_only=False,
            )
        )

    return SourceDiagnosticApi(metadata_lookup, shard_download)


def run_production_source_diagnostic_transaction(
    context: SourceDiagnosticContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> SourceDiagnosticTransactionSummary:
    authorization = context._authorization
    if (
        type(authorization) is not _ProductionAuthorization
        or authorization.fingerprint != context.fingerprint
    ):
        raise SourceDiagnosticError("production diagnostic context is unauthorized")
    paths = SourceDiagnosticPaths.production(project_root)

    def unchanged() -> None:
        assert_source_diagnostic_context_unchanged(
            context, project_root=project_root
        )

    unchanged()
    return _run_transaction(
        paths=paths,
        source_api_factory=lambda: _production_source_api(paths),
        execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        require_production=True,
        assert_unchanged=unchanged,
        observer=None,
        after_report_published=None,
        before_publish=None,
        before_evidence_publish=None,
    )


def verify_production_source_diagnostic_artifacts(
    context: SourceDiagnosticContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> SourceDiagnosticEvidenceSummary:
    assert_source_diagnostic_context_unchanged(context, project_root=project_root)
    paths = SourceDiagnosticPaths.production(project_root)
    decision = inspect_source_diagnostic_state(
        paths=paths,
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        require_production=True,
    )
    if decision.action != "skip":
        raise SourceDiagnosticError(
            "complete source diagnostic report/evidence are absent"
        )
    evidence = verify_source_diagnostic_evidence(
        paths=paths,
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
    )
    assert_source_diagnostic_context_unchanged(context, project_root=project_root)
    return evidence
