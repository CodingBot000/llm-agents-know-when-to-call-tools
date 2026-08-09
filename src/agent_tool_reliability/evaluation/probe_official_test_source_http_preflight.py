"""One-shot regular-HTTP transport preflight for the pinned official-test shard.

The module is standard-library-only at import time.  Production Hugging Face
imports live inside the first post-marker operation.  Synthetic callers must
use a repository-disjoint root and cannot publish into the production namespace.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from enum import StrEnum
import errno
import hashlib
from importlib import metadata as importlib_metadata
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
    probe_official_test_source_http_preflight_contract as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "4376bbe5573c38de73c01775f512b69081a78ecd"
PREREGISTRATION_TREE = "cb47c32a324e87bd30d7ad2bf4d4c301ac1e0e97"
EXPECTED_CONTRACT_SHA256 = (
    "9c276d6ad3ad1e2652b82b91c49875b9cc80e241771c72fd8e8ed8ea9e6730ea"
)
IMPLEMENTATION_RELATIVE_PATHS = tuple(contract.PLANNED_RUNNER_RELATIVE_PATHS)

ATTEMPT_FILE_NAME = "attempt.v2.json"
REPORT_FILE_NAME = "preflight.v2.json"
ATTEMPT_STATUS = contract.MARKER_STATUS

_SHA1 = re.compile(r"[0-9a-f]{40}")
_PRODUCTION_ATTEMPT_CAPABILITY = object()
_SYNTHETIC_ATTEMPT_CAPABILITY = object()
_AUTHORIZED_CONTEXTS: dict[int, "HttpPreflightContext"] = {}

__all__ = [
    "HttpPreflightContext",
    "HttpPreflightEvidenceSummary",
    "HttpPreflightPaths",
    "HttpPreflightResumeDecision",
    "HttpPreflightTransactionSummary",
    "SourceHttpPreflightError",
    "assert_http_preflight_context_unchanged",
    "inspect_http_preflight_state",
    "run_production_http_preflight_transaction",
    "verify_production_http_preflight_artifacts",
    "verify_production_http_preflight_context",
]


class SourceHttpPreflightError(RuntimeError):
    """The fixed HTTP preflight context, operation, or artifact is unsafe."""


class HttpPreflightOperation(StrEnum):
    RUNTIME_TRANSPORT_VALIDATION = "runtime_transport_validation"
    METADATA_LOOKUP = "metadata_lookup"
    METADATA_VALIDATION = "metadata_validation"
    SHARD_DOWNLOAD = "shard_download"
    DOWNLOADED_FILE_VALIDATION = "downloaded_file_validation"


if tuple(item.value for item in HttpPreflightOperation) != tuple(
    contract.DIAGNOSTIC_OPERATION_ORDER
):  # pragma: no cover - frozen-contract import tripwire
    raise RuntimeError("HTTP preflight operation enum differs from contract")


@dataclass(frozen=True, slots=True)
class ImmutableFileSnapshot:
    device: int
    inode: int
    mode: int
    size_bytes: int
    mtime_ns: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class HttpPreflightPaths:
    project_root: Path
    bundle_parent: Path
    candidate_directory: Path
    final_directory: Path
    attempt_marker: Path
    candidate_report: Path
    final_report: Path
    tracked_evidence: Path
    cache_directory: Path

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "HttpPreflightPaths":
        root = project_root.expanduser().absolute()
        candidate = root / contract.PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / contract.PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=root / contract.PREFLIGHT_MARKER_RELATIVE_PATH,
            candidate_report=(
                root / contract.PREFLIGHT_CANDIDATE_REPORT_RELATIVE_PATH
            ),
            final_report=root / contract.PREFLIGHT_FINAL_REPORT_RELATIVE_PATH,
            tracked_evidence=root / contract.PREFLIGHT_EVIDENCE_RELATIVE_PATH,
            cache_directory=root / contract.PREFLIGHT_CACHE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic_fixture(cls, project_root: Path) -> "HttpPreflightPaths":
        return cls.production(project_root)


@dataclass(frozen=True, slots=True)
class SourceHttpPreflightApi:
    runtime_transport_validation: Callable[[], Mapping[str, Any]]
    metadata_lookup: Callable[[], Any]
    shard_download: Callable[[], Path]
    downloaded_file_validation: Callable[
        [Path, Mapping[str, Any]], Mapping[str, Any]
    ]


@dataclass(frozen=True, slots=True)
class HttpPreflightContext:
    contract_value: Mapping[str, Any]
    contract_file_sha256: str
    environment: Mapping[str, Any]
    execution: Mapping[str, Any]
    snapshots: Mapping[str, ImmutableFileSnapshot]
    fingerprint: str
    _authorization: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class HttpPreflightExecution:
    outcome: Mapping[str, Any]
    operations_attempted: tuple[str, ...]
    network_operation_entered: bool


@dataclass(frozen=True, slots=True)
class HttpPreflightResumeDecision:
    action: Literal["start", "finalize_evidence", "skip"]
    reason: str


@dataclass(frozen=True, slots=True)
class HttpPreflightReportSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    outcome_kind: str


@dataclass(frozen=True, slots=True)
class HttpPreflightEvidenceSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    report: HttpPreflightReportSummary


@dataclass(frozen=True, slots=True)
class HttpPreflightTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    report: HttpPreflightReportSummary
    evidence: HttpPreflightEvidenceSummary
    preflight_executed: bool
    network_operation_entered: bool


class _CapturedWarning(RuntimeError):
    def __init__(self, metadata: Mapping[str, Any]) -> None:
        super().__init__("terminal HTTP preflight warning")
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
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, child in pairs:
            if key in result:
                raise SourceHttpPreflightError(f"duplicate key in {label}: {key}")
            result[key] = child
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SourceHttpPreflightError(f"{label} is not strict JSON") from error
    if type(value) is not dict:
        raise SourceHttpPreflightError(f"{label} must be a JSON object")
    contract.canonical_json_bytes(value)
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise SourceHttpPreflightError(f"{label} schema differs")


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
        raise SourceHttpPreflightError(f"{label} escapes its fixed root") from None
    current = root
    if current.is_symlink():
        raise SourceHttpPreflightError(f"{label} root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise SourceHttpPreflightError(f"{label} contains a symlink component")


def validate_http_preflight_paths(
    paths: HttpPreflightPaths, *, require_production: bool
) -> HttpPreflightPaths:
    expected = HttpPreflightPaths.production(paths.project_root)
    for field_name in paths.__dataclass_fields__:
        if getattr(paths, field_name).absolute() != getattr(
            expected, field_name
        ).absolute():
            raise SourceHttpPreflightError(f"HTTP preflight path differs: {field_name}")
    production_root = PROJECT_ROOT.resolve(strict=False)
    actual_root = paths.project_root.resolve(strict=False)
    if require_production:
        if actual_root != production_root:
            raise SourceHttpPreflightError("production preflight requires project root")
    elif (
        actual_root == production_root
        or actual_root in production_root.parents
        or production_root in actual_root.parents
    ):
        raise SourceHttpPreflightError(
            "synthetic preflight root must be disjoint from the repository"
        )
    for field_name in paths.__dataclass_fields__:
        _assert_below_root(
            paths.project_root,
            getattr(paths, field_name),
            f"HTTP preflight {field_name}",
        )
    leaves = {
        paths.candidate_directory,
        paths.final_directory,
        paths.attempt_marker,
        paths.candidate_report,
        paths.final_report,
        paths.tracked_evidence,
        paths.cache_directory,
    }
    if len(leaves) != 7:
        raise SourceHttpPreflightError("HTTP preflight artifact paths collide")
    if (
        paths.attempt_marker.parent != paths.candidate_directory
        or paths.candidate_report.parent != paths.candidate_directory
        or paths.final_report.parent != paths.final_directory
    ):
        raise SourceHttpPreflightError("HTTP preflight leaf parents differ")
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
        raise SourceHttpPreflightError(
            f"{label} is missing, unreadable, or symlinked"
        ) from error
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise SourceHttpPreflightError(f"{label} is not a regular file")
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
        raise SourceHttpPreflightError(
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
        raise SourceHttpPreflightError("HTTP preflight preregistration tree differs")
    contract_bytes = subprocess.run(
        ["git", "show", f"{PREREGISTRATION_COMMIT}:{contract.CONTRACT_RELATIVE_PATH}"],
        cwd=project_root,
        capture_output=True,
        check=False,
    )
    if (
        contract_bytes.returncode != 0
        or hashlib.sha256(contract_bytes.stdout).hexdigest()
        != EXPECTED_CONTRACT_SHA256
    ):
        raise SourceHttpPreflightError(
            "HTTP preflight contract differs in preregistration commit"
        )
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative_path}"],
            cwd=project_root,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            raise SourceHttpPreflightError(
                f"runner existed in preregistration commit: {relative_path}"
            )


def capture_http_preflight_execution(
    project_root: Path = PROJECT_ROOT, *, require_clean: bool
) -> dict[str, Any]:
    root = project_root.expanduser().absolute()
    _validate_preregistration_git(root)
    head = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    if head == PREREGISTRATION_COMMIT:
        raise SourceHttpPreflightError(
            "HTTP preflight runner must be committed after preregistration"
        )
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise SourceHttpPreflightError(
            "runner commit is not a preregistration descendant"
        )
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    if require_clean and status:
        raise SourceHttpPreflightError(
            "HTTP preflight requires a completely clean worktree"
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
            raise SourceHttpPreflightError(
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
    try:
        contract._validate_execution(execution)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    if (
        execution.get("contract_commit") != PREREGISTRATION_COMMIT
        or execution.get("contract_tree") != PREREGISTRATION_TREE
    ):
        raise SourceHttpPreflightError("stored preregistration provenance differs")
    execution_commit = str(execution["execution_commit"])
    execution_tree = str(execution["execution_tree"])
    _validate_preregistration_git(project_root)
    if _git(project_root, "rev-parse", f"{execution_commit}^{{tree}}") != execution_tree:
        raise SourceHttpPreflightError("stored execution tree differs")
    head = _git(project_root, "rev-parse", "HEAD")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", execution_commit, head],
        cwd=project_root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise SourceHttpPreflightError(
            "stored execution commit is not current ancestry"
        )
    current = _execution_files(project_root)
    if _canonical(current) != _canonical(execution.get("execution_files")):
        raise SourceHttpPreflightError("stored runner bytes differ from current bytes")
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
            raise SourceHttpPreflightError(
                f"stored runner commit bytes differ: {relative_path}"
            )


def validate_http_preflight_environment(
    *, require_hub_unimported: bool
) -> dict[str, Any]:
    for name, expected in contract.REQUIRED_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            raise SourceHttpPreflightError(f"required environment differs: {name}")
    for name in contract.REQUIRED_ABSENT_ENVIRONMENT:
        if name in os.environ:
            raise SourceHttpPreflightError(f"forbidden environment is set: {name}")
    if require_hub_unimported and any(
        name == "huggingface_hub" or name.startswith("huggingface_hub.")
        for name in sys.modules
    ):
        raise SourceHttpPreflightError(
            "huggingface_hub was imported before the durable marker"
        )
    versions = {
        "hf-xet": importlib_metadata.version("hf-xet"),
        "huggingface-hub": importlib_metadata.version("huggingface-hub"),
    }
    if versions != {"hf-xet": "1.6.0", "huggingface-hub": "0.36.2"}:
        raise SourceHttpPreflightError("HTTP preflight package versions differ")
    return {
        "required_absent_before_import": list(
            contract.REQUIRED_ABSENT_ENVIRONMENT
        ),
        "required_before_import": dict(contract.REQUIRED_ENVIRONMENT),
    }


def _verify_contract_file(project_root: Path) -> dict[str, Any]:
    path = project_root / contract.CONTRACT_RELATIVE_PATH
    snapshot = _read_regular_snapshot(path, "HTTP preflight contract")
    if snapshot.file_sha256 != EXPECTED_CONTRACT_SHA256:
        raise SourceHttpPreflightError("HTTP preflight contract hash differs")
    value = _load_json(path, "HTTP preflight contract")
    try:
        contract.validate_http_preflight_contract(value)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    if path.read_bytes() != contract.pretty_json_bytes(value):
        raise SourceHttpPreflightError("HTTP preflight contract formatting differs")
    try:
        current_inputs = contract._expected_input_anchors()
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    if _canonical(value.get("input_anchors")) != _canonical(current_inputs):
        raise SourceHttpPreflightError("HTTP preflight input anchors differ")
    return value


def _context_relative_paths() -> tuple[str, ...]:
    values = {contract.CONTRACT_RELATIVE_PATH}
    values.update(
        str(reference["relative_path"])
        for reference in contract.EXPECTED_REFERENCES.values()
    )
    values.update(
        str(reference["relative_path"])
        for reference in contract.RUNTIME_FILE_REFERENCES.values()
    )
    values.update(contract.IMPLEMENTATION_RELATIVE_PATHS)
    values.update(IMPLEMENTATION_RELATIVE_PATHS)
    return tuple(sorted(values))


def _capture_context_snapshots(
    project_root: Path,
) -> dict[str, ImmutableFileSnapshot]:
    return {
        relative_path: _read_regular_snapshot(
            project_root / relative_path, f"context file {relative_path}"
        )
        for relative_path in _context_relative_paths()
    }


def _context_fingerprint(
    *,
    contract_file_sha256: str,
    environment: Mapping[str, Any],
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
                "environment": environment,
                "execution": execution,
                "snapshots": snapshot_value,
            }
        )
    )


def _report_execution_if_complete(
    paths: HttpPreflightPaths,
) -> Mapping[str, Any] | None:
    if paths.candidate_directory.exists() or paths.candidate_directory.is_symlink():
        return None
    if not paths.final_directory.exists() and not paths.final_directory.is_symlink():
        return None
    report = _load_json(paths.final_report, "HTTP preflight final report")
    try:
        contract.validate_http_preflight_local_report(report)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    execution = report.get("execution")
    if type(execution) is not dict:
        raise SourceHttpPreflightError("final report execution provenance is absent")
    return execution


def verify_production_http_preflight_context(
    project_root: Path = PROJECT_ROOT,
) -> HttpPreflightContext:
    root = project_root.expanduser().absolute()
    paths = validate_http_preflight_paths(
        HttpPreflightPaths.production(root), require_production=True
    )
    environment = validate_http_preflight_environment(
        require_hub_unimported=True
    )
    contract_value = _verify_contract_file(root)
    stored = _report_execution_if_complete(paths)
    if stored is None:
        execution = capture_http_preflight_execution(root, require_clean=True)
    else:
        execution = dict(stored)
        _validate_stored_execution(root, execution)
    snapshots = _capture_context_snapshots(root)
    fingerprint = _context_fingerprint(
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        environment=environment,
        execution=execution,
        snapshots=snapshots,
    )
    context = HttpPreflightContext(
        contract_value=contract_value,
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        environment=environment,
        execution=execution,
        snapshots=snapshots,
        fingerprint=fingerprint,
        _authorization=object(),
    )
    _AUTHORIZED_CONTEXTS[id(context)] = context
    return context


def _require_authorized_context(context: HttpPreflightContext) -> None:
    if _AUTHORIZED_CONTEXTS.get(id(context)) is not context:
        raise SourceHttpPreflightError("production HTTP preflight context is unauthorized")


def assert_http_preflight_context_unchanged(
    context: HttpPreflightContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> None:
    _require_authorized_context(context)
    root = project_root.expanduser().absolute()
    environment = validate_http_preflight_environment(require_hub_unimported=False)
    if _canonical(environment) != _canonical(context.environment):
        raise SourceHttpPreflightError("HTTP preflight environment changed")
    if _verify_contract_file(root) != context.contract_value:
        raise SourceHttpPreflightError("HTTP preflight contract changed")
    _validate_stored_execution(root, context.execution)
    snapshots = _capture_context_snapshots(root)
    if snapshots != context.snapshots:
        raise SourceHttpPreflightError("HTTP preflight context files changed")
    if _context_fingerprint(
        contract_file_sha256=context.contract_file_sha256,
        environment=environment,
        execution=context.execution,
        snapshots=snapshots,
    ) != context.fingerprint:
        raise SourceHttpPreflightError("HTTP preflight context fingerprint differs")


def _normalize_source_path(path_text: str, project_root: Path) -> str:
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
    for root_text in {sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib")}:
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
        selected = [traceback.FrameSummary("<runtime>", 1, "unknown")]
    return [
        {
            "function": frame.name or "unknown",
            "line": max(1, int(frame.lineno)),
            "path_normalized": _normalize_source_path(frame.filename, project_root),
        }
        for frame in selected
    ]


def _display_warning_metadata(
    *,
    operation: HttpPreflightOperation,
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    project_root: Path,
) -> dict[str, Any]:
    text = str(message)
    return {
        "category": f"{category.__module__}.{category.__qualname__}",
        "message_exact": text,
        "message_sha256": contract.sha256_bytes(text.encode("utf-8")),
        "operation": operation.value,
        "sanitized_trace": _sanitized_stack(
            traceback.extract_stack()[:-1], project_root
        ),
        "source_line": max(1, int(lineno)),
        "source_path_normalized": _normalize_source_path(filename, project_root),
    }


def _exception_metadata(
    *, operation: HttpPreflightOperation, error: Exception, project_root: Path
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
        "source_path_normalized": _normalize_source_path(last.filename, project_root),
    }


def _execute_operation(
    operation: HttpPreflightOperation,
    callback: Callable[[], Any],
    *,
    project_root: Path,
    observer: Callable[[HttpPreflightOperation], None] | None,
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
            raise _CapturedWarning(
                _display_warning_metadata(
                    operation=operation,
                    message=message,
                    category=category,
                    filename=filename,
                    lineno=lineno,
                    project_root=project_root,
                )
            )

        warnings.showwarning = terminal_showwarning
        warnings.simplefilter("always")
        try:
            if observer is not None:
                observer(operation)
            return callback()
        finally:
            warnings.showwarning = previous


@dataclass(frozen=True, slots=True)
class _MetadataFixture:
    @dataclass(frozen=True, slots=True)
    class Lfs:
        sha256: str

    @dataclass(frozen=True, slots=True)
    class Sibling:
        rfilename: str
        blob_id: str | None
        size: int | None
        lfs: "_MetadataFixture.Lfs | None"

    id: str
    sha: str
    siblings: tuple[Sibling, ...]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "_MetadataFixture":
        siblings = [
            cls.Sibling(f"metadata/{index}", None, None, None)
            for index in range(contract.EXPECTED_REPOSITORY_TREE_FILE_COUNT - 1)
        ]
        siblings.append(
            cls.Sibling(
                contract.SOURCE_FILE,
                str(value["git_blob_sha1"]),
                int(value["size_bytes"]),
                cls.Lfs(str(value["lfs_sha256"])),
            )
        )
        return cls(contract.SOURCE_REPO_ID, contract.SOURCE_REVISION, tuple(siblings))


def _validate_transport(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "hf_hub_disable_xet": True,
        "hf_xet_available": False,
        "selected_transport": "regular-http",
    }
    if _canonical(value) != _canonical(expected):
        raise SourceHttpPreflightError("HTTP transport validation differs")
    return expected


def _validate_and_normalize_metadata(info: Any) -> dict[str, Any]:
    if getattr(info, "id", None) != contract.SOURCE_REPO_ID:
        raise SourceHttpPreflightError("pinned source repository differs")
    if getattr(info, "sha", None) != contract.SOURCE_REVISION:
        raise SourceHttpPreflightError("pinned source revision differs")
    siblings = tuple(getattr(info, "siblings", ()) or ())
    if len(siblings) != contract.EXPECTED_REPOSITORY_TREE_FILE_COUNT:
        raise SourceHttpPreflightError("pinned source tree file count differs")
    by_name = {getattr(item, "rfilename", None): item for item in siblings}
    sibling = by_name.get(contract.SOURCE_FILE)
    if sibling is None:
        raise SourceHttpPreflightError("pinned source shard is absent")
    lfs = getattr(sibling, "lfs", None)
    value = {
        "file": contract.SOURCE_FILE,
        "git_blob_sha1": getattr(sibling, "blob_id", None),
        "lfs_sha256": getattr(lfs, "sha256", None),
        "repo_id": contract.SOURCE_REPO_ID,
        "repo_type": contract.SOURCE_REPO_TYPE,
        "repository_tree_file_count": len(siblings),
        "revision": contract.SOURCE_REVISION,
        "size_bytes": getattr(sibling, "size", None),
    }
    try:
        contract._validate_remote_metadata(value)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    return value


def _validate_downloaded_file(
    path: Path,
    metadata: Mapping[str, Any],
    *,
    cache_directory: Path,
    project_root: Path,
) -> dict[str, Any]:
    lexical = path.expanduser().absolute()
    cache = cache_directory.expanduser().absolute()
    _assert_below_root(project_root, cache, "HTTP preflight cache")
    if cache.is_symlink() or not cache.is_dir():
        raise SourceHttpPreflightError("HTTP preflight cache is not a directory")
    try:
        lexical.relative_to(cache)
        resolved = lexical.resolve(strict=True)
        resolved.relative_to(cache.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise SourceHttpPreflightError(
            "downloaded shard escapes the fixed HTTP cache"
        ) from error
    snapshot = _read_regular_snapshot(resolved, "downloaded HTTP preflight shard")
    if snapshot.file_sha256 != metadata["lfs_sha256"]:
        raise SourceHttpPreflightError("downloaded shard SHA-256 differs")
    if snapshot.size_bytes != metadata["size_bytes"]:
        raise SourceHttpPreflightError("downloaded shard size differs")
    return {
        "cache_role": "ignored-http-preflight-cache",
        "file_sha256": snapshot.file_sha256,
        "size_bytes": snapshot.size_bytes,
        "upstream_relative_path": contract.SOURCE_FILE,
    }


def _run_http_preflight_operations(
    *,
    source_api_factory: Callable[[], SourceHttpPreflightApi],
    project_root: Path,
    before_first_operation: Callable[[], None],
    observer: Callable[[HttpPreflightOperation], None] | None = None,
) -> HttpPreflightExecution:
    """Execute the fixed five-operation path after durably arming its marker."""

    operations: list[str] = []
    source_api: SourceHttpPreflightApi | None = None
    transport: dict[str, Any] | None = None
    remote_metadata: dict[str, Any] | None = None
    downloaded_path: Path | None = None
    local_file: dict[str, Any] | None = None
    before_first_operation()

    def runtime_validation() -> dict[str, Any]:
        nonlocal source_api
        source_api = source_api_factory()
        return _validate_transport(source_api.runtime_transport_validation())

    def metadata_lookup() -> dict[str, Any]:
        if source_api is None:
            raise SourceHttpPreflightError("source API was not initialized")
        return _validate_and_normalize_metadata(source_api.metadata_lookup())

    def metadata_validation() -> dict[str, Any]:
        if remote_metadata is None:
            raise SourceHttpPreflightError("remote metadata is absent")
        return _validate_and_normalize_metadata(
            _MetadataFixture.from_mapping(remote_metadata)
        )

    def shard_download() -> Path:
        if source_api is None:
            raise SourceHttpPreflightError("source API was not initialized")
        return Path(source_api.shard_download())

    def downloaded_validation() -> dict[str, Any]:
        if source_api is None or downloaded_path is None or remote_metadata is None:
            raise SourceHttpPreflightError("download validation input is absent")
        return dict(
            source_api.downloaded_file_validation(downloaded_path, remote_metadata)
        )

    for operation, callback in (
        (HttpPreflightOperation.RUNTIME_TRANSPORT_VALIDATION, runtime_validation),
        (HttpPreflightOperation.METADATA_LOOKUP, metadata_lookup),
        (HttpPreflightOperation.METADATA_VALIDATION, metadata_validation),
        (HttpPreflightOperation.SHARD_DOWNLOAD, shard_download),
        (HttpPreflightOperation.DOWNLOADED_FILE_VALIDATION, downloaded_validation),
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
                    if operation
                    in {
                        HttpPreflightOperation.RUNTIME_TRANSPORT_VALIDATION,
                        HttpPreflightOperation.METADATA_LOOKUP,
                    }
                    else remote_metadata
                ),
                "warning": captured.metadata,
            }
            return HttpPreflightExecution(
                outcome=outcome,
                operations_attempted=tuple(operations),
                network_operation_entered=any(
                    item
                    in {
                        HttpPreflightOperation.METADATA_LOOKUP.value,
                        HttpPreflightOperation.SHARD_DOWNLOAD.value,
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
                    if operation
                    in {
                        HttpPreflightOperation.RUNTIME_TRANSPORT_VALIDATION,
                        HttpPreflightOperation.METADATA_LOOKUP,
                    }
                    else remote_metadata
                ),
            }
            return HttpPreflightExecution(
                outcome=outcome,
                operations_attempted=tuple(operations),
                network_operation_entered=any(
                    item
                    in {
                        HttpPreflightOperation.METADATA_LOOKUP.value,
                        HttpPreflightOperation.SHARD_DOWNLOAD.value,
                    }
                    for item in operations
                ),
            )
        if operation is HttpPreflightOperation.RUNTIME_TRANSPORT_VALIDATION:
            transport = dict(result)
        elif operation is HttpPreflightOperation.METADATA_LOOKUP:
            remote_metadata = dict(result)
        elif operation is HttpPreflightOperation.SHARD_DOWNLOAD:
            downloaded_path = Path(result)
        elif operation is HttpPreflightOperation.DOWNLOADED_FILE_VALIDATION:
            local_file = dict(result)
    outcome = {
        "checks": dict(contract.NO_WARNING_CHECKS),
        "kind": "http-preflight-passed",
        "local_file": local_file,
        "remote_metadata": remote_metadata,
        "transport": transport,
    }
    try:
        contract._validate_outcome(outcome)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    return HttpPreflightExecution(
        outcome=outcome,
        operations_attempted=tuple(operations),
        network_operation_entered=True,
    )


def _marker_value(
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    input_anchors_sha256: str,
) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "contract": {
                "file_sha256": contract_file_sha256,
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "environment": dict(environment),
            "execution": dict(execution),
            "input_anchors_sha256": input_anchors_sha256,
            "marker_version": 2,
            "status": ATTEMPT_STATUS,
        }
    )


def validate_http_preflight_marker(
    value: Any,
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    input_anchors_sha256: str,
) -> None:
    if type(value) is not dict:
        raise SourceHttpPreflightError("HTTP preflight marker must be an object")
    expected = _marker_value(
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        input_anchors_sha256=input_anchors_sha256,
    )
    if _canonical(value) != _canonical(expected):
        raise SourceHttpPreflightError("HTTP preflight marker differs")


def _begin_attempt(
    *,
    paths: HttpPreflightPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    input_anchors_sha256: str,
    require_production: bool,
    capability: object,
) -> dict[str, Any]:
    expected_capability = (
        _PRODUCTION_ATTEMPT_CAPABILITY
        if require_production
        else _SYNTHETIC_ATTEMPT_CAPABILITY
    )
    if capability is not expected_capability:
        raise SourceHttpPreflightError("HTTP preflight attempt is unauthorized")
    validate_http_preflight_paths(paths, require_production=require_production)
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.bundle_parent, "bundle parent")
    if any(
        path.exists() or path.is_symlink()
        for path in (
            paths.candidate_directory,
            paths.final_directory,
            paths.tracked_evidence,
            paths.cache_directory,
        )
    ):
        raise SourceHttpPreflightError("HTTP preflight state is not absent")
    try:
        paths.candidate_directory.mkdir(mode=0o700)
    except FileExistsError:
        raise SourceHttpPreflightError("competing preflight candidate appeared") from None
    _fsync_directory(paths.bundle_parent)
    marker = _marker_value(
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        input_anchors_sha256=input_anchors_sha256,
    )
    descriptor = os.open(
        paths.attempt_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(marker))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    _fsync_directory(paths.bundle_parent)
    loaded = _load_json(paths.attempt_marker, "HTTP preflight marker")
    validate_http_preflight_marker(
        loaded,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        input_anchors_sha256=input_anchors_sha256,
    )
    return loaded


def _marker_reference(
    paths: HttpPreflightPaths, marker: Mapping[str, Any]
) -> dict[str, Any]:
    snapshot = _read_regular_snapshot(paths.attempt_marker, "HTTP preflight marker")
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": contract.PREFLIGHT_MARKER_RELATIVE_PATH,
        "semantic_sha256": marker["semantic_sha256"],
        "status": ATTEMPT_STATUS,
    }


def build_http_preflight_report(
    *,
    marker_reference: Mapping[str, Any],
    execution: Mapping[str, Any],
    environment: Mapping[str, Any],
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
            "environment": dict(environment),
            "execution": dict(execution),
            "marker": dict(marker_reference),
            "outcome": dict(outcome),
            "preflight_version": 2,
            "scope": contract.LOCAL_REPORT_SCOPE,
            "status": "complete",
        }
    )
    try:
        contract.validate_http_preflight_local_report(value)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    return value


def _report_summary(
    path: Path, report: Mapping[str, Any]
) -> HttpPreflightReportSummary:
    snapshot = _read_regular_snapshot(path, "HTTP preflight report")
    return HttpPreflightReportSummary(
        file_sha256=snapshot.file_sha256,
        semantic_sha256=str(report["semantic_sha256"]),
        size_bytes=snapshot.size_bytes,
        outcome_kind=str(report["outcome"]["kind"]),
    )


def verify_http_preflight_report(
    *,
    path: Path,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
) -> HttpPreflightReportSummary:
    report = _load_json(path, "HTTP preflight report")
    try:
        contract.validate_http_preflight_local_report(report)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    if _canonical(report.get("execution")) != _canonical(expected_execution):
        raise SourceHttpPreflightError("HTTP preflight report execution differs")
    if _canonical(report.get("environment")) != _canonical(environment):
        raise SourceHttpPreflightError("HTTP preflight report environment differs")
    if report.get("contract", {}).get("file_sha256") != contract_file_sha256:
        raise SourceHttpPreflightError("HTTP preflight report contract differs")
    if path.read_bytes() != _json_bytes(report):
        raise SourceHttpPreflightError("HTTP preflight report formatting differs")
    return _report_summary(path, report)


def build_http_preflight_evidence(
    *, report: Mapping[str, Any], final_report: Path
) -> dict[str, Any]:
    snapshot = _read_regular_snapshot(final_report, "HTTP preflight final report")
    value = _with_semantic(
        {
            "artifact_namespace": report["artifact_namespace"],
            "attempt_number": report["attempt_number"],
            "boundaries": report["boundaries"],
            "contract": report["contract"],
            "environment": report["environment"],
            "evidence_version": 2,
            "execution": report["execution"],
            "marker": report["marker"],
            "outcome": report["outcome"],
            "scope": contract.TRACKED_EVIDENCE_SCOPE,
            "status": "recorded",
            "terminal_report": {
                "file_sha256": snapshot.file_sha256,
                "relative_path": contract.PREFLIGHT_FINAL_REPORT_RELATIVE_PATH,
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": snapshot.size_bytes,
            },
        }
    )
    try:
        contract.validate_http_preflight_tracked_evidence(value)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    return value


def verify_http_preflight_evidence(
    *,
    paths: HttpPreflightPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
) -> HttpPreflightEvidenceSummary:
    report_summary = verify_http_preflight_report(
        path=paths.final_report,
        expected_execution=expected_execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
    )
    report = _load_json(paths.final_report, "HTTP preflight final report")
    evidence = _load_json(paths.tracked_evidence, "HTTP preflight evidence")
    try:
        contract.validate_http_preflight_tracked_evidence(evidence)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    expected = build_http_preflight_evidence(
        report=report, final_report=paths.final_report
    )
    if _canonical(evidence) != _canonical(expected):
        raise SourceHttpPreflightError("HTTP preflight evidence linkage differs")
    if paths.tracked_evidence.read_bytes() != _json_bytes(evidence):
        raise SourceHttpPreflightError("HTTP preflight evidence formatting differs")
    snapshot = _read_regular_snapshot(paths.tracked_evidence, "HTTP preflight evidence")
    return HttpPreflightEvidenceSummary(
        file_sha256=snapshot.file_sha256,
        semantic_sha256=str(evidence["semantic_sha256"]),
        size_bytes=snapshot.size_bytes,
        report=report_summary,
    )


def _evidence_orphans(paths: HttpPreflightPaths) -> list[Path]:
    if not paths.tracked_evidence.parent.exists():
        return []
    return sorted(
        paths.tracked_evidence.parent.glob(
            f".{paths.tracked_evidence.name}.*.candidate"
        )
    )


def inspect_http_preflight_state(
    *,
    paths: HttpPreflightPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    require_production: bool,
) -> HttpPreflightResumeDecision:
    validate_http_preflight_paths(paths, require_production=require_production)
    if _evidence_orphans(paths):
        raise SourceHttpPreflightError("HTTP preflight evidence orphan exists")
    candidate_present = (
        paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    )
    final_present = paths.final_directory.exists() or paths.final_directory.is_symlink()
    evidence_present = (
        paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    )
    cache_present = paths.cache_directory.exists() or paths.cache_directory.is_symlink()
    if candidate_present:
        raise SourceHttpPreflightError(
            "HTTP preflight candidate is terminal and requires inspection"
        )
    if final_present:
        if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
            raise SourceHttpPreflightError("HTTP preflight final is not a directory")
        if {item.name for item in paths.final_directory.iterdir()} != {REPORT_FILE_NAME}:
            raise SourceHttpPreflightError("HTTP preflight final inventory differs")
        verify_http_preflight_report(
            path=paths.final_report,
            expected_execution=expected_execution,
            contract_file_sha256=contract_file_sha256,
            environment=environment,
        )
        if evidence_present:
            verify_http_preflight_evidence(
                paths=paths,
                expected_execution=expected_execution,
                contract_file_sha256=contract_file_sha256,
                environment=environment,
            )
            return HttpPreflightResumeDecision(
                "skip", "terminal report and evidence are exact"
            )
        return HttpPreflightResumeDecision(
            "finalize_evidence", "terminal report is exact and evidence is absent"
        )
    if evidence_present:
        raise SourceHttpPreflightError("HTTP preflight evidence exists without report")
    if cache_present:
        raise SourceHttpPreflightError(
            "HTTP cache exists without a durable candidate or final report"
        )
    return HttpPreflightResumeDecision("start", "HTTP preflight state is absent")


def _write_candidate_report(
    *, paths: HttpPreflightPaths, report: Mapping[str, Any]
) -> HttpPreflightReportSummary:
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        ATTEMPT_FILE_NAME
    }:
        raise SourceHttpPreflightError("candidate inventory differs before report")
    descriptor = os.open(
        paths.candidate_report, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(report))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    return verify_http_preflight_report(
        path=paths.candidate_report,
        expected_execution=report["execution"],
        contract_file_sha256=report["contract"]["file_sha256"],
        environment=report["environment"],
    )


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform != "darwin":  # pragma: no cover - production target is Darwin
        raise SourceHttpPreflightError("exclusive directory rename requires Darwin")
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    result = function(os.fsencode(source), os.fsencode(destination), 0x00000004)
    if result != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists():
            raise SourceHttpPreflightError(
                "competing final HTTP preflight directory appeared"
            )
        raise SourceHttpPreflightError(
            f"exclusive HTTP preflight directory rename failed: errno={number}"
        )


def _publish_candidate(
    *,
    paths: HttpPreflightPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    input_anchors_sha256: str,
    before_publish: Callable[[], None] | None,
) -> HttpPreflightReportSummary:
    if before_publish is not None:
        before_publish()
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        ATTEMPT_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise SourceHttpPreflightError("candidate inventory is not publishable")
    marker = _load_json(paths.attempt_marker, "HTTP preflight marker")
    validate_http_preflight_marker(
        marker,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        input_anchors_sha256=input_anchors_sha256,
    )
    report = _load_json(paths.candidate_report, "HTTP preflight candidate report")
    summary = verify_http_preflight_report(
        path=paths.candidate_report,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
    )
    if report.get("marker") != _marker_reference(paths, marker):
        raise SourceHttpPreflightError("candidate report marker reference differs")
    if paths.final_directory.exists() or paths.final_directory.is_symlink():
        raise SourceHttpPreflightError("final HTTP preflight directory appeared")
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.bundle_parent)
    verified = verify_http_preflight_report(
        path=paths.final_report,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
    )
    if verified != summary:
        raise SourceHttpPreflightError("published report summary changed")
    return verified


def _write_evidence_no_clobber(
    *,
    paths: HttpPreflightPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    before_evidence_publish: Callable[[], None] | None,
) -> HttpPreflightEvidenceSummary:
    report = _load_json(paths.final_report, "HTTP preflight final report")
    evidence = build_http_preflight_evidence(
        report=report, final_report=paths.final_report
    )
    payload = _json_bytes(evidence)
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.tracked_evidence.parent, "evidence parent")
    if _evidence_orphans(paths):
        raise SourceHttpPreflightError("HTTP preflight evidence orphan exists")
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        existing = verify_http_preflight_evidence(
            paths=paths,
            expected_execution=execution,
            contract_file_sha256=contract_file_sha256,
            environment=environment,
        )
        if paths.tracked_evidence.read_bytes() != payload:
            raise SourceHttpPreflightError("existing HTTP preflight evidence differs")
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
    candidate_value = _load_json(candidate, "HTTP preflight evidence candidate")
    try:
        contract.validate_http_preflight_tracked_evidence(candidate_value)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    if before_evidence_publish is not None:
        before_evidence_publish()
    candidate_value = _load_json(candidate, "HTTP preflight evidence candidate")
    try:
        contract.validate_http_preflight_tracked_evidence(candidate_value)
    except contract.OfficialTestSourceHttpPreflightContractError as error:
        raise SourceHttpPreflightError(str(error)) from error
    if candidate.read_bytes() != payload:
        raise SourceHttpPreflightError("HTTP preflight evidence candidate changed")
    try:
        os.link(candidate, paths.tracked_evidence, follow_symlinks=False)
    except FileExistsError:
        raise SourceHttpPreflightError(
            "competing HTTP preflight evidence appeared"
        ) from None
    _fsync_directory(paths.tracked_evidence.parent)
    candidate.unlink()
    _fsync_directory(paths.tracked_evidence.parent)
    return verify_http_preflight_evidence(
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
    )


def _run_transaction(
    *,
    paths: HttpPreflightPaths,
    source_api_factory: Callable[[], SourceHttpPreflightApi],
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    environment: Mapping[str, Any],
    input_anchors_sha256: str,
    require_production: bool,
    assert_unchanged: Callable[[], None],
    assert_before_attempt: Callable[[], None],
    observer: Callable[[HttpPreflightOperation], None] | None,
    after_report_published: Callable[[], None] | None,
    before_publish: Callable[[], None] | None,
    before_evidence_publish: Callable[[], None] | None,
) -> HttpPreflightTransactionSummary:
    decision = inspect_http_preflight_state(
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        require_production=require_production,
    )
    if decision.action == "skip":
        assert_unchanged()
        evidence = verify_http_preflight_evidence(
            paths=paths,
            expected_execution=execution,
            contract_file_sha256=contract_file_sha256,
            environment=environment,
        )
        assert_unchanged()
        return HttpPreflightTransactionSummary(
            "skip", evidence.report, evidence, False, False
        )
    if decision.action == "finalize_evidence":
        assert_unchanged()
        evidence = _write_evidence_no_clobber(
            paths=paths,
            execution=execution,
            contract_file_sha256=contract_file_sha256,
            environment=environment,
            before_evidence_publish=before_evidence_publish,
        )
        assert_unchanged()
        return HttpPreflightTransactionSummary(
            "finalize_evidence", evidence.report, evidence, False, False
        )

    armed = False

    def arm() -> None:
        nonlocal armed
        if armed:
            raise SourceHttpPreflightError("HTTP preflight boundary armed twice")
        assert_before_attempt()
        _begin_attempt(
            paths=paths,
            execution=execution,
            contract_file_sha256=contract_file_sha256,
            environment=environment,
            input_anchors_sha256=input_anchors_sha256,
            require_production=require_production,
            capability=(
                _PRODUCTION_ATTEMPT_CAPABILITY
                if require_production
                else _SYNTHETIC_ATTEMPT_CAPABILITY
            ),
        )
        armed = True

    operation_result = _run_http_preflight_operations(
        source_api_factory=source_api_factory,
        project_root=paths.project_root,
        before_first_operation=arm,
        observer=observer,
    )
    if not armed:
        raise SourceHttpPreflightError("preflight returned without durable marker")
    assert_unchanged()
    marker = _load_json(paths.attempt_marker, "HTTP preflight marker")
    validate_http_preflight_marker(
        marker,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        input_anchors_sha256=input_anchors_sha256,
    )
    report = build_http_preflight_report(
        marker_reference=_marker_reference(paths, marker),
        execution=execution,
        environment=environment,
        outcome=operation_result.outcome,
        contract_file_sha256=contract_file_sha256,
    )
    _write_candidate_report(paths=paths, report=report)
    assert_unchanged()
    report_summary = _publish_candidate(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        input_anchors_sha256=input_anchors_sha256,
        before_publish=before_publish,
    )
    assert_unchanged()
    if after_report_published is not None:
        after_report_published()
    evidence = _write_evidence_no_clobber(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        environment=environment,
        before_evidence_publish=before_evidence_publish,
    )
    assert_unchanged()
    return HttpPreflightTransactionSummary(
        "run",
        report_summary,
        evidence,
        True,
        operation_result.network_operation_entered,
    )


def _synthetic_execution_fixture() -> dict[str, Any]:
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


def _synthetic_pass_api_factory() -> SourceHttpPreflightApi:
    metadata = dict(contract.EXPECTED_REMOTE_METADATA)
    return SourceHttpPreflightApi(
        runtime_transport_validation=lambda: {
            "hf_hub_disable_xet": True,
            "hf_xet_available": False,
            "selected_transport": "regular-http",
        },
        metadata_lookup=lambda: _MetadataFixture.from_mapping(metadata),
        shard_download=lambda: Path("synthetic/download.parquet"),
        downloaded_file_validation=lambda _path, _metadata: {
            "cache_role": "ignored-http-preflight-cache",
            "file_sha256": metadata["lfs_sha256"],
            "size_bytes": metadata["size_bytes"],
            "upstream_relative_path": contract.SOURCE_FILE,
        },
    )


def _run_synthetic_http_preflight_transaction(
    *,
    paths: HttpPreflightPaths,
    source_api_factory: Callable[[], SourceHttpPreflightApi],
    execution: Mapping[str, Any] | None = None,
    assert_unchanged: Callable[[], None] = lambda: None,
    observer: Callable[[HttpPreflightOperation], None] | None = None,
    after_report_published: Callable[[], None] | None = None,
    before_publish: Callable[[], None] | None = None,
    before_evidence_publish: Callable[[], None] | None = None,
) -> HttpPreflightTransactionSummary:
    validate_http_preflight_paths(paths, require_production=False)
    return _run_transaction(
        paths=paths,
        source_api_factory=source_api_factory,
        execution=execution or _synthetic_execution_fixture(),
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        environment={
            "required_absent_before_import": list(
                contract.REQUIRED_ABSENT_ENVIRONMENT
            ),
            "required_before_import": dict(contract.REQUIRED_ENVIRONMENT),
        },
        input_anchors_sha256=contract.sha256_bytes(
            _canonical(contract._expected_input_anchors())
        ),
        require_production=False,
        assert_unchanged=assert_unchanged,
        assert_before_attempt=assert_unchanged,
        observer=observer,
        after_report_published=after_report_published,
        before_publish=before_publish,
        before_evidence_publish=before_evidence_publish,
    )


def _production_source_api(paths: HttpPreflightPaths) -> SourceHttpPreflightApi:
    def runtime_transport_validation() -> Mapping[str, Any]:
        from huggingface_hub import constants
        from huggingface_hub.utils._runtime import is_xet_available

        hf_xet_available = is_xet_available()
        return {
            "hf_hub_disable_xet": constants.HF_HUB_DISABLE_XET,
            "hf_xet_available": hf_xet_available,
            "selected_transport": (
                "regular-http" if not hf_xet_available else "xet"
            ),
        }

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
                cache_dir=paths.cache_directory,
                local_files_only=False,
            )
        )

    return SourceHttpPreflightApi(
        runtime_transport_validation=runtime_transport_validation,
        metadata_lookup=metadata_lookup,
        shard_download=shard_download,
        downloaded_file_validation=lambda path, metadata: _validate_downloaded_file(
            path,
            metadata,
            cache_directory=paths.cache_directory,
            project_root=paths.project_root,
        ),
    )


def run_production_http_preflight_transaction(
    context: HttpPreflightContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> HttpPreflightTransactionSummary:
    _require_authorized_context(context)
    paths = HttpPreflightPaths.production(project_root)

    def unchanged() -> None:
        assert_http_preflight_context_unchanged(context, project_root=project_root)

    def before_attempt() -> None:
        unchanged()
        validate_http_preflight_environment(require_hub_unimported=True)

    unchanged()
    return _run_transaction(
        paths=paths,
        source_api_factory=lambda: _production_source_api(paths),
        execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        environment=context.environment,
        input_anchors_sha256=contract.sha256_bytes(
            _canonical(context.contract_value["input_anchors"])
        ),
        require_production=True,
        assert_unchanged=unchanged,
        assert_before_attempt=before_attempt,
        observer=None,
        after_report_published=None,
        before_publish=None,
        before_evidence_publish=None,
    )


def verify_production_http_preflight_artifacts(
    context: HttpPreflightContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> HttpPreflightEvidenceSummary:
    assert_http_preflight_context_unchanged(context, project_root=project_root)
    paths = HttpPreflightPaths.production(project_root)
    decision = inspect_http_preflight_state(
        paths=paths,
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        environment=context.environment,
        require_production=True,
    )
    if decision.action != "skip":
        raise SourceHttpPreflightError("HTTP preflight artifacts are not complete")
    evidence = verify_http_preflight_evidence(
        paths=paths,
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        environment=context.environment,
    )
    assert_http_preflight_context_unchanged(context, project_root=project_root)
    return evidence
