"""Fail-closed runner for the preregistered official-test source index v2.

The module is standard-library-only at import time.  Production PyArrow and
the raw-row decoder are imported only inside the post-marker operation path.
Structural verification never opens the Parquet source or decodes local rows.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass, field
from enum import StrEnum
import errno
import hashlib
from importlib import metadata as importlib_metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile
import traceback
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import (
    probe_official_test_source_index_contract as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "2a302df42142b334e76fc1d303ddad6b33406578"
PREREGISTRATION_TREE = "4d22612d845495d44f3452a3e2eee27ff3e7eafd"
EXPECTED_CONTRACT_SHA256 = (
    "1544609046dd40af2e33a0811d43c14e69d5774a745c0a13118bb7f4aef712b7"
)
IMPLEMENTATION_RELATIVE_PATHS = tuple(contract.PLANNED_RUNNER_RELATIVE_PATHS)

ATTEMPT_FILE_NAME = "attempt.v2.json"
INDEX_FILE_NAME = "index.v2.json"
REPORT_FILE_NAME = "report.v2.json"
ATTEMPT_STATUS = "source_index_v2_boundary_armed"
REPORT_SCOPE = "when2tool-single-hop-official-test-source-index-v2-report"
EVIDENCE_SCOPE = "when2tool-single-hop-official-test-source-index-v2-evidence"
INDEX_SCOPE = "when2tool-single-hop-official-test-index-v2"

SOURCE_V1_SUCCESS_RELATIVE_PATHS = (
    "data/manifests/when2tool_single_hop_official_test_source.v1.json",
    "data/processed/when2tool_single_hop_official_test_index.v1.json",
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_TOP_LEVEL_SEMANTIC = re.compile(
    rb'\n  "semantic_sha256": "([0-9a-f]{64})",?\n'
)
_AUTHORIZED_CONTEXTS: dict[int, "SourceIndexContext"] = {}
_PRODUCTION_ATTEMPT_CAPABILITY = object()
_SYNTHETIC_ATTEMPT_CAPABILITY = object()
_RAW_TRACKED_KEYS = frozenset(contract._RAW_TRACKED_KEYS) | {
    "hidden_values",
    "logit",
    "logits",
    "prediction",
    "probability",
    "raw_rows",
    "scaler",
}

__all__ = [
    "SourceIndexContext",
    "SourceIndexEvidenceSummary",
    "SourceIndexOperation",
    "SourceIndexPaths",
    "SourceIndexPolicy",
    "SourceIndexResumeDecision",
    "SourceIndexRunnerError",
    "SourceIndexTransactionSummary",
    "assert_source_index_context_unchanged",
    "inspect_source_index_state",
    "run_production_source_index_transaction",
    "verify_production_source_index_artifacts",
    "verify_production_source_index_context",
]


class SourceIndexRunnerError(RuntimeError):
    """The source-index execution context or persisted state is unsafe."""


class SourceIndexOperation(StrEnum):
    VERIFIED_BLOB_VALIDATION = "verified_blob_validation"
    PARQUET_SCHEMA_AND_NULL_VALIDATION = "parquet_schema_and_null_validation"
    FULL_ROW_DECODE = "full_row_decode"
    DATASET_INVARIANT_VALIDATION = "dataset_invariant_validation"
    SOURCE_INDEX_BUILD = "source_index_build"


if tuple(item.value for item in SourceIndexOperation) != tuple(
    contract.FIXED_OPERATION_ORDER
):  # pragma: no cover - frozen-contract import tripwire
    raise RuntimeError("source-index operation enum differs from contract")


@dataclass(frozen=True, slots=True)
class ImmutableFileSnapshot:
    device: int
    inode: int
    mode: int
    size_bytes: int
    mtime_ns: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class SourceIndexPaths:
    project_root: Path
    bundle_parent: Path
    candidate_directory: Path
    final_directory: Path
    attempt_marker: Path
    candidate_index: Path
    candidate_report: Path
    final_index: Path
    final_report: Path
    tracked_evidence: Path
    source_snapshot: Path
    source_blob: Path

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "SourceIndexPaths":
        root = project_root.expanduser().absolute()
        candidate = root / contract.SOURCE_V2_CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / contract.SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_index=candidate / INDEX_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_index=final / INDEX_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_evidence=root / contract.SOURCE_V2_EVIDENCE_RELATIVE_PATH,
            source_snapshot=root / contract.HTTP_SNAPSHOT_RELATIVE_PATH,
            source_blob=root / contract.HTTP_BLOB_RELATIVE_PATH,
        )

    @classmethod
    def synthetic_fixture(
        cls, project_root: Path, source_file: Path
    ) -> "SourceIndexPaths":
        root = project_root.expanduser().absolute()
        candidate = root / "artifacts/.source-index-v2.candidate"
        final = root / "artifacts/source-index-v2"
        blob = source_file.expanduser().absolute()
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_index=candidate / INDEX_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_index=final / INDEX_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_evidence=root / "tracked/source-index-v2.json",
            source_snapshot=blob,
            source_blob=blob,
        )


@dataclass(frozen=True, slots=True)
class SourceIndexPolicy:
    expected_rows: int
    expected_environments: tuple[str, ...]
    expected_difficulty_counts: Mapping[str, int]
    category_environments: Mapping[str, tuple[str, ...]]
    expected_group_count: int
    source_reference: Mapping[str, Any]
    expected_blob_sha256: str
    expected_blob_size: int

    @classmethod
    def production(cls) -> "SourceIndexPolicy":
        return cls(
            expected_rows=contract.EXPECTED_ROW_COUNT,
            expected_environments=tuple(contract.EXPECTED_ENVIRONMENTS),
            expected_difficulty_counts=MappingProxyType(
                dict(contract.EXPECTED_DIFFICULTY_COUNTS)
            ),
            category_environments=MappingProxyType(
                {
                    key: tuple(value)
                    for key, value in contract.CATEGORY_ENVIRONMENTS.items()
                }
            ),
            expected_group_count=contract.EXPECTED_GROUP_COUNT,
            source_reference=MappingProxyType(
                {
                    "file": contract.SOURCE_FILE,
                    "file_sha256": contract.EXPECTED_BLOB_SHA256,
                    "repo_id": contract.SOURCE_REPO_ID,
                    "repo_type": contract.SOURCE_REPO_TYPE,
                    "revision": contract.SOURCE_REVISION,
                    "size_bytes": contract.EXPECTED_BLOB_SIZE,
                    "snapshot_relative_path": contract.HTTP_SNAPSHOT_RELATIVE_PATH,
                }
            ),
            expected_blob_sha256=contract.EXPECTED_BLOB_SHA256,
            expected_blob_size=contract.EXPECTED_BLOB_SIZE,
        )

    @classmethod
    def synthetic(
        cls,
        *,
        expected_rows: int,
        expected_environments: Sequence[str],
        expected_difficulty_counts: Mapping[str, int],
        category_environments: Mapping[str, Sequence[str]],
        expected_blob_sha256: str,
        expected_blob_size: int,
    ) -> "SourceIndexPolicy":
        environments = tuple(expected_environments)
        categories = {
            key: tuple(value) for key, value in category_environments.items()
        }
        policy = cls(
            expected_rows=expected_rows,
            expected_environments=environments,
            expected_difficulty_counts=MappingProxyType(
                dict(expected_difficulty_counts)
            ),
            category_environments=MappingProxyType(categories),
            expected_group_count=len(environments) * len(expected_difficulty_counts),
            source_reference=MappingProxyType(
                {
                    "file": "synthetic.parquet",
                    "file_sha256": expected_blob_sha256,
                    "repo_id": "synthetic/fixture",
                    "repo_type": "dataset",
                    "revision": "0" * 40,
                    "size_bytes": expected_blob_size,
                    "snapshot_relative_path": "fixture/synthetic.parquet",
                }
            ),
            expected_blob_sha256=expected_blob_sha256,
            expected_blob_size=expected_blob_size,
        )
        _validate_policy(policy, require_production=False)
        return policy


@dataclass(frozen=True, slots=True)
class SourceIndexContext:
    contract_value: Mapping[str, Any]
    contract_file_sha256: str
    execution: Mapping[str, Any]
    input_anchors: Mapping[str, Any]
    snapshots: Mapping[str, ImmutableFileSnapshot]
    fingerprint: str
    policy: SourceIndexPolicy
    _authorization: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class SourceIndexExecution:
    outcome: Mapping[str, Any]
    index: Mapping[str, Any] | None
    operations_attempted: tuple[str, ...]
    row_access_performed: bool


@dataclass(frozen=True, slots=True)
class SourceIndexResumeDecision:
    action: Literal["start", "finalize_evidence", "skip"]
    reason: str


@dataclass(frozen=True, slots=True)
class SourceIndexReportSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    outcome_kind: str


@dataclass(frozen=True, slots=True)
class SourceIndexEvidenceSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    report: SourceIndexReportSummary
    index_file_sha256: str | None


@dataclass(frozen=True, slots=True)
class SourceIndexTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    report: SourceIndexReportSummary
    evidence: SourceIndexEvidenceSummary
    row_access_performed: bool
    source_index_built: bool


class _CapturedWarning(RuntimeError):
    def __init__(self, metadata: Mapping[str, Any]) -> None:
        super().__init__("terminal source-index warning")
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


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise SourceIndexRunnerError(f"{label} is not SHA-256")
    return value


def _require_exact_keys(
    value: Any, expected: set[str], label: str
) -> Mapping[str, Any]:
    if type(value) is not dict or set(value) != expected:
        raise SourceIndexRunnerError(f"{label} schema differs")
    return value


def _assert_json_types(value: Any, label: str = "value") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise SourceIndexRunnerError(f"{label} has a non-string key")
            _assert_json_types(child, f"{label}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _assert_json_types(child, f"{label}[{index}]")
    elif value is not None and type(value) not in {str, int, float, bool}:
        raise SourceIndexRunnerError(f"{label} has an unsupported type")
    if type(value) is float and not math.isfinite(value):
        raise SourceIndexRunnerError(f"{label} is non-finite")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, child in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = child
        return result

    def no_constant(raw: str) -> Any:
        raise ValueError(f"non-finite constant: {raw}")

    try:
        text = _read_regular_bytes(path, label).decode("utf-8")
        value = json.loads(
            text,
            object_pairs_hook=no_duplicates,
            parse_constant=no_constant,
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise SourceIndexRunnerError(f"{label} is not strict JSON") from error
    if type(value) is not dict:
        raise SourceIndexRunnerError(f"{label} must be a JSON object")
    _assert_json_types(value, label)
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_regular_bytes(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise SourceIndexRunnerError(
            f"{label} is missing, unreadable, or symlinked"
        ) from error
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise SourceIndexRunnerError(f"{label} is not a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _assert_below_root(root: Path, path: Path, label: str) -> None:
    root = root.expanduser().absolute()
    path = path.expanduser().absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise SourceIndexRunnerError(f"{label} escapes its fixed root") from None
    current = root
    if current.is_symlink():
        raise SourceIndexRunnerError(f"{label} root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise SourceIndexRunnerError(f"{label} contains a symlink component")


def _read_regular_snapshot(path: Path, label: str) -> ImmutableFileSnapshot:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise SourceIndexRunnerError(
            f"{label} is missing, unreadable, or symlinked"
        ) from error
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise SourceIndexRunnerError(f"{label} is not a regular file")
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


def _snapshot_reference(snapshot: ImmutableFileSnapshot, relative_path: str) -> dict[str, Any]:
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": relative_path,
        "size_bytes": snapshot.size_bytes,
    }


def _validate_source_index_paths(
    paths: SourceIndexPaths, *, require_production: bool
) -> SourceIndexPaths:
    production_root = PROJECT_ROOT.resolve(strict=False)
    actual_root = paths.project_root.resolve(strict=False)
    if require_production:
        expected = SourceIndexPaths.production(paths.project_root)
        if actual_root != production_root:
            raise SourceIndexRunnerError("production source index requires project root")
        for field_name in paths.__dataclass_fields__:
            if getattr(paths, field_name).absolute() != getattr(
                expected, field_name
            ).absolute():
                raise SourceIndexRunnerError(
                    f"production source-index path differs: {field_name}"
                )
    elif (
        actual_root == production_root
        or actual_root in production_root.parents
        or production_root in actual_root.parents
    ):
        raise SourceIndexRunnerError(
            "synthetic source-index root must be disjoint from repository"
        )
    if not require_production:
        snapshot = paths.source_snapshot.expanduser().absolute()
        blob = paths.source_blob.expanduser().absolute()
        if snapshot != blob:
            raise SourceIndexRunnerError(
                "synthetic source blob and snapshot must be the same file"
            )
        resolved_source = snapshot.resolve(strict=False)
        if (
            resolved_source == production_root
            or resolved_source in production_root.parents
            or production_root in resolved_source.parents
        ):
            raise SourceIndexRunnerError(
                "synthetic source file must be disjoint from repository"
            )
    for field_name in paths.__dataclass_fields__:
        path = getattr(paths, field_name)
        checked_path = (
            path.parent
            if require_production and field_name == "source_snapshot"
            else path
        )
        _assert_below_root(
            paths.project_root, checked_path, f"source index {field_name}"
        )
    leaves = {
        paths.candidate_directory,
        paths.final_directory,
        paths.attempt_marker,
        paths.candidate_index,
        paths.candidate_report,
        paths.final_index,
        paths.final_report,
        paths.tracked_evidence,
    }
    if len(leaves) != 8:
        raise SourceIndexRunnerError("source-index artifact paths collide")
    if (
        paths.bundle_parent != paths.candidate_directory.parent
        or paths.bundle_parent != paths.final_directory.parent
        or paths.attempt_marker.name != ATTEMPT_FILE_NAME
        or paths.candidate_index.name != INDEX_FILE_NAME
        or paths.candidate_report.name != REPORT_FILE_NAME
        or paths.final_index.name != INDEX_FILE_NAME
        or paths.final_report.name != REPORT_FILE_NAME
        or paths.attempt_marker.parent != paths.candidate_directory
        or paths.candidate_index.parent != paths.candidate_directory
        or paths.candidate_report.parent != paths.candidate_directory
        or paths.final_index.parent != paths.final_directory
        or paths.final_report.parent != paths.final_directory
    ):
        raise SourceIndexRunnerError("source-index leaf parents differ")
    return paths


def _validate_policy(policy: SourceIndexPolicy, *, require_production: bool) -> None:
    if type(policy.expected_rows) is not int or policy.expected_rows <= 0:
        raise SourceIndexRunnerError("expected row count differs")
    if type(policy.expected_group_count) is not int or policy.expected_group_count <= 0:
        raise SourceIndexRunnerError("expected group count differs")
    if (
        type(policy.expected_blob_size) is not int
        or policy.expected_blob_size <= 0
        or _SHA256.fullmatch(policy.expected_blob_sha256) is None
    ):
        raise SourceIndexRunnerError("source blob policy differs")
    environments = tuple(policy.expected_environments)
    if (
        len(environments) != len(set(environments))
        or not environments
        or any(
            type(value) is not str or not value or "/" in value
            for value in environments
        )
    ):
        raise SourceIndexRunnerError("environment policy differs")
    difficulty_counts = dict(policy.expected_difficulty_counts)
    if set(difficulty_counts) != {"easy", "hard", "medium"}:
        raise SourceIndexRunnerError("difficulty policy differs")
    if any(type(value) is not int or value <= 0 for value in difficulty_counts.values()):
        raise SourceIndexRunnerError("difficulty count policy differs")
    if sum(difficulty_counts.values()) != policy.expected_rows:
        raise SourceIndexRunnerError("difficulty counts do not cover rows")
    if any(
        type(category) is not str or not category or "/" in category
        for category in policy.category_environments
    ):
        raise SourceIndexRunnerError("category policy differs")
    members = [
        item
        for values in policy.category_environments.values()
        for item in values
    ]
    if sorted(members) != sorted(environments) or len(members) != len(set(members)):
        raise SourceIndexRunnerError("category environment policy differs")
    if policy.expected_group_count != len(environments) * 3:
        raise SourceIndexRunnerError("group count policy differs")
    if require_production:
        expected = SourceIndexPolicy.production()
        if _canonical(_policy_value(policy)) != _canonical(_policy_value(expected)):
            raise SourceIndexRunnerError("production source-index policy differs")
    elif (
        policy.expected_rows == contract.EXPECTED_ROW_COUNT
        or policy.expected_blob_sha256 == contract.EXPECTED_BLOB_SHA256
        or tuple(sorted(environments))
        == tuple(sorted(contract.EXPECTED_ENVIRONMENTS))
    ):
        raise SourceIndexRunnerError(
            "synthetic policy cannot impersonate production dimensions or input"
        )


def _policy_value(policy: SourceIndexPolicy) -> dict[str, Any]:
    return {
        "category_environments": {
            key: list(value) for key, value in sorted(policy.category_environments.items())
        },
        "expected_blob_sha256": policy.expected_blob_sha256,
        "expected_blob_size": policy.expected_blob_size,
        "expected_difficulty_counts": dict(sorted(policy.expected_difficulty_counts.items())),
        "expected_environments": list(policy.expected_environments),
        "expected_group_count": policy.expected_group_count,
        "expected_rows": policy.expected_rows,
        "source_reference": dict(policy.source_reference),
    }


def _git(project_root: Path, *arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise SourceIndexRunnerError(f"Git command failed: git {' '.join(arguments)}")
    return result.stdout.strip()


def _execution_files(project_root: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        path = project_root / relative_path
        _assert_below_root(project_root, path, f"runner {relative_path}")
        snapshot = _read_regular_snapshot(path, f"runner {relative_path}")
        files[relative_path] = _snapshot_reference(snapshot, relative_path)
    return files


def _validate_preregistration_git(project_root: Path) -> None:
    if _git(project_root, "rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != (
        PREREGISTRATION_TREE
    ):
        raise SourceIndexRunnerError("source-index preregistration tree differs")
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
        raise SourceIndexRunnerError(
            "source-index contract differs in preregistration commit"
        )
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative_path}"],
            cwd=project_root,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            raise SourceIndexRunnerError(
                f"runner existed in preregistration commit: {relative_path}"
            )


def capture_source_index_execution(
    project_root: Path = PROJECT_ROOT, *, require_clean: bool
) -> dict[str, Any]:
    root = project_root.expanduser().absolute()
    _validate_preregistration_git(root)
    head = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    if head == PREREGISTRATION_COMMIT:
        raise SourceIndexRunnerError("runner must be committed after preregistration")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise SourceIndexRunnerError("runner commit is not a preregistration descendant")
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    if require_clean and status:
        raise SourceIndexRunnerError("source-index attempt requires clean worktree")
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
            or hashlib.sha256(result.stdout).hexdigest() != reference["file_sha256"]
        ):
            raise SourceIndexRunnerError(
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


def _validate_execution_shape(value: Any) -> Mapping[str, Any]:
    execution = _require_exact_keys(
        value,
        {
            "contract_commit",
            "contract_tree",
            "execution_commit",
            "execution_files",
            "execution_files_sha256",
            "execution_tree",
            "tracked_worktree_clean_before_attempt",
        },
        "source-index execution",
    )
    for key in ("contract_commit", "contract_tree", "execution_commit", "execution_tree"):
        if type(execution[key]) is not str or _SHA1.fullmatch(execution[key]) is None:
            raise SourceIndexRunnerError(f"source-index execution {key} differs")
    _require_sha256(execution["execution_files_sha256"], "execution files hash")
    if execution["tracked_worktree_clean_before_attempt"] is not True:
        raise SourceIndexRunnerError("source-index clean-worktree record differs")
    files = _require_exact_keys(
        execution["execution_files"],
        set(IMPLEMENTATION_RELATIVE_PATHS),
        "source-index execution files",
    )
    for relative_path, reference in files.items():
        ref = _require_exact_keys(
            reference,
            {"file_sha256", "relative_path", "size_bytes"},
            f"runner reference {relative_path}",
        )
        if (
            ref["relative_path"] != relative_path
            or type(ref["size_bytes"]) is not int
            or ref["size_bytes"] <= 0
        ):
            raise SourceIndexRunnerError(f"runner reference differs: {relative_path}")
        _require_sha256(ref["file_sha256"], f"runner {relative_path} hash")
    if contract.sha256_bytes(_canonical(files)) != execution["execution_files_sha256"]:
        raise SourceIndexRunnerError("execution file aggregate differs")
    return execution


def _validate_stored_execution(project_root: Path, value: Any) -> None:
    execution = _validate_execution_shape(value)
    if (
        execution["contract_commit"] != PREREGISTRATION_COMMIT
        or execution["contract_tree"] != PREREGISTRATION_TREE
    ):
        raise SourceIndexRunnerError("stored preregistration provenance differs")
    _validate_preregistration_git(project_root)
    execution_commit = str(execution["execution_commit"])
    if _git(project_root, "rev-parse", f"{execution_commit}^{{tree}}") != execution[
        "execution_tree"
    ]:
        raise SourceIndexRunnerError("stored execution tree differs")
    head = _git(project_root, "rev-parse", "HEAD")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", execution_commit, head],
        cwd=project_root,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0:
        raise SourceIndexRunnerError("stored execution is not current ancestry")
    current = _execution_files(project_root)
    if _canonical(current) != _canonical(execution["execution_files"]):
        raise SourceIndexRunnerError("stored runner bytes differ from current bytes")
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
            or hashlib.sha256(result.stdout).hexdigest() != reference["file_sha256"]
        ):
            raise SourceIndexRunnerError(
                f"stored runner commit bytes differ: {relative_path}"
            )


def _verify_contract_file(project_root: Path) -> dict[str, Any]:
    path = project_root / contract.CONTRACT_RELATIVE_PATH
    snapshot = _read_regular_snapshot(path, "source-index contract")
    if snapshot.file_sha256 != EXPECTED_CONTRACT_SHA256:
        raise SourceIndexRunnerError("source-index contract hash differs")
    value = _load_json(path, "source-index contract")
    try:
        contract.validate_source_index_contract(
            value,
            expected_inputs=value.get("anchors"),
            expected_implementation=value.get("implementation"),
            project_root=project_root,
        )
    except contract.OfficialTestSourceIndexContractError as error:
        raise SourceIndexRunnerError(str(error)) from error
    if _read_regular_bytes(path, "source-index contract") != contract.pretty_json_bytes(value):
        raise SourceIndexRunnerError("source-index contract formatting differs")
    return value


def _verify_current_input_anchors(
    project_root: Path, contract_value: Mapping[str, Any]
) -> dict[str, Any]:
    top = _require_exact_keys(
        contract_value.get("anchors"),
        {"anchors", "predecessor_result_commit", "predecessor_result_tree", "pyarrow_version"},
        "source-index input anchors",
    )
    if (
        top["predecessor_result_commit"] != contract.PREDECESSOR_RESULT_COMMIT
        or top["predecessor_result_tree"] != contract.PREDECESSOR_RESULT_TREE
        or top["pyarrow_version"] != "21.0.0"
        or importlib_metadata.version("pyarrow") != "21.0.0"
    ):
        raise SourceIndexRunnerError("source-index predecessor or PyArrow version differs")
    anchors = _require_exact_keys(
        top["anchors"],
        {
            "http_preflight_evidence",
            "http_preflight_report",
            "official_test_evaluation_contract",
            "root_lock",
            "root_pyproject",
            "source_diagnostic_evidence",
            "source_diagnostic_report",
            "source_v1_failure_evidence",
            "source_v1_marker",
            "verified_http_blob",
            "when2tool_parser_source",
        },
        "source-index anchored files",
    )
    for key, reference in anchors.items():
        if key == "verified_http_blob":
            continue
        ref = _require_exact_keys(
            reference,
            (
                {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"}
                if "semantic_sha256" in reference
                else {"file_sha256", "relative_path", "size_bytes"}
            ),
            f"source-index anchor {key}",
        )
        relative_path = ref["relative_path"]
        if type(relative_path) is not str:
            raise SourceIndexRunnerError(f"source-index anchor path differs: {key}")
        _assert_below_root(project_root, project_root / relative_path, f"anchor {key}")
        snapshot = _read_regular_snapshot(project_root / relative_path, f"anchor {key}")
        if (
            snapshot.file_sha256 != ref["file_sha256"]
            or snapshot.size_bytes != ref["size_bytes"]
        ):
            raise SourceIndexRunnerError(f"source-index anchor bytes differ: {key}")
        if "semantic_sha256" in ref:
            current = _load_json(project_root / relative_path, f"anchor {key}")
            if current.get("semantic_sha256") != ref["semantic_sha256"]:
                raise SourceIndexRunnerError(f"source-index anchor semantic differs: {key}")
    try:
        blob = contract._verified_blob_anchor(project_root)
    except contract.OfficialTestSourceIndexContractError as error:
        raise SourceIndexRunnerError(str(error)) from error
    if _canonical(blob) != _canonical(anchors["verified_http_blob"]):
        raise SourceIndexRunnerError("verified HTTP blob anchor differs")
    for relative_path in SOURCE_V1_SUCCESS_RELATIVE_PATHS:
        path = project_root / relative_path
        _assert_below_root(project_root, path.parent, "source v1 success parent")
        if path.exists() or path.is_symlink():
            raise SourceIndexRunnerError("source v1 success output must remain absent")
    return dict(top)


def _context_relative_paths(contract_value: Mapping[str, Any]) -> tuple[str, ...]:
    values = {contract.CONTRACT_RELATIVE_PATH}
    values.update(contract.IMPLEMENTATION_RELATIVE_PATHS)
    values.update(IMPLEMENTATION_RELATIVE_PATHS)
    anchors = contract_value["anchors"]["anchors"]
    values.update(
        reference["relative_path"]
        for key, reference in anchors.items()
        if key != "verified_http_blob"
    )
    values.add(contract.HTTP_BLOB_RELATIVE_PATH)
    return tuple(sorted(values))


def _capture_context_snapshots(
    project_root: Path, contract_value: Mapping[str, Any]
) -> dict[str, ImmutableFileSnapshot]:
    return {
        relative_path: _read_regular_snapshot(
            project_root / relative_path, f"source-index context {relative_path}"
        )
        for relative_path in _context_relative_paths(contract_value)
    }


def _snapshot_value(
    snapshots: Mapping[str, ImmutableFileSnapshot]
) -> dict[str, Any]:
    return {
        key: {
            "device": value.device,
            "file_sha256": value.file_sha256,
            "inode": value.inode,
            "mode": value.mode,
            "mtime_ns": value.mtime_ns,
            "size_bytes": value.size_bytes,
        }
        for key, value in sorted(snapshots.items())
    }


def _context_fingerprint(
    *,
    contract_file_sha256: str,
    execution: Mapping[str, Any],
    input_anchors: Mapping[str, Any],
    snapshots: Mapping[str, ImmutableFileSnapshot],
    policy: SourceIndexPolicy,
) -> str:
    return contract.sha256_bytes(
        _canonical(
            {
                "contract_file_sha256": contract_file_sha256,
                "execution": execution,
                "input_anchors": input_anchors,
                "policy": _policy_value(policy),
                "snapshots": _snapshot_value(snapshots),
            }
        )
    )


def _report_execution_if_complete(paths: SourceIndexPaths) -> Mapping[str, Any] | None:
    if paths.candidate_directory.exists() or paths.candidate_directory.is_symlink():
        return None
    if not paths.final_directory.exists() and not paths.final_directory.is_symlink():
        return None
    report = _load_json(paths.final_report, "source-index final report")
    execution = report.get("execution")
    _validate_execution_shape(execution)
    return execution


def _require_pre_marker_import_boundary() -> None:
    forbidden = tuple(
        name
        for name in sys.modules
        if name == "pyarrow"
        or name.startswith("pyarrow.")
        or name == "agent_tool_reliability.datasets.when2tool"
    )
    if forbidden:
        raise SourceIndexRunnerError(
            "PyArrow or the row parser was imported before durable marker"
        )


def verify_production_source_index_context(
    project_root: Path = PROJECT_ROOT,
) -> SourceIndexContext:
    root = project_root.expanduser().absolute()
    paths = _validate_source_index_paths(
        SourceIndexPaths.production(root), require_production=True
    )
    _require_pre_marker_import_boundary()
    contract_value = _verify_contract_file(root)
    input_anchors = _verify_current_input_anchors(root, contract_value)
    stored = _report_execution_if_complete(paths)
    if stored is None:
        execution = capture_source_index_execution(root, require_clean=True)
    else:
        execution = dict(stored)
        _validate_stored_execution(root, execution)
    policy = SourceIndexPolicy.production()
    _validate_policy(policy, require_production=True)
    snapshots = _capture_context_snapshots(root, contract_value)
    fingerprint = _context_fingerprint(
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        input_anchors=input_anchors,
        snapshots=snapshots,
        policy=policy,
    )
    context = SourceIndexContext(
        contract_value=contract_value,
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        input_anchors=input_anchors,
        snapshots=snapshots,
        fingerprint=fingerprint,
        policy=policy,
        _authorization=object(),
    )
    _AUTHORIZED_CONTEXTS[id(context)] = context
    return context


def _require_authorized_context(context: SourceIndexContext) -> None:
    if _AUTHORIZED_CONTEXTS.get(id(context)) is not context:
        raise SourceIndexRunnerError("production source-index context is unauthorized")


def assert_source_index_context_unchanged(
    context: SourceIndexContext,
    *,
    project_root: Path = PROJECT_ROOT,
    require_pre_marker_imports: bool = False,
) -> None:
    _require_authorized_context(context)
    root = project_root.expanduser().absolute()
    if require_pre_marker_imports:
        _require_pre_marker_import_boundary()
    contract_value = _verify_contract_file(root)
    if _canonical(contract_value) != _canonical(context.contract_value):
        raise SourceIndexRunnerError("source-index contract changed")
    current_inputs = _verify_current_input_anchors(root, contract_value)
    if _canonical(current_inputs) != _canonical(context.input_anchors):
        raise SourceIndexRunnerError("source-index input anchors changed")
    _validate_stored_execution(root, context.execution)
    snapshots = _capture_context_snapshots(root, contract_value)
    if snapshots != context.snapshots:
        raise SourceIndexRunnerError("source-index context files changed")
    if _context_fingerprint(
        contract_file_sha256=context.contract_file_sha256,
        execution=context.execution,
        input_anchors=current_inputs,
        snapshots=snapshots,
        policy=context.policy,
    ) != context.fingerprint:
        raise SourceIndexRunnerError("source-index context fingerprint differs")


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
    selected = frames[-64:]
    if not selected:
        selected = [traceback.FrameSummary("<runtime>", 1, "unknown")]
    return [
        {
            "function": frame.name or "unknown",
            "line": max(1, int(frame.lineno)),
            "source_path": _normalize_source_path(frame.filename, project_root),
        }
        for frame in selected
    ]


def _warning_metadata(
    *,
    operation: SourceIndexOperation,
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    project_root: Path,
) -> dict[str, Any]:
    text = str(message)
    if len(text) > 1024 or any(ord(character) < 32 and character not in "\t" for character in text):
        raise SourceIndexRunnerError("warning message is unsafe or too long")
    return {
        "category_module": category.__module__,
        "category_qualname": category.__qualname__,
        "message": text,
        "message_sha256": contract.sha256_bytes(text.encode("utf-8")),
        "operation": operation.value,
        "source_line": max(1, int(lineno)),
        "source_path": _normalize_source_path(filename, project_root),
        "traceback_frames": _sanitized_stack(
            traceback.extract_stack()[:-1], project_root
        ),
    }


def _exception_metadata(
    *, operation: SourceIndexOperation, error: Exception
) -> dict[str, Any]:
    category = type(error)
    return {
        "category_module": category.__module__,
        "category_qualname": category.__qualname__,
        "message_sha256": contract.sha256_bytes(str(error).encode("utf-8")),
        "operation": operation.value,
    }


def _execute_operation(
    operation: SourceIndexOperation,
    callback: Callable[[], Any],
    *,
    project_root: Path,
    observer: Callable[[SourceIndexOperation], None] | None,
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
                _warning_metadata(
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


def _category_for_environment(
    environment: str, policy: SourceIndexPolicy
) -> str:
    found = [
        category
        for category, environments in policy.category_environments.items()
        if environment in environments
    ]
    if len(found) != 1:
        raise SourceIndexRunnerError(
            f"unknown or multiply assigned environment: {environment}"
        )
    return found[0]


def _validate_blob_for_policy(
    *, paths: SourceIndexPaths, policy: SourceIndexPolicy, require_production: bool
) -> dict[str, Any]:
    if require_production:
        try:
            observed = contract._verified_blob_anchor(paths.project_root)
        except contract.OfficialTestSourceIndexContractError as error:
            raise SourceIndexRunnerError(str(error)) from error
        if (
            observed["file_sha256"] != policy.expected_blob_sha256
            or observed["size_bytes"] != policy.expected_blob_size
        ):
            raise SourceIndexRunnerError("production verified blob differs")
        return dict(policy.source_reference)
    snapshot = _read_regular_snapshot(paths.source_blob, "synthetic Parquet fixture")
    if (
        snapshot.file_sha256 != policy.expected_blob_sha256
        or snapshot.size_bytes != policy.expected_blob_size
    ):
        raise SourceIndexRunnerError("synthetic Parquet fixture differs")
    return dict(policy.source_reference)


def _validate_table_schema_and_nulls(table: Any) -> None:
    from agent_tool_reliability.datasets.when2tool import validate_arrow_schema

    validate_arrow_schema(table.schema)
    if type(table.num_columns) is not int or table.num_columns != len(
        contract.EXPECTED_ARROW_SCHEMA
    ):
        raise SourceIndexRunnerError("Parquet column count differs")
    null_counts = {
        name: table.column(name).null_count
        for name, _type_name in contract.EXPECTED_ARROW_SCHEMA
    }
    if any(type(value) is not int or value != 0 for value in null_counts.values()):
        raise SourceIndexRunnerError("Parquet null count differs")


def _decode_table_rows(table: Any) -> tuple[Any, ...]:
    from agent_tool_reliability.datasets.when2tool import decode_row

    raw_rows = table.to_pylist()
    if type(raw_rows) is not list:
        raise SourceIndexRunnerError("Arrow row conversion differs")
    return tuple(
        decode_row(raw, row_index=index) for index, raw in enumerate(raw_rows)
    )


def _validate_tasks_for_policy(
    tasks: Sequence[Any], policy: SourceIndexPolicy
) -> dict[str, Any]:
    from agent_tool_reliability.datasets.when2tool import validate_source_tasks

    validate_source_tasks(tasks, expected_rows=policy.expected_rows)
    environments = tuple(sorted({task.env_name for task in tasks}))
    if environments != tuple(sorted(policy.expected_environments)):
        raise SourceIndexRunnerError("source environment inventory differs")
    difficulty_counts = Counter(task.difficulty for task in tasks)
    if dict(sorted(difficulty_counts.items())) != dict(
        sorted(policy.expected_difficulty_counts.items())
    ):
        raise SourceIndexRunnerError("source difficulty counts differ")
    groups = {
        (
            _category_for_environment(task.env_name, policy),
            task.env_name,
            task.difficulty,
        )
        for task in tasks
    }
    expected_groups = {
        (
            _category_for_environment(environment, policy),
            environment,
            difficulty,
        )
        for environment in policy.expected_environments
        for difficulty in policy.expected_difficulty_counts
    }
    if groups != expected_groups or len(groups) != policy.expected_group_count:
        raise SourceIndexRunnerError("source group inventory differs")
    return {
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "environment_count": len(environments),
        "group_count": len(groups),
        "row_count": len(tasks),
    }


def _group_key(category: str, environment: str, difficulty: str) -> str:
    return f"{category}/{environment}/{difficulty}"


def _build_source_index_value(
    *, tasks: Sequence[Any], policy: SourceIndexPolicy
) -> dict[str, Any]:
    from agent_tool_reliability.datasets.when2tool import task_sha256

    _validate_tasks_for_policy(tasks, policy)
    rows = [
        {
            "category": _category_for_environment(task.env_name, policy),
            "source_position": position,
            "source_semantic_sha256": task_sha256(task),
            "task": task.to_json_value(),
        }
        for position, task in enumerate(tasks)
    ]
    difficulty_counts = Counter(task.difficulty for task in tasks)
    environment_counts = Counter(task.env_name for task in tasks)
    group_counts = Counter(
        _group_key(
            _category_for_environment(task.env_name, policy),
            task.env_name,
            task.difficulty,
        )
        for task in tasks
    )
    group_inventory = [
        {"group": key, "row_count": value}
        for key, value in sorted(group_counts.items())
    ]
    return _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "index_version": 2,
            "rows": rows,
            "scope": INDEX_SCOPE,
            "source": dict(policy.source_reference),
            "summary": {
                "difficulty_counts": dict(sorted(difficulty_counts.items())),
                "environment_counts": dict(sorted(environment_counts.items())),
                "group_counts": dict(sorted(group_counts.items())),
                "group_inventory_sha256": contract.sha256_bytes(
                    _canonical(group_inventory)
                ),
                "source_row_order_sha256": contract.sha256_bytes(
                    _canonical([task.to_json_value() for task in tasks])
                ),
                "task_id_order_sha256": contract.sha256_bytes(
                    _canonical([task.id for task in tasks])
                ),
            },
        }
    )


def _task_from_index_value(value: Any) -> Any:
    from agent_tool_reliability.datasets.when2tool import When2ToolTask

    expected = {
        "answer",
        "difficulty",
        "env_name",
        "id",
        "instruction",
        "multi_step",
        "parameters",
        "steps",
        "tags",
        "tools",
    }
    task = _require_exact_keys(value, expected, "indexed task")
    if (
        type(task["id"]) is not int
        or type(task["multi_step"]) is not bool
        or task["multi_step"] is not False
        or task["difficulty"] not in {"easy", "hard", "medium"}
        or type(task["instruction"]) is not str
        or not task["instruction"]
        or type(task["answer"]) is not str
        or not task["answer"]
        or type(task["env_name"]) is not str
        or type(task["tools"]) is not list
        or not all(type(item) is str for item in task["tools"])
        or type(task["parameters"]) is not dict
        or type(task["steps"]) is not list
        or type(task["tags"]) is not list
        or not all(type(item) is str for item in task["tags"])
    ):
        raise SourceIndexRunnerError("indexed task values differ")
    return When2ToolTask(
        id=task["id"],
        difficulty=task["difficulty"],
        multi_step=task["multi_step"],
        instruction=task["instruction"],
        env_name=task["env_name"],
        tools=tuple(task["tools"]),
        parameters=dict(task["parameters"]),
        answer=task["answer"],
        steps=tuple(task["steps"]),
        tags=tuple(task["tags"]),
    )


def validate_source_index_value(
    value: Any, *, policy: SourceIndexPolicy
) -> tuple[Any, ...]:
    top = _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "index_version",
            "rows",
            "scope",
            "semantic_sha256",
            "source",
            "summary",
        },
        "source index",
    )
    _assert_json_types(top, "source index")
    if (
        top["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or type(top["index_version"]) is not int
        or top["index_version"] != 2
        or top["scope"] != INDEX_SCOPE
        or top["semantic_sha256"] != _semantic(top)
        or _canonical(top["source"]) != _canonical(dict(policy.source_reference))
    ):
        raise SourceIndexRunnerError("source index envelope differs")
    rows = top["rows"]
    if type(rows) is not list or len(rows) != policy.expected_rows:
        raise SourceIndexRunnerError("source index row count differs")
    tasks: list[Any] = []
    from agent_tool_reliability.datasets.when2tool import task_sha256

    for position, row_value in enumerate(rows):
        row = _require_exact_keys(
            row_value,
            {"category", "source_position", "source_semantic_sha256", "task"},
            "indexed row",
        )
        task = _task_from_index_value(row["task"])
        if (
            type(row["source_position"]) is not int
            or row["source_position"] != position
            or row["category"] != _category_for_environment(task.env_name, policy)
            or row["source_semantic_sha256"] != task_sha256(task)
        ):
            raise SourceIndexRunnerError("indexed row binding differs")
        tasks.append(task)
    expected = _build_source_index_value(tasks=tasks, policy=policy)
    if _canonical(top) != _canonical(expected):
        raise SourceIndexRunnerError("source index semantic content differs")
    return tuple(tasks)


def _passed_outcome(index: Mapping[str, Any], policy: SourceIndexPolicy) -> dict[str, Any]:
    summary = index["summary"]
    return {
        "checks": {
            "blob_identity_exact": True,
            "difficulty_counts_exact": True,
            "environment_inventory_exact": True,
            "group_inventory_exact": True,
            "ids_unique_exact_int": True,
            "index_strictly_verified": True,
            "multi_step_all_false": True,
            "null_count_zero": True,
            "row_count_exact": True,
            "schema_exact": True,
            "strict_json_decode_all_rows": True,
        },
        "completed_operations": list(contract.FIXED_OPERATION_ORDER),
        "counts": {
            "difficulty_counts": dict(policy.expected_difficulty_counts),
            "environment_count": len(policy.expected_environments),
            "environment_counts": dict(summary["environment_counts"]),
            "group_count": policy.expected_group_count,
            "group_counts": dict(summary["group_counts"]),
            "null_count": 0,
            "row_count": policy.expected_rows,
        },
        "digests": {
            "group_inventory_sha256": summary["group_inventory_sha256"],
            "source_row_order_sha256": summary["source_row_order_sha256"],
            "task_id_order_sha256": summary["task_id_order_sha256"],
        },
        "kind": "source-index-passed",
        "warning_count": 0,
    }


def _run_source_index_operations(
    *,
    paths: SourceIndexPaths,
    policy: SourceIndexPolicy,
    require_production: bool,
    before_first_operation: Callable[[], None],
    table_reader: Callable[[Path], Any] | None = None,
    observer: Callable[[SourceIndexOperation], None] | None = None,
) -> SourceIndexExecution:
    completed: list[str] = []
    table: Any = None
    tasks: tuple[Any, ...] | None = None
    index: dict[str, Any] | None = None
    row_access_performed = False
    before_first_operation()

    def verify_blob() -> dict[str, Any]:
        return _validate_blob_for_policy(
            paths=paths, policy=policy, require_production=require_production
        )

    def read_and_validate_table() -> Any:
        nonlocal row_access_performed
        row_access_performed = True
        if table_reader is None:
            import pyarrow.parquet as parquet

            current = parquet.read_table(paths.source_snapshot)
        else:
            current = table_reader(paths.source_snapshot)
        _validate_table_schema_and_nulls(current)
        return current

    def decode_rows() -> tuple[Any, ...]:
        if table is None:
            raise SourceIndexRunnerError("Parquet table is absent")
        return _decode_table_rows(table)

    def validate_invariants() -> dict[str, Any]:
        if tasks is None:
            raise SourceIndexRunnerError("decoded tasks are absent")
        return _validate_tasks_for_policy(tasks, policy)

    def build_index() -> dict[str, Any]:
        if tasks is None:
            raise SourceIndexRunnerError("decoded tasks are absent")
        current = _build_source_index_value(tasks=tasks, policy=policy)
        validate_source_index_value(current, policy=policy)
        return current

    operations: tuple[tuple[SourceIndexOperation, Callable[[], Any]], ...] = (
        (SourceIndexOperation.VERIFIED_BLOB_VALIDATION, verify_blob),
        (SourceIndexOperation.PARQUET_SCHEMA_AND_NULL_VALIDATION, read_and_validate_table),
        (SourceIndexOperation.FULL_ROW_DECODE, decode_rows),
        (SourceIndexOperation.DATASET_INVARIANT_VALIDATION, validate_invariants),
        (SourceIndexOperation.SOURCE_INDEX_BUILD, build_index),
    )
    for operation, callback in operations:
        try:
            result = _execute_operation(
                operation,
                callback,
                project_root=paths.project_root,
                observer=observer,
            )
        except _CapturedWarning as captured:
            return SourceIndexExecution(
                outcome={
                    "completed_operations": list(completed),
                    "kind": "warning-captured",
                    "warning": captured.metadata,
                    "warning_count": 1,
                },
                index=None,
                operations_attempted=tuple(
                    [*completed, operation.value]
                ),
                row_access_performed=row_access_performed,
            )
        except Exception as error:
            return SourceIndexExecution(
                outcome={
                    "checks": {"operation_completed": False},
                    "completed_operations": list(completed),
                    "error": _exception_metadata(operation=operation, error=error),
                    "kind": "operation-failed-without-warning",
                    "warning_count": 0,
                },
                index=None,
                operations_attempted=tuple([*completed, operation.value]),
                row_access_performed=row_access_performed,
            )
        completed.append(operation.value)
        if operation is SourceIndexOperation.PARQUET_SCHEMA_AND_NULL_VALIDATION:
            table = result
        elif operation is SourceIndexOperation.FULL_ROW_DECODE:
            tasks = result
        elif operation is SourceIndexOperation.SOURCE_INDEX_BUILD:
            index = result
    if index is None:
        raise SourceIndexRunnerError("source-index operations completed without index")
    return SourceIndexExecution(
        outcome=_passed_outcome(index, policy),
        index=index,
        operations_attempted=tuple(completed),
        row_access_performed=row_access_performed,
    )


def _fixed_boundaries() -> dict[str, Any]:
    return {
        "automatic_retry_after_marker": False,
        "fit_prediction_or_metric_performed": False,
        "network_performed": False,
        "official_test_performance_observed": False,
        "qwen_model_or_tokenizer_used": False,
        "same_version_manual_retry_allowed": False,
        "warnings_filtered_ignored_or_suppressed": False,
    }


def _contract_reference(contract_file_sha256: str) -> dict[str, Any]:
    return {
        "file_sha256": contract_file_sha256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
    }


def _input_reference(
    *, input_anchors: Mapping[str, Any], policy: SourceIndexPolicy
) -> dict[str, Any]:
    return {
        "input_anchors_sha256": contract.sha256_bytes(_canonical(input_anchors)),
        "verified_blob": dict(policy.source_reference),
    }


def _marker_value(
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "boundaries": _fixed_boundaries(),
            "contract": _contract_reference(contract_file_sha256),
            "execution": dict(execution),
            "input": _input_reference(input_anchors=input_anchors, policy=policy),
            "operation_order": list(contract.FIXED_OPERATION_ORDER),
            "status": ATTEMPT_STATUS,
        }
    )


def validate_source_index_marker(
    value: Any,
    *,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
) -> None:
    if type(value) is not dict:
        raise SourceIndexRunnerError("source-index marker must be an object")
    expected = _marker_value(
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    if _canonical(value) != _canonical(expected):
        raise SourceIndexRunnerError("source-index marker differs")


def _relative_path(paths: SourceIndexPaths, path: Path) -> str:
    try:
        return path.absolute().relative_to(paths.project_root.absolute()).as_posix()
    except ValueError:
        raise SourceIndexRunnerError("source-index artifact escapes root") from None


def _marker_reference(
    paths: SourceIndexPaths, marker: Mapping[str, Any]
) -> dict[str, Any]:
    snapshot = _read_regular_snapshot(paths.attempt_marker, "source-index marker")
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": _relative_path(paths, paths.attempt_marker),
        "semantic_sha256": marker["semantic_sha256"],
        "size_bytes": snapshot.size_bytes,
        "status": ATTEMPT_STATUS,
    }


def _write_exclusive(path: Path, payload: bytes, mode: int = 0o600) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, mode)
    except FileExistsError:
        raise SourceIndexRunnerError(f"competing artifact appeared: {path.name}") from None
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(path.parent)


def _begin_attempt(
    *,
    paths: SourceIndexPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
    require_production: bool,
    capability: object,
) -> dict[str, Any]:
    expected_capability = (
        _PRODUCTION_ATTEMPT_CAPABILITY
        if require_production
        else _SYNTHETIC_ATTEMPT_CAPABILITY
    )
    if capability is not expected_capability:
        raise SourceIndexRunnerError("source-index attempt is unauthorized")
    _validate_source_index_paths(paths, require_production=require_production)
    _validate_policy(policy, require_production=require_production)
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.bundle_parent, "bundle parent")
    if any(
        item.exists() or item.is_symlink()
        for item in (
            paths.candidate_directory,
            paths.final_directory,
            paths.tracked_evidence,
        )
    ):
        raise SourceIndexRunnerError("source-index state is not absent")
    try:
        paths.candidate_directory.mkdir(mode=0o700)
    except FileExistsError:
        raise SourceIndexRunnerError("competing source-index candidate appeared") from None
    _fsync_directory(paths.bundle_parent)
    marker = _marker_value(
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    _write_exclusive(paths.attempt_marker, _json_bytes(marker))
    validate_source_index_marker(
        _load_json(paths.attempt_marker, "source-index marker"),
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    return marker


def _validate_warning(value: Any) -> None:
    warning = _require_exact_keys(
        value,
        {
            "category_module",
            "category_qualname",
            "message",
            "message_sha256",
            "operation",
            "source_line",
            "source_path",
            "traceback_frames",
        },
        "source-index warning",
    )
    if (
        type(warning["category_module"]) is not str
        or not warning["category_module"]
        or type(warning["category_qualname"]) is not str
        or not warning["category_qualname"]
        or type(warning["message"]) is not str
        or len(warning["message"]) > 1024
        or warning["operation"] not in contract.FIXED_OPERATION_ORDER
        or type(warning["source_line"]) is not int
        or warning["source_line"] <= 0
        or type(warning["source_path"]) is not str
        or not warning["source_path"]
        or Path(warning["source_path"]).is_absolute()
    ):
        raise SourceIndexRunnerError("source-index warning values differ")
    if contract.sha256_bytes(warning["message"].encode("utf-8")) != warning[
        "message_sha256"
    ]:
        raise SourceIndexRunnerError("source-index warning message hash differs")
    frames = warning["traceback_frames"]
    if type(frames) is not list or not 1 <= len(frames) <= 64:
        raise SourceIndexRunnerError("source-index warning trace differs")
    for frame in frames:
        current = _require_exact_keys(
            frame, {"function", "line", "source_path"}, "warning frame"
        )
        if (
            type(current["function"]) is not str
            or not current["function"]
            or type(current["line"]) is not int
            or current["line"] <= 0
            or type(current["source_path"]) is not str
            or not current["source_path"]
            or Path(current["source_path"]).is_absolute()
        ):
            raise SourceIndexRunnerError("warning frame values differ")


def _validate_outcome(value: Any, *, policy: SourceIndexPolicy) -> None:
    if type(value) is not dict:
        raise SourceIndexRunnerError("source-index outcome must be an object")
    kind = value.get("kind")
    expected_fields = contract._result_schema_policy()["outcome_fields_exact"].get(kind)
    if expected_fields is None or set(value) != set(expected_fields):
        raise SourceIndexRunnerError("source-index outcome schema differs")
    completed = value["completed_operations"]
    if type(completed) is not list or not all(type(item) is str for item in completed):
        raise SourceIndexRunnerError("completed operation list differs")
    if completed != list(contract.FIXED_OPERATION_ORDER[: len(completed)]):
        raise SourceIndexRunnerError("completed operation prefix differs")
    if kind == "source-index-passed":
        if completed != list(contract.FIXED_OPERATION_ORDER):
            raise SourceIndexRunnerError("passed outcome is incomplete")
        checks = _require_exact_keys(
            value["checks"],
            set(contract._result_schema_policy()["passed_checks_exact"]),
            "source-index passed checks",
        )
        if any(item is not True for item in checks.values()):
            raise SourceIndexRunnerError("source-index passed checks differ")
        counts = _require_exact_keys(
            value["counts"],
            {
                "difficulty_counts",
                "environment_count",
                "environment_counts",
                "group_count",
                "group_counts",
                "null_count",
                "row_count",
            },
            "source-index counts",
        )
        fixed_counts = {
            "difficulty_counts": dict(policy.expected_difficulty_counts),
            "environment_count": len(policy.expected_environments),
            "group_count": policy.expected_group_count,
            "null_count": 0,
            "row_count": policy.expected_rows,
        }
        if any(counts[key] != expected for key, expected in fixed_counts.items()):
            raise SourceIndexRunnerError("source-index passed counts differ")
        environment_counts = counts["environment_counts"]
        if (
            type(environment_counts) is not dict
            or set(environment_counts) != set(policy.expected_environments)
            or any(
                type(item) is not int or item <= 0
                for item in environment_counts.values()
            )
            or sum(environment_counts.values()) != policy.expected_rows
        ):
            raise SourceIndexRunnerError("source-index environment counts differ")
        expected_group_keys = {
            _group_key(
                _category_for_environment(environment, policy),
                environment,
                difficulty,
            )
            for environment in policy.expected_environments
            for difficulty in policy.expected_difficulty_counts
        }
        group_counts = counts["group_counts"]
        if (
            type(group_counts) is not dict
            or set(group_counts) != expected_group_keys
            or any(
                type(item) is not int or item <= 0 for item in group_counts.values()
            )
            or sum(group_counts.values()) != policy.expected_rows
        ):
            raise SourceIndexRunnerError("source-index group counts differ")
        observed_by_environment: Counter[str] = Counter()
        observed_by_difficulty: Counter[str] = Counter()
        for group, row_count in group_counts.items():
            _category, environment, difficulty = group.split("/", 2)
            observed_by_environment[environment] += row_count
            observed_by_difficulty[difficulty] += row_count
        if (
            dict(observed_by_environment) != environment_counts
            or dict(observed_by_difficulty)
            != dict(policy.expected_difficulty_counts)
        ):
            raise SourceIndexRunnerError("source-index aggregate count algebra differs")
        digests = _require_exact_keys(
            value["digests"],
            {"group_inventory_sha256", "source_row_order_sha256", "task_id_order_sha256"},
            "source-index digests",
        )
        for key, digest in digests.items():
            _require_sha256(digest, f"source-index {key}")
        if type(value["warning_count"]) is not int or value["warning_count"] != 0:
            raise SourceIndexRunnerError("passed warning count differs")
    elif kind == "warning-captured":
        if type(value["warning_count"]) is not int or value["warning_count"] != 1:
            raise SourceIndexRunnerError("captured warning count differs")
        _validate_warning(value["warning"])
        expected_operation = contract.FIXED_OPERATION_ORDER[len(completed)]
        if value["warning"]["operation"] != expected_operation:
            raise SourceIndexRunnerError("warning operation differs from prefix")
    else:
        if type(value["warning_count"]) is not int or value["warning_count"] != 0:
            raise SourceIndexRunnerError("failed warning count differs")
        checks = _require_exact_keys(
            value["checks"], {"operation_completed"}, "failure checks"
        )
        if checks["operation_completed"] is not False:
            raise SourceIndexRunnerError("failure check differs")
        error = _require_exact_keys(
            value["error"],
            {"category_module", "category_qualname", "message_sha256", "operation"},
            "source-index error",
        )
        if (
            type(error["category_module"]) is not str
            or not error["category_module"]
            or type(error["category_qualname"]) is not str
            or not error["category_qualname"]
        ):
            raise SourceIndexRunnerError("source-index error category differs")
        _require_sha256(error["message_sha256"], "source-index error message hash")
        expected_operation = contract.FIXED_OPERATION_ORDER[len(completed)]
        if error["operation"] != expected_operation:
            raise SourceIndexRunnerError("failure operation differs from prefix")


def _walk_raw_free(value: Any, path: tuple[str, ...] = ()) -> None:
    if type(value) is dict:
        for key, child in value.items():
            normalized = key.lower().replace("-", "_")
            if normalized in _RAW_TRACKED_KEYS:
                raise SourceIndexRunnerError(
                    f"raw key is forbidden in tracked evidence: {'.'.join((*path, key))}"
                )
            _walk_raw_free(child, (*path, key))
    elif type(value) is list:
        if len(value) >= 100:
            raise SourceIndexRunnerError("tracked evidence contains a large array")
        for index, child in enumerate(value):
            _walk_raw_free(child, (*path, str(index)))


def build_source_index_report(
    *,
    paths: SourceIndexPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
    marker_reference: Mapping[str, Any],
    outcome: Mapping[str, Any],
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": _fixed_boundaries(),
            "contract": _contract_reference(contract_file_sha256),
            "execution": dict(execution),
            "input": _input_reference(input_anchors=input_anchors, policy=policy),
            "marker": dict(marker_reference),
            "outcome": dict(outcome),
            "relative_path": _relative_path(paths, paths.final_report),
            "scope": REPORT_SCOPE,
            "status": "complete",
        }
    )
    validate_source_index_report(
        value,
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    return value


def validate_source_index_report(
    value: Any,
    *,
    paths: SourceIndexPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
) -> None:
    report = _require_exact_keys(
        value,
        set(contract._result_schema_policy()["report_top_level_fields_exact"]),
        "source-index report",
    )
    _assert_json_types(report, "source-index report")
    if (
        report["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or report["scope"] != REPORT_SCOPE
        or report["status"] != "complete"
        or report["relative_path"] != _relative_path(paths, paths.final_report)
        or report["semantic_sha256"] != _semantic(report)
        or _canonical(report["boundaries"]) != _canonical(_fixed_boundaries())
        or _canonical(report["contract"]) != _canonical(
            _contract_reference(contract_file_sha256)
        )
        or _canonical(report["execution"]) != _canonical(expected_execution)
        or _canonical(report["input"]) != _canonical(
            _input_reference(input_anchors=input_anchors, policy=policy)
        )
    ):
        raise SourceIndexRunnerError("source-index report envelope differs")
    _validate_execution_shape(report["execution"])
    marker = _require_exact_keys(
        report["marker"],
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes", "status"},
        "source-index marker reference",
    )
    _require_sha256(marker["file_sha256"], "marker file hash")
    _require_sha256(marker["semantic_sha256"], "marker semantic hash")
    if (
        marker["relative_path"] != _relative_path(paths, paths.attempt_marker)
        or type(marker["size_bytes"]) is not int
        or marker["size_bytes"] <= 0
        or marker["status"] != ATTEMPT_STATUS
    ):
        raise SourceIndexRunnerError("source-index marker reference differs")
    _validate_outcome(report["outcome"], policy=policy)


def _report_summary(path: Path, report: Mapping[str, Any]) -> SourceIndexReportSummary:
    snapshot = _read_regular_snapshot(path, "source-index report")
    return SourceIndexReportSummary(
        file_sha256=snapshot.file_sha256,
        semantic_sha256=str(report["semantic_sha256"]),
        size_bytes=snapshot.size_bytes,
        outcome_kind=str(report["outcome"]["kind"]),
    )


def verify_source_index_report(
    *,
    path: Path,
    paths: SourceIndexPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
) -> SourceIndexReportSummary:
    report = _load_json(path, "source-index report")
    validate_source_index_report(
        report,
        paths=paths,
        expected_execution=expected_execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    if _read_regular_bytes(path, "source-index report") != _json_bytes(report):
        raise SourceIndexRunnerError("source-index report formatting differs")
    return _report_summary(path, report)


def _terminal_report_reference(
    *, paths: SourceIndexPaths, report: Mapping[str, Any]
) -> dict[str, Any]:
    snapshot = _read_regular_snapshot(paths.final_report, "source-index final report")
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": _relative_path(paths, paths.final_report),
        "semantic_sha256": report["semantic_sha256"],
        "size_bytes": snapshot.size_bytes,
    }


def _index_semantic_from_canonical_bytes(path: Path) -> str:
    """Read only the fixed top-level digest, without decoding local raw rows."""

    try:
        payload = _read_regular_bytes(path, "source-index local index")
    except SourceIndexRunnerError:
        raise
    matches = _TOP_LEVEL_SEMANTIC.findall(payload)
    if len(matches) != 1:
        raise SourceIndexRunnerError("source-index top-level semantic field differs")
    return matches[0].decode("ascii")


def build_source_index_evidence(
    *,
    paths: SourceIndexPaths,
    report: Mapping[str, Any],
    policy: SourceIndexPolicy,
) -> dict[str, Any]:
    outcome_kind = report["outcome"]["kind"]
    value: dict[str, Any] = {
        "artifact_namespace": report["artifact_namespace"],
        "boundaries": report["boundaries"],
        "contract": report["contract"],
        "execution": report["execution"],
        "input": report["input"],
        "outcome": report["outcome"],
        "scope": EVIDENCE_SCOPE,
        "status": "recorded",
        "terminal_report": _terminal_report_reference(paths=paths, report=report),
    }
    if outcome_kind == "source-index-passed":
        index_snapshot = _read_regular_snapshot(
            paths.final_index, "source-index final index"
        )
        value["index_reference"] = {
            "file_sha256": index_snapshot.file_sha256,
            "relative_path": _relative_path(paths, paths.final_index),
            "semantic_sha256": _index_semantic_from_canonical_bytes(
                paths.final_index
            ),
            "size_bytes": index_snapshot.size_bytes,
        }
    evidence = _with_semantic(value)
    validate_source_index_evidence(
        evidence,
        paths=paths,
        expected_execution=report["execution"],
        contract_file_sha256=report["contract"]["file_sha256"],
        input_reference=report["input"],
        policy=policy,
        expected_report=report,
    )
    return evidence


def _validate_file_reference(
    value: Any,
    *,
    label: str,
    expected_relative_path: str,
    expected_snapshot: ImmutableFileSnapshot,
    expected_semantic_sha256: str,
) -> None:
    reference = _require_exact_keys(
        value,
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"},
        label,
    )
    if (
        reference["relative_path"] != expected_relative_path
        or reference["file_sha256"] != expected_snapshot.file_sha256
        or type(reference["size_bytes"]) is not int
        or reference["size_bytes"] != expected_snapshot.size_bytes
        or reference["semantic_sha256"] != expected_semantic_sha256
    ):
        raise SourceIndexRunnerError(f"{label} differs")
    _require_sha256(reference["file_sha256"], f"{label} file hash")
    _require_sha256(reference["semantic_sha256"], f"{label} semantic hash")


def validate_source_index_evidence(
    value: Any,
    *,
    paths: SourceIndexPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_reference: Mapping[str, Any],
    policy: SourceIndexPolicy | None,
    expected_report: Mapping[str, Any],
) -> None:
    if type(value) is not dict:
        raise SourceIndexRunnerError("source-index evidence must be an object")
    kind = value.get("outcome", {}).get("kind") if type(value.get("outcome")) is dict else None
    fields = contract._result_schema_policy()[
        "evidence_top_level_fields_by_outcome"
    ].get(kind)
    if fields is None or set(value) != set(fields):
        raise SourceIndexRunnerError("source-index evidence schema differs")
    _assert_json_types(value, "source-index evidence")
    if (
        value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != EVIDENCE_SCOPE
        or value["status"] != "recorded"
        or value["semantic_sha256"] != _semantic(value)
        or _canonical(value["boundaries"]) != _canonical(_fixed_boundaries())
        or _canonical(value["contract"])
        != _canonical(_contract_reference(contract_file_sha256))
        or _canonical(value["execution"]) != _canonical(expected_execution)
        or _canonical(value["input"]) != _canonical(input_reference)
        or _canonical(value["outcome"]) != _canonical(expected_report["outcome"])
    ):
        raise SourceIndexRunnerError("source-index evidence envelope differs")
    _validate_execution_shape(value["execution"])
    if policy is not None:
        _validate_outcome(value["outcome"], policy=policy)
    report_snapshot = _read_regular_snapshot(
        paths.final_report, "source-index final report"
    )
    _validate_file_reference(
        value["terminal_report"],
        label="source-index terminal report reference",
        expected_relative_path=_relative_path(paths, paths.final_report),
        expected_snapshot=report_snapshot,
        expected_semantic_sha256=str(expected_report["semantic_sha256"]),
    )
    if kind == "source-index-passed":
        index_snapshot = _read_regular_snapshot(
            paths.final_index, "source-index final index"
        )
        _validate_file_reference(
            value["index_reference"],
            label="source-index local index reference",
            expected_relative_path=_relative_path(paths, paths.final_index),
            expected_snapshot=index_snapshot,
            expected_semantic_sha256=_index_semantic_from_canonical_bytes(
                paths.final_index
            ),
        )
    _walk_raw_free(value)


def verify_source_index_evidence(
    *,
    paths: SourceIndexPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
) -> SourceIndexEvidenceSummary:
    report_summary = verify_source_index_report(
        path=paths.final_report,
        paths=paths,
        expected_execution=expected_execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    report = _load_json(paths.final_report, "source-index final report")
    evidence = _load_json(paths.tracked_evidence, "source-index evidence")
    input_reference = _input_reference(input_anchors=input_anchors, policy=policy)
    validate_source_index_evidence(
        evidence,
        paths=paths,
        expected_execution=expected_execution,
        contract_file_sha256=contract_file_sha256,
        input_reference=input_reference,
        policy=policy,
        expected_report=report,
    )
    expected = build_source_index_evidence(
        paths=paths, report=report, policy=policy
    )
    if _canonical(evidence) != _canonical(expected):
        raise SourceIndexRunnerError("source-index evidence linkage differs")
    if _read_regular_bytes(
        paths.tracked_evidence, "source-index evidence"
    ) != _json_bytes(evidence):
        raise SourceIndexRunnerError("source-index evidence formatting differs")
    snapshot = _read_regular_snapshot(paths.tracked_evidence, "source-index evidence")
    index_hash = None
    if report_summary.outcome_kind == "source-index-passed":
        index_hash = str(evidence["index_reference"]["file_sha256"])
    return SourceIndexEvidenceSummary(
        file_sha256=snapshot.file_sha256,
        semantic_sha256=str(evidence["semantic_sha256"]),
        size_bytes=snapshot.size_bytes,
        report=report_summary,
        index_file_sha256=index_hash,
    )


def _evidence_orphans(paths: SourceIndexPaths) -> tuple[Path, ...]:
    parent = paths.tracked_evidence.parent
    if not parent.exists():
        return ()
    return tuple(
        sorted(parent.glob(f".{paths.tracked_evidence.name}.*.candidate"))
    )


def _expected_final_inventory(kind: str) -> set[str]:
    if kind == "source-index-passed":
        return {INDEX_FILE_NAME, REPORT_FILE_NAME}
    if kind in {"warning-captured", "operation-failed-without-warning"}:
        return {REPORT_FILE_NAME}
    raise SourceIndexRunnerError("source-index final outcome differs")


def inspect_source_index_state(
    *,
    paths: SourceIndexPaths,
    expected_execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
    require_production: bool,
) -> SourceIndexResumeDecision:
    _validate_source_index_paths(paths, require_production=require_production)
    _validate_policy(policy, require_production=require_production)
    if _evidence_orphans(paths):
        raise SourceIndexRunnerError("source-index evidence orphan requires inspection")
    candidate_present = (
        paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    )
    final_present = paths.final_directory.exists() or paths.final_directory.is_symlink()
    evidence_present = (
        paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    )
    if candidate_present:
        raise SourceIndexRunnerError(
            "source-index candidate is terminal and requires inspection"
        )
    if final_present:
        if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
            raise SourceIndexRunnerError("source-index final is not a directory")
        report = _load_json(paths.final_report, "source-index final report")
        kind = report.get("outcome", {}).get("kind") if type(report.get("outcome")) is dict else None
        if {item.name for item in paths.final_directory.iterdir()} != _expected_final_inventory(
            str(kind)
        ):
            raise SourceIndexRunnerError("source-index final inventory differs")
        verify_source_index_report(
            path=paths.final_report,
            paths=paths,
            expected_execution=expected_execution,
            contract_file_sha256=contract_file_sha256,
            input_anchors=input_anchors,
            policy=policy,
        )
        if evidence_present:
            verify_source_index_evidence(
                paths=paths,
                expected_execution=expected_execution,
                contract_file_sha256=contract_file_sha256,
                input_anchors=input_anchors,
                policy=policy,
            )
            return SourceIndexResumeDecision(
                "skip", "terminal source-index artifacts and evidence are exact"
            )
        return SourceIndexResumeDecision(
            "finalize_evidence",
            "terminal source-index artifacts are exact and evidence is absent",
        )
    if evidence_present:
        raise SourceIndexRunnerError("source-index evidence exists without final report")
    return SourceIndexResumeDecision("start", "source-index state is absent")


def _write_candidate_index(
    *, paths: SourceIndexPaths, index: Mapping[str, Any]
) -> ImmutableFileSnapshot:
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        ATTEMPT_FILE_NAME
    }:
        raise SourceIndexRunnerError("candidate inventory differs before index write")
    payload = _json_bytes(index)
    _write_exclusive(paths.candidate_index, payload)
    if _read_regular_bytes(
        paths.candidate_index, "source-index candidate index"
    ) != payload:
        raise SourceIndexRunnerError("source-index candidate index bytes differ")
    return _read_regular_snapshot(paths.candidate_index, "source-index candidate index")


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
            raise SourceIndexRunnerError("competing source-index final appeared")
        raise SourceIndexRunnerError(
            f"exclusive source-index directory rename failed: errno={number}"
        )
    if destination.exists() or destination.is_symlink():  # pragma: no cover
        raise SourceIndexRunnerError("competing source-index final appeared")
    os.rename(source, destination)  # pragma: no cover


def _publish_candidate(
    *,
    paths: SourceIndexPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
    expected_index_snapshot: ImmutableFileSnapshot | None,
    before_publish: Callable[[], None] | None,
) -> SourceIndexReportSummary:
    marker = _load_json(paths.attempt_marker, "source-index marker")
    validate_source_index_marker(
        marker,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    report = _load_json(paths.candidate_report, "source-index candidate report")
    kind = str(report.get("outcome", {}).get("kind"))
    expected_inventory = {
        ATTEMPT_FILE_NAME,
        REPORT_FILE_NAME,
        *({INDEX_FILE_NAME} if kind == "source-index-passed" else set()),
    }
    if {item.name for item in paths.candidate_directory.iterdir()} != expected_inventory:
        raise SourceIndexRunnerError("source-index candidate inventory is not publishable")
    if _canonical(report.get("marker")) != _canonical(_marker_reference(paths, marker)):
        raise SourceIndexRunnerError("source-index report marker linkage differs")
    report_summary = verify_source_index_report(
        path=paths.candidate_report,
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    if kind == "source-index-passed":
        if expected_index_snapshot is None:
            raise SourceIndexRunnerError("source-index expected index snapshot is absent")
        actual_index_snapshot = _read_regular_snapshot(
            paths.candidate_index, "source-index candidate index"
        )
        if actual_index_snapshot != expected_index_snapshot:
            raise SourceIndexRunnerError("source-index candidate index changed")
    elif expected_index_snapshot is not None:
        raise SourceIndexRunnerError("failure outcome unexpectedly has an index")
    report_snapshot = _read_regular_snapshot(
        paths.candidate_report, "source-index candidate report"
    )
    if paths.final_directory.exists() or paths.final_directory.is_symlink():
        raise SourceIndexRunnerError("source-index final appeared before publish")
    if before_publish is not None:
        before_publish()
    if paths.final_directory.exists() or paths.final_directory.is_symlink():
        raise SourceIndexRunnerError("source-index final appeared before publish")
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.bundle_parent)
    final_report = _read_regular_snapshot(paths.final_report, "source-index final report")
    if final_report != report_snapshot:
        raise SourceIndexRunnerError("source-index report changed during publish")
    if expected_index_snapshot is not None:
        final_index = _read_regular_snapshot(paths.final_index, "source-index final index")
        if final_index != expected_index_snapshot:
            raise SourceIndexRunnerError("source-index index changed during publish")
    return report_summary


def _write_evidence_no_clobber(
    *,
    paths: SourceIndexPaths,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    policy: SourceIndexPolicy,
    before_evidence_publish: Callable[[], None] | None,
) -> SourceIndexEvidenceSummary:
    report = _load_json(paths.final_report, "source-index final report")
    verify_source_index_report(
        path=paths.final_report,
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    evidence = build_source_index_evidence(
        paths=paths, report=report, policy=policy
    )
    payload = _json_bytes(evidence)
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.tracked_evidence.parent, "evidence parent")
    if _evidence_orphans(paths):
        raise SourceIndexRunnerError("source-index evidence orphan requires inspection")
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        existing = verify_source_index_evidence(
            paths=paths,
            expected_execution=execution,
            contract_file_sha256=contract_file_sha256,
            input_anchors=input_anchors,
            policy=policy,
        )
        if _read_regular_bytes(
            paths.tracked_evidence, "source-index evidence"
        ) != payload:
            raise SourceIndexRunnerError("existing source-index evidence differs")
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
    candidate_value = _load_json(candidate, "source-index evidence candidate")
    validate_source_index_evidence(
        candidate_value,
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_reference=_input_reference(input_anchors=input_anchors, policy=policy),
        policy=policy,
        expected_report=report,
    )
    if before_evidence_publish is not None:
        before_evidence_publish()
    try:
        os.link(candidate, paths.tracked_evidence, follow_symlinks=False)
    except FileExistsError:
        raise SourceIndexRunnerError("competing source-index evidence appeared") from None
    _fsync_directory(paths.tracked_evidence.parent)
    candidate.unlink()
    _fsync_directory(paths.tracked_evidence.parent)
    return verify_source_index_evidence(
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )


def synthetic_source_index_execution_fixture() -> dict[str, Any]:
    files = {
        relative_path: {
            "file_sha256": hashlib.sha256(relative_path.encode("utf-8")).hexdigest(),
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


def _run_transaction(
    *,
    paths: SourceIndexPaths,
    policy: SourceIndexPolicy,
    execution: Mapping[str, Any],
    contract_file_sha256: str,
    input_anchors: Mapping[str, Any],
    require_production: bool,
    assert_unchanged: Callable[[], None],
    table_reader: Callable[[Path], Any] | None,
    observer: Callable[[SourceIndexOperation], None] | None,
    after_report_published: Callable[[], None] | None,
    before_publish: Callable[[], None] | None,
    before_evidence_publish: Callable[[], None] | None,
) -> SourceIndexTransactionSummary:
    decision = inspect_source_index_state(
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
        require_production=require_production,
    )
    if decision.action == "skip":
        assert_unchanged()
        evidence = verify_source_index_evidence(
            paths=paths,
            expected_execution=execution,
            contract_file_sha256=contract_file_sha256,
            input_anchors=input_anchors,
            policy=policy,
        )
        assert_unchanged()
        return SourceIndexTransactionSummary(
            "skip", evidence.report, evidence, False, False
        )
    if decision.action == "finalize_evidence":
        assert_unchanged()
        evidence = _write_evidence_no_clobber(
            paths=paths,
            execution=execution,
            contract_file_sha256=contract_file_sha256,
            input_anchors=input_anchors,
            policy=policy,
            before_evidence_publish=before_evidence_publish,
        )
        assert_unchanged()
        return SourceIndexTransactionSummary(
            "finalize_evidence", evidence.report, evidence, False, False
        )

    armed = False

    def arm() -> None:
        nonlocal armed
        if armed:
            raise SourceIndexRunnerError("source-index boundary armed twice")
        assert_unchanged()
        _begin_attempt(
            paths=paths,
            execution=execution,
            contract_file_sha256=contract_file_sha256,
            input_anchors=input_anchors,
            policy=policy,
            require_production=require_production,
            capability=(
                _PRODUCTION_ATTEMPT_CAPABILITY
                if require_production
                else _SYNTHETIC_ATTEMPT_CAPABILITY
            ),
        )
        armed = True

    result = _run_source_index_operations(
        paths=paths,
        policy=policy,
        require_production=require_production,
        before_first_operation=arm,
        table_reader=table_reader,
        observer=observer,
    )
    if not armed:
        raise SourceIndexRunnerError("source-index operations returned before marker")
    assert_unchanged()
    marker = _load_json(paths.attempt_marker, "source-index marker")
    validate_source_index_marker(
        marker,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    index_snapshot = None
    if result.index is not None:
        index_snapshot = _write_candidate_index(
            paths=paths, index=result.index
        )
    report = build_source_index_report(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
        marker_reference=_marker_reference(paths, marker),
        outcome=result.outcome,
    )
    # The generic helper cannot reconstruct input_anchors from the pre-hashed
    # report reference, so write and verify here using the original binding.
    expected_inventory = {ATTEMPT_FILE_NAME}
    if result.index is not None:
        expected_inventory.add(INDEX_FILE_NAME)
    if {item.name for item in paths.candidate_directory.iterdir()} != expected_inventory:
        raise SourceIndexRunnerError("candidate inventory differs before report write")
    _write_exclusive(paths.candidate_report, _json_bytes(report))
    verify_source_index_report(
        path=paths.candidate_report,
        paths=paths,
        expected_execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
    )
    assert_unchanged()
    report_summary = _publish_candidate(
        paths=paths,
        execution=execution,
        contract_file_sha256=contract_file_sha256,
        input_anchors=input_anchors,
        policy=policy,
        expected_index_snapshot=index_snapshot,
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
        input_anchors=input_anchors,
        policy=policy,
        before_evidence_publish=before_evidence_publish,
    )
    assert_unchanged()
    return SourceIndexTransactionSummary(
        "run",
        report_summary,
        evidence,
        result.row_access_performed,
        result.index is not None,
    )


def run_synthetic_source_index_transaction(
    *,
    paths: SourceIndexPaths,
    policy: SourceIndexPolicy,
    table_reader: Callable[[Path], Any],
    execution: Mapping[str, Any] | None = None,
    input_anchors: Mapping[str, Any] | None = None,
    assert_unchanged: Callable[[], None] = lambda: None,
    observer: Callable[[SourceIndexOperation], None] | None = None,
    after_report_published: Callable[[], None] | None = None,
    before_publish: Callable[[], None] | None = None,
    before_evidence_publish: Callable[[], None] | None = None,
) -> SourceIndexTransactionSummary:
    _validate_source_index_paths(paths, require_production=False)
    _validate_policy(policy, require_production=False)
    return _run_transaction(
        paths=paths,
        policy=policy,
        execution=execution or synthetic_source_index_execution_fixture(),
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        input_anchors=input_anchors or {"synthetic_fixture": dict(policy.source_reference)},
        require_production=False,
        assert_unchanged=assert_unchanged,
        table_reader=table_reader,
        observer=observer,
        after_report_published=after_report_published,
        before_publish=before_publish,
        before_evidence_publish=before_evidence_publish,
    )


def run_production_source_index_transaction(
    context: SourceIndexContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> SourceIndexTransactionSummary:
    _require_authorized_context(context)
    paths = SourceIndexPaths.production(project_root)

    def unchanged() -> None:
        assert_source_index_context_unchanged(context, project_root=project_root)

    assert_source_index_context_unchanged(
        context, project_root=project_root, require_pre_marker_imports=True
    )
    return _run_transaction(
        paths=paths,
        policy=context.policy,
        execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        input_anchors=context.input_anchors,
        require_production=True,
        assert_unchanged=unchanged,
        table_reader=None,
        observer=None,
        after_report_published=None,
        before_publish=None,
        before_evidence_publish=None,
    )


def verify_production_source_index_artifacts(
    context: SourceIndexContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> SourceIndexEvidenceSummary:
    _require_authorized_context(context)
    assert_source_index_context_unchanged(context, project_root=project_root)
    paths = SourceIndexPaths.production(project_root)
    decision = inspect_source_index_state(
        paths=paths,
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        input_anchors=context.input_anchors,
        policy=context.policy,
        require_production=True,
    )
    if decision.action != "skip":
        raise SourceIndexRunnerError("complete source-index artifacts are absent")
    evidence = verify_source_index_evidence(
        paths=paths,
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        input_anchors=context.input_anchors,
        policy=context.policy,
    )
    assert_source_index_context_unchanged(context, project_root=project_root)
    return evidence
