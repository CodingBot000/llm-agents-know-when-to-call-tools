"""One-shot, raw-free warning localization for the failed Phase 1-H probe.

The diagnostic deliberately reproduces only candidate zero's preregistered
numeric path.  It stops at the first warning, never computes a project metric,
and persists no scaler, estimator, coefficient, prediction, or output array.
Local publication uses a durable pre-numeric marker and a report-only directory
rename; tracked evidence is published last without overwriting existing bytes.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
import errno
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import sys
import sysconfig
from tempfile import NamedTemporaryFile
import traceback
from typing import Any, Callable, Literal, Mapping, Sequence, TypeVar
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info

from agent_tool_reliability.evaluation.probe_training_contract import (
    EXPECTED_PROBE_PACKAGE_VERSIONS,
)
from agent_tool_reliability.evaluation.probe_warning_diagnostic_contract import (
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH,
    DIAGNOSTIC_CANDIDATE_REPORT_RELATIVE_PATH,
    DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
    DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH,
    DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
    DIAGNOSTIC_MARKER_RELATIVE_PATH,
    DIAGNOSTIC_OPERATION_ORDER,
    EXPECTED_IMPLEMENTATION_PATHS as CONTRACT_IMPLEMENTATION_PATHS,
    LOCAL_REPORT_SCOPE,
    PLANNED_NUMERIC_RUNNER_PATHS,
    RESULT_BOUNDARIES,
    TRACKED_EVIDENCE_SCOPE,
    V1_FAILURE_EVIDENCE_RELATIVE_PATH,
    V1_MARKER_RELATIVE_PATH,
    ProbeWarningDiagnosticContractError,
    load_and_verify_probe_warning_diagnostic_contract,
    validate_probe_warning_diagnostic_local_report,
    validate_probe_warning_diagnostic_tracked_evidence,
)
from agent_tool_reliability.models.probe_training import (
    CLASSIFIER_MAX_ITER,
    CLASSIFIER_TOL,
    ProbeDataset,
    ProbeTrainingDataError,
    flatten_hidden_states,
    verify_production_probe_context,
)
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_CONTRACT_SHA256 = (
    "021dba2c9424861450ba575afe4968514cf470792d7ebc94a5b7849c8c611cfc"
)
EXPECTED_INPUT_ANCHORS_SHA256 = (
    "d077e4a10caf0caba1fa5337bdd6138e1049d217f9ef42535d6772e80640b156"
)
ATTEMPT_SCOPE = "phase1h-qwen3-warning-diagnostic-attempt-v1"
ATTEMPT_FILE_NAME = "attempt.v1.json"
REPORT_FILE_NAME = "diagnostic.v1.json"
ATTEMPT_STATUS = "diagnostic_boundary_armed"
ATTEMPT_TIMESTAMP_PATTERN = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
)
REQUIRED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
IMPLEMENTATION_RELATIVE_PATHS = tuple(PLANNED_NUMERIC_RUNNER_PATHS)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_T = TypeVar("_T")
_PRODUCTION_NUMERIC_AUTHORIZATION = object()
_SYNTHETIC_NUMERIC_AUTHORIZATION = object()
_PRODUCTION_ATTEMPT_AUTHORIZATION = object()
_SYNTHETIC_ATTEMPT_AUTHORIZATION = object()


class WarningDiagnosticError(RuntimeError):
    """The diagnostic boundary, numeric path, or artifact state is unsafe."""


class DiagnosticOperation(StrEnum):
    SCALER_FIT_TRANSFORM = "scaler_fit_transform"
    VALIDATION_SCALER_TRANSFORM = "validation_scaler_transform"
    SCALER_OUTPUT_VALIDATION = "scaler_output_validation"
    SCALER_STATE_VALIDATION = "scaler_state_validation"
    CLASSIFIER_FIT = "classifier_fit"
    TRAIN_DECISION = "train_decision"
    TRAIN_DECISION_OUTPUT_VALIDATION = "train_decision_output_validation"
    TRAIN_PREDICT_PROBA = "train_predict_proba"
    TRAIN_PROBABILITY_OUTPUT_VALIDATION = "train_probability_output_validation"
    VALIDATION_DECISION = "validation_decision"
    VALIDATION_DECISION_OUTPUT_VALIDATION = (
        "validation_decision_output_validation"
    )
    VALIDATION_PREDICT_PROBA = "validation_predict_proba"
    VALIDATION_PROBABILITY_OUTPUT_VALIDATION = (
        "validation_probability_output_validation"
    )
    CANDIDATE0_STATE_VALIDATION = "candidate0_state_validation"


if tuple(item.value for item in DiagnosticOperation) != tuple(
    DIAGNOSTIC_OPERATION_ORDER
):  # pragma: no cover - import-time frozen-contract tripwire
    raise RuntimeError("diagnostic operation enum differs from the frozen contract")


@dataclass(frozen=True, slots=True)
class ImmutableFileSnapshot:
    device: int
    inode: int
    mode: int
    size_bytes: int
    mtime_ns: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class _ProductionContextAuthorization:
    verified_dataset_fingerprint: str


@dataclass(frozen=True, slots=True)
class WarningDiagnosticPaths:
    project_root: Path
    bundle_parent: Path
    candidate_directory: Path
    final_directory: Path
    attempt_marker: Path
    candidate_report: Path
    final_report: Path
    tracked_evidence: Path

    @classmethod
    def production(
        cls, project_root: Path = PROJECT_ROOT
    ) -> "WarningDiagnosticPaths":
        root = project_root.absolute()
        candidate = root / DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=root / DIAGNOSTIC_MARKER_RELATIVE_PATH,
            candidate_report=root / DIAGNOSTIC_CANDIDATE_REPORT_RELATIVE_PATH,
            final_report=root / DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
            tracked_evidence=root / DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic_fixture(cls, project_root: Path) -> "WarningDiagnosticPaths":
        """Return the same leaf layout under a disposable, explicit test root."""

        return cls.production(project_root.absolute())


@dataclass(frozen=True, slots=True)
class WarningDiagnosticPolicy:
    feature_count: int
    train_count: int
    validation_count: int
    max_iter: int = CLASSIFIER_MAX_ITER

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value <= 0
            for value in (
                self.feature_count,
                self.train_count,
                self.validation_count,
                self.max_iter,
            )
        ):
            raise ValueError("warning diagnostic policy dimensions must be positive")


PRODUCTION_POLICY = WarningDiagnosticPolicy(
    feature_count=29 * 2_048,
    train_count=602,
    validation_count=167,
)


@dataclass(frozen=True, slots=True)
class WarningDiagnosticContext:
    dataset: ProbeDataset
    dataset_fingerprint: str
    contract: Mapping[str, Any]
    runtime_identity: Mapping[str, Any]
    execution_anchors: Mapping[str, Any]
    input_anchors_sha256: str
    v1_marker_snapshot: ImmutableFileSnapshot
    v1_failure_evidence_snapshot: ImmutableFileSnapshot
    _authorization: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class WarningDiagnosticExecution:
    outcome: Mapping[str, Any]
    operations_attempted: tuple[str, ...]
    classifier_fit_entered: bool


@dataclass(frozen=True, slots=True)
class WarningDiagnosticResumeDecision:
    action: Literal["start", "finalize_evidence", "skip"]
    reason: str


@dataclass(frozen=True, slots=True)
class WarningDiagnosticReportSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    outcome_kind: Literal["warning-captured", "warning-not-reproduced"]


@dataclass(frozen=True, slots=True)
class WarningDiagnosticEvidenceSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    report: WarningDiagnosticReportSummary


@dataclass(frozen=True, slots=True)
class WarningDiagnosticTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    report: WarningDiagnosticReportSummary
    evidence: WarningDiagnosticEvidenceSummary
    numeric_path_executed: bool
    classifier_fit_entered: bool


class _CapturedWarning(RuntimeError):
    def __init__(self, metadata_value: Mapping[str, Any]) -> None:
        super().__init__("first diagnostic warning captured")
        self.metadata_value = dict(metadata_value)


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    without = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(without))


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = _semantic_sha256(result)
    return result


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _array_value_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, np.ndarray) or not value.flags.c_contiguous:
        raise WarningDiagnosticError(f"{label} must be a C-contiguous NumPy array")
    digest = sha256()
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _dataset_fingerprint(dataset: ProbeDataset) -> str:
    """Bind every in-memory row and split fact without retaining raw values."""

    splits: dict[str, Any] = {}
    for expected_name, split in (
        ("train", dataset.train),
        ("validation", dataset.validation),
    ):
        if split.name != expected_name:
            raise WarningDiagnosticError("diagnostic in-memory split name differs")
        hidden = split.hidden_states
        labels = split.labels
        if (
            not isinstance(hidden, np.ndarray)
            or hidden.dtype != np.float32
            or hidden.ndim != 3
            or hidden.flags.writeable
            or not isinstance(labels, np.ndarray)
            or labels.dtype != np.int64
            or labels.shape != (len(hidden),)
            or labels.flags.writeable
        ):
            raise WarningDiagnosticError(
                "diagnostic in-memory dataset arrays are not frozen and exact"
            )
        groups = [
            {
                "assigned_count": group.assigned_count,
                "dimension": group.dimension,
                "value": group.value,
            }
            for group in split.assigned_group_counts
        ]
        splits[expected_name] = {
            "assigned_count": split.assigned_count,
            "assigned_group_counts": groups,
            "categories": list(split.categories),
            "difficulties": list(split.difficulties),
            "environments": list(split.environments),
            "hidden_states": {
                "dtype": hidden.dtype.str,
                "shape": list(hidden.shape),
                "value_sha256": _array_value_sha256(
                    hidden, label=f"{expected_name} hidden states"
                ),
            },
            "labels": {
                "dtype": labels.dtype.str,
                "shape": list(labels.shape),
                "value_sha256": _array_value_sha256(
                    labels, label=f"{expected_name} labels"
                ),
            },
            "task_ids": list(split.task_ids),
        }
    value = {
        "excluded_development_smoke_count": dataset.excluded_development_smoke_count,
        "source_row_count": dataset.source_row_count,
        "splits": splits,
        "unresolved_null_count": dataset.unresolved_null_count,
    }
    return sha256_bytes(canonical_json_bytes(value))


def _assert_dataset_matches_contract_partitions(
    dataset: ProbeDataset, contract: Mapping[str, Any]
) -> None:
    input_anchors = contract.get("input_anchors")
    phase1g = input_anchors.get("phase1g") if isinstance(input_anchors, Mapping) else None
    partitions = phase1g.get("id_partitions") if isinstance(phase1g, Mapping) else None
    if not isinstance(partitions, Mapping):
        raise WarningDiagnosticError("diagnostic contract ID partitions are missing")
    if (
        dataset.source_row_count != 900
        or dataset.excluded_development_smoke_count != 12
        or dataset.unresolved_null_count != 121
        or dataset.train.assigned_count != 708
        or dataset.validation.assigned_count != 180
        or len(dataset.train.labels) != 602
        or len(dataset.validation.labels) != 167
        or dataset.train.hidden_states.shape != (602, 29, 2_048)
        or dataset.validation.hidden_states.shape != (167, 29, 2_048)
        or int(np.count_nonzero(dataset.train.labels == 0)) != 215
        or int(np.count_nonzero(dataset.train.labels == 1)) != 387
        or int(np.count_nonzero(dataset.validation.labels == 0)) != 73
        or int(np.count_nonzero(dataset.validation.labels == 1)) != 94
    ):
        raise WarningDiagnosticError("production diagnostic dataset facts differ")
    for name, split in (
        ("train_binary", dataset.train),
        ("validation_binary", dataset.validation),
    ):
        expected = partitions.get(name)
        if not isinstance(expected, Mapping):
            raise WarningDiagnosticError(f"diagnostic {name} anchor is missing")
        ids = list(split.task_ids)
        label_pairs = [
            {"label": int(label), "task_id": task_id}
            for task_id, label in zip(split.task_ids, split.labels, strict=True)
        ]
        feature_pairs = [
            {
                "feature_values_sha256": _array_value_sha256(
                    row, label=f"{name} feature row"
                ),
                "task_id": task_id,
            }
            for task_id, row in zip(
                split.task_ids, split.hidden_states, strict=True
            )
        ]
        if (
            expected.get("count") != len(ids)
            or expected.get("id_array_sha256")
            != sha256_bytes(canonical_json_bytes(ids))
            or expected.get("id_label_pairs_sha256")
            != sha256_bytes(canonical_json_bytes(label_pairs))
            or expected.get("id_feature_hash_pairs_sha256")
            != sha256_bytes(canonical_json_bytes(feature_pairs))
        ):
            raise WarningDiagnosticError(
                f"production diagnostic partition anchor differs: {name}"
            )
    for name, count in (("development_smoke_all", 12), ("null_all", 121)):
        expected = partitions.get(name)
        if not isinstance(expected, Mapping) or expected.get("count") != count:
            raise WarningDiagnosticError(f"diagnostic {name} count anchor differs")


def _load_json(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise WarningDiagnosticError(f"{label} is missing or is not a regular file")
    try:
        value = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise WarningDiagnosticError(str(error)) from error
    if not isinstance(value, Mapping):
        raise WarningDiagnosticError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise WarningDiagnosticError(f"{label} schema differs")


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise WarningDiagnosticError(f"{label} must be a lowercase SHA-256")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    """Perform the contract's single directory rename without replacement.

    Darwin's ordinary ``rename(2)`` can replace a competing empty directory,
    so an exists-then-rename check is not a no-clobber boundary.  ``renamex_np``
    with ``RENAME_EXCL`` makes the nonexistence check part of the rename itself.
    """

    if sys.platform != "darwin":  # pragma: no cover - frozen runtime is Darwin
        raise WarningDiagnosticError("exclusive directory rename requires Darwin")
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    rename_excl = 0x00000004
    result = function(
        os.fsencode(source), os.fsencode(destination), rename_excl
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST or destination.exists():
            raise WarningDiagnosticError(
                "competing final diagnostic directory appeared"
            )
        raise WarningDiagnosticError(
            f"exclusive diagnostic directory rename failed: errno={error_number}"
        )


def _assert_below_root(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise WarningDiagnosticError(f"{label} escapes the project root") from None
    current = root
    if current.is_symlink():
        raise WarningDiagnosticError("project root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise WarningDiagnosticError(f"{label} contains a symlink component")


def validate_warning_diagnostic_paths(
    paths: WarningDiagnosticPaths, *, require_production: bool
) -> WarningDiagnosticPaths:
    production = WarningDiagnosticPaths.production(PROJECT_ROOT)
    if require_production:
        expected = WarningDiagnosticPaths.production(paths.project_root)
        for field_name in paths.__dataclass_fields__:
            if getattr(paths, field_name).absolute() != getattr(
                expected, field_name
            ).absolute():
                raise WarningDiagnosticError(
                    f"fixed warning diagnostic path differs: {field_name}"
                )
    else:
        if paths.project_root.resolve(strict=False) == PROJECT_ROOT.resolve():
            raise WarningDiagnosticError(
                "synthetic diagnostic cannot use the production project root"
            )
        production_leaves = {
            getattr(production, field_name).resolve(strict=False)
            for field_name in production.__dataclass_fields__
            if field_name != "project_root"
        }
        for field_name in paths.__dataclass_fields__:
            if field_name == "project_root":
                continue
            if getattr(paths, field_name).resolve(strict=False) in production_leaves:
                raise WarningDiagnosticError(
                    "synthetic diagnostic path overlaps a production artifact"
                )
    for field_name in paths.__dataclass_fields__:
        _assert_below_root(
            paths.project_root,
            getattr(paths, field_name),
            f"warning diagnostic {field_name}",
        )
    leaves = {
        paths.candidate_directory,
        paths.final_directory,
        paths.attempt_marker,
        paths.candidate_report,
        paths.final_report,
        paths.tracked_evidence,
    }
    if len(leaves) != 6:
        raise WarningDiagnosticError("warning diagnostic artifact paths collide")
    if paths.attempt_marker.parent != paths.candidate_directory or (
        paths.candidate_report.parent != paths.candidate_directory
        or paths.final_report.parent != paths.final_directory
    ):
        raise WarningDiagnosticError("warning diagnostic leaf parents differ")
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
        raise WarningDiagnosticError(f"{label} is missing, unreadable, or symlinked") from error
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise WarningDiagnosticError(f"{label} is not a regular file")
        digest = sha256()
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


def capture_warning_diagnostic_execution_anchors(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root.absolute()
    files: dict[str, str] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative
        _assert_below_root(root, path, f"numeric runner {relative}")
        if path.is_symlink() or not path.is_file():
            raise WarningDiagnosticError(f"numeric runner is missing: {relative}")
        files[relative] = sha256_file(path)
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def _read_machine_model() -> str:
    """Read Apple's CPU brand through libc without spawning a subprocess."""

    libc = ctypes.CDLL(None)
    function = libc.sysctlbyname
    function.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    function.restype = ctypes.c_int
    size = ctypes.c_size_t()
    name = b"machdep.cpu.brand_string"
    if function(name, None, ctypes.byref(size), None, 0) != 0 or size.value <= 1:
        raise WarningDiagnosticError("machine model lookup failed")
    buffer = ctypes.create_string_buffer(size.value)
    if function(name, buffer, ctypes.byref(size), None, 0) != 0:
        raise WarningDiagnosticError("machine model lookup failed")
    return buffer.value.decode("utf-8")


def validate_warning_diagnostic_runtime_identity(
    environment: Mapping[str, str] | None = None,
    *,
    machine_model_reader: Callable[[], str] = _read_machine_model,
    threadpool_reader: Callable[[], list[dict[str, Any]]] = threadpool_info,
) -> dict[str, Any]:
    observed = os.environ if environment is None else environment
    exact_environment: dict[str, str] = {}
    for name, expected in REQUIRED_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise WarningDiagnosticError(
                f"required process environment differs: {name}={actual!r}"
            )
        exact_environment[name] = actual
    if (
        platform.python_version() != "3.11.15"
        or sys.platform != "darwin"
        or platform.machine() != "arm64"
    ):
        raise WarningDiagnosticError("warning diagnostic Python/platform differs")
    packages: dict[str, str] = {}
    for name, expected in EXPECTED_PROBE_PACKAGE_VERSIONS.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise WarningDiagnosticError(f"probe package is missing: {name}") from None
        if actual != expected:
            raise WarningDiagnosticError(f"probe package version differs: {name}")
        packages[name] = actual
    config = getattr(np.__config__, "CONFIG", {})
    blas_name = (
        config.get("Build Dependencies", {}).get("blas", {}).get("name")
        if isinstance(config, Mapping)
        else None
    )
    lapack_name = (
        config.get("Build Dependencies", {}).get("lapack", {}).get("name")
        if isinstance(config, Mapping)
        else None
    )
    if blas_name != "accelerate" or lapack_name != "accelerate":
        raise WarningDiagnosticError("NumPy BLAS/LAPACK is not Apple Accelerate")
    machine_model = machine_model_reader()
    if machine_model != "Apple M4 Max":
        raise WarningDiagnosticError("warning diagnostic machine model differs")
    pools: list[dict[str, Any]] = []
    for raw in threadpool_reader():
        count = raw.get("num_threads")
        if type(count) is not int or count != 1:
            raise WarningDiagnosticError("effective native thread count differs")
        entry = {
            "architecture": raw.get("architecture"),
            "internal_api": raw.get("internal_api"),
            "num_threads": count,
            "prefix": raw.get("prefix"),
            "user_api": raw.get("user_api"),
            "version": raw.get("version"),
        }
        if any(
            value is not None and type(value) is not str
            for key, value in entry.items()
            if key != "num_threads"
        ):
            raise WarningDiagnosticError("threadpool identity field is invalid")
        pools.append(entry)
    pools.sort(
        key=lambda item: (
            str(item["user_api"]),
            str(item["internal_api"]),
            str(item["prefix"]),
        )
    )
    runtime = {
        "blas_lapack": "Apple Accelerate",
        "environment_variables": exact_environment,
        "machine_model": machine_model,
        "packages": packages,
        "platform_machine": platform.machine(),
        "python": platform.python_version(),
        "sys_platform": sys.platform,
        "threadpools": pools,
    }
    try:
        # The frozen validator is the authoritative exact runtime schema.
        synthetic_report = _with_semantic(
            {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_marker": {
                    "file_sha256": "0" * 64,
                    "relative_path": DIAGNOSTIC_MARKER_RELATIVE_PATH,
                    "semantic_sha256": "1" * 64,
                    "status": ATTEMPT_STATUS,
                },
                "attempt_number": 1,
                "boundaries": dict(RESULT_BOUNDARIES),
                "contract": {
                    "file_sha256": EXPECTED_CONTRACT_SHA256,
                    "relative_path": CONTRACT_RELATIVE_PATH,
                },
                "diagnostic_version": 1,
                "execution_anchors": {
                    "files": {
                        relative: "2" * 64 for relative in IMPLEMENTATION_RELATIVE_PATHS
                    },
                    "files_sha256": sha256_bytes(
                        canonical_json_bytes(
                            {
                                relative: "2" * 64
                                for relative in IMPLEMENTATION_RELATIVE_PATHS
                            }
                        )
                    ),
                },
                "input_anchors_sha256": EXPECTED_INPUT_ANCHORS_SHA256,
                "outcome": {"kind": "warning-not-reproduced"},
                "runtime_identity": runtime,
                "scope": LOCAL_REPORT_SCOPE,
                "status": "complete",
            }
        )
        validate_probe_warning_diagnostic_local_report(synthetic_report)
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    return runtime


def _normalize_source_path(path_text: str, project_root: Path) -> str:
    if path_text.startswith("<") and path_text.endswith(">"):
        if re.fullmatch(r"<[A-Za-z0-9_.:-]+>", path_text) is None:
            raise WarningDiagnosticError("warning angle-bracket source is invalid")
        return path_text
    path = Path(path_text)
    if not path.is_absolute():
        normalized = PurePosixPath(path_text).as_posix()
        if ".." in PurePosixPath(normalized).parts or normalized in {"", "."}:
            raise WarningDiagnosticError("warning source path is not normalized")
        return normalized
    candidates: list[tuple[Path, str]] = [(project_root.absolute(), "")]
    if PROJECT_ROOT.absolute() != project_root.absolute():
        candidates.append((PROJECT_ROOT.absolute(), ""))
    for package_name in ("numpy", "scipy", "sklearn"):
        package = sys.modules.get(package_name)
        package_file = getattr(package, "__file__", None)
        if package_file:
            candidates.append(
                (Path(package_file).resolve().parent, package_name)
            )
    stdlib = Path(sysconfig.get_path("stdlib")).absolute()
    candidates.append((stdlib, "python-stdlib"))
    absolute = path.absolute()
    for root, prefix in candidates:
        try:
            relative = absolute.relative_to(root)
        except ValueError:
            continue
        result = relative.as_posix()
        if prefix:
            result = f"{prefix}/{result}"
        if result and ".." not in PurePosixPath(result).parts:
            return result
    raise WarningDiagnosticError("warning source path is outside allowed roots")


def _warning_metadata(
    warning: Warning,
    *,
    operation: DiagnosticOperation,
    project_root: Path,
) -> dict[str, Any]:
    message = str(warning)
    if (
        not message
        or not message.isprintable()
        or len(message.encode("utf-8")) > 2_048
    ):
        raise WarningDiagnosticError("warning message is not bounded printable text")
    category_type = type(warning)
    category = f"{category_type.__module__}.{category_type.__qualname__}"
    extracted = list(traceback.extract_tb(warning.__traceback__))
    if not extracted:
        raise WarningDiagnosticError("warning traceback is unavailable")
    extracted = extracted[-16:]
    frames = [
        {
            "function": frame.name,
            "line": frame.lineno,
            "path_normalized": _normalize_source_path(
                frame.filename, project_root
            ),
        }
        for frame in extracted
    ]
    origin = frames[-1]
    return {
        "category": category,
        "message_exact": message,
        "message_sha256": sha256_bytes(message.encode("utf-8")),
        "operation": operation.value,
        "sanitized_trace": frames,
        "source_line": origin["line"],
        "source_path_normalized": origin["path_normalized"],
    }


def _display_warning_metadata(
    message_value: Warning | str,
    category_type: type[Warning],
    filename: str,
    lineno: int,
    *,
    operation: DiagnosticOperation,
    project_root: Path,
) -> dict[str, Any]:
    """Capture the origin selected by Python's warning stacklevel logic."""

    message = str(message_value)
    if (
        not message
        or not message.isprintable()
        or len(message.encode("utf-8")) > 2_048
    ):
        raise WarningDiagnosticError("warning message is not bounded printable text")
    if (
        not isinstance(category_type, type)
        or not issubclass(category_type, Warning)
        or type(filename) is not str
        or type(lineno) is not int
        or lineno <= 0
    ):
        raise WarningDiagnosticError("warning display origin is invalid")
    category = f"{category_type.__module__}.{category_type.__qualname__}"
    extracted = traceback.extract_stack()[:-1]
    if not extracted:
        raise WarningDiagnosticError("warning capture stack is unavailable")
    frames = [
        {
            "function": frame.name,
            "line": frame.lineno,
            "path_normalized": _normalize_source_path(
                frame.filename, project_root
            ),
        }
        for frame in extracted[-16:]
    ]
    return {
        "category": category,
        "message_exact": message,
        "message_sha256": sha256_bytes(message.encode("utf-8")),
        "operation": operation.value,
        "sanitized_trace": frames,
        "source_line": lineno,
        "source_path_normalized": _normalize_source_path(filename, project_root),
    }


def _execute_operation(
    operation: DiagnosticOperation,
    callable_value: Callable[[], _T],
    *,
    project_root: Path,
    attempted: list[str],
    observer: Callable[[DiagnosticOperation], None] | None,
) -> _T:
    attempted.append(operation.value)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")

            def stop_at_first_warning(
                message: Warning | str,
                category: type[Warning],
                filename: str,
                lineno: int,
                file: Any = None,
                line: str | None = None,
            ) -> None:
                del file, line
                metadata_value = _display_warning_metadata(
                    message,
                    category,
                    filename,
                    lineno,
                    operation=operation,
                    project_root=project_root,
                )
                raise _CapturedWarning(metadata_value)

            warnings.showwarning = stop_at_first_warning
            if observer is not None:
                observer(operation)
            return callable_value()
    except _CapturedWarning:
        raise
    except Warning as warning:
        metadata_value = _warning_metadata(
            warning, operation=operation, project_root=project_root
        )
        raise _CapturedWarning(metadata_value) from warning


def _validate_probability_output(
    decisions: np.ndarray,
    probabilities: Any,
    *,
    row_count: int,
) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if (
        decisions.shape != (row_count,)
        or values.shape != (row_count, 2)
        or not bool(np.isfinite(decisions).all())
        or not bool(np.isfinite(values).all())
        or bool(np.any(values < 0.0))
        or bool(np.any(values > 1.0))
        or not bool(
            np.array_equal(
                values.sum(axis=1), np.ones(row_count, dtype=np.float64)
            )
        )
    ):
        raise WarningDiagnosticError("diagnostic probability output is invalid")
    class_one = values[:, 1]
    del class_one
    return values


def _has_production_dimensions(policy: WarningDiagnosticPolicy) -> bool:
    return (
        policy.feature_count,
        policy.train_count,
        policy.validation_count,
    ) == (
        PRODUCTION_POLICY.feature_count,
        PRODUCTION_POLICY.train_count,
        PRODUCTION_POLICY.validation_count,
    )


def _run_warning_diagnostic_numeric_path(
    dataset: ProbeDataset,
    *,
    policy: WarningDiagnosticPolicy,
    project_root: Path,
    before_first_numeric: Callable[[], None],
    scaler_factory: Callable[..., Any] = StandardScaler,
    classifier_factory: Callable[..., Any] = LogisticRegression,
    operation_observer: Callable[[DiagnosticOperation], None] | None = None,
    _authorization: object,
) -> WarningDiagnosticExecution:
    """Execute the exact 14 operations and retain only bounded warning metadata."""

    production_dimensions = _has_production_dimensions(policy)
    if production_dimensions:
        if (
            _authorization is not _PRODUCTION_NUMERIC_AUTHORIZATION
            or policy != PRODUCTION_POLICY
        ):
            raise WarningDiagnosticError(
                "production numeric path lacks exact transaction authorization"
            )
    elif _authorization is not _SYNTHETIC_NUMERIC_AUTHORIZATION:
        raise WarningDiagnosticError("synthetic numeric path authorization differs")
    if len(dataset.train.labels) != policy.train_count or (
        len(dataset.validation.labels) != policy.validation_count
    ):
        raise WarningDiagnosticError("diagnostic dataset counts differ")
    before_first_numeric()
    train_flat = flatten_hidden_states(dataset.train.hidden_states)
    validation_flat = flatten_hidden_states(dataset.validation.hidden_states)
    if (
        train_flat.shape != (policy.train_count, policy.feature_count)
        or validation_flat.shape
        != (policy.validation_count, policy.feature_count)
    ):
        raise WarningDiagnosticError("diagnostic flat feature shape differs")
    attempted: list[str] = []
    classifier_fit_entered = False
    try:
        scaler = scaler_factory(copy=True, with_mean=True, with_std=True)
        train_scaled = _execute_operation(
            DiagnosticOperation.SCALER_FIT_TRANSFORM,
            lambda: scaler.fit_transform(train_flat),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        validation_scaled = _execute_operation(
            DiagnosticOperation.VALIDATION_SCALER_TRANSFORM,
            lambda: scaler.transform(validation_flat),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )

        def validate_scaler_outputs() -> tuple[np.ndarray, np.ndarray]:
            train_values = np.asarray(train_scaled)
            validation_values = np.asarray(validation_scaled)
            if (
                train_values.dtype != np.float64
                or validation_values.dtype != np.float64
                or train_values.shape != train_flat.shape
                or validation_values.shape != validation_flat.shape
                or not bool(np.isfinite(train_values).all())
                or not bool(np.isfinite(validation_values).all())
            ):
                raise WarningDiagnosticError("scaled diagnostic features are invalid")
            return train_values, validation_values

        train_scaled, validation_scaled = _execute_operation(
            DiagnosticOperation.SCALER_OUTPUT_VALIDATION,
            validate_scaler_outputs,
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )

        def validate_scaler_state() -> None:
            mean = np.asarray(getattr(scaler, "mean_", None), dtype=np.float64)
            variance = np.asarray(getattr(scaler, "var_", None), dtype=np.float64)
            scale = np.asarray(getattr(scaler, "scale_", None), dtype=np.float64)
            samples = np.asarray(getattr(scaler, "n_samples_seen_", None))
            if (
                mean.shape != (policy.feature_count,)
                or variance.shape != (policy.feature_count,)
                or scale.shape != (policy.feature_count,)
                or not bool(np.isfinite(mean).all())
                or not bool(np.isfinite(variance).all())
                or not bool(np.isfinite(scale).all())
                or bool(np.any(variance < 0.0))
                or bool(np.any(scale <= 0.0))
                or samples.ndim != 0
                or int(samples) != policy.train_count
                or getattr(scaler, "n_features_in_", None) != policy.feature_count
            ):
                raise WarningDiagnosticError("diagnostic scaler state is invalid")

        _execute_operation(
            DiagnosticOperation.SCALER_STATE_VALIDATION,
            validate_scaler_state,
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        classifier = classifier_factory(
            C=1.0,
            l1_ratio=0.0,
            dual=False,
            tol=CLASSIFIER_TOL,
            fit_intercept=True,
            class_weight=None,
            solver="lbfgs",
            max_iter=CLASSIFIER_MAX_ITER,
            warm_start=False,
        )

        def fit_candidate_zero() -> None:
            nonlocal classifier_fit_entered
            classifier_fit_entered = True
            classifier.fit(train_scaled, dataset.train.labels)

        _execute_operation(
            DiagnosticOperation.CLASSIFIER_FIT,
            fit_candidate_zero,
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        train_decision_raw = _execute_operation(
            DiagnosticOperation.TRAIN_DECISION,
            lambda: classifier.decision_function(train_scaled),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        train_decisions = _execute_operation(
            DiagnosticOperation.TRAIN_DECISION_OUTPUT_VALIDATION,
            lambda: np.asarray(train_decision_raw, dtype=np.float64),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        train_probability_raw = _execute_operation(
            DiagnosticOperation.TRAIN_PREDICT_PROBA,
            lambda: classifier.predict_proba(train_scaled),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        train_probabilities = _execute_operation(
            DiagnosticOperation.TRAIN_PROBABILITY_OUTPUT_VALIDATION,
            lambda: _validate_probability_output(
                train_decisions,
                train_probability_raw,
                row_count=policy.train_count,
            ),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        del train_decision_raw, train_decisions, train_probability_raw
        del train_probabilities
        validation_decision_raw = _execute_operation(
            DiagnosticOperation.VALIDATION_DECISION,
            lambda: classifier.decision_function(validation_scaled),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        validation_decisions = _execute_operation(
            DiagnosticOperation.VALIDATION_DECISION_OUTPUT_VALIDATION,
            lambda: np.asarray(validation_decision_raw, dtype=np.float64),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        validation_probability_raw = _execute_operation(
            DiagnosticOperation.VALIDATION_PREDICT_PROBA,
            lambda: classifier.predict_proba(validation_scaled),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        validation_probabilities = _execute_operation(
            DiagnosticOperation.VALIDATION_PROBABILITY_OUTPUT_VALIDATION,
            lambda: _validate_probability_output(
                validation_decisions,
                validation_probability_raw,
                row_count=policy.validation_count,
            ),
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        del validation_decision_raw, validation_decisions
        del validation_probability_raw, validation_probabilities

        def validate_candidate_zero_state() -> None:
            classes = np.asarray(getattr(classifier, "classes_", None))
            coefficients = np.asarray(
                getattr(classifier, "coef_", None), dtype=np.float64
            )
            intercepts = np.asarray(
                getattr(classifier, "intercept_", None), dtype=np.float64
            )
            iterations = np.asarray(getattr(classifier, "n_iter_", None))
            if (
                classes.dtype != np.int64
                or classes.shape != (2,)
                or not np.array_equal(classes, np.asarray([0, 1], dtype=np.int64))
                or coefficients.shape != (1, policy.feature_count)
                or intercepts.shape != (1,)
                or not bool(np.isfinite(coefficients).all())
                or not bool(np.isfinite(intercepts).all())
                or iterations.shape != (1,)
                or int(iterations[0]) <= 0
                or int(iterations[0]) >= policy.max_iter
            ):
                raise WarningDiagnosticError("candidate zero state is invalid")

        _execute_operation(
            DiagnosticOperation.CANDIDATE0_STATE_VALIDATION,
            validate_candidate_zero_state,
            project_root=project_root,
            attempted=attempted,
            observer=operation_observer,
        )
        outcome: Mapping[str, Any] = {"kind": "warning-not-reproduced"}
    except _CapturedWarning as captured:
        outcome = {
            "kind": "warning-captured",
            "warning": dict(captured.metadata_value),
        }
    finally:
        # Numeric values are intentionally process-memory-only and never returned.
        for name in (
            "train_flat",
            "validation_flat",
            "train_scaled",
            "validation_scaled",
            "scaler",
            "classifier",
        ):
            if name in locals():
                del locals()[name]
    return WarningDiagnosticExecution(
        outcome=outcome,
        operations_attempted=tuple(attempted),
        classifier_fit_entered=classifier_fit_entered,
    )


def run_warning_diagnostic_numeric_path(
    dataset: ProbeDataset,
    *,
    policy: WarningDiagnosticPolicy,
    project_root: Path,
    before_first_numeric: Callable[[], None],
    scaler_factory: Callable[..., Any] = StandardScaler,
    classifier_factory: Callable[..., Any] = LogisticRegression,
    operation_observer: Callable[[DiagnosticOperation], None] | None = None,
) -> WarningDiagnosticExecution:
    """Exercise the numeric protocol only with a non-production test fixture.

    The production dimensions are intentionally reachable only through the
    durable transaction entry point, which owns marker creation and resume
    enforcement.  This public seam exists for small synthetic operation tests.
    """

    if _has_production_dimensions(policy):
        raise WarningDiagnosticError(
            "production diagnostic dimensions require the durable transaction"
        )
    return _run_warning_diagnostic_numeric_path(
        dataset,
        policy=policy,
        project_root=project_root,
        before_first_numeric=before_first_numeric,
        scaler_factory=scaler_factory,
        classifier_factory=classifier_factory,
        operation_observer=operation_observer,
        _authorization=_SYNTHETIC_NUMERIC_AUTHORIZATION,
    )


def _marker_value(
    *,
    contract_sha256: str,
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    created_at_utc: str,
) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "contract_sha256": contract_sha256,
            "created_at_utc": created_at_utc,
            "execution_files_sha256": execution_anchors["files_sha256"],
            "input_anchors_sha256": input_anchors_sha256,
            "marker_version": 1,
            "scope": ATTEMPT_SCOPE,
            "status": ATTEMPT_STATUS,
        }
    )


def validate_warning_diagnostic_attempt_marker(
    value: Any,
    *,
    contract_sha256: str,
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
) -> None:
    if not isinstance(value, Mapping):
        raise WarningDiagnosticError("warning diagnostic marker must be an object")
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_number",
            "automatic_retry_after_marker",
            "contract_sha256",
            "created_at_utc",
            "execution_files_sha256",
            "input_anchors_sha256",
            "marker_version",
            "scope",
            "semantic_sha256",
            "status",
        },
        "warning diagnostic marker",
    )
    timestamp = value.get("created_at_utc")
    if type(timestamp) is not str or ATTEMPT_TIMESTAMP_PATTERN.fullmatch(timestamp) is None:
        raise WarningDiagnosticError("warning diagnostic marker timestamp differs")
    try:
        datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise WarningDiagnosticError("warning diagnostic marker timestamp is invalid") from None
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("attempt_number") != 1
        or value.get("automatic_retry_after_marker") is not False
        or value.get("contract_sha256") != contract_sha256
        or value.get("execution_files_sha256") != execution_anchors.get("files_sha256")
        or value.get("input_anchors_sha256") != input_anchors_sha256
        or value.get("marker_version") != 1
        or value.get("scope") != ATTEMPT_SCOPE
        or value.get("status") != ATTEMPT_STATUS
        or value.get("semantic_sha256") != _semantic_sha256(value)
    ):
        raise WarningDiagnosticError("warning diagnostic marker identity differs")


def _begin_warning_diagnostic_attempt(
    *,
    paths: WarningDiagnosticPaths,
    contract_sha256: str,
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    require_production_paths: bool,
    _authorization: object,
) -> Mapping[str, Any]:
    expected_authorization = (
        _PRODUCTION_ATTEMPT_AUTHORIZATION
        if require_production_paths
        else _SYNTHETIC_ATTEMPT_AUTHORIZATION
    )
    if _authorization is not expected_authorization:
        raise WarningDiagnosticError("diagnostic attempt authorization differs")
    validate_warning_diagnostic_paths(
        paths, require_production=require_production_paths
    )
    if paths.candidate_directory.exists() or paths.candidate_directory.is_symlink():
        raise WarningDiagnosticError("an earlier diagnostic candidate requires inspection")
    if paths.final_directory.exists() or paths.final_directory.is_symlink():
        raise WarningDiagnosticError("warning diagnostic final directory already exists")
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        raise WarningDiagnosticError("warning diagnostic evidence already exists")
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.bundle_parent, "diagnostic parent")
    try:
        paths.candidate_directory.mkdir(mode=0o700)
    except FileExistsError:
        raise WarningDiagnosticError("an earlier diagnostic candidate requires inspection") from None
    _fsync_directory(paths.bundle_parent)
    timestamp = now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    marker = _marker_value(
        contract_sha256=contract_sha256,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
        created_at_utc=timestamp,
    )
    descriptor = os.open(
        paths.attempt_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(marker))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    actual = _load_json(paths.attempt_marker, "warning diagnostic marker")
    validate_warning_diagnostic_attempt_marker(
        actual,
        contract_sha256=contract_sha256,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
    )
    if canonical_json_bytes(actual) != canonical_json_bytes(marker):
        raise WarningDiagnosticError("durable warning diagnostic marker differs")
    return marker


def _marker_reference(paths: WarningDiagnosticPaths, marker: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "file_sha256": sha256_file(paths.attempt_marker),
        "relative_path": DIAGNOSTIC_MARKER_RELATIVE_PATH,
        "semantic_sha256": marker["semantic_sha256"],
        "status": ATTEMPT_STATUS,
    }


def build_warning_diagnostic_local_report(
    *,
    marker_reference: Mapping[str, Any],
    outcome: Mapping[str, Any],
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    runtime_identity: Mapping[str, Any],
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_marker": dict(marker_reference),
            "attempt_number": 1,
            "boundaries": dict(RESULT_BOUNDARIES),
            "contract": {
                "file_sha256": EXPECTED_CONTRACT_SHA256,
                "relative_path": CONTRACT_RELATIVE_PATH,
            },
            "diagnostic_version": 1,
            "execution_anchors": json.loads(
                canonical_json_bytes(execution_anchors).decode("utf-8")
            ),
            "input_anchors_sha256": input_anchors_sha256,
            "outcome": json.loads(canonical_json_bytes(outcome).decode("utf-8")),
            "runtime_identity": json.loads(
                canonical_json_bytes(runtime_identity).decode("utf-8")
            ),
            "scope": LOCAL_REPORT_SCOPE,
            "status": "complete",
        }
    )
    try:
        validate_probe_warning_diagnostic_local_report(value)
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    return value


def _report_summary(path: Path, report: Mapping[str, Any]) -> WarningDiagnosticReportSummary:
    outcome = report.get("outcome")
    kind = outcome.get("kind") if isinstance(outcome, Mapping) else None
    if kind not in {"warning-captured", "warning-not-reproduced"}:
        raise WarningDiagnosticError("warning diagnostic outcome differs")
    return WarningDiagnosticReportSummary(
        file_sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        semantic_sha256=_require_sha256(
            report.get("semantic_sha256"), "diagnostic report semantic hash"
        ),
        outcome_kind=kind,
    )


def verify_warning_diagnostic_report(
    *,
    path: Path,
    expected_execution_anchors: Mapping[str, Any],
    expected_input_anchors_sha256: str,
    expected_runtime_identity: Mapping[str, Any],
) -> WarningDiagnosticReportSummary:
    report = _load_json(path, "warning diagnostic report")
    try:
        validate_probe_warning_diagnostic_local_report(report)
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    if (
        canonical_json_bytes(report.get("execution_anchors"))
        != canonical_json_bytes(expected_execution_anchors)
        or report.get("input_anchors_sha256") != expected_input_anchors_sha256
        or canonical_json_bytes(report.get("runtime_identity"))
        != canonical_json_bytes(expected_runtime_identity)
        or report.get("contract")
        != {
            "file_sha256": EXPECTED_CONTRACT_SHA256,
            "relative_path": CONTRACT_RELATIVE_PATH,
        }
    ):
        raise WarningDiagnosticError("warning diagnostic report anchors differ")
    return _report_summary(path, report)


def build_warning_diagnostic_tracked_evidence(
    *, report: Mapping[str, Any], final_report_path: Path
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": report["artifact_namespace"],
            "attempt_marker": report["attempt_marker"],
            "attempt_number": report["attempt_number"],
            "boundaries": report["boundaries"],
            "contract": report["contract"],
            "evidence_version": 1,
            "execution_anchors": report["execution_anchors"],
            "input_anchors_sha256": report["input_anchors_sha256"],
            "outcome": report["outcome"],
            "runtime_identity": report["runtime_identity"],
            "scope": TRACKED_EVIDENCE_SCOPE,
            "status": "recorded",
            "terminal_report": {
                "file_sha256": sha256_file(final_report_path),
                "relative_path": DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": final_report_path.stat().st_size,
            },
        }
    )
    try:
        validate_probe_warning_diagnostic_tracked_evidence(value)
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    return value


def verify_warning_diagnostic_evidence(
    *,
    paths: WarningDiagnosticPaths,
    expected_execution_anchors: Mapping[str, Any],
    expected_input_anchors_sha256: str,
    expected_runtime_identity: Mapping[str, Any],
) -> WarningDiagnosticEvidenceSummary:
    report_summary = verify_warning_diagnostic_report(
        path=paths.final_report,
        expected_execution_anchors=expected_execution_anchors,
        expected_input_anchors_sha256=expected_input_anchors_sha256,
        expected_runtime_identity=expected_runtime_identity,
    )
    report = _load_json(paths.final_report, "warning diagnostic final report")
    expected = build_warning_diagnostic_tracked_evidence(
        report=report, final_report_path=paths.final_report
    )
    actual = _load_json(paths.tracked_evidence, "warning diagnostic evidence")
    try:
        validate_probe_warning_diagnostic_tracked_evidence(actual)
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise WarningDiagnosticError("warning diagnostic evidence differs from report")
    return WarningDiagnosticEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=_require_sha256(
            actual.get("semantic_sha256"), "diagnostic evidence semantic hash"
        ),
        report=report_summary,
    )


def _candidate_inventory(paths: WarningDiagnosticPaths) -> set[str]:
    if not paths.candidate_directory.is_dir() or paths.candidate_directory.is_symlink():
        raise WarningDiagnosticError("warning diagnostic candidate is not a directory")
    return {entry.name for entry in paths.candidate_directory.iterdir()}


def _ensure_no_orphan_siblings(paths: WarningDiagnosticPaths) -> None:
    if paths.bundle_parent.exists():
        for entry in paths.bundle_parent.iterdir():
            if (
                entry.name.startswith(".warning_diagnostic_v1")
                and entry != paths.candidate_directory
            ):
                raise WarningDiagnosticError("orphan diagnostic candidate requires inspection")
    if paths.tracked_evidence.parent.exists():
        prefix = f".{paths.tracked_evidence.name}."
        for entry in paths.tracked_evidence.parent.iterdir():
            if entry.name.startswith(prefix) and entry.name.endswith(".candidate"):
                raise WarningDiagnosticError("orphan evidence candidate requires inspection")


def inspect_warning_diagnostic_state(
    *,
    paths: WarningDiagnosticPaths,
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    runtime_identity: Mapping[str, Any],
    require_production_paths: bool,
) -> WarningDiagnosticResumeDecision:
    validate_warning_diagnostic_paths(paths, require_production=require_production_paths)
    _ensure_no_orphan_siblings(paths)
    candidate_present = paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    final_present = paths.final_directory.exists() or paths.final_directory.is_symlink()
    evidence_present = paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    if candidate_present and final_present:
        raise WarningDiagnosticError("candidate and final diagnostic directories coexist")
    if not candidate_present and not final_present and not evidence_present:
        return WarningDiagnosticResumeDecision("start", "all diagnostic outputs are absent")
    if evidence_present and not final_present:
        raise WarningDiagnosticError("diagnostic evidence exists without final report")
    if candidate_present:
        inventory = _candidate_inventory(paths)
        if inventory not in (
            {ATTEMPT_FILE_NAME, REPORT_FILE_NAME},
            {REPORT_FILE_NAME},
        ):
            raise WarningDiagnosticError(
                "partial diagnostic candidate blocks every numeric retry"
            )
        report = _load_json(paths.candidate_report, "candidate diagnostic report")
        verify_warning_diagnostic_report(
            path=paths.candidate_report,
            expected_execution_anchors=execution_anchors,
            expected_input_anchors_sha256=input_anchors_sha256,
            expected_runtime_identity=runtime_identity,
        )
        if ATTEMPT_FILE_NAME in inventory:
            marker = _load_json(paths.attempt_marker, "candidate diagnostic marker")
            validate_warning_diagnostic_attempt_marker(
                marker,
                contract_sha256=EXPECTED_CONTRACT_SHA256,
                execution_anchors=execution_anchors,
                input_anchors_sha256=input_anchors_sha256,
            )
            if report.get("attempt_marker") != _marker_reference(paths, marker):
                raise WarningDiagnosticError("report marker reference differs")
        return WarningDiagnosticResumeDecision(
            "finalize_evidence", "complete candidate report requires publication only"
        )
    if not paths.final_directory.is_dir() or paths.final_directory.is_symlink():
        raise WarningDiagnosticError("warning diagnostic final output is not a directory")
    if {entry.name for entry in paths.final_directory.iterdir()} != {REPORT_FILE_NAME}:
        raise WarningDiagnosticError("warning diagnostic final inventory differs")
    verify_warning_diagnostic_report(
        path=paths.final_report,
        expected_execution_anchors=execution_anchors,
        expected_input_anchors_sha256=input_anchors_sha256,
        expected_runtime_identity=runtime_identity,
    )
    if not evidence_present:
        return WarningDiagnosticResumeDecision(
            "finalize_evidence", "final report exists without tracked evidence"
        )
    verify_warning_diagnostic_evidence(
        paths=paths,
        expected_execution_anchors=execution_anchors,
        expected_input_anchors_sha256=input_anchors_sha256,
        expected_runtime_identity=runtime_identity,
    )
    return WarningDiagnosticResumeDecision("skip", "report and evidence are exact")


def _write_candidate_report(
    *, paths: WarningDiagnosticPaths, report: Mapping[str, Any]
) -> WarningDiagnosticReportSummary:
    if _candidate_inventory(paths) != {ATTEMPT_FILE_NAME}:
        raise WarningDiagnosticError("diagnostic candidate is partial before report")
    descriptor = os.open(
        paths.candidate_report, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(report))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    return verify_warning_diagnostic_report(
        path=paths.candidate_report,
        expected_execution_anchors=report["execution_anchors"],
        expected_input_anchors_sha256=report["input_anchors_sha256"],
        expected_runtime_identity=report["runtime_identity"],
    )


def _publish_complete_candidate(
    *,
    paths: WarningDiagnosticPaths,
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    runtime_identity: Mapping[str, Any],
) -> WarningDiagnosticReportSummary:
    inventory = _candidate_inventory(paths)
    if inventory == {ATTEMPT_FILE_NAME, REPORT_FILE_NAME}:
        marker = _load_json(paths.attempt_marker, "diagnostic marker before publish")
        validate_warning_diagnostic_attempt_marker(
            marker,
            contract_sha256=EXPECTED_CONTRACT_SHA256,
            execution_anchors=execution_anchors,
            input_anchors_sha256=input_anchors_sha256,
        )
        report = _load_json(paths.candidate_report, "diagnostic candidate report")
        if report.get("attempt_marker") != _marker_reference(paths, marker):
            raise WarningDiagnosticError("diagnostic report marker reference differs")
        verify_warning_diagnostic_report(
            path=paths.candidate_report,
            expected_execution_anchors=execution_anchors,
            expected_input_anchors_sha256=input_anchors_sha256,
            expected_runtime_identity=runtime_identity,
        )
        paths.attempt_marker.unlink()
        _fsync_directory(paths.candidate_directory)
    elif inventory == {REPORT_FILE_NAME}:
        verify_warning_diagnostic_report(
            path=paths.candidate_report,
            expected_execution_anchors=execution_anchors,
            expected_input_anchors_sha256=input_anchors_sha256,
            expected_runtime_identity=runtime_identity,
        )
    else:
        raise WarningDiagnosticError("diagnostic candidate inventory is not publishable")
    if paths.final_directory.exists() or paths.final_directory.is_symlink():
        raise WarningDiagnosticError("final diagnostic directory appeared before rename")
    _rename_directory_no_replace(
        paths.candidate_directory, paths.final_directory
    )
    _fsync_directory(paths.bundle_parent)
    if {entry.name for entry in paths.final_directory.iterdir()} != {REPORT_FILE_NAME}:
        raise WarningDiagnosticError("published diagnostic inventory differs")
    return verify_warning_diagnostic_report(
        path=paths.final_report,
        expected_execution_anchors=execution_anchors,
        expected_input_anchors_sha256=input_anchors_sha256,
        expected_runtime_identity=runtime_identity,
    )


def _write_evidence_no_clobber(
    *,
    paths: WarningDiagnosticPaths,
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    runtime_identity: Mapping[str, Any],
) -> WarningDiagnosticEvidenceSummary:
    report = _load_json(paths.final_report, "warning diagnostic final report")
    evidence = build_warning_diagnostic_tracked_evidence(
        report=report, final_report_path=paths.final_report
    )
    payload = _json_bytes(evidence)
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_below_root(paths.project_root, paths.tracked_evidence.parent, "evidence parent")
    _ensure_no_orphan_siblings(paths)
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        existing = verify_warning_diagnostic_evidence(
            paths=paths,
            expected_execution_anchors=execution_anchors,
            expected_input_anchors_sha256=input_anchors_sha256,
            expected_runtime_identity=runtime_identity,
        )
        if paths.tracked_evidence.read_bytes() != payload:
            raise WarningDiagnosticError("existing evidence formatting differs")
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
    # Deliberately preserve a failed/raced candidate for investigation.
    actual = _load_json(candidate, "warning diagnostic evidence candidate")
    try:
        validate_probe_warning_diagnostic_tracked_evidence(actual)
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    try:
        os.link(candidate, paths.tracked_evidence, follow_symlinks=False)
    except FileExistsError:
        raise WarningDiagnosticError("competing diagnostic evidence appeared") from None
    _fsync_directory(paths.tracked_evidence.parent)
    candidate.unlink()
    _fsync_directory(paths.tracked_evidence.parent)
    return verify_warning_diagnostic_evidence(
        paths=paths,
        expected_execution_anchors=execution_anchors,
        expected_input_anchors_sha256=input_anchors_sha256,
        expected_runtime_identity=runtime_identity,
    )


def _run_warning_diagnostic_transaction_impl(
    *,
    paths: WarningDiagnosticPaths,
    dataset: ProbeDataset,
    policy: WarningDiagnosticPolicy,
    runtime_identity: Mapping[str, Any],
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str,
    require_production_paths: bool,
    assert_unchanged: Callable[[], None],
    scaler_factory: Callable[..., Any],
    classifier_factory: Callable[..., Any],
    operation_observer: Callable[[DiagnosticOperation], None] | None,
    now: Callable[[], datetime],
    after_report_published: Callable[[], None] | None,
) -> WarningDiagnosticTransactionSummary:
    decision = inspect_warning_diagnostic_state(
        paths=paths,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
        runtime_identity=runtime_identity,
        require_production_paths=require_production_paths,
    )
    if decision.action == "skip":
        assert_unchanged()
        evidence = verify_warning_diagnostic_evidence(
            paths=paths,
            expected_execution_anchors=execution_anchors,
            expected_input_anchors_sha256=input_anchors_sha256,
            expected_runtime_identity=runtime_identity,
        )
        assert_unchanged()
        return WarningDiagnosticTransactionSummary(
            "skip", evidence.report, evidence, False, False
        )
    if decision.action == "finalize_evidence":
        assert_unchanged()
        if paths.candidate_directory.exists():
            report = _publish_complete_candidate(
                paths=paths,
                execution_anchors=execution_anchors,
                input_anchors_sha256=input_anchors_sha256,
                runtime_identity=runtime_identity,
            )
        else:
            report = verify_warning_diagnostic_report(
                path=paths.final_report,
                expected_execution_anchors=execution_anchors,
                expected_input_anchors_sha256=input_anchors_sha256,
                expected_runtime_identity=runtime_identity,
            )
        assert_unchanged()
        evidence = _write_evidence_no_clobber(
            paths=paths,
            execution_anchors=execution_anchors,
            input_anchors_sha256=input_anchors_sha256,
            runtime_identity=runtime_identity,
        )
        assert_unchanged()
        return WarningDiagnosticTransactionSummary(
            "finalize_evidence", report, evidence, False, False
        )

    armed = False

    def arm() -> None:
        nonlocal armed
        if armed:
            raise WarningDiagnosticError("diagnostic boundary was armed twice")
        assert_unchanged()
        _begin_warning_diagnostic_attempt(
            paths=paths,
            contract_sha256=EXPECTED_CONTRACT_SHA256,
            execution_anchors=execution_anchors,
            input_anchors_sha256=input_anchors_sha256,
            now=now,
            require_production_paths=require_production_paths,
            _authorization=(
                _PRODUCTION_ATTEMPT_AUTHORIZATION
                if require_production_paths
                else _SYNTHETIC_ATTEMPT_AUTHORIZATION
            ),
        )
        armed = True

    execution = _run_warning_diagnostic_numeric_path(
        dataset,
        policy=policy,
        project_root=paths.project_root,
        before_first_numeric=arm,
        scaler_factory=scaler_factory,
        classifier_factory=classifier_factory,
        operation_observer=operation_observer,
        _authorization=(
            _PRODUCTION_NUMERIC_AUTHORIZATION
            if require_production_paths
            else _SYNTHETIC_NUMERIC_AUTHORIZATION
        ),
    )
    if not armed:
        raise WarningDiagnosticError("numeric path returned without durable marker")
    assert_unchanged()
    marker = _load_json(paths.attempt_marker, "warning diagnostic marker")
    validate_warning_diagnostic_attempt_marker(
        marker,
        contract_sha256=EXPECTED_CONTRACT_SHA256,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
    )
    report_value = build_warning_diagnostic_local_report(
        marker_reference=_marker_reference(paths, marker),
        outcome=execution.outcome,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
        runtime_identity=runtime_identity,
    )
    _write_candidate_report(paths=paths, report=report_value)
    assert_unchanged()
    report = _publish_complete_candidate(
        paths=paths,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
        runtime_identity=runtime_identity,
    )
    assert_unchanged()
    if after_report_published is not None:
        after_report_published()
    assert_unchanged()
    evidence = _write_evidence_no_clobber(
        paths=paths,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
        runtime_identity=runtime_identity,
    )
    assert_unchanged()
    return WarningDiagnosticTransactionSummary(
        "run",
        report,
        evidence,
        True,
        execution.classifier_fit_entered,
    )


def run_synthetic_warning_diagnostic_transaction(
    *,
    paths: WarningDiagnosticPaths,
    dataset: ProbeDataset,
    policy: WarningDiagnosticPolicy,
    runtime_identity: Mapping[str, Any],
    execution_anchors: Mapping[str, Any],
    input_anchors_sha256: str = EXPECTED_INPUT_ANCHORS_SHA256,
    assert_unchanged: Callable[[], None] = lambda: None,
    scaler_factory: Callable[..., Any] = StandardScaler,
    classifier_factory: Callable[..., Any] = LogisticRegression,
    operation_observer: Callable[[DiagnosticOperation], None] | None = None,
    now: Callable[[], datetime] = lambda: datetime(
        2026, 8, 8, tzinfo=timezone.utc
    ),
    after_report_published: Callable[[], None] | None = None,
) -> WarningDiagnosticTransactionSummary:
    if _has_production_dimensions(policy):
        raise WarningDiagnosticError("production policy requires production entry point")
    return _run_warning_diagnostic_transaction_impl(
        paths=paths,
        dataset=dataset,
        policy=policy,
        runtime_identity=runtime_identity,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_anchors_sha256,
        require_production_paths=False,
        assert_unchanged=assert_unchanged,
        scaler_factory=scaler_factory,
        classifier_factory=classifier_factory,
        operation_observer=operation_observer,
        now=now,
        after_report_published=after_report_published,
    )


def verify_production_warning_diagnostic_context(
    project_root: Path = PROJECT_ROOT,
) -> WarningDiagnosticContext:
    root = project_root.absolute()
    if not root.is_absolute():  # pragma: no cover - absolute() narrows
        raise WarningDiagnosticError("project root must be absolute")
    marker_before = _read_regular_snapshot(
        root / V1_MARKER_RELATIVE_PATH, "preserved v1 marker"
    )
    evidence_before = _read_regular_snapshot(
        root / V1_FAILURE_EVIDENCE_RELATIVE_PATH, "preserved v1 failure evidence"
    )
    contract_path = root / CONTRACT_RELATIVE_PATH
    if contract_path.is_symlink() or sha256_file(contract_path) != EXPECTED_CONTRACT_SHA256:
        raise WarningDiagnosticError("warning diagnostic contract hash differs")
    try:
        contract = load_and_verify_probe_warning_diagnostic_contract(
            project_root=root,
            implementation_paths={
                relative: root / relative for relative in CONTRACT_IMPLEMENTATION_PATHS
            },
        )
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    input_anchors = contract.get("input_anchors")
    if not isinstance(input_anchors, Mapping):
        raise WarningDiagnosticError("warning diagnostic input anchors are missing")
    input_hash = sha256_bytes(canonical_json_bytes(input_anchors))
    if input_hash != EXPECTED_INPUT_ANCHORS_SHA256:
        raise WarningDiagnosticError("warning diagnostic input anchor hash differs")
    try:
        probe_context = verify_production_probe_context(root)
    except ProbeTrainingDataError as error:
        raise WarningDiagnosticError(str(error)) from error
    runtime = validate_warning_diagnostic_runtime_identity()
    execution_anchors = capture_warning_diagnostic_execution_anchors(root)
    marker_after = _read_regular_snapshot(
        root / V1_MARKER_RELATIVE_PATH, "preserved v1 marker"
    )
    evidence_after = _read_regular_snapshot(
        root / V1_FAILURE_EVIDENCE_RELATIVE_PATH, "preserved v1 failure evidence"
    )
    if marker_after != marker_before or evidence_after != evidence_before:
        raise WarningDiagnosticError("preserved v1 failure state changed during verify")
    dataset_fingerprint = _dataset_fingerprint(probe_context.dataset)
    _assert_dataset_matches_contract_partitions(probe_context.dataset, contract)
    return WarningDiagnosticContext(
        dataset=probe_context.dataset,
        dataset_fingerprint=dataset_fingerprint,
        contract=contract,
        runtime_identity=runtime,
        execution_anchors=execution_anchors,
        input_anchors_sha256=input_hash,
        v1_marker_snapshot=marker_before,
        v1_failure_evidence_snapshot=evidence_before,
        _authorization=_ProductionContextAuthorization(dataset_fingerprint),
    )


def assert_warning_diagnostic_context_unchanged(
    context: WarningDiagnosticContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> None:
    root = project_root.absolute()
    authorization = context._authorization
    if type(authorization) is not _ProductionContextAuthorization:
        raise WarningDiagnosticError("production diagnostic context is not authorized")
    if authorization.verified_dataset_fingerprint != context.dataset_fingerprint:
        raise WarningDiagnosticError("production diagnostic dataset binding differs")
    if (
        _dataset_fingerprint(context.dataset) != context.dataset_fingerprint
        or not _SHA256.fullmatch(context.dataset_fingerprint)
    ):
        raise WarningDiagnosticError("production diagnostic dataset fingerprint differs")
    _assert_dataset_matches_contract_partitions(context.dataset, context.contract)
    if _read_regular_snapshot(
        root / V1_MARKER_RELATIVE_PATH, "preserved v1 marker"
    ) != context.v1_marker_snapshot or _read_regular_snapshot(
        root / V1_FAILURE_EVIDENCE_RELATIVE_PATH, "preserved v1 failure evidence"
    ) != context.v1_failure_evidence_snapshot:
        raise WarningDiagnosticError("preserved v1 failure state changed")
    if capture_warning_diagnostic_execution_anchors(root) != context.execution_anchors:
        raise WarningDiagnosticError("warning diagnostic implementation changed")
    if validate_warning_diagnostic_runtime_identity() != context.runtime_identity:
        raise WarningDiagnosticError("warning diagnostic runtime changed")
    try:
        current = load_and_verify_probe_warning_diagnostic_contract(
            project_root=root,
            implementation_paths={
                relative: root / relative for relative in CONTRACT_IMPLEMENTATION_PATHS
            },
        )
    except ProbeWarningDiagnosticContractError as error:
        raise WarningDiagnosticError(str(error)) from error
    if canonical_json_bytes(current) != canonical_json_bytes(context.contract):
        raise WarningDiagnosticError("warning diagnostic contract/input changed")
    current_input_anchors = current.get("input_anchors")
    if not isinstance(current_input_anchors, Mapping) or (
        sha256_bytes(canonical_json_bytes(current_input_anchors))
        != context.input_anchors_sha256
        or context.input_anchors_sha256 != EXPECTED_INPUT_ANCHORS_SHA256
    ):
        raise WarningDiagnosticError("warning diagnostic input anchor binding differs")


def run_production_warning_diagnostic_transaction(
    context: WarningDiagnosticContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> WarningDiagnosticTransactionSummary:
    paths = WarningDiagnosticPaths.production(project_root)

    def unchanged() -> None:
        assert_warning_diagnostic_context_unchanged(
            context, project_root=project_root
        )

    unchanged()
    return _run_warning_diagnostic_transaction_impl(
        paths=paths,
        dataset=context.dataset,
        policy=PRODUCTION_POLICY,
        runtime_identity=context.runtime_identity,
        execution_anchors=context.execution_anchors,
        input_anchors_sha256=context.input_anchors_sha256,
        require_production_paths=True,
        assert_unchanged=unchanged,
        scaler_factory=StandardScaler,
        classifier_factory=LogisticRegression,
        operation_observer=None,
        now=lambda: datetime.now(timezone.utc),
        after_report_published=None,
    )


def verify_production_warning_diagnostic_artifacts(
    context: WarningDiagnosticContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> WarningDiagnosticEvidenceSummary:
    paths = WarningDiagnosticPaths.production(project_root)
    assert_warning_diagnostic_context_unchanged(context, project_root=project_root)
    decision = inspect_warning_diagnostic_state(
        paths=paths,
        execution_anchors=context.execution_anchors,
        input_anchors_sha256=context.input_anchors_sha256,
        runtime_identity=context.runtime_identity,
        require_production_paths=True,
    )
    if decision.action != "skip":
        raise WarningDiagnosticError("complete diagnostic report/evidence are absent")
    evidence = verify_warning_diagnostic_evidence(
        paths=paths,
        expected_execution_anchors=context.execution_anchors,
        expected_input_anchors_sha256=context.input_anchors_sha256,
        expected_runtime_identity=context.runtime_identity,
    )
    assert_warning_diagnostic_context_unchanged(context, project_root=project_root)
    return evidence
