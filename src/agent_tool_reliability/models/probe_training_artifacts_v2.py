"""Fail-closed persistence for the preregistered Phase 1-H linear probe v2.

The local checkpoint and report are published as one directory rename.  A
durable marker is created before the first scaler fit; an interrupted attempt
is deliberately preserved and blocks automatic retry.  The tracked evidence
contains only aggregate metrics, counts, and cryptographic references.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Literal, Mapping, Sequence
import warnings

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save as save_safetensors_bytes

from agent_tool_reliability.models.probe_training_v2 import (
    CLASSIFIER_MAX_ITER,
    C_CANDIDATES,
    EXPECTED_PROBE_CONTRACT_SHA256,
    CandidateScore,
    FittedProbeCandidate,
    ProbeDataset,
    ProbeSplitData,
    ProbeTrainingRun,
    evaluate_split,
    fit_probe_candidates,
    flatten_hidden_states,
    quantize_metric_q12,
    select_candidate_index,
    verify_probe_v2_metadata_context,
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
PREREGISTRATION_COMMIT = "9368d85214ddad88120e3bbd9e8cf3abcbe10676"
PREREGISTRATION_TREE = "cc46ff3c51545da2d932209b1c66c677f0169ed3"
PREREGISTRATION_RELATIVE_PATHS = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json",
    "scripts/prepare_probe_training_v2.py",
    "src/agent_tool_reliability/evaluation/probe_training_contract_v2.py",
    "environments/probe_v2/pyproject.toml",
    "environments/probe_v2/.python-version",
    "environments/probe_v2/uv.lock",
)
PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".linear_probe_v2_preflight.candidate"
)
PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2_preflight"
)
PREFLIGHT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_linear_probe_preflight.v2.json"
)
PREFLIGHT_ATTEMPT_FILE_NAME = "attempt.v2.json"
PREFLIGHT_REPORT_FILE_NAME = "preflight.v2.json"
PREFLIGHT_ATTEMPT_SCOPE = "phase1h-qwen3-linear-probe-preflight-attempt-v2"
PREFLIGHT_REPORT_SCOPE = "phase1h-qwen3-linear-probe-preflight-result-v2"
PREFLIGHT_EVIDENCE_SCOPE = "phase1h-qwen3-linear-probe-preflight-evidence-v2"
PREFLIGHT_OPERATION = "numpy.identity15-matmul-identity15"
LOCAL_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2"
)
TRACKED_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json"
)
CHECKPOINT_FILE_NAME = "checkpoint.v2.safetensors"
REPORT_FILE_NAME = "report.v2.json"
CANDIDATE_DIRECTORY_NAME = ".linear_probe_v2.candidate"
ATTEMPT_FILE_NAME = "attempt.v2.json"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
)
ROOT_UV_LOCK_RELATIVE_PATH = "uv.lock"
PROBE_PROJECT_RELATIVE_PATH = "environments/probe_v2/pyproject.toml"
PROBE_UV_LOCK_RELATIVE_PATH = "environments/probe_v2/uv.lock"
PROBE_PYTHON_VERSION_RELATIVE_PATH = "environments/probe_v2/.python-version"
COMPACT_LABELS_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json"
)
COMPACT_FEATURE_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json"
)
COMPACT_FEATURE_TENSORS_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.safetensors"
)
READINESS_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/readiness.v1.json"
)
READINESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/train_probe_v2.py",
    "src/agent_tool_reliability/models/probe_training_v2.py",
    "src/agent_tool_reliability/models/probe_training_artifacts_v2.py",
)

ARTIFACT_NAMESPACE = "project_independent_validation_v2"
ATTEMPT_SCOPE = "phase1h-qwen3-linear-probe-attempt-v2"
REPORT_SCOPE = "phase1h-qwen3-linear-probe-report-v2"
EVIDENCE_SCOPE = "phase1h-qwen3-linear-probe-evidence-v2"

WARNING_DIAGNOSTIC_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "warning_diagnostic_v1/diagnostic.v1.json"
)
WARNING_DIAGNOSTIC_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_warning_diagnostic.v1.json"
)

_PRODUCTION_PREFLIGHT_MARKER_AUTHORIZATION = object()
_SYNTHETIC_PREFLIGHT_AUTHORIZATION = object()
_PRODUCTION_TRAINING_AUTHORIZATION = object()
_SYNTHETIC_TRAINING_AUTHORIZATION = object()

CHECKPOINT_TENSOR_KEYS = frozenset(
    {
        "candidate_coefficients",
        "candidate_intercepts",
        "candidate_n_iter",
        "classes",
        "scaler_mean",
        "scaler_n_samples_seen",
        "scaler_scale",
        "scaler_var",
    }
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_EVIDENCE_KEYS = {
    "answer",
    "answers",
    "coefficient",
    "coefficients",
    "decoded_output",
    "feature_values",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "instructions",
    "intercept",
    "intercepts",
    "label",
    "labels",
    "logits",
    "messages",
    "observations",
    "predictions",
    "probabilities",
    "prompt",
    "prompts",
    "records",
    "scaler_mean",
    "scaler_scale",
    "scaler_var",
    "task_id",
    "task_ids",
    "token_ids",
}
_CANDIDATE_REPORT_KEYS = {
    "c",
    "candidate_index",
    "n_iter",
    "train_metrics",
    "validation_auroc_q12",
    "validation_log_loss_q12",
    "validation_metrics",
}
_SPLIT_EVALUATION_KEYS = {"overall", "subgroups"}
_SUBGROUP_METRICS_KEYS = {"dimension", "metrics", "value"}
_BINARY_METRICS_KEYS = {
    "accuracy",
    "assigned_count",
    "auroc",
    "balanced_accuracy",
    "binary_coverage",
    "binary_valid_count",
    "confusion_tn_fp_fn_tp",
    "f1",
    "log_loss",
    "majority_class_accuracy_baseline",
    "precision",
    "prevalence",
    "recall",
    "specificity",
    "undefined_reasons",
}


class ProbeTrainingArtifactError(RuntimeError):
    """A persisted training artifact is partial, stale, or unsafe."""


@dataclass(frozen=True, slots=True)
class ProbeV2ExecutionContext:
    """Metadata-only context safe to create before production data loading."""

    contract: Mapping[str, Any]
    runtime_identity: Mapping[str, Any]
    execution_anchors: Mapping[str, Any]
    git_provenance: Mapping[str, Any]
    input_anchors_sha256: str


@dataclass(frozen=True, slots=True)
class ProbeV2PreflightPaths:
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
    ) -> "ProbeV2PreflightPaths":
        root = project_root.absolute()
        candidate = root / PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=candidate.parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=candidate / PREFLIGHT_ATTEMPT_FILE_NAME,
            candidate_report=candidate / PREFLIGHT_REPORT_FILE_NAME,
            final_report=final / PREFLIGHT_REPORT_FILE_NAME,
            tracked_evidence=root / PREFLIGHT_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, project_root: Path) -> "ProbeV2PreflightPaths":
        root = project_root.absolute()
        parent = root / "artifacts"
        candidate = parent / ".preflight.candidate"
        final = parent / "preflight"
        return cls(
            project_root=root,
            bundle_parent=parent,
            candidate_directory=candidate,
            final_directory=final,
            attempt_marker=candidate / PREFLIGHT_ATTEMPT_FILE_NAME,
            candidate_report=candidate / PREFLIGHT_REPORT_FILE_NAME,
            final_report=final / PREFLIGHT_REPORT_FILE_NAME,
            tracked_evidence=root / "manifests" / "preflight.v2.json",
        )


@dataclass(frozen=True, slots=True)
class ProbeV2PreflightResumeDecision:
    action: Literal["start", "finalize_evidence", "skip"]
    reason: str


@dataclass(frozen=True, slots=True)
class ProbeV2PreflightReportSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    outcome_kind: Literal[
        "preflight-passed",
        "preflight-failed-warning",
        "preflight-failed-result",
    ]


@dataclass(frozen=True, slots=True)
class ProbeV2PreflightEvidenceSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    report: ProbeV2PreflightReportSummary


@dataclass(frozen=True, slots=True)
class ProbeV2PreflightTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    report: ProbeV2PreflightReportSummary
    evidence: ProbeV2PreflightEvidenceSummary
    identity_operation_performed: bool


@dataclass(frozen=True, slots=True)
class _ProductionPreflightNumericAuthorization:
    """One marker-bound capability issued only after durable arming."""

    marker_file_sha256: str
    marker_semantic_sha256: str


@dataclass(frozen=True, slots=True)
class ProbeTrainingArtifactPolicy:
    """Exact tensor dimensions for production or an injected synthetic test."""

    feature_count: int = 29 * 2_048
    train_count: int = 602
    validation_count: int = 167
    candidate_count: int = 6
    max_iter: int = CLASSIFIER_MAX_ITER
    c_candidates: tuple[float, ...] = C_CANDIDATES

    def __post_init__(self) -> None:
        if (
            type(self.feature_count) is not int
            or self.feature_count <= 0
            or type(self.train_count) is not int
            or self.train_count <= 0
            or type(self.validation_count) is not int
            or self.validation_count <= 0
            or type(self.candidate_count) is not int
            or self.candidate_count <= 0
            or type(self.max_iter) is not int
            or self.max_iter <= 1
            or len(self.c_candidates) != self.candidate_count
            or any(type(value) is not float or value <= 0 for value in self.c_candidates)
        ):
            raise ValueError("probe artifact policy is invalid")


PRODUCTION_ARTIFACT_POLICY = ProbeTrainingArtifactPolicy()


@dataclass(frozen=True, slots=True)
class ProbeTrainingArtifactPaths:
    project_root: Path
    bundle_parent: Path
    candidate_bundle: Path
    final_bundle: Path
    attempt_marker: Path
    candidate_checkpoint: Path
    candidate_report: Path
    final_checkpoint: Path
    final_report: Path
    tracked_evidence: Path

    @classmethod
    def production(
        cls, project_root: Path = PROJECT_ROOT
    ) -> "ProbeTrainingArtifactPaths":
        project_root = project_root.absolute()
        final = project_root / LOCAL_BUNDLE_RELATIVE_PATH
        parent = final.parent
        candidate = parent / CANDIDATE_DIRECTORY_NAME
        return cls(
            project_root=project_root,
            bundle_parent=parent,
            candidate_bundle=candidate,
            final_bundle=final,
            attempt_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_checkpoint=candidate / CHECKPOINT_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_checkpoint=final / CHECKPOINT_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_evidence=project_root / TRACKED_EVIDENCE_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class ProbeTrainingResumeDecision:
    action: Literal["start", "finalize_evidence", "skip"]
    reason: str


@dataclass(frozen=True, slots=True)
class ProbeTrainingBundleSummary:
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    checkpoint_semantic_sha256: str
    report_sha256: str
    report_size_bytes: int
    report_semantic_sha256: str
    selected_candidate_index: int
    selected_c: float


@dataclass(frozen=True, slots=True)
class ProbeTrainingEvidenceSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    bundle: ProbeTrainingBundleSummary


@dataclass(frozen=True, slots=True)
class ProbeTrainingTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    bundle: ProbeTrainingBundleSummary
    evidence: ProbeTrainingEvidenceSummary
    fit_performed: bool


@dataclass(frozen=True, slots=True)
class _TrainingPublishAuthorization:
    production: bool
    marker_file_sha256: str
    marker_semantic_sha256: str
    anchors_sha256: str
    dataset_semantic_sha256: str
    git_provenance_sha256: str
    preflight_sha256: str


@dataclass(frozen=True, slots=True)
class _TrainingEvidenceAuthorization:
    production: bool
    report_file_sha256: str
    report_semantic_sha256: str
    anchors_sha256: str
    git_provenance_sha256: str
    preflight_sha256: str


@dataclass(frozen=True, slots=True)
class _PreverifiedTrainingPublication:
    bundle: ProbeTrainingBundleSummary
    evidence_value: Mapping[str, Any]
    evidence_authorization: "_TrainingEvidencePayloadAuthorization"
    transaction_authorization: _TrainingEvidenceAuthorization


@dataclass(frozen=True, slots=True)
class _TrainingEvidencePayloadAuthorization:
    payload_sha256: str
    semantic_sha256: str
    checkpoint_sha256: str
    report_sha256: str
    recovery_device: int | None
    recovery_inode: int | None


@dataclass(frozen=True, slots=True)
class _TrainingRecoveryAuthorization:
    candidate_path: Path
    device: int
    inode: int
    initial_sha256: str


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _binding_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = _semantic_sha256(result)
    return result


def _load_json(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ProbeTrainingArtifactError(f"{label} is missing or not a regular file")
    try:
        value = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise ProbeTrainingArtifactError(str(error)) from error
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ProbeTrainingArtifactError(f"{label} schema differs")


def _json_value_is_exact(value: Any, expected: Any) -> bool:
    """Compare JSON values without Python's bool/int/float equality aliases."""

    try:
        return canonical_json_bytes(value) == canonical_json_bytes(expected)
    except (TypeError, ValueError):
        return False


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeTrainingArtifactError(f"{label} must be a lowercase SHA-256")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing a competing leaf."""

    if sys.platform != "darwin":  # pragma: no cover - production is frozen Darwin
        raise ProbeTrainingArtifactError(
            "exclusive directory rename requires Darwin"
        )
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.renamex_np
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists() or destination.is_symlink():
            raise ProbeTrainingArtifactError("competing final directory appeared")
        raise ProbeTrainingArtifactError(
            f"exclusive directory rename failed: errno={number}"
        )


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _clone_json(value: Any) -> Any:
    return json.loads(canonical_json_bytes(value).decode("utf-8"))


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ProbeTrainingArtifactError(f"{label} escapes project root") from None
    current = root
    if current.is_symlink():
        raise ProbeTrainingArtifactError("project root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeTrainingArtifactError(
                f"{label} path contains a symlink: {current}"
            )


def _paths_overlap(first: Path, second: Path) -> bool:
    """Return true when either resolved path contains the other."""

    first_real = first.resolve(strict=False)
    second_real = second.resolve(strict=False)
    try:
        first_real.relative_to(second_real)
        return True
    except ValueError:
        pass
    try:
        second_real.relative_to(first_real)
        return True
    except ValueError:
        return False


def _assert_synthetic_namespace_disjoint(
    *, project_root: Path, paths: Sequence[Path], label: str
) -> None:
    """Keep injectable fixtures completely outside the production repository."""

    protected = (
        PROJECT_ROOT,
        ProbeV2PreflightPaths.production(PROJECT_ROOT).bundle_parent,
        ProbeTrainingArtifactPaths.production(PROJECT_ROOT).bundle_parent,
    )
    observed = (project_root, *paths)
    if any(
        _paths_overlap(candidate, production)
        for candidate in observed
        for production in protected
    ):
        raise ProbeTrainingArtifactError(
            f"synthetic {label} namespace overlaps the production repository"
        )


def validate_probe_v2_preflight_paths(
    paths: ProbeV2PreflightPaths, *, require_production: bool
) -> ProbeV2PreflightPaths:
    """Reject redirects, symlink components, collisions, and production overlap."""

    if require_production:
        if paths.project_root.resolve(strict=False) != PROJECT_ROOT.resolve():
            raise ProbeTrainingArtifactError("production preflight root differs")
        expected = ProbeV2PreflightPaths.production(PROJECT_ROOT)
        for name in paths.__dataclass_fields__:
            if getattr(paths, name).absolute() != getattr(expected, name).absolute():
                raise ProbeTrainingArtifactError(
                    f"fixed preflight path differs: {name}"
                )
    else:
        _assert_synthetic_namespace_disjoint(
            project_root=paths.project_root,
            paths=tuple(
                getattr(paths, name)
                for name in paths.__dataclass_fields__
                if name != "project_root"
            ),
            label="preflight",
        )
        production = ProbeV2PreflightPaths.production(PROJECT_ROOT)
        production_realpaths = {
            getattr(production, name).resolve(strict=False)
            for name in production.__dataclass_fields__
            if name != "project_root"
        }
        for name in paths.__dataclass_fields__:
            if name != "project_root" and getattr(paths, name).resolve(
                strict=False
            ) in production_realpaths:
                raise ProbeTrainingArtifactError(
                    "synthetic preflight overlaps a production artifact"
                )
    for name in paths.__dataclass_fields__:
        _assert_no_symlink_components(
            paths.project_root, getattr(paths, name), f"preflight {name}"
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
        raise ProbeTrainingArtifactError("preflight paths collide")
    if (
        paths.attempt_marker.parent != paths.candidate_directory
        or paths.candidate_report.parent != paths.candidate_directory
        or paths.final_report.parent != paths.final_directory
    ):
        raise ProbeTrainingArtifactError("preflight leaf parents differ")
    return paths


def _run_git(
    project_root: Path, arguments: Sequence[str], *, check: bool = True
) -> subprocess.CompletedProcess[bytes]:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=project_root,
            check=False,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ProbeTrainingArtifactError("Git provenance command failed") from error
    if check and (completed.returncode != 0 or completed.stderr):
        raise ProbeTrainingArtifactError(
            f"Git provenance command rejected: {' '.join(arguments)}"
        )
    return completed


def _git_text(project_root: Path, arguments: Sequence[str]) -> str:
    completed = _run_git(project_root, arguments)
    try:
        return completed.stdout.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise ProbeTrainingArtifactError("Git provenance output is not UTF-8") from error


def _assert_only_expected_evidence_dirty(
    *, project_root: Path, evidence_path: Path
) -> None:
    """After evidence-last publication, allow only that new untracked leaf."""

    try:
        relative = evidence_path.absolute().relative_to(
            project_root.absolute()
        ).as_posix()
    except ValueError:
        raise ProbeTrainingArtifactError("evidence path escapes Git root") from None
    status = _run_git(
        project_root,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
    ).stdout
    allowed = f"?? {relative}\0".encode("utf-8")
    if status not in {b"", allowed}:
        raise ProbeTrainingArtifactError(
            "post-evidence worktree contains an unexpected dirty path"
        )


def capture_probe_v2_git_provenance(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Capture the frozen preregistration tree and a later clean execution HEAD."""

    root = project_root.absolute()
    if root.resolve() != PROJECT_ROOT.resolve():
        raise ProbeTrainingArtifactError("production Git root differs")
    prereg_tree = _git_text(root, ["rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}"])
    if prereg_tree != PREREGISTRATION_TREE:
        raise ProbeTrainingArtifactError("preregistration tree differs")
    execution_commit = _git_text(root, ["rev-parse", "HEAD"])
    execution_tree = _git_text(root, ["rev-parse", "HEAD^{tree}"])
    if (
        re.fullmatch(r"[0-9a-f]{40}", execution_commit) is None
        or re.fullmatch(r"[0-9a-f]{40}", execution_tree) is None
        or execution_commit == PREREGISTRATION_COMMIT
    ):
        raise ProbeTrainingArtifactError("execution Git identity differs")
    ancestor = _run_git(
        root,
        ["merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, execution_commit],
        check=False,
    )
    if ancestor.returncode != 0 or ancestor.stderr:
        raise ProbeTrainingArtifactError(
            "preregistration commit is not an execution ancestor"
        )
    status = _run_git(
        root, ["status", "--porcelain=v1", "--untracked-files=all"]
    ).stdout
    if status:
        raise ProbeTrainingArtifactError(
            "worktree is not clean, including untracked non-ignored files"
        )
    preregistration_files: dict[str, str] = {}
    for relative in PREREGISTRATION_RELATIVE_PATHS:
        committed = _run_git(root, ["show", f"{PREREGISTRATION_COMMIT}:{relative}"]).stdout
        current = root / relative
        _assert_no_symlink_components(root, current, f"preregistration {relative}")
        if current.is_symlink() or not current.is_file() or current.read_bytes() != committed:
            raise ProbeTrainingArtifactError(
                f"preregistration/current bytes differ: {relative}"
            )
        preregistration_files[relative] = sha256(committed).hexdigest()
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        absent = _run_git(
            root,
            ["cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            check=False,
        )
        if absent.returncode == 0:
            raise ProbeTrainingArtifactError(
                "planned runner existed in preregistration tree"
            )
        current = root / relative
        committed = _run_git(root, ["show", f"HEAD:{relative}"]).stdout
        if current.is_symlink() or not current.is_file() or current.read_bytes() != committed:
            raise ProbeTrainingArtifactError(
                f"execution source differs from HEAD: {relative}"
            )
    value = {
        "contract_and_environment_bytes_match_preregistration_tree": True,
        "execution_commit": execution_commit,
        "execution_tree": execution_tree,
        "planned_runner_paths_absent_in_preregistration_tree": True,
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_files": dict(sorted(preregistration_files.items())),
        "preregistration_files_sha256": sha256_bytes(
            canonical_json_bytes(dict(sorted(preregistration_files.items())))
        ),
        "preregistration_is_ancestor_of_execution": True,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean": True,
    }
    validate_probe_v2_git_provenance(value, project_root=root)
    return value


def validate_probe_v2_git_provenance(
    value: Mapping[str, Any], *, project_root: Path = PROJECT_ROOT
) -> None:
    """Validate stored provenance and permit only a later descendant HEAD."""

    _require_exact_keys(
        value,
        {
            "contract_and_environment_bytes_match_preregistration_tree",
            "execution_commit",
            "execution_tree",
            "planned_runner_paths_absent_in_preregistration_tree",
            "preregistration_commit",
            "preregistration_files",
            "preregistration_files_sha256",
            "preregistration_is_ancestor_of_execution",
            "preregistration_tree",
            "tracked_worktree_clean",
        },
        "Git provenance",
    )
    if (
        value.get("contract_and_environment_bytes_match_preregistration_tree") is not True
        or value.get("planned_runner_paths_absent_in_preregistration_tree") is not True
        or value.get("preregistration_is_ancestor_of_execution") is not True
        or value.get("tracked_worktree_clean") is not True
        or value.get("preregistration_commit") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree") != PREREGISTRATION_TREE
    ):
        raise ProbeTrainingArtifactError("Git provenance fixed values differ")
    execution_commit = value.get("execution_commit")
    execution_tree = value.get("execution_tree")
    if (
        type(execution_commit) is not str
        or re.fullmatch(r"[0-9a-f]{40}", execution_commit) is None
        or type(execution_tree) is not str
        or re.fullmatch(r"[0-9a-f]{40}", execution_tree) is None
    ):
        raise ProbeTrainingArtifactError("Git execution identity is invalid")
    files = value.get("preregistration_files")
    if not isinstance(files, Mapping) or set(files) != set(PREREGISTRATION_RELATIVE_PATHS):
        raise ProbeTrainingArtifactError("preregistration file inventory differs")
    for relative, digest in files.items():
        _require_sha256(digest, f"preregistration file {relative}")
    if value.get("preregistration_files_sha256") != sha256_bytes(
        canonical_json_bytes(dict(sorted(files.items())))
    ):
        raise ProbeTrainingArtifactError("preregistration file aggregate differs")
    root = project_root.absolute()
    for relative in PREREGISTRATION_RELATIVE_PATHS:
        committed = _run_git(
            root, ["show", f"{PREREGISTRATION_COMMIT}:{relative}"]
        ).stdout
        if files.get(relative) != sha256(committed).hexdigest():
            raise ProbeTrainingArtifactError(
                f"stored preregistration file hash differs: {relative}"
            )
        current = root / relative
        if current.is_symlink() or not current.is_file() or current.read_bytes() != committed:
            raise ProbeTrainingArtifactError(
                f"current preregistration bytes differ: {relative}"
            )
    prereg_ancestor = _run_git(
        root,
        ["merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, execution_commit],
        check=False,
    )
    if prereg_ancestor.returncode != 0 or prereg_ancestor.stderr:
        raise ProbeTrainingArtifactError(
            "stored execution commit does not descend from preregistration"
        )
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        absent = _run_git(
            root,
            ["cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            check=False,
        )
        if absent.returncode == 0:
            raise ProbeTrainingArtifactError(
                "runner path existed in preregistration tree"
            )
    if _git_text(root, ["rev-parse", f"{execution_commit}^{{tree}}"] ) != execution_tree:
        raise ProbeTrainingArtifactError("stored execution tree differs")
    current_head = _git_text(root, ["rev-parse", "HEAD"])
    ancestor = _run_git(
        root, ["merge-base", "--is-ancestor", execution_commit, current_head], check=False
    )
    if ancestor.returncode != 0 or ancestor.stderr:
        raise ProbeTrainingArtifactError("stored execution commit is not a current ancestor")
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        stored = _run_git(root, ["show", f"{execution_commit}:{relative}"]).stdout
        current = root / relative
        if current.is_symlink() or not current.is_file() or current.read_bytes() != stored:
            raise ProbeTrainingArtifactError("runner bytes changed after execution commit")


def validate_probe_training_artifact_paths(
    paths: ProbeTrainingArtifactPaths,
) -> ProbeTrainingArtifactPaths:
    """Require the exact fixed production leafs below one lexical project root."""

    expected = ProbeTrainingArtifactPaths.production(paths.project_root)
    for field in paths.__dataclass_fields__:
        observed = getattr(paths, field).absolute()
        wanted = getattr(expected, field).absolute()
        if observed != wanted:
            raise ProbeTrainingArtifactError(f"fixed artifact path differs: {field}")
        _assert_no_symlink_components(paths.project_root, observed, field)
    all_paths = {
        paths.candidate_bundle,
        paths.final_bundle,
        paths.attempt_marker,
        paths.candidate_checkpoint,
        paths.candidate_report,
        paths.final_checkpoint,
        paths.final_report,
        paths.tracked_evidence,
    }
    if len(all_paths) != 8:
        raise ProbeTrainingArtifactError("probe artifact paths collide")
    return paths


def _validate_execution_anchors(value: Mapping[str, Any]) -> None:
    expected_keys = {
        "compact_feature_report_sha256",
        "compact_feature_tensors_sha256",
        "compact_labels_sha256",
        "contract_sha256",
        "files",
        "files_sha256",
        "probe_environment",
        "probe_project_sha256",
        "probe_python_version_sha256",
        "probe_uv_lock_sha256",
        "readiness_evidence_sha256",
        "readiness_report_sha256",
        "root_uv_lock_sha256",
        "warning_diagnostic_evidence_sha256",
        "warning_diagnostic_report_sha256",
    }
    _require_exact_keys(value, expected_keys, "execution anchors")
    files = value.get("files")
    if not isinstance(files, Mapping) or set(files) != set(IMPLEMENTATION_RELATIVE_PATHS):
        raise ProbeTrainingArtifactError("execution anchor file inventory differs")
    for relative, digest in files.items():
        if type(relative) is not str or Path(relative).is_absolute():
            raise ProbeTrainingArtifactError("execution anchor path is invalid")
        _require_sha256(digest, f"execution anchor {relative}")
    if value.get("files_sha256") != sha256_bytes(canonical_json_bytes(files)):
        raise ProbeTrainingArtifactError("execution anchor aggregate differs")
    for key in expected_keys - {"files", "files_sha256", "probe_environment"}:
        _require_sha256(value.get(key), key)
    runtime = value.get("probe_environment")
    if not isinstance(runtime, Mapping):
        raise ProbeTrainingArtifactError("probe runtime anchor is missing")


def _validate_runtime_anchor_binding(
    anchors: Any, runtime_identity: Any, *, label: str
) -> None:
    if (
        not isinstance(anchors, Mapping)
        or canonical_json_bytes(anchors.get("probe_environment"))
        != canonical_json_bytes(runtime_identity)
    ):
        raise ProbeTrainingArtifactError(f"{label} runtime anchor differs")


def _frozen_input_anchors_sha256() -> str:
    """Return the aggregate of the exact tracked H-E-A input anchor object."""

    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path.is_symlink() or not path.is_file():
        raise ProbeTrainingArtifactError("frozen v2 contract is missing")
    if sha256_file(path) != EXPECTED_PROBE_CONTRACT_SHA256:
        raise ProbeTrainingArtifactError("frozen v2 contract bytes differ")
    contract = _load_json(path, "frozen v2 contract")
    input_anchors = contract.get("input_anchors")
    if not isinstance(input_anchors, Mapping):
        raise ProbeTrainingArtifactError("frozen v2 input anchors are missing")
    return sha256_bytes(canonical_json_bytes(input_anchors))


def _expected_fixed_execution_anchor_hashes() -> Mapping[str, str]:
    """Centralize non-runner hashes frozen by the H-E-A contract module."""

    from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
        EXPECTED_FILE_REFERENCES,
        EXPECTED_PROBE_V2_PROJECT_SHA256,
        EXPECTED_PROBE_V2_UV_LOCK_SHA256,
        EXPECTED_PYTHON_VERSION_SHA256,
        EXPECTED_ROOT_UV_LOCK_SHA256,
        EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SHA256,
        EXPECTED_WARNING_DIAGNOSTIC_REPORT_SHA256,
    )

    return {
        "compact_feature_report_sha256": EXPECTED_FILE_REFERENCES[
            "compact_feature_report"
        ]["file_sha256"],
        "compact_feature_tensors_sha256": EXPECTED_FILE_REFERENCES[
            "compact_feature_tensors"
        ]["file_sha256"],
        "compact_labels_sha256": EXPECTED_FILE_REFERENCES["compact_labels"][
            "file_sha256"
        ],
        "contract_sha256": EXPECTED_PROBE_CONTRACT_SHA256,
        "probe_project_sha256": EXPECTED_PROBE_V2_PROJECT_SHA256,
        "probe_python_version_sha256": EXPECTED_PYTHON_VERSION_SHA256,
        "probe_uv_lock_sha256": EXPECTED_PROBE_V2_UV_LOCK_SHA256,
        "readiness_evidence_sha256": EXPECTED_FILE_REFERENCES[
            "readiness_evidence"
        ]["file_sha256"],
        "readiness_report_sha256": EXPECTED_FILE_REFERENCES[
            "readiness_report"
        ]["file_sha256"],
        "root_uv_lock_sha256": EXPECTED_ROOT_UV_LOCK_SHA256,
        "warning_diagnostic_evidence_sha256": (
            EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SHA256
        ),
        "warning_diagnostic_report_sha256": (
            EXPECTED_WARNING_DIAGNOSTIC_REPORT_SHA256
        ),
    }


def _validate_production_envelope_anchors(
    *,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    input_anchors_sha256: Any,
    runtime_identity: Any,
    label: str,
) -> None:
    """Bind a production envelope to frozen bytes and its stored execution tree."""

    expected_input = _frozen_input_anchors_sha256()
    if input_anchors_sha256 != expected_input:
        raise ProbeTrainingArtifactError(f"{label} input anchors differ")
    _validate_runtime_identity(runtime_identity)
    _validate_runtime_anchor_binding(anchors, runtime_identity, label=label)
    for key, expected in _expected_fixed_execution_anchor_hashes().items():
        if anchors.get(key) != expected:
            raise ProbeTrainingArtifactError(f"{label} fixed execution anchor differs: {key}")
    execution_commit = git_provenance.get("execution_commit")
    if type(execution_commit) is not str or re.fullmatch(
        r"[0-9a-f]{40}", execution_commit
    ) is None:
        raise ProbeTrainingArtifactError(f"{label} execution commit is invalid")
    files = anchors.get("files")
    if not isinstance(files, Mapping):
        raise ProbeTrainingArtifactError(f"{label} runner anchors are missing")
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        committed = _run_git(
            PROJECT_ROOT, ["show", f"{execution_commit}:{relative}"]
        ).stdout
        current = PROJECT_ROOT / relative
        if (
            current.is_symlink()
            or not current.is_file()
            or current.read_bytes() != committed
            or files.get(relative) != sha256(committed).hexdigest()
        ):
            raise ProbeTrainingArtifactError(
                f"{label} runner execution anchor differs: {relative}"
            )


def capture_probe_training_execution_anchors(
    project_root: Path = PROJECT_ROOT,
    *,
    implementation_relative_paths: Sequence[str] = IMPLEMENTATION_RELATIVE_PATHS,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture all three runner files and every frozen input/runtime anchor."""

    root = project_root.absolute()
    if root.resolve() != PROJECT_ROOT.resolve():
        raise ProbeTrainingArtifactError("production execution root differs")
    if tuple(implementation_relative_paths) != IMPLEMENTATION_RELATIVE_PATHS:
        raise ProbeTrainingArtifactError(
            "production execution implementation inventory differs"
        )
    contract, current_runtime = verify_probe_v2_metadata_context(root)
    if runtime is not None and canonical_json_bytes(runtime) != canonical_json_bytes(
        current_runtime
    ):
        raise ProbeTrainingArtifactError("supplied runtime anchor is not current")
    files: dict[str, str] = {}
    for relative in implementation_relative_paths:
        path = root / relative
        _assert_no_symlink_components(root, path, f"runner {relative}")
        if path.is_symlink() or not path.is_file():
            raise ProbeTrainingArtifactError(f"runner file is missing: {relative}")
        files[relative] = sha256_file(path)
    references = {
        "contract_sha256": CONTRACT_RELATIVE_PATH,
        "compact_feature_report_sha256": COMPACT_FEATURE_REPORT_RELATIVE_PATH,
        "compact_feature_tensors_sha256": COMPACT_FEATURE_TENSORS_RELATIVE_PATH,
        "compact_labels_sha256": COMPACT_LABELS_RELATIVE_PATH,
        "probe_project_sha256": PROBE_PROJECT_RELATIVE_PATH,
        "probe_python_version_sha256": PROBE_PYTHON_VERSION_RELATIVE_PATH,
        "probe_uv_lock_sha256": PROBE_UV_LOCK_RELATIVE_PATH,
        "readiness_evidence_sha256": READINESS_EVIDENCE_RELATIVE_PATH,
        "readiness_report_sha256": READINESS_REPORT_RELATIVE_PATH,
        "root_uv_lock_sha256": ROOT_UV_LOCK_RELATIVE_PATH,
        "warning_diagnostic_evidence_sha256": (
            WARNING_DIAGNOSTIC_EVIDENCE_RELATIVE_PATH
        ),
        "warning_diagnostic_report_sha256": (
            WARNING_DIAGNOSTIC_REPORT_RELATIVE_PATH
        ),
    }
    result: dict[str, Any] = {}
    for key, relative in references.items():
        path = root / relative
        _assert_no_symlink_components(root, path, f"execution anchor {relative}")
        if path.is_symlink() or not path.is_file():
            raise ProbeTrainingArtifactError(
                f"execution anchor file is missing: {relative}"
            )
        result[key] = sha256_file(path)
    if result["contract_sha256"] != EXPECTED_PROBE_CONTRACT_SHA256:
        raise ProbeTrainingArtifactError("v2 contract hash differs")
    expected_runtime = contract.get("runtime_policy")
    if canonical_json_bytes(current_runtime) != canonical_json_bytes(expected_runtime):
        raise ProbeTrainingArtifactError("runtime differs from v2 contract")
    sorted_files = dict(sorted(files.items()))
    result.update(
        {
            "files": sorted_files,
            "files_sha256": sha256_bytes(canonical_json_bytes(sorted_files)),
            "probe_environment": _clone_json(current_runtime),
        }
    )
    _validate_execution_anchors(result)
    return result


def assert_probe_training_execution_anchors_unchanged(
    expected: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
    implementation_relative_paths: Sequence[str] = IMPLEMENTATION_RELATIVE_PATHS,
    runtime: Mapping[str, Any] | None = None,
) -> None:
    actual = capture_probe_training_execution_anchors(
        project_root,
        implementation_relative_paths=implementation_relative_paths,
        runtime=runtime,
    )
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeTrainingArtifactError("execution anchors changed during v2 attempt")


def build_probe_v2_execution_context(
    project_root: Path = PROJECT_ROOT,
) -> ProbeV2ExecutionContext:
    """Build the metadata-only context used before either durable marker."""

    contract, runtime = verify_probe_v2_metadata_context(project_root)
    anchors = capture_probe_training_execution_anchors(
        project_root, runtime=runtime
    )
    git_provenance = capture_probe_v2_git_provenance(project_root)
    input_anchors = contract.get("input_anchors")
    if not isinstance(input_anchors, Mapping):
        raise ProbeTrainingArtifactError("v2 input anchors are missing")
    return ProbeV2ExecutionContext(
        contract=contract,
        runtime_identity=runtime,
        execution_anchors=anchors,
        git_provenance=git_provenance,
        input_anchors_sha256=sha256_bytes(canonical_json_bytes(input_anchors)),
    )


def _build_probe_v2_context_with_stored_git(
    *,
    stored_git_provenance: Mapping[str, Any],
    allowed_dirty_evidence: Path,
    project_root: Path = PROJECT_ROOT,
) -> ProbeV2ExecutionContext:
    """Build a non-mutating verifier context from historical marker provenance."""

    contract, runtime = verify_probe_v2_metadata_context(project_root)
    anchors = capture_probe_training_execution_anchors(
        project_root,
        runtime=runtime,
    )
    _assert_only_expected_evidence_dirty(
        project_root=project_root,
        evidence_path=allowed_dirty_evidence,
    )
    validate_probe_v2_git_provenance(
        stored_git_provenance,
        project_root=project_root,
    )
    input_anchors = contract.get("input_anchors")
    if not isinstance(input_anchors, Mapping):
        raise ProbeTrainingArtifactError("v2 input anchors are missing")
    return ProbeV2ExecutionContext(
        contract=contract,
        runtime_identity=runtime,
        execution_anchors=anchors,
        git_provenance=_clone_json(stored_git_provenance),
        input_anchors_sha256=sha256_bytes(canonical_json_bytes(input_anchors)),
    )


def build_probe_v2_preflight_verification_context(
    project_root: Path = PROJECT_ROOT,
) -> ProbeV2ExecutionContext:
    paths = ProbeV2PreflightPaths.production(project_root)
    report = _load_json(paths.final_report, "preflight verification report")
    validate_probe_v2_preflight_report(report)
    git_provenance = report.get("git_provenance")
    if not isinstance(git_provenance, Mapping):
        raise ProbeTrainingArtifactError("preflight verification Git provenance missing")
    return _build_probe_v2_context_with_stored_git(
        stored_git_provenance=git_provenance,
        allowed_dirty_evidence=paths.tracked_evidence,
        project_root=project_root,
    )


def build_probe_v2_training_verification_context(
    project_root: Path = PROJECT_ROOT,
) -> ProbeV2ExecutionContext:
    paths = ProbeTrainingArtifactPaths.production(project_root)
    report = _load_json(paths.final_report, "training verification report")
    git_provenance = report.get("git_provenance")
    if not isinstance(git_provenance, Mapping):
        raise ProbeTrainingArtifactError("training verification Git provenance missing")
    return _build_probe_v2_context_with_stored_git(
        stored_git_provenance=git_provenance,
        allowed_dirty_evidence=paths.tracked_evidence,
        project_root=project_root,
    )


def _contract_reference() -> dict[str, Any]:
    return {
        "file_sha256": EXPECTED_PROBE_CONTRACT_SHA256,
        "relative_path": CONTRACT_RELATIVE_PATH,
    }


_PREFLIGHT_BOUNDARIES = {
    "array_or_per_element_value_persisted": False,
    "elapsed_or_resource_timing_persisted": False,
    "official_test_rows_accessed": False,
    "production_data_loaded": False,
    "production_marker_armed": False,
    "project_metric_api_called": False,
    "scaler_or_classifier_fit_called": False,
}
_PREFLIGHT_CHECK_KEYS = {
    "all_finite",
    "dtype_is_float64",
    "exact_identity",
    "shape_is_15_by_15",
    "warning_count",
}


def _validate_runtime_identity(value: Any) -> None:
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path.is_symlink() or not path.is_file():
        raise ProbeTrainingArtifactError("frozen v2 contract is missing")
    if sha256_file(path) != EXPECTED_PROBE_CONTRACT_SHA256:
        raise ProbeTrainingArtifactError("frozen v2 contract bytes differ")
    contract = _load_json(path, "frozen v2 contract runtime policy")
    if (
        not isinstance(value, Mapping)
        or canonical_json_bytes(value)
        != canonical_json_bytes(contract.get("runtime_policy"))
    ):
        raise ProbeTrainingArtifactError("v2 runtime identity differs")


def _validate_warning_metadata(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("preflight warning must be an object")
    _require_exact_keys(
        value,
        {
            "category",
            "message_exact",
            "message_sha256",
            "source_line",
            "source_path_normalized",
        },
        "preflight warning",
    )
    category = value.get("category")
    message = value.get("message_exact")
    source_path = value.get("source_path_normalized")
    if (
        type(category) is not str
        or re.fullmatch(
            r"(?:[A-Za-z_][A-Za-z0-9_]*\.)+[A-Za-z_][A-Za-z0-9_]*",
            category,
        )
        is None
        or type(message) is not str
        or not message
        or len(message.encode("utf-8")) > 2_048
        or any(ord(character) < 32 or ord(character) == 127 for character in message)
        or value.get("message_sha256")
        != sha256(message.encode("utf-8")).hexdigest()
        or type(value.get("source_line")) is not int
        or value["source_line"] <= 0
        or type(source_path) is not str
        or not source_path
        or PurePathValidation.is_unsafe(source_path)
    ):
        raise ProbeTrainingArtifactError("preflight warning metadata differs")


class PurePathValidation:
    """Small lexical path validator kept independent from filesystem state."""

    @staticmethod
    def is_unsafe(value: str) -> bool:
        path = Path(value)
        return (
            path.is_absolute()
            or "\\" in value
            or value != path.as_posix()
            or any(part in {"", ".", ".."} for part in path.parts)
            or any(ord(character) < 32 or ord(character) == 127 for character in value)
        )


def _validate_preflight_outcome(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("preflight outcome must be an object")
    kind = value.get("kind")
    if kind == "preflight-failed-warning":
        _require_exact_keys(value, {"kind", "operation", "warning"}, "preflight outcome")
        _validate_warning_metadata(value.get("warning"))
    elif kind in {"preflight-passed", "preflight-failed-result"}:
        _require_exact_keys(value, {"checks", "kind", "operation"}, "preflight outcome")
        checks = value.get("checks")
        if not isinstance(checks, Mapping):
            raise ProbeTrainingArtifactError("preflight checks must be an object")
        _require_exact_keys(checks, _PREFLIGHT_CHECK_KEYS, "preflight checks")
        if (
            type(checks.get("warning_count")) is not int
            or checks["warning_count"] != 0
            or any(
                type(checks.get(name)) is not bool
                for name in _PREFLIGHT_CHECK_KEYS - {"warning_count"}
            )
        ):
            raise ProbeTrainingArtifactError("preflight result checks differ")
        all_true = all(
            checks[name]
            for name in _PREFLIGHT_CHECK_KEYS - {"warning_count"}
        )
        if (kind == "preflight-passed") is not all_true:
            raise ProbeTrainingArtifactError("preflight outcome/check relation differs")
    else:
        raise ProbeTrainingArtifactError("preflight outcome kind differs")
    if value.get("operation") != PREFLIGHT_OPERATION:
        raise ProbeTrainingArtifactError("preflight operation identity differs")


def _preflight_attempt_marker_value(
    *, context: ProbeV2ExecutionContext, require_production: bool
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "attempt_version": 2,
            "boundary": {
                "automatic_retry_after_marker": False,
                "identity_operation_may_start_after_marker_fsync": True,
                "production_marker_armed": False,
            },
            "contract": _contract_reference(),
            "execution_anchors": _clone_json(context.execution_anchors),
            "git_provenance": _clone_json(context.git_provenance),
            "input_anchors_sha256": context.input_anchors_sha256,
            "runtime_identity": _clone_json(context.runtime_identity),
            "scope": PREFLIGHT_ATTEMPT_SCOPE,
            "status": "preflight_boundary_armed",
        }
    )
    validate_probe_v2_preflight_marker(
        value, require_production=require_production
    )
    return value


def validate_probe_v2_preflight_marker(
    value: Any, *, require_production: bool = True
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("preflight marker must be an object")
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_number",
            "attempt_version",
            "boundary",
            "contract",
            "execution_anchors",
            "git_provenance",
            "input_anchors_sha256",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
        },
        "preflight marker",
    )
    expected_boundary = {
        "automatic_retry_after_marker": False,
        "identity_operation_may_start_after_marker_fsync": True,
        "production_marker_armed": False,
    }
    if (
        type(value.get("artifact_namespace")) is not str
        or value["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(value.get("attempt_number")) is not int
        or value["attempt_number"] != 1
        or type(value.get("attempt_version")) is not int
        or value["attempt_version"] != 2
        or not _json_value_is_exact(value.get("boundary"), expected_boundary)
        or not _json_value_is_exact(value.get("contract"), _contract_reference())
        or value.get("scope") != PREFLIGHT_ATTEMPT_SCOPE
        or value.get("status") != "preflight_boundary_armed"
        or value.get("semantic_sha256") != _semantic_sha256(value)
    ):
        raise ProbeTrainingArtifactError("preflight marker identity differs")
    _validate_execution_anchors(value.get("execution_anchors"))
    validate_probe_v2_git_provenance(value.get("git_provenance"), project_root=PROJECT_ROOT)
    _require_sha256(value.get("input_anchors_sha256"), "preflight input anchors")
    _validate_runtime_identity(value.get("runtime_identity"))
    _validate_runtime_anchor_binding(
        value.get("execution_anchors"),
        value.get("runtime_identity"),
        label="preflight marker",
    )
    if require_production:
        _validate_production_envelope_anchors(
            anchors=value["execution_anchors"],
            git_provenance=value["git_provenance"],
            input_anchors_sha256=value["input_anchors_sha256"],
            runtime_identity=value["runtime_identity"],
            label="preflight marker",
        )


def _begin_probe_v2_preflight_attempt(
    *,
    paths: ProbeV2PreflightPaths,
    context: ProbeV2ExecutionContext,
    require_production: bool,
    authorization: object,
) -> Mapping[str, Any]:
    expected = (
        _PRODUCTION_PREFLIGHT_MARKER_AUTHORIZATION
        if require_production
        else _SYNTHETIC_PREFLIGHT_AUTHORIZATION
    )
    if authorization is not expected:
        raise ProbeTrainingArtifactError("preflight marker authorization differs")
    validate_probe_v2_preflight_paths(paths, require_production=require_production)
    if any(
        path.exists() or path.is_symlink()
        for path in (
            paths.candidate_directory,
            paths.final_directory,
            paths.tracked_evidence,
        )
    ):
        raise ProbeTrainingArtifactError("preflight output already exists")
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(paths.project_root, paths.bundle_parent, "preflight parent")
    try:
        paths.candidate_directory.mkdir(mode=0o700)
    except FileExistsError:
        raise ProbeTrainingArtifactError("earlier preflight candidate blocks retry") from None
    _fsync_directory(paths.bundle_parent)
    marker = _preflight_attempt_marker_value(
        context=context, require_production=require_production
    )
    descriptor = os.open(
        paths.attempt_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(marker))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    actual = _load_json(paths.attempt_marker, "preflight marker")
    if canonical_json_bytes(actual) != canonical_json_bytes(marker):
        raise ProbeTrainingArtifactError("durable preflight marker differs")
    return marker


def _preflight_marker_reference(
    paths: ProbeV2PreflightPaths, marker: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "file_sha256": sha256_file(paths.attempt_marker),
        "relative_path": (
            f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/"
            f"{PREFLIGHT_ATTEMPT_FILE_NAME}"
        ),
        "semantic_sha256": marker["semantic_sha256"],
        "status": "preflight_boundary_armed",
    }


def build_probe_v2_preflight_report(
    *,
    marker_reference: Mapping[str, Any],
    outcome: Mapping[str, Any],
    context: ProbeV2ExecutionContext,
    require_production: bool,
) -> dict[str, Any]:
    _validate_preflight_outcome(outcome)
    value = _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_marker": _clone_json(marker_reference),
            "attempt_number": 1,
            "boundaries": dict(_PREFLIGHT_BOUNDARIES),
            "contract": _contract_reference(),
            "execution_anchors": _clone_json(context.execution_anchors),
            "git_provenance": _clone_json(context.git_provenance),
            "input_anchors_sha256": context.input_anchors_sha256,
            "outcome": _clone_json(outcome),
            "preflight_version": 2,
            "runtime_identity": _clone_json(context.runtime_identity),
            "scope": PREFLIGHT_REPORT_SCOPE,
            "status": "complete",
        }
    )
    validate_probe_v2_preflight_report(
        value, require_production=require_production
    )
    return value


def _validate_marker_reference(
    value: Any, *, expected_relative_path: str, expected_status: str
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("attempt marker reference must be an object")
    _require_exact_keys(
        value,
        {"file_sha256", "relative_path", "semantic_sha256", "status"},
        "attempt marker reference",
    )
    _require_sha256(value.get("file_sha256"), "marker file hash")
    _require_sha256(value.get("semantic_sha256"), "marker semantic hash")
    if (
        value.get("relative_path") != expected_relative_path
        or value.get("status") != expected_status
    ):
        raise ProbeTrainingArtifactError("attempt marker reference differs")


def validate_probe_v2_preflight_report(
    value: Any, *, require_production: bool = True
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("preflight report must be an object")
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_marker",
            "attempt_number",
            "boundaries",
            "contract",
            "execution_anchors",
            "git_provenance",
            "input_anchors_sha256",
            "outcome",
            "preflight_version",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
        },
        "preflight report",
    )
    if (
        type(value.get("artifact_namespace")) is not str
        or value["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(value.get("attempt_number")) is not int
        or value["attempt_number"] != 1
        or not _json_value_is_exact(value.get("boundaries"), _PREFLIGHT_BOUNDARIES)
        or not _json_value_is_exact(value.get("contract"), _contract_reference())
        or type(value.get("preflight_version")) is not int
        or value["preflight_version"] != 2
        or value.get("scope") != PREFLIGHT_REPORT_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != _semantic_sha256(value)
    ):
        raise ProbeTrainingArtifactError("preflight report identity differs")
    _validate_marker_reference(
        value.get("attempt_marker"),
        expected_relative_path=(
            f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/"
            f"{PREFLIGHT_ATTEMPT_FILE_NAME}"
        ),
        expected_status="preflight_boundary_armed",
    )
    _validate_execution_anchors(value.get("execution_anchors"))
    validate_probe_v2_git_provenance(value.get("git_provenance"), project_root=PROJECT_ROOT)
    _require_sha256(value.get("input_anchors_sha256"), "preflight input anchors")
    _validate_preflight_outcome(value.get("outcome"))
    _validate_runtime_identity(value.get("runtime_identity"))
    _validate_runtime_anchor_binding(
        value.get("execution_anchors"),
        value.get("runtime_identity"),
        label="preflight report",
    )
    if require_production:
        _validate_production_envelope_anchors(
            anchors=value["execution_anchors"],
            git_provenance=value["git_provenance"],
            input_anchors_sha256=value["input_anchors_sha256"],
            runtime_identity=value["runtime_identity"],
            label="preflight report",
        )
    from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
        ProbeTrainingV2ContractError,
        validate_probe_training_v2_result_json_safety,
    )
    try:
        validate_probe_training_v2_result_json_safety(value)
    except ProbeTrainingV2ContractError as error:
        raise ProbeTrainingArtifactError(str(error)) from error


def _preflight_report_summary(
    path: Path, report: Mapping[str, Any]
) -> ProbeV2PreflightReportSummary:
    kind = report.get("outcome", {}).get("kind")
    if kind not in {
        "preflight-passed",
        "preflight-failed-warning",
        "preflight-failed-result",
    }:
        raise ProbeTrainingArtifactError("preflight report outcome differs")
    return ProbeV2PreflightReportSummary(
        file_sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        semantic_sha256=_require_sha256(
            report.get("semantic_sha256"), "preflight report semantic hash"
        ),
        outcome_kind=kind,
    )


def verify_probe_v2_preflight_report(
    *,
    path: Path,
    context: ProbeV2ExecutionContext,
    require_current_git: bool = False,
    require_production: bool = True,
) -> ProbeV2PreflightReportSummary:
    report = _load_json(path, "preflight report")
    validate_probe_v2_preflight_report(
        report, require_production=require_production
    )
    for key, expected in (
        ("execution_anchors", context.execution_anchors),
        ("runtime_identity", context.runtime_identity),
    ):
        if canonical_json_bytes(report.get(key)) != canonical_json_bytes(expected):
            raise ProbeTrainingArtifactError(f"preflight report {key} differs")
    if (
        report.get("input_anchors_sha256") != context.input_anchors_sha256
        or report.get("contract") != _contract_reference()
    ):
        raise ProbeTrainingArtifactError("preflight report frozen anchor differs")
    if require_current_git and canonical_json_bytes(
        report.get("git_provenance")
    ) != canonical_json_bytes(context.git_provenance):
        raise ProbeTrainingArtifactError(
            "preflight recovery Git provenance differs from the active context"
        )
    return _preflight_report_summary(path, report)


def build_probe_v2_preflight_evidence(
    *,
    report: Mapping[str, Any],
    final_report_path: Path,
    project_root: Path,
    require_production: bool,
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": report["artifact_namespace"],
            "attempt_marker": report["attempt_marker"],
            "attempt_number": report["attempt_number"],
            "boundaries": report["boundaries"],
            "contract": report["contract"],
            "evidence_version": 2,
            "execution_anchors": report["execution_anchors"],
            "git_provenance": report["git_provenance"],
            "input_anchors_sha256": report["input_anchors_sha256"],
            "outcome": report["outcome"],
            "runtime_identity": report["runtime_identity"],
            "scope": PREFLIGHT_EVIDENCE_SCOPE,
            "status": "recorded",
            "terminal_report": {
                "file_sha256": sha256_file(final_report_path),
                "relative_path": (
                    f"{PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/"
                    f"{PREFLIGHT_REPORT_FILE_NAME}"
                ),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": final_report_path.stat().st_size,
            },
        }
    )
    validate_probe_v2_preflight_evidence(
        value, require_production=require_production
    )
    return value


def validate_probe_v2_preflight_evidence(
    value: Any, *, require_production: bool = True
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("preflight evidence must be an object")
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_marker",
            "attempt_number",
            "boundaries",
            "contract",
            "evidence_version",
            "execution_anchors",
            "git_provenance",
            "input_anchors_sha256",
            "outcome",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
            "terminal_report",
        },
        "preflight evidence",
    )
    if (
        type(value.get("artifact_namespace")) is not str
        or value["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(value.get("attempt_number")) is not int
        or value["attempt_number"] != 1
        or not _json_value_is_exact(value.get("boundaries"), _PREFLIGHT_BOUNDARIES)
        or not _json_value_is_exact(value.get("contract"), _contract_reference())
        or type(value.get("evidence_version")) is not int
        or value["evidence_version"] != 2
        or value.get("scope") != PREFLIGHT_EVIDENCE_SCOPE
        or value.get("status") != "recorded"
        or value.get("semantic_sha256") != _semantic_sha256(value)
    ):
        raise ProbeTrainingArtifactError("preflight evidence identity differs")
    _validate_marker_reference(
        value.get("attempt_marker"),
        expected_relative_path=(
            f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/"
            f"{PREFLIGHT_ATTEMPT_FILE_NAME}"
        ),
        expected_status="preflight_boundary_armed",
    )
    _validate_execution_anchors(value.get("execution_anchors"))
    validate_probe_v2_git_provenance(value.get("git_provenance"), project_root=PROJECT_ROOT)
    _require_sha256(value.get("input_anchors_sha256"), "preflight input anchors")
    _validate_preflight_outcome(value.get("outcome"))
    _validate_runtime_identity(value.get("runtime_identity"))
    _validate_runtime_anchor_binding(
        value.get("execution_anchors"),
        value.get("runtime_identity"),
        label="preflight evidence",
    )
    if require_production:
        _validate_production_envelope_anchors(
            anchors=value["execution_anchors"],
            git_provenance=value["git_provenance"],
            input_anchors_sha256=value["input_anchors_sha256"],
            runtime_identity=value["runtime_identity"],
            label="preflight evidence",
        )
    terminal = value.get("terminal_report")
    if not isinstance(terminal, Mapping):
        raise ProbeTrainingArtifactError("terminal report reference is missing")
    _require_exact_keys(
        terminal,
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"},
        "terminal report reference",
    )
    _require_sha256(terminal.get("file_sha256"), "terminal report file hash")
    _require_sha256(terminal.get("semantic_sha256"), "terminal report semantic hash")
    if (
        terminal.get("relative_path")
        != f"{PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/{PREFLIGHT_REPORT_FILE_NAME}"
        or type(terminal.get("size_bytes")) is not int
        or terminal["size_bytes"] <= 0
    ):
        raise ProbeTrainingArtifactError("terminal report reference differs")


def verify_probe_v2_preflight_evidence(
    *, paths: ProbeV2PreflightPaths, context: ProbeV2ExecutionContext
) -> ProbeV2PreflightEvidenceSummary:
    require_production = (
        paths.project_root.resolve(strict=False) == PROJECT_ROOT.resolve()
    )
    validate_probe_v2_preflight_paths(
        paths, require_production=require_production
    )
    _ensure_no_preflight_orphans(paths)
    if paths.candidate_directory.exists() or paths.candidate_directory.is_symlink():
        raise ProbeTrainingArtifactError("preflight candidate blocks verification")
    if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
        raise ProbeTrainingArtifactError("preflight final output is not a directory")
    if {entry.name for entry in paths.final_directory.iterdir()} != {
        PREFLIGHT_REPORT_FILE_NAME
    }:
        raise ProbeTrainingArtifactError("preflight final inventory differs")
    report_summary = verify_probe_v2_preflight_report(
        path=paths.final_report,
        context=context,
        require_production=require_production,
    )
    report = _load_json(paths.final_report, "preflight final report")
    expected = build_probe_v2_preflight_evidence(
        report=report,
        final_report_path=paths.final_report,
        project_root=paths.project_root,
        require_production=require_production,
    )
    actual = _load_json(paths.tracked_evidence, "preflight evidence")
    validate_probe_v2_preflight_evidence(
        actual, require_production=require_production
    )
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeTrainingArtifactError("preflight evidence differs from report")
    return ProbeV2PreflightEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=_require_sha256(
            actual.get("semantic_sha256"), "preflight evidence semantic hash"
        ),
        report=report_summary,
    )


def _preflight_candidate_inventory(paths: ProbeV2PreflightPaths) -> set[str]:
    if paths.candidate_directory.is_symlink() or not paths.candidate_directory.is_dir():
        raise ProbeTrainingArtifactError("preflight candidate is not a directory")
    return {entry.name for entry in paths.candidate_directory.iterdir()}


def _ensure_no_preflight_orphans(paths: ProbeV2PreflightPaths) -> None:
    if paths.bundle_parent.exists():
        for entry in paths.bundle_parent.iterdir():
            if (
                entry.name.startswith(".linear_probe_v2_preflight")
                and entry != paths.candidate_directory
            ):
                raise ProbeTrainingArtifactError("preflight orphan requires inspection")
    if paths.tracked_evidence.parent.exists():
        prefix = f".{paths.tracked_evidence.name}."
        for entry in paths.tracked_evidence.parent.iterdir():
            if entry.name.startswith(prefix) and entry.name.endswith(".candidate"):
                raise ProbeTrainingArtifactError("preflight evidence orphan requires inspection")


def _production_training_state_present() -> bool:
    """Observe production training leaves without importing or running numerics."""

    paths = ProbeTrainingArtifactPaths.production(PROJECT_ROOT)
    direct = (
        paths.candidate_bundle,
        paths.final_bundle,
        paths.tracked_evidence,
    )
    if any(path.exists() or path.is_symlink() for path in direct):
        return True
    if paths.bundle_parent.exists() and any(
        entry.name.startswith(".linear_probe_v2")
        for entry in paths.bundle_parent.iterdir()
    ):
        return True
    if paths.tracked_evidence.parent.exists():
        prefix = f".{paths.tracked_evidence.name}."
        if any(
            entry.name.startswith(prefix) and entry.name.endswith(".candidate")
            for entry in paths.tracked_evidence.parent.iterdir()
        ):
            return True
    return False


def inspect_probe_v2_preflight_state(
    *,
    paths: ProbeV2PreflightPaths,
    context: ProbeV2ExecutionContext,
    require_production: bool,
) -> ProbeV2PreflightResumeDecision:
    validate_probe_v2_preflight_paths(paths, require_production=require_production)
    _ensure_no_preflight_orphans(paths)
    candidate = paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    final = paths.final_directory.exists() or paths.final_directory.is_symlink()
    evidence = paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    if candidate:
        # Every candidate/orphan state is terminal.  Even a complete report may
        # only be published by the same transaction before returning.
        raise ProbeTrainingArtifactError("preflight candidate blocks every retry")
    if not final and not evidence:
        if require_production and _production_training_state_present():
            raise ProbeTrainingArtifactError(
                "production training state exists before a passed preflight"
            )
        return ProbeV2PreflightResumeDecision("start", "all preflight outputs are absent")
    if evidence and not final:
        raise ProbeTrainingArtifactError("preflight evidence exists without final report")
    if not paths.final_directory.is_dir() or paths.final_directory.is_symlink():
        raise ProbeTrainingArtifactError("preflight final output is not a directory")
    if {entry.name for entry in paths.final_directory.iterdir()} != {PREFLIGHT_REPORT_FILE_NAME}:
        raise ProbeTrainingArtifactError("preflight final inventory differs")
    report = verify_probe_v2_preflight_report(
        path=paths.final_report,
        context=context,
        require_current_git=not evidence,
        require_production=require_production,
    )
    if not evidence:
        if require_production and _production_training_state_present():
            raise ProbeTrainingArtifactError(
                "production training state exists before preflight evidence"
            )
        return ProbeV2PreflightResumeDecision(
            "finalize_evidence", "verified final report lacks evidence"
        )
    verified = verify_probe_v2_preflight_evidence(paths=paths, context=context)
    if verified.report != report:
        raise ProbeTrainingArtifactError("preflight report/evidence summaries differ")
    if (
        require_production
        and verified.report.outcome_kind != "preflight-passed"
        and _production_training_state_present()
    ):
        raise ProbeTrainingArtifactError(
            "production training state exists after a failed preflight"
        )
    return ProbeV2PreflightResumeDecision("skip", "preflight report and evidence are exact")


def _write_preflight_candidate_report(
    *,
    paths: ProbeV2PreflightPaths,
    report: Mapping[str, Any],
    require_production: bool,
) -> ProbeV2PreflightReportSummary:
    if _preflight_candidate_inventory(paths) != {PREFLIGHT_ATTEMPT_FILE_NAME}:
        raise ProbeTrainingArtifactError("preflight candidate is partial before report")
    descriptor = os.open(
        paths.candidate_report, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(report))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_directory)
    actual = _load_json(paths.candidate_report, "preflight candidate report")
    validate_probe_v2_preflight_report(
        actual, require_production=require_production
    )
    return _preflight_report_summary(paths.candidate_report, actual)


def _publish_preflight_candidate(
    *,
    paths: ProbeV2PreflightPaths,
    context: ProbeV2ExecutionContext,
    require_production: bool,
) -> ProbeV2PreflightReportSummary:
    if _preflight_candidate_inventory(paths) != {
        PREFLIGHT_ATTEMPT_FILE_NAME,
        PREFLIGHT_REPORT_FILE_NAME,
    }:
        raise ProbeTrainingArtifactError("preflight candidate is not publishable")
    marker = _load_json(paths.attempt_marker, "preflight marker before publish")
    validate_probe_v2_preflight_marker(
        marker, require_production=require_production
    )
    report = _load_json(paths.candidate_report, "preflight report before publish")
    verify_probe_v2_preflight_report(
        path=paths.candidate_report,
        context=context,
        require_current_git=True,
        require_production=require_production,
    )
    if report.get("attempt_marker") != _preflight_marker_reference(paths, marker):
        raise ProbeTrainingArtifactError("preflight report marker reference differs")
    for report_key, marker_key in (
        ("execution_anchors", "execution_anchors"),
        ("git_provenance", "git_provenance"),
        ("input_anchors_sha256", "input_anchors_sha256"),
        ("runtime_identity", "runtime_identity"),
    ):
        if canonical_json_bytes(report.get(report_key)) != canonical_json_bytes(
            marker.get(marker_key)
        ):
            raise ProbeTrainingArtifactError(
                f"preflight report/marker {report_key} differs"
            )
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.bundle_parent)
    return verify_probe_v2_preflight_report(
        path=paths.final_report,
        context=context,
        require_current_git=True,
        require_production=require_production,
    )


def _write_json_evidence_no_clobber(
    *,
    path: Path,
    project_root: Path,
    value: Mapping[str, Any],
    verifier: Callable[[Path], Any],
) -> Any:
    payload = _json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(project_root, path.parent, "evidence parent")
    if path.exists() or path.is_symlink():
        existing = verifier(path)
        if path.read_bytes() != payload:
            raise ProbeTrainingArtifactError("existing evidence formatting differs")
        return existing
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".candidate",
        delete=False,
    ) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.fsync(temporary.fileno())
        candidate = Path(temporary.name)
    try:
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError:
        raise ProbeTrainingArtifactError("competing evidence appeared") from None
    _fsync_directory(path.parent)
    candidate.unlink()
    _fsync_directory(path.parent)
    return verifier(path)


def _write_preflight_evidence(
    *,
    paths: ProbeV2PreflightPaths,
    context: ProbeV2ExecutionContext,
    require_production: bool,
) -> ProbeV2PreflightEvidenceSummary:
    report = _load_json(paths.final_report, "preflight final report")
    evidence = build_probe_v2_preflight_evidence(
        report=report,
        final_report_path=paths.final_report,
        project_root=paths.project_root,
        require_production=require_production,
    )
    return _write_json_evidence_no_clobber(
        path=paths.tracked_evidence,
        project_root=paths.project_root,
        value=evidence,
        verifier=lambda _path: verify_probe_v2_preflight_evidence(
            paths=paths, context=context
        ),
    )


class _CapturedPreflightWarning(BaseException):
    def __init__(self, metadata: Mapping[str, Any]):
        super().__init__("preflight warning captured")
        self.metadata = dict(metadata)


def _normalize_warning_source(filename: str) -> str:
    source = Path(filename)
    if source.is_absolute():
        try:
            source = source.relative_to(PROJECT_ROOT)
        except ValueError:
            source = Path("external") / source.name
    normalized = source.as_posix()
    if PurePathValidation.is_unsafe(normalized):
        raise ProbeTrainingArtifactError("warning source path is unsafe")
    return normalized


def _warning_metadata(
    message: Warning, category: type[Warning], filename: str, line: int
) -> dict[str, Any]:
    exact = str(message)
    value = {
        "category": f"{category.__module__}.{category.__qualname__}",
        "message_exact": exact,
        "message_sha256": sha256(exact.encode("utf-8")).hexdigest(),
        "source_line": line,
        "source_path_normalized": _normalize_warning_source(filename),
    }
    _validate_warning_metadata(value)
    return value


def _issue_production_preflight_numeric_authorization(
    *, paths: ProbeV2PreflightPaths, marker: Mapping[str, Any]
) -> _ProductionPreflightNumericAuthorization:
    validate_probe_v2_preflight_paths(paths, require_production=True)
    if _preflight_candidate_inventory(paths) != {PREFLIGHT_ATTEMPT_FILE_NAME}:
        raise ProbeTrainingArtifactError(
            "production preflight numeric authorization requires marker-only state"
        )
    actual = _load_json(paths.attempt_marker, "preflight marker authorization")
    validate_probe_v2_preflight_marker(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(marker):
        raise ProbeTrainingArtifactError(
            "production preflight numeric authorization marker differs"
        )
    return _ProductionPreflightNumericAuthorization(
        marker_file_sha256=sha256_file(paths.attempt_marker),
        marker_semantic_sha256=_require_sha256(
            actual.get("semantic_sha256"), "preflight marker semantic hash"
        ),
    )


def _execute_production_identity_preflight(
    *, authorization: object
) -> Mapping[str, Any]:
    """Execute the exact identity15 operation; only production transaction owns token."""

    if not isinstance(authorization, _ProductionPreflightNumericAuthorization):
        raise ProbeTrainingArtifactError("production identity authorization differs")
    paths = ProbeV2PreflightPaths.production(PROJECT_ROOT)
    if _preflight_candidate_inventory(paths) != {PREFLIGHT_ATTEMPT_FILE_NAME}:
        raise ProbeTrainingArtifactError(
            "production identity authorization marker state differs"
        )
    marker = _load_json(paths.attempt_marker, "preflight numeric marker")
    validate_probe_v2_preflight_marker(marker)
    if (
        sha256_file(paths.attempt_marker) != authorization.marker_file_sha256
        or marker.get("semantic_sha256")
        != authorization.marker_semantic_sha256
    ):
        raise ProbeTrainingArtifactError("production identity marker binding differs")

    def showwarning(
        message: Warning,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        del file, line
        raise _CapturedPreflightWarning(
            _warning_metadata(message, category, filename, lineno)
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always", Warning)
            warnings.showwarning = showwarning
            left = np.identity(15, dtype=np.float64)
            right = np.identity(15, dtype=np.float64)
            result = left @ right
            checks = {
                "all_finite": bool(np.isfinite(result).all()),
                "dtype_is_float64": result.dtype == np.float64,
                "exact_identity": bool(np.array_equal(result, left)),
                "shape_is_15_by_15": result.shape == (15, 15),
                "warning_count": 0,
            }
    except _CapturedPreflightWarning as captured:
        return {
            "kind": "preflight-failed-warning",
            "operation": PREFLIGHT_OPERATION,
            "warning": captured.metadata,
        }
    kind = "preflight-passed" if all(
        checks[name] for name in _PREFLIGHT_CHECK_KEYS - {"warning_count"}
    ) else "preflight-failed-result"
    return {"checks": checks, "kind": kind, "operation": PREFLIGHT_OPERATION}


def execute_synthetic_preflight_probe(
    operation: Callable[[], Mapping[str, bool]],
) -> Mapping[str, Any]:
    """Classify a fake/non-numeric operation without exposing identity15 capability."""

    def showwarning(
        message: Warning,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: str | None = None,
    ) -> None:
        del file, line
        raise _CapturedPreflightWarning(
            _warning_metadata(message, category, filename, lineno)
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always", Warning)
            warnings.showwarning = showwarning
            observed = operation()
    except _CapturedPreflightWarning as captured:
        return {
            "kind": "preflight-failed-warning",
            "operation": PREFLIGHT_OPERATION,
            "warning": captured.metadata,
        }
    if not isinstance(observed, Mapping) or set(observed) != {
        "all_finite",
        "dtype_is_float64",
        "exact_identity",
        "shape_is_15_by_15",
    }:
        raise ProbeTrainingArtifactError(
            "synthetic preflight must return four aggregate booleans"
        )
    if any(type(value) is not bool for value in observed.values()):
        raise ProbeTrainingArtifactError(
            "synthetic preflight aggregate checks must be booleans"
        )
    checks = {**dict(observed), "warning_count": 0}
    kind = "preflight-passed" if all(observed.values()) else "preflight-failed-result"
    outcome = {"checks": checks, "kind": kind, "operation": PREFLIGHT_OPERATION}
    _validate_preflight_outcome(outcome)
    return outcome


def _run_preflight_transaction_impl(
    *,
    paths: ProbeV2PreflightPaths,
    context: ProbeV2ExecutionContext,
    require_production: bool,
    outcome_factory: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    assert_unchanged: Callable[[], None],
) -> ProbeV2PreflightTransactionSummary:
    decision = inspect_probe_v2_preflight_state(
        paths=paths, context=context, require_production=require_production
    )
    if decision.action == "skip":
        evidence = verify_probe_v2_preflight_evidence(paths=paths, context=context)
        return ProbeV2PreflightTransactionSummary(
            "skip", evidence.report, evidence, False
        )
    if decision.action == "finalize_evidence":
        assert_unchanged()
        evidence = _write_preflight_evidence(
            paths=paths,
            context=context,
            require_production=require_production,
        )
        assert_unchanged()
        return ProbeV2PreflightTransactionSummary(
            "finalize_evidence", evidence.report, evidence, False
        )
    assert_unchanged()
    marker = _begin_probe_v2_preflight_attempt(
        paths=paths,
        context=context,
        require_production=require_production,
        authorization=(
            _PRODUCTION_PREFLIGHT_MARKER_AUTHORIZATION
            if require_production
            else _SYNTHETIC_PREFLIGHT_AUTHORIZATION
        ),
    )
    assert_unchanged()
    outcome = outcome_factory(marker)
    _validate_preflight_outcome(outcome)
    assert_unchanged()
    report = build_probe_v2_preflight_report(
        marker_reference=_preflight_marker_reference(paths, marker),
        outcome=outcome,
        context=context,
        require_production=require_production,
    )
    _write_preflight_candidate_report(
        paths=paths,
        report=report,
        require_production=require_production,
    )
    published = _publish_preflight_candidate(
        paths=paths,
        context=context,
        require_production=require_production,
    )
    assert_unchanged()
    evidence = _write_preflight_evidence(
        paths=paths,
        context=context,
        require_production=require_production,
    )
    assert_unchanged()
    return ProbeV2PreflightTransactionSummary("run", published, evidence, True)


def run_synthetic_probe_v2_preflight_transaction(
    *,
    paths: ProbeV2PreflightPaths,
    context: ProbeV2ExecutionContext,
    outcome_factory: Callable[[], Mapping[str, Any]],
    assert_unchanged: Callable[[], None] = lambda: None,
) -> ProbeV2PreflightTransactionSummary:
    """Test lifecycle with injected metadata; never accepts arrays or NumPy modules."""

    return _run_preflight_transaction_impl(
        paths=paths,
        context=context,
        require_production=False,
        outcome_factory=lambda _marker: outcome_factory(),
        assert_unchanged=assert_unchanged,
    )


def run_production_probe_v2_preflight_transaction(
    *, project_root: Path = PROJECT_ROOT
) -> ProbeV2PreflightTransactionSummary:
    """Run or evidence-finalize the exact one-shot production preflight."""

    if project_root.resolve() != PROJECT_ROOT.resolve():
        raise ProbeTrainingArtifactError("production preflight root differs")
    paths = ProbeV2PreflightPaths.production(project_root)
    if paths.final_report.exists() and not paths.final_report.is_symlink():
        context = build_probe_v2_preflight_verification_context(project_root)
    else:
        context = build_probe_v2_execution_context(project_root)

    def recapture() -> None:
        if paths.final_report.exists() and not paths.final_report.is_symlink():
            _validate_production_envelope_anchors(
                anchors=context.execution_anchors,
                git_provenance=context.git_provenance,
                input_anchors_sha256=context.input_anchors_sha256,
                runtime_identity=context.runtime_identity,
                label="preflight post-publication anchors",
            )
        else:
            _fatal_artifact_numeric_call(
                lambda: assert_probe_training_execution_anchors_unchanged(
                    context.execution_anchors,
                    project_root=project_root,
                    runtime=context.runtime_identity,
                ),
                "preflight execution-anchor state validation",
            )
        if not paths.tracked_evidence.exists():
            current_git = capture_probe_v2_git_provenance(project_root)
            if canonical_json_bytes(current_git) != canonical_json_bytes(
                context.git_provenance
            ):
                raise ProbeTrainingArtifactError("Git provenance changed during preflight")
        else:
            _assert_only_expected_evidence_dirty(
                project_root=project_root,
                evidence_path=paths.tracked_evidence,
            )
            validate_probe_v2_git_provenance(
                context.git_provenance,
                project_root=project_root,
            )

    return _run_preflight_transaction_impl(
        paths=paths,
        context=context,
        require_production=True,
        outcome_factory=lambda marker: _execute_production_identity_preflight(
            authorization=_issue_production_preflight_numeric_authorization(
                paths=paths,
                marker=marker,
            )
        ),
        assert_unchanged=recapture,
    )


def _array_sha256(value: np.ndarray) -> str:
    if not isinstance(value, np.ndarray) or not value.flags.c_contiguous:
        raise ProbeTrainingArtifactError(
            "array hashing requires an existing C-contiguous NumPy buffer"
        )
    return sha256(memoryview(value).cast("B")).hexdigest()


def build_probe_dataset_anchor(dataset: ProbeDataset) -> dict[str, Any]:
    """Bind the allowed rows without persisting task IDs or feature values."""

    def split_anchor(split: Any) -> dict[str, Any]:
        pairs = [
            {"label": int(label), "task_id": task_id}
            for task_id, label in zip(split.task_ids, split.labels, strict=True)
        ]
        return {
            "assigned_count": split.assigned_count,
            "binary_valid_count": len(split.labels),
            "feature_payload_sha256": _array_sha256(split.hidden_states),
            "id_array_sha256": sha256_bytes(canonical_json_bytes(list(split.task_ids))),
            "id_label_pairs_sha256": sha256_bytes(canonical_json_bytes(pairs)),
            "label_payload_sha256": _array_sha256(split.labels),
        }

    value = {
        "excluded_development_smoke_count": dataset.excluded_development_smoke_count,
        "source_row_count": dataset.source_row_count,
        "train": split_anchor(dataset.train),
        "unresolved_null_count": dataset.unresolved_null_count,
        "validation": split_anchor(dataset.validation),
    }
    return _with_semantic(value)


def validate_probe_dataset_anchor(
    value: Any,
    *,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> None:
    """Validate the exact raw-free dataset anchor embedded in v2 artifacts."""

    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("probe dataset anchor must be an object")
    _require_exact_keys(
        value,
        {
            "excluded_development_smoke_count",
            "semantic_sha256",
            "source_row_count",
            "train",
            "unresolved_null_count",
            "validation",
        },
        "probe dataset anchor",
    )
    if value.get("semantic_sha256") != _semantic_sha256(value):
        raise ProbeTrainingArtifactError("probe dataset semantic hash differs")
    counts: dict[str, int] = {}
    for key in (
        "excluded_development_smoke_count",
        "source_row_count",
        "unresolved_null_count",
    ):
        observed = value.get(key)
        if type(observed) is not int or observed < 0:
            raise ProbeTrainingArtifactError(f"probe dataset count differs: {key}")
        counts[key] = observed
    split_values: dict[str, Mapping[str, Any]] = {}
    for name, expected_binary in (
        ("train", policy.train_count),
        ("validation", policy.validation_count),
    ):
        split = value.get(name)
        if not isinstance(split, Mapping):
            raise ProbeTrainingArtifactError(f"probe dataset {name} must be an object")
        _require_exact_keys(
            split,
            {
                "assigned_count",
                "binary_valid_count",
                "feature_payload_sha256",
                "id_array_sha256",
                "id_label_pairs_sha256",
                "label_payload_sha256",
            },
            f"probe dataset {name}",
        )
        assigned = split.get("assigned_count")
        binary = split.get("binary_valid_count")
        if (
            type(assigned) is not int
            or assigned < 0
            or type(binary) is not int
            or binary != expected_binary
            or binary > assigned
        ):
            raise ProbeTrainingArtifactError(f"probe dataset {name} counts differ")
        for key in (
            "feature_payload_sha256",
            "id_array_sha256",
            "id_label_pairs_sha256",
            "label_payload_sha256",
        ):
            _require_sha256(split.get(key), f"probe dataset {name} {key}")
        split_values[name] = split
    if (
        split_values["train"]["assigned_count"]
        + split_values["validation"]["assigned_count"]
        + counts["excluded_development_smoke_count"]
        != counts["source_row_count"]
    ):
        raise ProbeTrainingArtifactError("probe dataset assigned counts differ")
    if policy == PRODUCTION_ARTIFACT_POLICY and (
        counts
        != {
            "excluded_development_smoke_count": 12,
            "source_row_count": 900,
            "unresolved_null_count": 121,
        }
        or split_values["train"]["assigned_count"] != 708
        or split_values["validation"]["assigned_count"] != 180
    ):
        raise ProbeTrainingArtifactError("production dataset anchor counts differ")
    _walk_forbidden_raw_keys(value)


def _validate_dataset_policy(
    dataset: ProbeDataset, policy: ProbeTrainingArtifactPolicy
) -> None:
    if len(dataset.train.labels) != policy.train_count:
        raise ProbeTrainingArtifactError("training row count differs from policy")
    if len(dataset.validation.labels) != policy.validation_count:
        raise ProbeTrainingArtifactError("validation row count differs from policy")
    for split in (dataset.train, dataset.validation):
        if split.hidden_states.shape[1] * split.hidden_states.shape[2] != policy.feature_count:
            raise ProbeTrainingArtifactError("flattened feature count differs from policy")


def _reject_production_shaped_synthetic_dataset(dataset: ProbeDataset) -> None:
    """Prevent a forged near-production policy from bypassing the one-shot gate."""

    train_shape = getattr(getattr(dataset, "train", None), "hidden_states", None)
    validation_shape = getattr(
        getattr(dataset, "validation", None), "hidden_states", None
    )
    train_shape = getattr(train_shape, "shape", ())
    validation_shape = getattr(validation_shape, "shape", ())
    try:
        production_signature = (
            len(dataset.train.labels) == PRODUCTION_ARTIFACT_POLICY.train_count
            and len(dataset.validation.labels)
            == PRODUCTION_ARTIFACT_POLICY.validation_count
            and len(train_shape) == 3
            and len(validation_shape) == 3
            and train_shape[1] * train_shape[2]
            == PRODUCTION_ARTIFACT_POLICY.feature_count
            and validation_shape[1] * validation_shape[2]
            == PRODUCTION_ARTIFACT_POLICY.feature_count
        )
    except (AttributeError, IndexError, TypeError):
        production_signature = False
    if production_signature:
        raise ProbeTrainingArtifactError(
            "production-shaped dataset requires the private production transaction"
        )


def _file_reference(path: Path, project_root: Path) -> dict[str, Any]:
    try:
        relative = path.absolute().relative_to(project_root.absolute()).as_posix()
    except ValueError:
        raise ProbeTrainingArtifactError("artifact reference escapes project root") from None
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative,
        "size_bytes": path.stat().st_size,
    }


def _metrics_json(evaluation: Any) -> dict[str, Any]:
    return evaluation.to_json_value()


def _candidate_json(candidate: FittedProbeCandidate) -> dict[str, Any]:
    score = candidate.score
    return {
        "c": candidate.c,
        "candidate_index": candidate.candidate_index,
        "n_iter": candidate.n_iter,
        "train_metrics": _metrics_json(candidate.train_evaluation),
        "validation_auroc_q12": format(
            quantize_metric_q12(score.validation_auroc), "f"
        ),
        "validation_log_loss_q12": format(
            quantize_metric_q12(score.validation_log_loss), "f"
        ),
        "validation_metrics": _metrics_json(candidate.validation_evaluation),
    }


def _checkpoint_arrays(run: ProbeTrainingRun) -> dict[str, np.ndarray]:
    return {
        "candidate_coefficients": np.ascontiguousarray(
            np.stack([item.coefficients for item in run.candidates]),
            dtype=np.float64,
        ),
        "candidate_intercepts": np.ascontiguousarray(
            [item.intercept for item in run.candidates], dtype=np.float64
        ),
        "candidate_n_iter": np.ascontiguousarray(
            [item.n_iter for item in run.candidates], dtype=np.int64
        ),
        "classes": np.ascontiguousarray(run.classes, dtype=np.int64),
        "scaler_mean": np.ascontiguousarray(run.scaler_mean, dtype=np.float64),
        "scaler_n_samples_seen": np.asarray(
            run.scaler_n_samples_seen, dtype=np.int64
        ),
        "scaler_scale": np.ascontiguousarray(run.scaler_scale, dtype=np.float64),
        "scaler_var": np.ascontiguousarray(run.scaler_var, dtype=np.float64),
    }


def _checkpoint_semantic_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    inventory = {
        name: {
            "dtype": str(value.dtype),
            "payload_sha256": _array_sha256(value),
            "shape": list(value.shape),
        }
        for name, value in sorted(arrays.items())
    }
    return sha256_bytes(canonical_json_bytes(inventory))


def _validate_checkpoint_arrays(
    arrays: Mapping[str, np.ndarray], policy: ProbeTrainingArtifactPolicy
) -> None:
    if frozenset(arrays) != CHECKPOINT_TENSOR_KEYS:
        raise ProbeTrainingArtifactError("checkpoint tensor key inventory differs")
    expected = {
        "candidate_coefficients": (np.dtype("float64"), (policy.candidate_count, policy.feature_count)),
        "candidate_intercepts": (np.dtype("float64"), (policy.candidate_count,)),
        "candidate_n_iter": (np.dtype("int64"), (policy.candidate_count,)),
        "classes": (np.dtype("int64"), (2,)),
        "scaler_mean": (np.dtype("float64"), (policy.feature_count,)),
        "scaler_n_samples_seen": (np.dtype("int64"), ()),
        "scaler_scale": (np.dtype("float64"), (policy.feature_count,)),
        "scaler_var": (np.dtype("float64"), (policy.feature_count,)),
    }
    for name, (dtype, shape) in expected.items():
        value = arrays[name]
        if value.dtype != dtype or value.shape != shape:
            raise ProbeTrainingArtifactError(f"checkpoint tensor schema differs: {name}")
        if np.issubdtype(dtype, np.floating) and not bool(np.isfinite(value).all()):
            raise ProbeTrainingArtifactError(f"checkpoint tensor is non-finite: {name}")
    if not np.array_equal(arrays["classes"], np.asarray([0, 1], dtype=np.int64)):
        raise ProbeTrainingArtifactError("checkpoint classes differ")
    if int(arrays["scaler_n_samples_seen"]) != policy.train_count:
        raise ProbeTrainingArtifactError("checkpoint scaler sample count differs")
    if bool(np.any(arrays["scaler_scale"] <= 0.0)) or bool(
        np.any(arrays["scaler_var"] < 0.0)
    ):
        raise ProbeTrainingArtifactError("checkpoint scaler state differs")
    variance = arrays["scaler_var"]
    scale = arrays["scaler_scale"]
    if not bool(np.array_equal(scale[variance == 0.0], np.ones(np.count_nonzero(variance == 0.0)))):
        raise ProbeTrainingArtifactError("zero-variance scaler scale must equal one")
    positive = variance > 0.0
    if bool(np.any(positive)) and not bool(
        np.allclose(
            scale[positive],
            np.sqrt(variance[positive]),
            rtol=1e-12,
            atol=0.0,
        )
    ):
        raise ProbeTrainingArtifactError("positive-variance scaler scale differs")
    iterations = arrays["candidate_n_iter"]
    if bool(np.any(iterations <= 0)) or bool(np.any(iterations >= policy.max_iter)):
        raise ProbeTrainingArtifactError("checkpoint candidate convergence state differs")


def _load_checkpoint(
    path: Path, policy: ProbeTrainingArtifactPolicy
) -> tuple[dict[str, np.ndarray], str]:
    if path.is_symlink() or not path.is_file():
        raise ProbeTrainingArtifactError("checkpoint is missing or not a regular file")
    try:
        with safe_open(str(path), framework="np") as source:
            if source.metadata() is not None:
                raise ProbeTrainingArtifactError("checkpoint metadata must be empty")
            if frozenset(source.keys()) != CHECKPOINT_TENSOR_KEYS:
                raise ProbeTrainingArtifactError("checkpoint tensor key inventory differs")
            arrays = {name: source.get_tensor(name) for name in source.keys()}
    except ProbeTrainingArtifactError:
        raise
    except Exception as error:
        raise ProbeTrainingArtifactError(f"checkpoint cannot be loaded: {error}") from error
    _validate_checkpoint_arrays(arrays, policy)
    return arrays, _checkpoint_semantic_sha256(arrays)


def build_probe_training_report(
    *,
    run: ProbeTrainingRun,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    checkpoint_path: Path,
    checkpoint_reference_path: Path | None = None,
    project_root: Path,
    attempt_marker_reference: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> dict[str, Any]:
    """Build the raw-free local report from one completed train-only run."""

    _validate_execution_anchors(anchors)
    _validate_dataset_policy(dataset, policy)
    arrays = _checkpoint_arrays(run)
    _validate_checkpoint_arrays(arrays, policy)
    if tuple(item.c for item in run.candidates) != policy.c_candidates:
        raise ProbeTrainingArtifactError("candidate execution order differs")
    if run.selected_candidate_index != select_candidate_index(
        tuple(item.score for item in run.candidates)
    ):
        raise ProbeTrainingArtifactError("selected candidate differs")
    expected_reference = ProbeTrainingArtifactPaths.production(
        project_root
    ).final_checkpoint.absolute()
    observed_reference = (
        expected_reference
        if checkpoint_reference_path is None
        else checkpoint_reference_path.absolute()
    )
    if observed_reference != expected_reference:
        raise ProbeTrainingArtifactError("checkpoint report reference is not fixed")
    checkpoint = _file_reference(checkpoint_path, project_root)
    checkpoint["relative_path"] = expected_reference.relative_to(
        project_root.absolute()
    ).as_posix()
    checkpoint["semantic_sha256"] = _checkpoint_semantic_sha256(arrays)
    selected = run.selected_candidate
    value = {
        "anchors": dict(anchors),
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "attempt_marker": _clone_json(attempt_marker_reference),
        "boundaries": {
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "predictions_persisted": False,
            "probe_training_performed": True,
            "raw_text_persisted": False,
            "strict_replay_uses_saved_parameters_without_fit": True,
        },
        "candidates": [_candidate_json(item) for item in run.candidates],
        "checkpoint": checkpoint,
        "contract": _contract_reference(),
        "dataset": build_probe_dataset_anchor(dataset),
        "git_provenance": _clone_json(git_provenance),
        "persistence": {
            "candidate_parameter_sets_persisted": len(run.candidates),
            "checkpoint_format": "safetensors-no-pickle-or-joblib",
            "metadata_empty": True,
            "per_row_values_persisted": False,
            "single_train_fitted_scaler_persisted": True,
        },
        "preflight": _clone_json(preflight),
        "report_version": 2,
        "runtime_identity": _clone_json(anchors["probe_environment"]),
        "scope": REPORT_SCOPE,
        "selection": {
            "selected_c": selected.c,
            "selected_candidate_index": run.selected_candidate_index,
            "validation_auroc_q12": format(
                quantize_metric_q12(selected.score.validation_auroc), "f"
            ),
            "validation_log_loss_q12": format(
                quantize_metric_q12(selected.score.validation_log_loss), "f"
            ),
        },
        "status": "complete",
    }
    result = _with_semantic(value)
    _walk_forbidden_raw_keys(result)
    return result


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def _rebuild_probe_training_run_without_fit_unchecked(
    *,
    arrays: Mapping[str, np.ndarray],
    dataset: ProbeDataset,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingRun:
    """Replay all predictions/metrics from persisted state without estimator fit."""

    _validate_checkpoint_arrays(arrays, policy)
    _validate_dataset_policy(dataset, policy)
    train = flatten_hidden_states(dataset.train.hidden_states)
    validation = flatten_hidden_states(dataset.validation.hidden_states)
    mean = arrays["scaler_mean"]
    scale = arrays["scaler_scale"]
    train_scaled = (train - mean) / scale
    validation_scaled = (validation - mean) / scale
    if not bool(np.isfinite(train_scaled).all()) or not bool(
        np.isfinite(validation_scaled).all()
    ):
        raise ProbeTrainingArtifactError("replayed scaled features are non-finite")
    candidates: list[FittedProbeCandidate] = []
    for index, c_value in enumerate(policy.c_candidates):
        coefficient = arrays["candidate_coefficients"][index]
        intercept = float(arrays["candidate_intercepts"][index])
        train_logits = train_scaled @ coefficient + intercept
        validation_logits = validation_scaled @ coefficient + intercept
        train_p1 = _stable_sigmoid(train_logits)
        validation_p1 = _stable_sigmoid(validation_logits)
        if not all(
            bool(np.isfinite(value).all())
            for value in (train_logits, validation_logits, train_p1, validation_p1)
        ):
            raise ProbeTrainingArtifactError("replayed predictions are non-finite")
        candidates.append(
            FittedProbeCandidate(
                candidate_index=index,
                c=c_value,
                coefficients=np.ascontiguousarray(coefficient).copy(),
                intercept=intercept,
                n_iter=int(arrays["candidate_n_iter"][index]),
                train_evaluation=evaluate_split(
                    dataset.train, train_logits, train_p1
                ),
                validation_evaluation=evaluate_split(
                    dataset.validation, validation_logits, validation_p1
                ),
            )
        )
    selected = select_candidate_index(tuple(item.score for item in candidates))
    return ProbeTrainingRun(
        scaler_mean=np.ascontiguousarray(arrays["scaler_mean"]).copy(),
        scaler_var=np.ascontiguousarray(arrays["scaler_var"]).copy(),
        scaler_scale=np.ascontiguousarray(arrays["scaler_scale"]).copy(),
        scaler_n_samples_seen=int(arrays["scaler_n_samples_seen"]),
        classes=np.ascontiguousarray(arrays["classes"]).copy(),
        candidates=tuple(candidates),
        selected_candidate_index=selected,
    )


def rebuild_probe_training_run_without_fit(
    *,
    arrays: Mapping[str, np.ndarray],
    dataset: ProbeDataset,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingRun:
    """Replay under an all-warning-fatal scope, without estimator fitting."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return _rebuild_probe_training_run_without_fit_unchecked(
                arrays=arrays, dataset=dataset, policy=policy
            )
    except Warning as warning:
        raise ProbeTrainingArtifactError(
            f"strict replay emitted fatal {type(warning).__name__}"
        ) from None


def _validate_binary_metrics_json(
    value: Any,
    label: str,
    *,
    expected_assigned_count: int,
    expected_labels: Sequence[int],
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError(f"{label} must be an object")
    _require_exact_keys(value, _BINARY_METRICS_KEYS, label)
    labels = tuple(expected_labels)
    if (
        type(expected_assigned_count) is not int
        or expected_assigned_count < len(labels)
        or any(type(item) is not int or item not in {0, 1} for item in labels)
    ):
        raise ProbeTrainingArtifactError(f"{label} dataset expectation differs")
    confusion = value.get("confusion_tn_fp_fn_tp")
    if (
        not isinstance(confusion, list)
        or len(confusion) != 4
        or any(type(item) is not int or item < 0 for item in confusion)
    ):
        raise ProbeTrainingArtifactError(f"{label} confusion schema differs")
    reasons = value.get("undefined_reasons")
    allowed_reason_keys = {
        "auroc",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "specificity",
    }
    allowed_reason_values = {
        "undefined-one-class-subgroup",
        "undefined-zero-denominator",
    }
    if (
        not isinstance(reasons, Mapping)
        or not set(reasons).issubset(allowed_reason_keys)
        or any(
            type(reason) is not str or reason not in allowed_reason_values
            for reason in reasons.values()
        )
    ):
        raise ProbeTrainingArtifactError(f"{label} undefined reasons differ")
    for metric_key in allowed_reason_keys:
        if (value.get(metric_key) is None) != (metric_key in reasons):
            raise ProbeTrainingArtifactError(
                f"{label} undefined reason presence differs: {metric_key}"
            )
    if (
        type(value.get("assigned_count")) is not int
        or value["assigned_count"] != expected_assigned_count
        or type(value.get("binary_valid_count")) is not int
        or value["binary_valid_count"] != len(labels)
    ):
        raise ProbeTrainingArtifactError(f"{label} count differs")

    always_defined = {
        "accuracy",
        "binary_coverage",
        "log_loss",
        "majority_class_accuracy_baseline",
        "prevalence",
    }
    nullable = allowed_reason_keys
    for key in always_defined | nullable:
        item = value.get(key)
        if item is None and key in nullable:
            continue
        if type(item) is not float or not math.isfinite(item):
            raise ProbeTrainingArtifactError(f"{label} metric differs: {key}")
    for key in (
        "accuracy",
        "auroc",
        "balanced_accuracy",
        "binary_coverage",
        "f1",
        "majority_class_accuracy_baseline",
        "precision",
        "prevalence",
        "recall",
        "specificity",
    ):
        item = value.get(key)
        if item is not None and not 0.0 <= item <= 1.0:
            raise ProbeTrainingArtifactError(f"{label} bounded metric differs: {key}")
    if value["log_loss"] < 0.0:
        raise ProbeTrainingArtifactError(f"{label} log loss differs")

    row_count = len(labels)
    if row_count == 0 or expected_assigned_count == 0:
        raise ProbeTrainingArtifactError(
            f"{label} zero-row aggregate is outside the frozen result schema"
        )
    tn, fp, fn, tp = confusion
    zero_count = sum(item == 0 for item in labels)
    one_count = row_count - zero_count
    if (
        tn + fp + fn + tp != row_count
        or tn + fp != zero_count
        or fn + tp != one_count
    ):
        raise ProbeTrainingArtifactError(f"{label} confusion/count relation differs")

    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    specificity = None if tn + fp == 0 else tn / (tn + fp)
    balanced = (
        None
        if recall is None or specificity is None
        else (recall + specificity) / 2.0
    )
    f1 = None if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    expected_metrics = {
        "accuracy": (tn + tp) / row_count,
        "balanced_accuracy": balanced,
        "binary_coverage": row_count / expected_assigned_count,
        "f1": f1,
        "majority_class_accuracy_baseline": max(zero_count, one_count) / row_count,
        "precision": precision,
        "prevalence": one_count / row_count,
        "recall": recall,
        "specificity": specificity,
    }
    for key, expected in expected_metrics.items():
        if not _json_value_is_exact(value.get(key), expected):
            raise ProbeTrainingArtifactError(
                f"{label} derived metric differs: {key}"
            )
    expected_reasons: dict[str, str] = {}
    for key, expected in (
        ("precision", precision),
        ("recall", recall),
        ("specificity", specificity),
        ("balanced_accuracy", balanced),
        ("f1", f1),
    ):
        if expected is None:
            expected_reasons[key] = "undefined-zero-denominator"
    if zero_count == 0 or one_count == 0:
        expected_reasons["auroc"] = "undefined-one-class-subgroup"
        if value.get("auroc") is not None:
            raise ProbeTrainingArtifactError(f"{label} one-class AUROC differs")
    elif value.get("auroc") is None:
        raise ProbeTrainingArtifactError(f"{label} two-class AUROC differs")
    if not _json_value_is_exact(reasons, expected_reasons):
        raise ProbeTrainingArtifactError(f"{label} undefined reasons differ")


def _split_labels(split: ProbeSplitData) -> tuple[int, ...]:
    labels = tuple(int(item) for item in split.labels)
    if any(item not in {0, 1} for item in labels):
        raise ProbeTrainingArtifactError("probe split labels differ")
    return labels


def _validate_split_evaluation_json(
    value: Any, label: str, *, split: ProbeSplitData
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError(f"{label} must be an object")
    _require_exact_keys(value, _SPLIT_EVALUATION_KEYS, label)
    labels = _split_labels(split)
    _validate_binary_metrics_json(
        value.get("overall"),
        f"{label} overall",
        expected_assigned_count=split.assigned_count,
        expected_labels=labels,
    )
    subgroups = value.get("subgroups")
    expected_groups = split.assigned_group_counts
    if not isinstance(subgroups, list) or len(subgroups) != len(expected_groups):
        raise ProbeTrainingArtifactError(f"{label} subgroup inventory differs")
    metadata = {
        "category": split.categories,
        "environment": split.environments,
        "difficulty": split.difficulties,
    }
    dimension_order = {name: index for index, name in enumerate(metadata)}
    expected_identities: list[tuple[str, str]] = []
    for group in expected_groups:
        if (
            type(group.dimension) is not str
            or group.dimension not in metadata
            or type(group.value) is not str
            or not group.value
            or type(group.assigned_count) is not int
            or group.assigned_count < 0
        ):
            raise ProbeTrainingArtifactError(f"{label} dataset subgroup differs")
        expected_identities.append((group.dimension, group.value))
    if expected_identities != sorted(
        expected_identities,
        key=lambda item: (dimension_order[item[0]], item[1]),
    ) or len(expected_identities) != len(set(expected_identities)):
        raise ProbeTrainingArtifactError(f"{label} dataset subgroup order differs")
    for dimension, values in metadata.items():
        groups = tuple(
            group for group in expected_groups if group.dimension == dimension
        )
        if (
            sum(group.assigned_count for group in groups) != split.assigned_count
            or not set(values).issubset({group.value for group in groups})
        ):
            raise ProbeTrainingArtifactError(
                f"{label} dataset subgroup coverage differs: {dimension}"
            )
    for index, (subgroup, expected_group) in enumerate(
        zip(subgroups, expected_groups, strict=True)
    ):
        if not isinstance(subgroup, Mapping):
            raise ProbeTrainingArtifactError(f"{label} subgroup must be an object")
        _require_exact_keys(
            subgroup, _SUBGROUP_METRICS_KEYS, f"{label} subgroup {index}"
        )
        if (
            not _json_value_is_exact(
                {
                    "dimension": subgroup.get("dimension"),
                    "value": subgroup.get("value"),
                },
                {
                    "dimension": expected_group.dimension,
                    "value": expected_group.value,
                },
            )
        ):
            raise ProbeTrainingArtifactError(f"{label} subgroup identity differs")
        values = metadata[expected_group.dimension]
        group_labels = tuple(
            labels[index]
            for index, observed in enumerate(values)
            if observed == expected_group.value
        )
        _validate_binary_metrics_json(
            subgroup.get("metrics"),
            f"{label} subgroup {index} metrics",
            expected_assigned_count=expected_group.assigned_count,
            expected_labels=group_labels,
        )


def _validate_file_reference(
    value: Any, *, label: str, expected_relative_path: str | None = None
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError(f"{label} must be an object")
    _require_exact_keys(
        value,
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"},
        label,
    )
    _require_sha256(value.get("file_sha256"), f"{label} file hash")
    _require_sha256(value.get("semantic_sha256"), f"{label} semantic hash")
    if (
        type(value.get("relative_path")) is not str
        or PurePathValidation.is_unsafe(value["relative_path"])
        or (
            expected_relative_path is not None
            and value["relative_path"] != expected_relative_path
        )
        or type(value.get("size_bytes")) is not int
        or value["size_bytes"] <= 0
    ):
        raise ProbeTrainingArtifactError(f"{label} reference differs")


def _validate_preflight_gate_reference(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("preflight gate reference must be an object")
    _require_exact_keys(value, {"evidence", "outcome", "report"}, "preflight gate")
    if value.get("outcome") != "preflight-passed":
        raise ProbeTrainingArtifactError("preflight gate did not pass")
    _validate_file_reference(
        value.get("report"),
        label="preflight report reference",
        expected_relative_path=(
            f"{PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/"
            f"{PREFLIGHT_REPORT_FILE_NAME}"
        ),
    )
    _validate_file_reference(
        value.get("evidence"),
        label="preflight evidence reference",
        expected_relative_path=PREFLIGHT_EVIDENCE_RELATIVE_PATH,
    )


def _validate_report_structure(
    report: Mapping[str, Any],
    *,
    checkpoint_path: Path,
    checkpoint_reference_path: Path,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy,
    project_root: Path,
) -> ProbeTrainingBundleSummary:
    _require_exact_keys(
        report,
        {
            "anchors",
            "artifact_namespace",
            "attempt_marker",
            "boundaries",
            "candidates",
            "checkpoint",
            "contract",
            "dataset",
            "git_provenance",
            "persistence",
            "preflight",
            "report_version",
            "runtime_identity",
            "scope",
            "selection",
            "semantic_sha256",
            "status",
        },
        "probe report",
    )
    if (
        type(report.get("artifact_namespace")) is not str
        or report["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(report.get("report_version")) is not int
        or report["report_version"] != 2
        or report.get("scope") != REPORT_SCOPE
        or report.get("status") != "complete"
        or report.get("semantic_sha256") != _semantic_sha256(report)
        or not _json_value_is_exact(report.get("contract"), _contract_reference())
    ):
        raise ProbeTrainingArtifactError("probe report envelope differs")
    _walk_forbidden_raw_keys(report)
    from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
        ProbeTrainingV2ContractError,
        validate_probe_training_v2_result_json_safety,
    )
    try:
        validate_probe_training_v2_result_json_safety(report)
    except ProbeTrainingV2ContractError as error:
        raise ProbeTrainingArtifactError(str(error)) from error
    _validate_marker_reference(
        report.get("attempt_marker"),
        expected_relative_path=(
            f"experiments/local/phase1h/qwen3_1_7b/"
            f"{CANDIDATE_DIRECTORY_NAME}/{ATTEMPT_FILE_NAME}"
        ),
        expected_status="fit_boundary_armed",
    )
    validate_probe_v2_git_provenance(
        report.get("git_provenance"), project_root=PROJECT_ROOT
    )
    _validate_preflight_gate_reference(report.get("preflight"))
    if project_root.resolve(strict=False) == PROJECT_ROOT.resolve():
        report_git = report.get("git_provenance")
        if not isinstance(report_git, Mapping):
            raise ProbeTrainingArtifactError("probe report Git provenance is missing")
        current_context = _build_probe_v2_context_with_stored_git(
            stored_git_provenance=report_git,
            allowed_dirty_evidence=(
                ProbeTrainingArtifactPaths.production(PROJECT_ROOT).tracked_evidence
            ),
            project_root=PROJECT_ROOT,
        )
        current_preflight = build_verified_probe_v2_preflight_gate_reference(
            context=current_context,
            project_root=PROJECT_ROOT,
        )
        if canonical_json_bytes(report.get("preflight")) != canonical_json_bytes(
            current_preflight
        ):
            raise ProbeTrainingArtifactError(
                "probe report preflight differs from the current passed gate"
            )
    if canonical_json_bytes(report.get("anchors")) != canonical_json_bytes(anchors):
        raise ProbeTrainingArtifactError("probe report execution anchors differ")
    _validate_runtime_identity(report.get("runtime_identity"))
    if canonical_json_bytes(report.get("runtime_identity")) != canonical_json_bytes(
        anchors.get("probe_environment")
    ):
        raise ProbeTrainingArtifactError("probe report runtime differs")
    if project_root.resolve(strict=False) == PROJECT_ROOT.resolve():
        _validate_production_envelope_anchors(
            anchors=report["anchors"],
            git_provenance=report["git_provenance"],
            input_anchors_sha256=_frozen_input_anchors_sha256(),
            runtime_identity=report["runtime_identity"],
            label="probe report",
        )
    validate_probe_dataset_anchor(report.get("dataset"), policy=policy)
    if canonical_json_bytes(report.get("dataset")) != canonical_json_bytes(
        build_probe_dataset_anchor(dataset)
    ):
        raise ProbeTrainingArtifactError("probe report dataset anchor differs")
    boundaries = report.get("boundaries")
    if not _json_value_is_exact(
        boundaries,
        {
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "predictions_persisted": False,
            "probe_training_performed": True,
            "raw_text_persisted": False,
            "strict_replay_uses_saved_parameters_without_fit": True,
        },
    ):
        raise ProbeTrainingArtifactError("probe report boundary differs")
    persistence = report.get("persistence")
    if not _json_value_is_exact(
        persistence,
        {
            "candidate_parameter_sets_persisted": policy.candidate_count,
            "checkpoint_format": "safetensors-no-pickle-or-joblib",
            "metadata_empty": True,
            "per_row_values_persisted": False,
            "single_train_fitted_scaler_persisted": True,
        },
    ):
        raise ProbeTrainingArtifactError("probe report persistence policy differs")
    arrays, checkpoint_semantic = _load_checkpoint(checkpoint_path, policy)
    checkpoint = report.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ProbeTrainingArtifactError("probe checkpoint reference is missing")
    _validate_file_reference(
        checkpoint,
        label="probe checkpoint reference",
        expected_relative_path=checkpoint_reference_path.relative_to(
            project_root
        ).as_posix(),
    )
    if checkpoint.get("file_sha256") != sha256_file(checkpoint_path):
        raise ProbeTrainingArtifactError("probe checkpoint file hash differs")
    if checkpoint.get("size_bytes") != checkpoint_path.stat().st_size:
        raise ProbeTrainingArtifactError("probe checkpoint size differs")
    if checkpoint.get("semantic_sha256") != checkpoint_semantic:
        raise ProbeTrainingArtifactError("probe checkpoint semantic hash differs")
    candidates = report.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != policy.candidate_count:
        raise ProbeTrainingArtifactError("probe report candidate count differs")
    scores: list[CandidateScore] = []
    for index, (candidate, c_value) in enumerate(
        zip(candidates, policy.c_candidates, strict=True)
    ):
        if not isinstance(candidate, Mapping):
            raise ProbeTrainingArtifactError("probe report candidate must be an object")
        _require_exact_keys(
            candidate, _CANDIDATE_REPORT_KEYS, "probe report candidate"
        )
        _validate_split_evaluation_json(
            candidate.get("train_metrics"),
            f"candidate {index} train metrics",
            split=dataset.train,
        )
        _validate_split_evaluation_json(
            candidate.get("validation_metrics"),
            f"candidate {index} validation metrics",
            split=dataset.validation,
        )
        if (
            type(candidate.get("candidate_index")) is not int
            or candidate["candidate_index"] != index
            or type(candidate.get("c")) is not float
            or candidate["c"] != c_value
            or type(candidate.get("n_iter")) is not int
            or candidate["n_iter"] != int(arrays["candidate_n_iter"][index])
            or type(candidate.get("validation_auroc_q12")) is not str
            or type(candidate.get("validation_log_loss_q12")) is not str
        ):
            raise ProbeTrainingArtifactError("probe report candidate identity differs")
        validation = candidate.get("validation_metrics")
        if not isinstance(validation, Mapping):
            raise ProbeTrainingArtifactError("candidate validation metrics are missing")
        auroc = validation.get("overall", {}).get("auroc") if isinstance(validation.get("overall"), Mapping) else None
        loss = validation.get("overall", {}).get("log_loss") if isinstance(validation.get("overall"), Mapping) else None
        try:
            score = CandidateScore(index, c_value, auroc, loss)
        except (TypeError, ValueError) as error:
            raise ProbeTrainingArtifactError("candidate selection metrics differ") from error
        if (
            candidate.get("validation_auroc_q12")
            != format(quantize_metric_q12(score.validation_auroc), "f")
            or candidate.get("validation_log_loss_q12")
            != format(quantize_metric_q12(score.validation_log_loss), "f")
        ):
            raise ProbeTrainingArtifactError("candidate Q12 metrics differ")
        scores.append(score)
    selected_index = select_candidate_index(tuple(scores))
    selection = report.get("selection")
    if not isinstance(selection, Mapping) or not _json_value_is_exact(
        selection,
        {
            "selected_c": policy.c_candidates[selected_index],
            "selected_candidate_index": selected_index,
            "validation_auroc_q12": format(
                quantize_metric_q12(scores[selected_index].validation_auroc), "f"
            ),
            "validation_log_loss_q12": format(
                quantize_metric_q12(scores[selected_index].validation_log_loss), "f"
            ),
        },
    ):
        raise ProbeTrainingArtifactError("probe report selection differs")
    return ProbeTrainingBundleSummary(
        checkpoint_sha256=sha256_file(checkpoint_path),
        checkpoint_size_bytes=checkpoint_path.stat().st_size,
        checkpoint_semantic_sha256=checkpoint_semantic,
        report_sha256="",
        report_size_bytes=0,
        report_semantic_sha256=_require_sha256(
            report.get("semantic_sha256"), "probe report semantic hash"
        ),
        selected_candidate_index=selected_index,
        selected_c=policy.c_candidates[selected_index],
    )


def _walk_forbidden_raw_keys(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower() in _FORBIDDEN_EVIDENCE_KEYS:
        raise ProbeTrainingArtifactError(f"persisted raw key is forbidden: {key}")
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise ProbeTrainingArtifactError("persisted JSON keys must be text")
            _walk_forbidden_raw_keys(child, key=child_key)
    elif isinstance(value, list):
        for child in value:
            _walk_forbidden_raw_keys(child)


def _fatal_artifact_numeric_call(operation: Callable[[], Any], label: str) -> Any:
    """Make the first Warning terminal across persistence/replay numeric work."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise ProbeTrainingArtifactError(
            f"{label} emitted fatal {type(warning).__name__}"
        ) from None


def _verify_probe_training_bundle_unchecked(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    bundle_path: Path | None = None,
) -> ProbeTrainingBundleSummary:
    """Structurally verify the exact pair without estimator fitting."""

    validate_probe_training_artifact_paths(paths)
    _validate_execution_anchors(anchors)
    _validate_dataset_policy(dataset, policy)
    bundle = paths.final_bundle if bundle_path is None else bundle_path
    if bundle_path is not None and bundle.absolute() != paths.candidate_bundle.absolute():
        raise ProbeTrainingArtifactError("probe bundle verifier path is not fixed")
    if bundle.is_symlink() or not bundle.is_dir():
        raise ProbeTrainingArtifactError("probe bundle is missing or not a directory")
    is_candidate = bundle.absolute() == paths.candidate_bundle.absolute()
    expected_names = {CHECKPOINT_FILE_NAME, REPORT_FILE_NAME}
    if is_candidate:
        expected_names.add(ATTEMPT_FILE_NAME)
    try:
        names = {entry.name for entry in bundle.iterdir()}
    except OSError as error:
        raise ProbeTrainingArtifactError("probe bundle cannot be inspected") from error
    if names != expected_names:
        raise ProbeTrainingArtifactError("probe bundle file inventory differs")
    checkpoint_path = bundle / CHECKPOINT_FILE_NAME
    report_path = bundle / REPORT_FILE_NAME
    report = _load_json(report_path, "probe report")
    if is_candidate:
        marker = _load_json(paths.attempt_marker, "candidate training marker")
        validate_probe_v2_training_marker(marker, policy=policy)
        if report.get("attempt_marker") != _training_marker_reference(paths, marker):
            raise ProbeTrainingArtifactError(
                "candidate report marker reference differs"
            )
    summary = _validate_report_structure(
        report,
        checkpoint_path=checkpoint_path,
        checkpoint_reference_path=paths.final_checkpoint,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
        project_root=paths.project_root,
    )
    checkpoint_reference = report.get("checkpoint")
    if not isinstance(checkpoint_reference, Mapping):
        raise ProbeTrainingArtifactError("checkpoint reference is missing")
    expected_relative = paths.final_checkpoint.relative_to(paths.project_root).as_posix()
    if checkpoint_reference.get("relative_path") != expected_relative:
        raise ProbeTrainingArtifactError("checkpoint reference path differs")
    return ProbeTrainingBundleSummary(
        checkpoint_sha256=summary.checkpoint_sha256,
        checkpoint_size_bytes=summary.checkpoint_size_bytes,
        checkpoint_semantic_sha256=summary.checkpoint_semantic_sha256,
        report_sha256=sha256_file(report_path),
        report_size_bytes=report_path.stat().st_size,
        report_semantic_sha256=summary.report_semantic_sha256,
        selected_candidate_index=summary.selected_candidate_index,
        selected_c=summary.selected_c,
    )


def verify_probe_training_bundle(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    bundle_path: Path | None = None,
    allowed_evidence_orphan: Path | None = None,
) -> ProbeTrainingBundleSummary:
    """Structurally verify the pair under an all-warning-fatal numeric scope."""

    if bundle_path is None:
        candidate_orphans = _bundle_orphan_candidates(paths)
        if candidate_orphans:
            raise ProbeTrainingArtifactError(
                "training candidate/orphan blocks final verification"
            )
        evidence_orphans = _evidence_orphan_candidates(paths.tracked_evidence)
        if evidence_orphans and tuple(evidence_orphans) != (
            (allowed_evidence_orphan,)
            if allowed_evidence_orphan is not None
            else ()
        ):
            raise ProbeTrainingArtifactError(
                "tracked evidence orphan blocks final verification"
            )
    return _fatal_artifact_numeric_call(
        lambda: _verify_probe_training_bundle_unchecked(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            policy=policy,
            bundle_path=bundle_path,
        ),
        "checkpoint structural verification",
    )


def _strict_replay_probe_training_unchecked(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    bundle_path: Path | None = None,
    allowed_evidence_orphan: Path | None = None,
) -> ProbeTrainingBundleSummary:
    """Recompute every metric and winner from saved arrays without fitting."""

    summary = verify_probe_training_bundle(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
        bundle_path=bundle_path,
        allowed_evidence_orphan=allowed_evidence_orphan,
    )
    bundle = paths.final_bundle if bundle_path is None else bundle_path
    arrays, _ = _load_checkpoint(bundle / CHECKPOINT_FILE_NAME, policy)
    replayed = rebuild_probe_training_run_without_fit(
        arrays=arrays, dataset=dataset, policy=policy
    )
    actual = _load_json(bundle / REPORT_FILE_NAME, "probe report")
    expected = build_probe_training_report(
        run=replayed,
        dataset=dataset,
        anchors=anchors,
        checkpoint_path=bundle / CHECKPOINT_FILE_NAME,
        checkpoint_reference_path=paths.final_checkpoint,
        project_root=paths.project_root,
        attempt_marker_reference=actual.get("attempt_marker", {}),
        git_provenance=actual.get("git_provenance", {}),
        preflight=actual.get("preflight", {}),
        policy=policy,
    )
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeTrainingArtifactError("strict no-fit replay differs from report")
    return summary


def strict_replay_probe_training(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    bundle_path: Path | None = None,
    recovery: _TrainingRecoveryAuthorization | None = None,
) -> ProbeTrainingBundleSummary:
    """Replay the entire saved-state path under a first-Warning fatal scope."""

    allowed_evidence_orphan: Path | None = None
    if recovery is not None:
        candidate = recovery.candidate_path
        stat_result = candidate.stat(follow_symlinks=False)
        if (
            candidate != _training_recovery_candidate_path(paths)
            or candidate.is_symlink()
            or not candidate.is_file()
            or stat_result.st_dev != recovery.device
            or stat_result.st_ino != recovery.inode
            or sha256_file(candidate) != recovery.initial_sha256
        ):
            raise ProbeTrainingArtifactError(
                "strict replay recovery authorization differs"
            )
        allowed_evidence_orphan = candidate
    return _fatal_artifact_numeric_call(
        lambda: _strict_replay_probe_training_unchecked(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            policy=policy,
            bundle_path=bundle_path,
            allowed_evidence_orphan=allowed_evidence_orphan,
        ),
        "strict replay",
    )


def _attempt_value(
    *,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy,
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "anchors": dict(anchors),
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "attempt_version": 2,
            "boundary": {
                "automatic_retry_after_marker": False,
                "fit_may_start_after_marker_fsync": True,
                "official_test_rows_accessed": False,
            },
            "dataset": build_probe_dataset_anchor(dataset),
            "git_provenance": _clone_json(git_provenance),
            "preflight": _clone_json(preflight),
            "runtime_identity": _clone_json(anchors["probe_environment"]),
            "scope": ATTEMPT_SCOPE,
            "status": "fit_boundary_armed",
        }
    )
    validate_probe_v2_training_marker(value, policy=policy)
    return value


def validate_probe_v2_training_marker(
    value: Any,
    *,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError("training marker must be an object")
    _require_exact_keys(
        value,
        {
            "anchors",
            "artifact_namespace",
            "attempt_number",
            "attempt_version",
            "boundary",
            "dataset",
            "git_provenance",
            "preflight",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
        },
        "training marker",
    )
    expected_boundary = {
        "automatic_retry_after_marker": False,
        "fit_may_start_after_marker_fsync": True,
        "official_test_rows_accessed": False,
    }
    if (
        type(value.get("artifact_namespace")) is not str
        or value["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(value.get("attempt_number")) is not int
        or value["attempt_number"] != 1
        or type(value.get("attempt_version")) is not int
        or value["attempt_version"] != 2
        or not _json_value_is_exact(value.get("boundary"), expected_boundary)
        or value.get("scope") != ATTEMPT_SCOPE
        or value.get("status") != "fit_boundary_armed"
        or value.get("semantic_sha256") != _semantic_sha256(value)
    ):
        raise ProbeTrainingArtifactError("training marker identity differs")
    _validate_execution_anchors(value.get("anchors"))
    validate_probe_dataset_anchor(value.get("dataset"), policy=policy)
    validate_probe_v2_git_provenance(value.get("git_provenance"), project_root=PROJECT_ROOT)
    _validate_preflight_gate_reference(value.get("preflight"))
    _validate_runtime_identity(value.get("runtime_identity"))
    if canonical_json_bytes(value.get("runtime_identity")) != canonical_json_bytes(
        value.get("anchors", {}).get("probe_environment")
    ):
        raise ProbeTrainingArtifactError("training marker runtime differs")
    if policy == PRODUCTION_ARTIFACT_POLICY:
        _validate_production_envelope_anchors(
            anchors=value["anchors"],
            git_provenance=value["git_provenance"],
            input_anchors_sha256=_frozen_input_anchors_sha256(),
            runtime_identity=value["runtime_identity"],
            label="training marker",
        )


def _training_marker_reference(
    paths: ProbeTrainingArtifactPaths, marker: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "file_sha256": sha256_file(paths.attempt_marker),
        "relative_path": (
            f"experiments/local/phase1h/qwen3_1_7b/"
            f"{CANDIDATE_DIRECTORY_NAME}/{ATTEMPT_FILE_NAME}"
        ),
        "semantic_sha256": marker["semantic_sha256"],
        "status": "fit_boundary_armed",
    }


def _validate_training_mutation_boundary(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    policy: ProbeTrainingArtifactPolicy,
    require_production: bool,
) -> None:
    validate_probe_training_artifact_paths(paths)
    is_production_root = (
        paths.project_root.resolve(strict=False) == PROJECT_ROOT.resolve()
    )
    if require_production:
        if not is_production_root or policy != PRODUCTION_ARTIFACT_POLICY:
            raise ProbeTrainingArtifactError(
                "production training mutation boundary differs"
            )
    else:
        if is_production_root or policy == PRODUCTION_ARTIFACT_POLICY:
            raise ProbeTrainingArtifactError(
                "synthetic training mutation boundary differs"
            )
        _assert_synthetic_namespace_disjoint(
            project_root=paths.project_root,
            paths=tuple(
                getattr(paths, name)
                for name in paths.__dataclass_fields__
                if name != "project_root"
            ),
            label="training",
        )
        _reject_production_shaped_synthetic_dataset(dataset)


def _issue_training_publish_authorization(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    marker: Mapping[str, Any],
    require_production: bool,
    policy: ProbeTrainingArtifactPolicy,
) -> _TrainingPublishAuthorization:
    _validate_training_mutation_boundary(
        paths=paths,
        dataset=dataset,
        policy=policy,
        require_production=require_production,
    )
    actual = _load_json(paths.attempt_marker, "training publish marker")
    validate_probe_v2_training_marker(actual, policy=policy)
    dataset_anchor = _fatal_artifact_numeric_call(
        lambda: build_probe_dataset_anchor(dataset),
        "training publish dataset authorization",
    )
    for key, expected in (
        ("anchors", anchors),
        ("dataset", dataset_anchor),
        ("git_provenance", git_provenance),
        ("preflight", preflight),
    ):
        if canonical_json_bytes(actual.get(key)) != canonical_json_bytes(expected):
            raise ProbeTrainingArtifactError(
                f"training publish marker {key} binding differs"
            )
    if canonical_json_bytes(actual) != canonical_json_bytes(marker):
        raise ProbeTrainingArtifactError("training publish marker bytes differ")
    if require_production:
        current = build_probe_v2_execution_context(PROJECT_ROOT)
        current_preflight = build_verified_probe_v2_preflight_gate_reference(
            context=current,
            project_root=PROJECT_ROOT,
        )
        if (
            canonical_json_bytes(current.execution_anchors)
            != canonical_json_bytes(anchors)
            or canonical_json_bytes(current.git_provenance)
            != canonical_json_bytes(git_provenance)
            or canonical_json_bytes(current_preflight)
            != canonical_json_bytes(preflight)
        ):
            raise ProbeTrainingArtifactError(
                "production publish authorization context differs"
            )
    return _TrainingPublishAuthorization(
        production=require_production,
        marker_file_sha256=sha256_file(paths.attempt_marker),
        marker_semantic_sha256=_require_sha256(
            actual.get("semantic_sha256"), "training marker semantic hash"
        ),
        anchors_sha256=_binding_sha256(anchors),
        dataset_semantic_sha256=_require_sha256(
            dataset_anchor.get("semantic_sha256"), "dataset semantic hash"
        ),
        git_provenance_sha256=_binding_sha256(git_provenance),
        preflight_sha256=_binding_sha256(preflight),
    )


def _begin_probe_training_attempt(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    require_production: bool,
    authorization: object,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> Mapping[str, Any]:
    """Durably arm the no-retry boundary before the first scaler fit."""

    expected_authorization = (
        _PRODUCTION_TRAINING_AUTHORIZATION
        if require_production
        else _SYNTHETIC_TRAINING_AUTHORIZATION
    )
    if authorization is not expected_authorization:
        raise ProbeTrainingArtifactError("training marker authorization differs")
    _validate_training_mutation_boundary(
        paths=paths,
        dataset=dataset,
        policy=policy,
        require_production=require_production,
    )
    _validate_execution_anchors(anchors)
    _validate_dataset_policy(dataset, policy)
    candidate_orphans = _bundle_orphan_candidates(paths)
    if candidate_orphans:
        raise ProbeTrainingArtifactError("an earlier candidate attempt requires inspection")
    if paths.final_bundle.exists() or paths.final_bundle.is_symlink():
        raise ProbeTrainingArtifactError("final bundle already exists")
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        raise ProbeTrainingArtifactError("tracked evidence already exists")
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(paths.project_root, paths.bundle_parent, "bundle parent")
    try:
        paths.candidate_bundle.mkdir(mode=0o700)
    except FileExistsError:
        raise ProbeTrainingArtifactError(
            "an earlier candidate attempt requires inspection"
        ) from None
    _fsync_directory(paths.bundle_parent)
    marker = _attempt_value(
        dataset=dataset,
        anchors=anchors,
        git_provenance=git_provenance,
        preflight=preflight,
        policy=policy,
    )
    payload = _json_bytes(marker)
    descriptor = os.open(
        paths.attempt_marker,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        # Never clean an armed candidate automatically.
        raise
    _fsync_directory(paths.candidate_bundle)
    actual = _load_json(paths.attempt_marker, "probe attempt marker")
    if canonical_json_bytes(actual) != canonical_json_bytes(marker):
        raise ProbeTrainingArtifactError("durable attempt marker differs")
    return marker


def _publish_probe_training_bundle_atomic(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    run: ProbeTrainingRun,
    authorization: _TrainingPublishAuthorization,
    require_production: bool,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> _PreverifiedTrainingPublication:
    """Verify the hidden pair and publish it with one directory rename."""

    _validate_training_mutation_boundary(
        paths=paths,
        dataset=dataset,
        policy=policy,
        require_production=require_production,
    )
    if (
        not isinstance(authorization, _TrainingPublishAuthorization)
        or authorization.production is not require_production
    ):
        raise ProbeTrainingArtifactError("training publish authorization differs")
    actual_marker = _load_json(paths.attempt_marker, "probe attempt marker")
    validate_probe_v2_training_marker(actual_marker, policy=policy)
    current_dataset_anchor = _fatal_artifact_numeric_call(
        lambda: build_probe_dataset_anchor(dataset),
        "training dataset state validation",
    )
    if (
        sha256_file(paths.attempt_marker) != authorization.marker_file_sha256
        or actual_marker.get("semantic_sha256")
        != authorization.marker_semantic_sha256
        or _binding_sha256(anchors) != authorization.anchors_sha256
        or current_dataset_anchor.get("semantic_sha256")
        != authorization.dataset_semantic_sha256
        or _binding_sha256(actual_marker.get("git_provenance"))
        != authorization.git_provenance_sha256
        or _binding_sha256(actual_marker.get("preflight"))
        != authorization.preflight_sha256
    ):
        raise ProbeTrainingArtifactError("training publish capability binding differs")
    if (
        canonical_json_bytes(actual_marker.get("anchors"))
        != canonical_json_bytes(anchors)
        or canonical_json_bytes(actual_marker.get("dataset"))
        != canonical_json_bytes(current_dataset_anchor)
    ):
        raise ProbeTrainingArtifactError("probe attempt marker differs")
    if require_production:
        current = build_probe_v2_execution_context(PROJECT_ROOT)
        current_preflight = build_verified_probe_v2_preflight_gate_reference(
            context=current,
            project_root=PROJECT_ROOT,
        )
        if (
            _binding_sha256(current.execution_anchors)
            != authorization.anchors_sha256
            or _binding_sha256(current.git_provenance)
            != authorization.git_provenance_sha256
            or _binding_sha256(current_preflight)
            != authorization.preflight_sha256
        ):
            raise ProbeTrainingArtifactError(
                "production publish capability context changed"
            )
    if paths.final_bundle.exists() or paths.final_bundle.is_symlink():
        raise ProbeTrainingArtifactError("final bundle appeared during training")
    def build_checkpoint_payload() -> tuple[dict[str, np.ndarray], bytes]:
        arrays = _checkpoint_arrays(run)
        _validate_checkpoint_arrays(arrays, policy)
        return arrays, save_safetensors_bytes(arrays, metadata=None)

    arrays, checkpoint_payload = _fatal_artifact_numeric_call(
        build_checkpoint_payload, "checkpoint state serialization"
    )
    if paths.candidate_checkpoint.exists() or paths.candidate_report.exists():
        raise ProbeTrainingArtifactError("candidate bundle is already partial")
    try:
        descriptor = os.open(
            paths.candidate_checkpoint,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        raise ProbeTrainingArtifactError(
            "candidate checkpoint appeared concurrently"
        ) from None
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(checkpoint_payload)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        # A partial checkpoint remains an orphan and permanently blocks retry.
        raise
    _fsync_directory(paths.candidate_bundle)
    persisted_arrays, _ = _fatal_artifact_numeric_call(
        lambda: _load_checkpoint(paths.candidate_checkpoint, policy),
        "persisted checkpoint validation",
    )
    replayed_run = rebuild_probe_training_run_without_fit(
        arrays=persisted_arrays,
        dataset=dataset,
        policy=policy,
    )
    if replayed_run.selected_candidate_index != run.selected_candidate_index:
        raise ProbeTrainingArtifactError(
            "persisted candidate selection differs from completed run"
        )
    report = _fatal_artifact_numeric_call(
        lambda: build_probe_training_report(
            run=replayed_run,
            dataset=dataset,
            anchors=anchors,
            checkpoint_path=paths.candidate_checkpoint,
            checkpoint_reference_path=paths.final_checkpoint,
            project_root=paths.project_root,
            attempt_marker_reference=_training_marker_reference(paths, actual_marker),
            git_provenance=actual_marker["git_provenance"],
            preflight=actual_marker["preflight"],
            policy=policy,
        ),
        "checkpoint report state validation",
    )
    descriptor = os.open(
        paths.candidate_report,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(_json_bytes(report))
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.candidate_bundle)
    summary = strict_replay_probe_training(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
        bundle_path=paths.candidate_bundle,
    )
    def prepare_evidence_payload() -> tuple[
        Mapping[str, Any], _TrainingEvidencePayloadAuthorization
    ]:
        value = build_probe_training_evidence(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            bundle=summary,
            policy=policy,
            source_bundle=paths.candidate_bundle,
            dataset_anchor=current_dataset_anchor,
        )
        _validate_evidence_value(value, expected=value, policy=policy)
        return value, _authorize_prevalidated_evidence_payload(
            value=value,
            bundle=summary,
        )

    evidence_value, evidence_authorization = _fatal_artifact_numeric_call(
        prepare_evidence_payload,
        "candidate evidence payload validation",
    )
    transaction_authorization = _TrainingEvidenceAuthorization(
        production=require_production,
        report_file_sha256=summary.report_sha256,
        report_semantic_sha256=summary.report_semantic_sha256,
        anchors_sha256=_binding_sha256(anchors),
        git_provenance_sha256=_binding_sha256(
            actual_marker["git_provenance"]
        ),
        preflight_sha256=_binding_sha256(actual_marker["preflight"]),
    )
    # Strict replay completed while the durable marker was still present.
    # Removing it does not re-arm retry: the candidate directory remains the
    # no-retry signal until the exclusive directory rename succeeds.
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_bundle)
    if paths.final_bundle.exists() or paths.final_bundle.is_symlink():
        raise ProbeTrainingArtifactError("final bundle appeared before publication")
    _rename_directory_no_replace(paths.candidate_bundle, paths.final_bundle)
    _fsync_directory(paths.bundle_parent)
    if (
        sha256_file(paths.final_checkpoint) != summary.checkpoint_sha256
        or paths.final_checkpoint.stat().st_size != summary.checkpoint_size_bytes
        or sha256_file(paths.final_report) != summary.report_sha256
        or paths.final_report.stat().st_size != summary.report_size_bytes
    ):
        raise ProbeTrainingArtifactError("published bundle bytes differ")
    return _PreverifiedTrainingPublication(
        bundle=summary,
        evidence_value=evidence_value,
        evidence_authorization=evidence_authorization,
        transaction_authorization=transaction_authorization,
    )


def _walk_evidence_safety(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower() in _FORBIDDEN_EVIDENCE_KEYS:
        raise ProbeTrainingArtifactError(f"tracked evidence key is forbidden: {key}")
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise ProbeTrainingArtifactError("tracked evidence keys must be text")
            _walk_evidence_safety(child, key=child_key)
    elif isinstance(value, list):
        if len(value) > 16:
            raise ProbeTrainingArtifactError("tracked evidence array is too large")
        for child in value:
            _walk_evidence_safety(child)
    elif value is not None and type(value) not in {str, int, float, bool}:
        raise ProbeTrainingArtifactError("tracked evidence value type is unsafe")
    elif type(value) is float and not math.isfinite(value):
        raise ProbeTrainingArtifactError("tracked evidence contains non-finite value")


def build_probe_training_evidence(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    bundle: ProbeTrainingBundleSummary,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    source_bundle: Path | None = None,
    dataset_anchor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    source = paths.final_bundle if source_bundle is None else source_bundle
    if source.absolute() not in {
        paths.final_bundle.absolute(),
        paths.candidate_bundle.absolute(),
    }:
        raise ProbeTrainingArtifactError("evidence source bundle differs")
    source_report = source / REPORT_FILE_NAME
    source_checkpoint = source / CHECKPOINT_FILE_NAME
    report = _load_json(source_report, "probe report")
    candidates = report.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != policy.candidate_count:
        raise ProbeTrainingArtifactError("probe report candidate inventory differs")
    candidate_metrics = [
        {
            "c": candidate.get("c"),
            "candidate_index": candidate.get("candidate_index"),
            "validation_auroc_q12": candidate.get("validation_auroc_q12"),
            "validation_log_loss_q12": candidate.get("validation_log_loss_q12"),
        }
        for candidate in candidates
        if isinstance(candidate, Mapping)
    ]
    if len(candidate_metrics) != policy.candidate_count:
        raise ProbeTrainingArtifactError("candidate aggregate metrics differ")
    if (
        sha256_file(source_checkpoint) != bundle.checkpoint_sha256
        or source_checkpoint.stat().st_size != bundle.checkpoint_size_bytes
        or sha256_file(source_report) != bundle.report_sha256
        or source_report.stat().st_size != bundle.report_size_bytes
        or report.get("semantic_sha256") != bundle.report_semantic_sha256
    ):
        raise ProbeTrainingArtifactError("preverified evidence source bytes differ")
    frozen_dataset_anchor = (
        _clone_json(dataset_anchor)
        if dataset_anchor is not None
        else build_probe_dataset_anchor(dataset)
    )
    validate_probe_dataset_anchor(frozen_dataset_anchor, policy=policy)
    if canonical_json_bytes(report.get("dataset")) != canonical_json_bytes(
        frozen_dataset_anchor
    ):
        raise ProbeTrainingArtifactError("evidence dataset anchor differs")
    value = {
        "anchors": dict(anchors),
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "attempt_marker": report["attempt_marker"],
        "boundaries": {
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "strict_replay_verified": True,
        },
        "candidate_metrics_q12": candidate_metrics,
        "contract": report["contract"],
        "dataset": frozen_dataset_anchor,
        "evidence_version": 2,
        "git_provenance": report["git_provenance"],
        "local_bundle": {
            "checkpoint": {
                **_file_reference(source_checkpoint, paths.project_root),
                "relative_path": paths.final_checkpoint.relative_to(
                    paths.project_root
                ).as_posix(),
                "semantic_sha256": bundle.checkpoint_semantic_sha256,
            },
            "report": {
                **_file_reference(source_report, paths.project_root),
                "relative_path": paths.final_report.relative_to(
                    paths.project_root
                ).as_posix(),
                "semantic_sha256": bundle.report_semantic_sha256,
            },
        },
        "preflight": report["preflight"],
        "runtime_identity": report["runtime_identity"],
        "scope": EVIDENCE_SCOPE,
        "selection": {
            "selected_c": bundle.selected_c,
            "selected_candidate_index": bundle.selected_candidate_index,
        },
        "status": "verified_complete",
    }
    result = _with_semantic(value)
    _walk_evidence_safety(result)
    return result


def _validate_evidence_value(
    value: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy,
) -> None:
    _walk_evidence_safety(value)
    from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
        ProbeTrainingV2ContractError,
        validate_probe_training_v2_result_json_safety,
    )
    try:
        validate_probe_training_v2_result_json_safety(value)
    except ProbeTrainingV2ContractError as error:
        raise ProbeTrainingArtifactError(str(error)) from error
    _require_exact_keys(
        value,
        {
            "anchors",
            "artifact_namespace",
            "attempt_marker",
            "boundaries",
            "candidate_metrics_q12",
            "contract",
            "dataset",
            "evidence_version",
            "git_provenance",
            "local_bundle",
            "preflight",
            "runtime_identity",
            "scope",
            "selection",
            "semantic_sha256",
            "status",
        },
        "tracked probe evidence",
    )
    if (
        type(value.get("artifact_namespace")) is not str
        or value["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(value.get("evidence_version")) is not int
        or value["evidence_version"] != 2
        or value.get("scope") != EVIDENCE_SCOPE
        or value.get("status") != "verified_complete"
        or value.get("semantic_sha256") != _semantic_sha256(value)
        or canonical_json_bytes(value) != canonical_json_bytes(expected)
    ):
        raise ProbeTrainingArtifactError("tracked probe evidence differs")
    _validate_marker_reference(
        value.get("attempt_marker"),
        expected_relative_path=(
            f"experiments/local/phase1h/qwen3_1_7b/"
            f"{CANDIDATE_DIRECTORY_NAME}/{ATTEMPT_FILE_NAME}"
        ),
        expected_status="fit_boundary_armed",
    )
    _validate_runtime_identity(value.get("runtime_identity"))
    _validate_runtime_anchor_binding(
        value.get("anchors"),
        value.get("runtime_identity"),
        label="training evidence",
    )
    if policy == PRODUCTION_ARTIFACT_POLICY:
        _validate_production_envelope_anchors(
            anchors=value["anchors"],
            git_provenance=value["git_provenance"],
            input_anchors_sha256=_frozen_input_anchors_sha256(),
            runtime_identity=value["runtime_identity"],
            label="training evidence",
        )
    validate_probe_dataset_anchor(value.get("dataset"), policy=policy)


def _authorize_prevalidated_evidence_payload(
    *,
    value: Mapping[str, Any],
    bundle: ProbeTrainingBundleSummary,
    recovery: _TrainingRecoveryAuthorization | None = None,
) -> _TrainingEvidencePayloadAuthorization:
    """Bind payload bytes after warning-fatal validation under a durable marker."""

    payload = _json_bytes(value)
    return _TrainingEvidencePayloadAuthorization(
        payload_sha256=sha256(payload).hexdigest(),
        semantic_sha256=_require_sha256(
            value.get("semantic_sha256"), "prevalidated evidence semantic hash"
        ),
        checkpoint_sha256=bundle.checkpoint_sha256,
        report_sha256=bundle.report_sha256,
        recovery_device=(recovery.device if recovery is not None else None),
        recovery_inode=(recovery.inode if recovery is not None else None),
    )


def verify_probe_training_evidence(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingEvidenceSummary:
    validate_probe_training_artifact_paths(paths)
    bundle = strict_replay_probe_training(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    expected = build_probe_training_evidence(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        bundle=bundle,
        policy=policy,
    )
    actual = _load_json(paths.tracked_evidence, "tracked probe evidence")
    _validate_evidence_value(actual, expected=expected, policy=policy)
    return ProbeTrainingEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=_require_sha256(
            actual.get("semantic_sha256"), "tracked evidence semantic hash"
        ),
        bundle=bundle,
    )


def verify_probe_training_evidence_structural(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingEvidenceSummary:
    """Verify schemas, hashes, references, and selection without metric replay.

    Unlike :func:`verify_probe_training_evidence`, this function never rebuilds
    logits, probabilities, or metrics from saved parameters.  The CLI's
    ``strict-replay`` command uses the semantic verifier separately.
    """

    validate_probe_training_artifact_paths(paths)
    bundle = verify_probe_training_bundle(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    expected = build_probe_training_evidence(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        bundle=bundle,
        policy=policy,
    )
    actual = _load_json(paths.tracked_evidence, "tracked probe evidence")
    _validate_evidence_value(actual, expected=expected, policy=policy)
    return ProbeTrainingEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=_require_sha256(
            actual.get("semantic_sha256"), "tracked evidence semantic hash"
        ),
        bundle=bundle,
    )


def _evidence_orphan_candidates(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def _training_recovery_candidate_path(
    paths: ProbeTrainingArtifactPaths,
) -> Path:
    return (
        paths.tracked_evidence.parent
        / f".{paths.tracked_evidence.name}.strict-replay-recovery.candidate"
    )


def _arm_training_evidence_recovery(
    *, paths: ProbeTrainingArtifactPaths
) -> _TrainingRecoveryAuthorization:
    """Durably block retry before final-without-evidence numeric replay."""

    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(
        paths.project_root,
        paths.tracked_evidence.parent,
        "training recovery evidence parent",
    )
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        raise ProbeTrainingArtifactError("training evidence appeared before recovery")
    if _evidence_orphan_candidates(paths.tracked_evidence):
        raise ProbeTrainingArtifactError(
            "an earlier evidence recovery candidate requires inspection"
        )
    candidate = _training_recovery_candidate_path(paths)
    report = _load_json(paths.final_report, "training recovery final report")
    value = _with_semantic(
        {
            "final_report_file_sha256": sha256_file(paths.final_report),
            "final_report_semantic_sha256": _require_sha256(
                report.get("semantic_sha256"),
                "training recovery report semantic hash",
            ),
            "scope": "phase1h-qwen3-linear-probe-evidence-recovery-v2",
            "status": "strict-replay-armed",
        }
    )
    payload = _json_bytes(value)
    try:
        descriptor = os.open(
            candidate,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        raise ProbeTrainingArtifactError(
            "an earlier evidence recovery candidate requires inspection"
        ) from None
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(paths.tracked_evidence.parent)
    stat_result = candidate.stat(follow_symlinks=False)
    if not candidate.is_file() or candidate.is_symlink():
        raise ProbeTrainingArtifactError("training recovery candidate is unsafe")
    return _TrainingRecoveryAuthorization(
        candidate_path=candidate,
        device=stat_result.st_dev,
        inode=stat_result.st_ino,
        initial_sha256=sha256_file(candidate),
    )


def _bundle_orphan_candidates(
    paths: ProbeTrainingArtifactPaths,
) -> tuple[Path, ...]:
    if not paths.bundle_parent.exists():
        return ()
    return tuple(
        sorted(paths.bundle_parent.glob(".linear_probe_v2*candidate*"))
    )


def _issue_training_evidence_authorization(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    require_production: bool,
    policy: ProbeTrainingArtifactPolicy,
) -> _TrainingEvidenceAuthorization:
    _validate_training_mutation_boundary(
        paths=paths,
        dataset=dataset,
        policy=policy,
        require_production=require_production,
    )
    report = _load_json(paths.final_report, "training evidence authorization report")
    if (
        canonical_json_bytes(report.get("anchors")) != canonical_json_bytes(anchors)
        or canonical_json_bytes(report.get("git_provenance"))
        != canonical_json_bytes(git_provenance)
        or canonical_json_bytes(report.get("preflight"))
        != canonical_json_bytes(preflight)
    ):
        raise ProbeTrainingArtifactError(
            "training evidence authorization context differs"
        )
    return _TrainingEvidenceAuthorization(
        production=require_production,
        report_file_sha256=sha256_file(paths.final_report),
        report_semantic_sha256=_require_sha256(
            report.get("semantic_sha256"), "training report semantic hash"
        ),
        anchors_sha256=_binding_sha256(anchors),
        git_provenance_sha256=_binding_sha256(git_provenance),
        preflight_sha256=_binding_sha256(preflight),
    )


def _write_probe_training_evidence_atomic(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    authorization: _TrainingEvidenceAuthorization,
    require_production: bool,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    bundle: ProbeTrainingBundleSummary | None = None,
    evidence_value: Mapping[str, Any] | None = None,
    payload_authorization: _TrainingEvidencePayloadAuthorization | None = None,
    recovery: _TrainingRecoveryAuthorization | None = None,
) -> ProbeTrainingEvidenceSummary:
    """Publish exact tracked evidence last; never overwrite unrelated bytes."""

    _validate_training_mutation_boundary(
        paths=paths,
        dataset=dataset,
        policy=policy,
        require_production=require_production,
    )
    if (
        not isinstance(authorization, _TrainingEvidenceAuthorization)
        or authorization.production is not require_production
    ):
        raise ProbeTrainingArtifactError("training evidence authorization differs")
    report = _load_json(paths.final_report, "training evidence capability report")
    if (
        sha256_file(paths.final_report) != authorization.report_file_sha256
        or report.get("semantic_sha256") != authorization.report_semantic_sha256
        or _binding_sha256(anchors) != authorization.anchors_sha256
        or _binding_sha256(report.get("git_provenance"))
        != authorization.git_provenance_sha256
        or _binding_sha256(report.get("preflight"))
        != authorization.preflight_sha256
    ):
        raise ProbeTrainingArtifactError("training evidence capability differs")
    if not isinstance(bundle, ProbeTrainingBundleSummary) or not isinstance(
        evidence_value, Mapping
    ):
        raise ProbeTrainingArtifactError(
            "training evidence requires a preverified bundle and payload"
        )
    value = dict(evidence_value)
    payload = _json_bytes(value)
    if (
        not isinstance(
            payload_authorization, _TrainingEvidencePayloadAuthorization
        )
        or sha256(payload).hexdigest() != payload_authorization.payload_sha256
        or value.get("semantic_sha256")
        != payload_authorization.semantic_sha256
        or bundle.checkpoint_sha256
        != payload_authorization.checkpoint_sha256
        or bundle.report_sha256 != payload_authorization.report_sha256
        or payload_authorization.recovery_device
        != (recovery.device if recovery is not None else None)
        or payload_authorization.recovery_inode
        != (recovery.inode if recovery is not None else None)
    ):
        raise ProbeTrainingArtifactError(
            "prevalidated training evidence payload authorization differs"
        )
    if (
        sha256_file(paths.final_checkpoint) != bundle.checkpoint_sha256
        or paths.final_checkpoint.stat().st_size != bundle.checkpoint_size_bytes
        or sha256_file(paths.final_report) != bundle.report_sha256
        or paths.final_report.stat().st_size != bundle.report_size_bytes
    ):
        raise ProbeTrainingArtifactError("preverified final bundle bytes differ")
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(
        paths.project_root, paths.tracked_evidence.parent, "manifest directory"
    )
    orphans = _evidence_orphan_candidates(paths.tracked_evidence)
    expected_recovery = recovery.candidate_path if recovery is not None else None
    if orphans and tuple(orphans) != (
        (expected_recovery,) if expected_recovery is not None else ()
    ):
        raise ProbeTrainingArtifactError(
            f"orphan tracked evidence candidate requires inspection: {orphans[0]}"
        )
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        actual = _load_json(paths.tracked_evidence, "existing tracked probe evidence")
        if (
            paths.tracked_evidence.read_bytes() != payload
            or canonical_json_bytes(actual) != canonical_json_bytes(value)
            or actual.get("semantic_sha256")
            != payload_authorization.semantic_sha256
        ):
            raise ProbeTrainingArtifactError(
                "existing tracked evidence formatting differs; refusing overwrite"
            )
        return ProbeTrainingEvidenceSummary(
            file_sha256=sha256_file(paths.tracked_evidence),
            size_bytes=paths.tracked_evidence.stat().st_size,
            semantic_sha256=_require_sha256(
                actual.get("semantic_sha256"), "tracked evidence semantic hash"
            ),
            bundle=bundle,
        )
    if recovery is None:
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
    else:
        candidate = recovery.candidate_path
        if candidate != _training_recovery_candidate_path(paths):
            raise ProbeTrainingArtifactError("training recovery candidate path differs")
        current_stat = candidate.stat(follow_symlinks=False)
        if (
            candidate.is_symlink()
            or not candidate.is_file()
            or current_stat.st_dev != recovery.device
            or current_stat.st_ino != recovery.inode
            or sha256_file(candidate) != recovery.initial_sha256
        ):
            raise ProbeTrainingArtifactError("training recovery capability differs")
        flags = os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(candidate, flags)
        with os.fdopen(descriptor, "wb") as destination:
            opened_stat = os.fstat(destination.fileno())
            if (
                opened_stat.st_dev != recovery.device
                or opened_stat.st_ino != recovery.inode
            ):
                raise ProbeTrainingArtifactError(
                    "training recovery inode changed"
                )
            os.ftruncate(destination.fileno(), 0)
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
    actual = _load_json(candidate, "tracked evidence candidate")
    if (
        candidate.read_bytes() != payload
        or canonical_json_bytes(actual) != canonical_json_bytes(value)
        or actual.get("semantic_sha256")
        != payload_authorization.semantic_sha256
    ):
        raise ProbeTrainingArtifactError("tracked evidence candidate bytes differ")
    candidate_stat = candidate.stat(follow_symlinks=False)
    try:
        os.link(candidate, paths.tracked_evidence, follow_symlinks=False)
    except FileExistsError:
        # Preserve the candidate for explicit race investigation.
        raise ProbeTrainingArtifactError("competing tracked evidence appeared") from None
    published_stat = paths.tracked_evidence.stat(follow_symlinks=False)
    if (
        published_stat.st_dev != candidate_stat.st_dev
        or published_stat.st_ino != candidate_stat.st_ino
    ):
        raise ProbeTrainingArtifactError("published evidence inode differs")
    _fsync_directory(paths.tracked_evidence.parent)
    candidate.unlink()
    _fsync_directory(paths.tracked_evidence.parent)
    final = _load_json(paths.tracked_evidence, "published tracked probe evidence")
    if (
        paths.tracked_evidence.read_bytes() != payload
        or canonical_json_bytes(final) != canonical_json_bytes(value)
        or final.get("semantic_sha256")
        != payload_authorization.semantic_sha256
    ):
        raise ProbeTrainingArtifactError("published tracked evidence bytes differ")
    return ProbeTrainingEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=_require_sha256(
            final.get("semantic_sha256"), "tracked evidence semantic hash"
        ),
        bundle=bundle,
    )


def _verify_training_evidence_nonnumeric_for_noop(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy,
) -> ProbeTrainingEvidenceSummary:
    """Verify a completed no-op state without reopening numeric saved state."""

    if paths.final_bundle.is_symlink() or not paths.final_bundle.is_dir():
        raise ProbeTrainingArtifactError("final probe bundle is not a directory")
    if {entry.name for entry in paths.final_bundle.iterdir()} != {
        CHECKPOINT_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise ProbeTrainingArtifactError("final probe bundle inventory differs")
    report = _load_json(paths.final_report, "completed probe report")
    evidence = _load_json(paths.tracked_evidence, "completed probe evidence")
    _require_exact_keys(
        report,
        {
            "anchors",
            "artifact_namespace",
            "attempt_marker",
            "boundaries",
            "candidates",
            "checkpoint",
            "contract",
            "dataset",
            "git_provenance",
            "persistence",
            "preflight",
            "report_version",
            "runtime_identity",
            "scope",
            "selection",
            "semantic_sha256",
            "status",
        },
        "completed probe report",
    )
    _require_exact_keys(
        evidence,
        {
            "anchors",
            "artifact_namespace",
            "attempt_marker",
            "boundaries",
            "candidate_metrics_q12",
            "contract",
            "dataset",
            "evidence_version",
            "git_provenance",
            "local_bundle",
            "preflight",
            "runtime_identity",
            "scope",
            "selection",
            "semantic_sha256",
            "status",
        },
        "completed probe evidence",
    )
    if (
        type(report.get("artifact_namespace")) is not str
        or report["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(report.get("report_version")) is not int
        or report["report_version"] != 2
        or report.get("scope") != REPORT_SCOPE
        or report.get("status") != "complete"
        or not _json_value_is_exact(report.get("contract"), _contract_reference())
        or report.get("semantic_sha256") != _semantic_sha256(report)
    ):
        raise ProbeTrainingArtifactError("completed probe report envelope differs")
    if (
        type(evidence.get("artifact_namespace")) is not str
        or evidence["artifact_namespace"] != ARTIFACT_NAMESPACE
        or type(evidence.get("evidence_version")) is not int
        or evidence["evidence_version"] != 2
        or evidence.get("scope") != EVIDENCE_SCOPE
        or evidence.get("status") != "verified_complete"
        or evidence.get("semantic_sha256") != _semantic_sha256(evidence)
    ):
        raise ProbeTrainingArtifactError("completed probe evidence envelope differs")
    _walk_forbidden_raw_keys(report)
    _walk_evidence_safety(evidence)
    _validate_marker_reference(
        report.get("attempt_marker"),
        expected_relative_path=(
            f"experiments/local/phase1h/qwen3_1_7b/"
            f"{CANDIDATE_DIRECTORY_NAME}/{ATTEMPT_FILE_NAME}"
        ),
        expected_status="fit_boundary_armed",
    )
    _validate_preflight_gate_reference(report.get("preflight"))
    if not _json_value_is_exact(
        report.get("boundaries"),
        {
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "predictions_persisted": False,
            "probe_training_performed": True,
            "raw_text_persisted": False,
            "strict_replay_uses_saved_parameters_without_fit": True,
        },
    ) or not _json_value_is_exact(
        report.get("persistence"),
        {
            "candidate_parameter_sets_persisted": policy.candidate_count,
            "checkpoint_format": "safetensors-no-pickle-or-joblib",
            "metadata_empty": True,
            "per_row_values_persisted": False,
            "single_train_fitted_scaler_persisted": True,
        },
    ):
        raise ProbeTrainingArtifactError("completed probe policy differs")
    if not _json_value_is_exact(
        evidence.get("boundaries"),
        {
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "strict_replay_verified": True,
        },
    ):
        raise ProbeTrainingArtifactError("completed evidence boundary differs")
    for report_key, expected in (
        ("anchors", anchors),
        ("git_provenance", git_provenance),
        ("preflight", preflight),
    ):
        if canonical_json_bytes(report.get(report_key)) != canonical_json_bytes(
            expected
        ):
            raise ProbeTrainingArtifactError(
                f"completed probe report {report_key} differs"
            )
    for key in (
        "anchors",
        "attempt_marker",
        "contract",
        "dataset",
        "git_provenance",
        "preflight",
        "runtime_identity",
    ):
        if canonical_json_bytes(evidence.get(key)) != canonical_json_bytes(
            report.get(key)
        ):
            raise ProbeTrainingArtifactError(
                f"completed report/evidence {key} differs"
            )
    validate_probe_dataset_anchor(report.get("dataset"), policy=policy)
    if not _json_value_is_exact(
        report.get("dataset"), build_probe_dataset_anchor(dataset)
    ):
        raise ProbeTrainingArtifactError(
            "completed probe dataset differs from the current verified dataset"
        )
    if canonical_json_bytes(report.get("runtime_identity")) != canonical_json_bytes(
        anchors.get("probe_environment")
    ):
        raise ProbeTrainingArtifactError("completed probe runtime differs")
    checkpoint = report.get("checkpoint")
    local_bundle = evidence.get("local_bundle")
    if not isinstance(checkpoint, Mapping) or not isinstance(local_bundle, Mapping):
        raise ProbeTrainingArtifactError("completed probe file references are missing")
    _require_exact_keys(
        local_bundle, {"checkpoint", "report"}, "completed local bundle"
    )
    evidence_checkpoint = local_bundle.get("checkpoint")
    evidence_report = local_bundle.get("report")
    _validate_file_reference(
        checkpoint,
        label="completed report checkpoint",
        expected_relative_path=paths.final_checkpoint.relative_to(
            paths.project_root
        ).as_posix(),
    )
    _validate_file_reference(
        evidence_checkpoint,
        label="completed evidence checkpoint",
        expected_relative_path=paths.final_checkpoint.relative_to(
            paths.project_root
        ).as_posix(),
    )
    _validate_file_reference(
        evidence_report,
        label="completed evidence report",
        expected_relative_path=paths.final_report.relative_to(
            paths.project_root
        ).as_posix(),
    )
    if (
        checkpoint.get("file_sha256") != sha256_file(paths.final_checkpoint)
        or checkpoint.get("size_bytes") != paths.final_checkpoint.stat().st_size
        or canonical_json_bytes(evidence_checkpoint) != canonical_json_bytes(checkpoint)
        or evidence_report.get("file_sha256") != sha256_file(paths.final_report)
        or evidence_report.get("size_bytes") != paths.final_report.stat().st_size
        or evidence_report.get("semantic_sha256")
        != report.get("semantic_sha256")
    ):
        raise ProbeTrainingArtifactError("completed probe byte references differ")
    selection = report.get("selection")
    evidence_selection = evidence.get("selection")
    if (
        not isinstance(selection, Mapping)
        or not isinstance(evidence_selection, Mapping)
        or set(selection)
        != {
            "selected_c",
            "selected_candidate_index",
            "validation_auroc_q12",
            "validation_log_loss_q12",
        }
        or set(evidence_selection)
        != {"selected_c", "selected_candidate_index"}
        or not _json_value_is_exact(
            evidence_selection,
            {
                "selected_c": selection.get("selected_c"),
                "selected_candidate_index": selection.get(
                    "selected_candidate_index"
                ),
            },
        )
        or type(evidence_selection.get("selected_c")) is not float
        or type(evidence_selection.get("selected_candidate_index")) is not int
    ):
        raise ProbeTrainingArtifactError("completed probe selection differs")
    candidates = report.get("candidates")
    candidate_metrics = evidence.get("candidate_metrics_q12")
    if (
        not isinstance(candidates, list)
        or len(candidates) != policy.candidate_count
        or not isinstance(candidate_metrics, list)
        or len(candidate_metrics) != policy.candidate_count
    ):
        raise ProbeTrainingArtifactError("completed candidate inventory differs")
    scores: list[CandidateScore] = []
    for index, (candidate, metric, expected_c) in enumerate(
        zip(candidates, candidate_metrics, policy.c_candidates, strict=True)
    ):
        if not isinstance(candidate, Mapping) or not isinstance(metric, Mapping):
            raise ProbeTrainingArtifactError("completed candidate schema differs")
        _require_exact_keys(
            candidate, _CANDIDATE_REPORT_KEYS, "completed report candidate"
        )
        _require_exact_keys(
            metric,
            {
                "c",
                "candidate_index",
                "validation_auroc_q12",
                "validation_log_loss_q12",
            },
            "completed evidence candidate metric",
        )
        _validate_split_evaluation_json(
            candidate.get("train_metrics"),
            "completed candidate train metrics",
            split=dataset.train,
        )
        _validate_split_evaluation_json(
            candidate.get("validation_metrics"),
            "completed candidate validation metrics",
            split=dataset.validation,
        )
        validation = candidate.get("validation_metrics")
        overall = validation.get("overall") if isinstance(validation, Mapping) else None
        if not isinstance(overall, Mapping):
            raise ProbeTrainingArtifactError(
                "completed candidate validation overall is missing"
            )
        try:
            score = CandidateScore(
                candidate_index=index,
                c=expected_c,
                validation_auroc=overall.get("auroc"),
                validation_log_loss=overall.get("log_loss"),
            )
        except (TypeError, ValueError) as error:
            raise ProbeTrainingArtifactError(
                "completed candidate selection metrics differ"
            ) from error
        expected_auroc_q12 = format(
            quantize_metric_q12(score.validation_auroc), "f"
        )
        expected_loss_q12 = format(
            quantize_metric_q12(score.validation_log_loss), "f"
        )
        if (
            type(candidate.get("candidate_index")) is not int
            or candidate.get("candidate_index") != index
            or type(candidate.get("c")) is not float
            or candidate.get("c") != expected_c
            or type(candidate.get("n_iter")) is not int
            or candidate["n_iter"] <= 0
            or candidate["n_iter"] >= policy.max_iter
            or type(candidate.get("validation_auroc_q12")) is not str
            or re.fullmatch(
                r"-?[0-9]+\.[0-9]{12}",
                candidate["validation_auroc_q12"],
            )
            is None
            or type(candidate.get("validation_log_loss_q12")) is not str
            or re.fullmatch(
                r"-?[0-9]+\.[0-9]{12}",
                candidate["validation_log_loss_q12"],
            )
            is None
            or candidate["validation_auroc_q12"] != expected_auroc_q12
            or candidate["validation_log_loss_q12"] != expected_loss_q12
            or type(metric.get("candidate_index")) is not int
            or type(metric.get("c")) is not float
            or not _json_value_is_exact(
                metric,
                {
                    "c": expected_c,
                    "candidate_index": index,
                    "validation_auroc_q12": candidate.get(
                        "validation_auroc_q12"
                    ),
                    "validation_log_loss_q12": candidate.get(
                        "validation_log_loss_q12"
                    ),
                },
            )
        ):
            raise ProbeTrainingArtifactError("completed candidate identity differs")
        scores.append(score)
    selected_index = selection.get("selected_candidate_index")
    recalculated_index = select_candidate_index(tuple(scores))
    if (
        type(selected_index) is not int
        or selected_index < 0
        or selected_index >= policy.candidate_count
        or selected_index != recalculated_index
        or type(selection.get("selected_c")) is not float
        or selection.get("selected_c") != policy.c_candidates[selected_index]
        or selection.get("validation_auroc_q12")
        != candidates[selected_index].get("validation_auroc_q12")
        or selection.get("validation_log_loss_q12")
        != candidates[selected_index].get("validation_log_loss_q12")
    ):
        raise ProbeTrainingArtifactError("completed selected candidate differs")
    bundle = ProbeTrainingBundleSummary(
        checkpoint_sha256=checkpoint["file_sha256"],
        checkpoint_size_bytes=checkpoint["size_bytes"],
        checkpoint_semantic_sha256=checkpoint["semantic_sha256"],
        report_sha256=evidence_report["file_sha256"],
        report_size_bytes=evidence_report["size_bytes"],
        report_semantic_sha256=evidence_report["semantic_sha256"],
        selected_candidate_index=evidence_selection["selected_candidate_index"],
        selected_c=evidence_selection["selected_c"],
    )
    return ProbeTrainingEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=_require_sha256(
            evidence.get("semantic_sha256"), "completed evidence semantic hash"
        ),
        bundle=bundle,
    )


def check_probe_training_resume(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any] | None = None,
    preflight: Mapping[str, Any] | None = None,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingResumeDecision:
    """Return the only three safe states; preserve and reject every other state."""

    validate_probe_training_artifact_paths(paths)
    _validate_execution_anchors(anchors)
    _validate_dataset_policy(dataset, policy)
    candidate_orphans = _bundle_orphan_candidates(paths)
    if candidate_orphans:
        raise ProbeTrainingArtifactError(
            "an earlier training candidate requires explicit inspection"
        )
    evidence_orphans = _evidence_orphan_candidates(paths.tracked_evidence)
    if evidence_orphans:
        raise ProbeTrainingArtifactError(
            f"orphan tracked evidence candidate requires inspection: {evidence_orphans[0]}"
        )
    bundle_present = paths.final_bundle.exists() or paths.final_bundle.is_symlink()
    evidence_present = (
        paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    )
    if not bundle_present and not evidence_present:
        return ProbeTrainingResumeDecision("start", "all outputs are absent")
    if not bundle_present and evidence_present:
        raise ProbeTrainingArtifactError(
            "tracked evidence exists without the local bundle"
        )
    if paths.final_bundle.is_symlink() or not paths.final_bundle.is_dir():
        raise ProbeTrainingArtifactError("final probe bundle is not a directory")
    if {entry.name for entry in paths.final_bundle.iterdir()} != {
        CHECKPOINT_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise ProbeTrainingArtifactError("final probe bundle inventory differs")
    report = _load_json(paths.final_report, "probe report during recovery")
    if preflight is not None and canonical_json_bytes(
        report.get("preflight")
    ) != canonical_json_bytes(preflight):
        raise ProbeTrainingArtifactError(
            "training recovery preflight differs from the active gate"
        )
    if not evidence_present:
        if git_provenance is not None and canonical_json_bytes(
            report.get("git_provenance")
        ) != canonical_json_bytes(git_provenance):
            raise ProbeTrainingArtifactError(
                "training recovery Git provenance differs from the active context"
            )
        return ProbeTrainingResumeDecision(
            "finalize_evidence", "verified bundle exists without tracked evidence"
        )
    if git_provenance is None or preflight is None:
        raise ProbeTrainingArtifactError(
            "completed training state requires active Git and preflight context"
        )
    _verify_training_evidence_nonnumeric_for_noop(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        git_provenance=git_provenance,
        preflight=preflight,
        policy=policy,
    )
    return ProbeTrainingResumeDecision("skip", "bundle and evidence are exact")


def _run_probe_training_transaction_impl(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    require_production: bool,
    authorization: object,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    fit: Callable[..., ProbeTrainingRun] = fit_probe_candidates,
    assert_anchors_unchanged: Callable[[], None] | None = None,
    after_bundle_published: Callable[[], None] | None = None,
) -> ProbeTrainingTransactionSummary:
    """Run once, recover evidence only, or skip without ever auto-refitting."""

    _validate_execution_anchors(anchors)
    validate_probe_v2_git_provenance(git_provenance, project_root=PROJECT_ROOT)
    _validate_preflight_gate_reference(preflight)
    if not isinstance(anchors.get("probe_environment"), Mapping):
        raise ProbeTrainingArtifactError("training runtime anchor is missing")
    decision = check_probe_training_resume(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        git_provenance=git_provenance,
        preflight=preflight,
        policy=policy,
    )
    if decision.action == "skip":
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        evidence = _verify_training_evidence_nonnumeric_for_noop(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            git_provenance=git_provenance,
            preflight=preflight,
            policy=policy,
        )
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        return ProbeTrainingTransactionSummary("skip", evidence.bundle, evidence, False)
    if decision.action == "finalize_evidence":
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        evidence_authorization = _issue_training_evidence_authorization(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            git_provenance=git_provenance,
            preflight=preflight,
            require_production=require_production,
            policy=policy,
        )
        recovery = _arm_training_evidence_recovery(paths=paths)
        bundle = strict_replay_probe_training(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            policy=policy,
            recovery=recovery,
        )

        def prepare_recovery_evidence() -> tuple[
            Mapping[str, Any], _TrainingEvidencePayloadAuthorization
        ]:
            dataset_anchor = build_probe_dataset_anchor(dataset)
            value = build_probe_training_evidence(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                bundle=bundle,
                policy=policy,
                dataset_anchor=dataset_anchor,
            )
            _validate_evidence_value(value, expected=value, policy=policy)
            return value, _authorize_prevalidated_evidence_payload(
                value=value,
                bundle=bundle,
                recovery=recovery,
            )

        evidence_value, payload_authorization = _fatal_artifact_numeric_call(
            prepare_recovery_evidence,
            "training evidence recovery state validation",
        )
        evidence = _write_probe_training_evidence_atomic(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            authorization=evidence_authorization,
            require_production=require_production,
            policy=policy,
            bundle=bundle,
            evidence_value=evidence_value,
            payload_authorization=payload_authorization,
            recovery=recovery,
        )
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        return ProbeTrainingTransactionSummary(
            "finalize_evidence", evidence.bundle, evidence, False
        )

    armed = False
    publish_authorization: _TrainingPublishAuthorization | None = None

    def arm_before_first_fit() -> None:
        nonlocal armed, publish_authorization
        if armed:
            raise ProbeTrainingArtifactError("attempt boundary was armed twice")
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        marker = _begin_probe_training_attempt(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            git_provenance=git_provenance,
            preflight=preflight,
            require_production=require_production,
            authorization=authorization,
            policy=policy,
        )
        publish_authorization = _issue_training_publish_authorization(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            git_provenance=git_provenance,
            preflight=preflight,
            marker=marker,
            require_production=require_production,
            policy=policy,
        )
        armed = True

    run = fit(dataset, before_first_fit=arm_before_first_fit)
    if not armed:
        raise ProbeTrainingArtifactError("fit returned without arming attempt boundary")
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    if publish_authorization is None:
        raise ProbeTrainingArtifactError("training publish authorization is missing")
    publication = _publish_probe_training_bundle_atomic(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        run=run,
        authorization=publish_authorization,
        require_production=require_production,
        policy=policy,
    )
    bundle = publication.bundle
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    if after_bundle_published is not None:
        after_bundle_published()
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    evidence_authorization = publication.transaction_authorization
    evidence = _write_probe_training_evidence_atomic(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        authorization=evidence_authorization,
        require_production=require_production,
        policy=policy,
        bundle=bundle,
        evidence_value=publication.evidence_value,
        payload_authorization=publication.evidence_authorization,
    )
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    return ProbeTrainingTransactionSummary("run", bundle, evidence, True)


def run_probe_training_transaction(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    preflight: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy,
    fit: Callable[..., ProbeTrainingRun] = fit_probe_candidates,
    assert_anchors_unchanged: Callable[[], None] | None = None,
    after_bundle_published: Callable[[], None] | None = None,
) -> ProbeTrainingTransactionSummary:
    """Synthetic-only injectable transaction used by isolated tests.

    Production callers must use :func:`run_production_probe_training_transaction`,
    which fixes paths, policy, fitter, and mandatory anchor recapture.
    """

    if policy == PRODUCTION_ARTIFACT_POLICY:
        raise ProbeTrainingArtifactError(
            "production policy requires run_production_probe_training_transaction"
        )
    _assert_synthetic_namespace_disjoint(
        project_root=paths.project_root,
        paths=tuple(
            getattr(paths, name)
            for name in paths.__dataclass_fields__
            if name != "project_root"
        ),
        label="training",
    )
    _reject_production_shaped_synthetic_dataset(dataset)
    return _run_probe_training_transaction_impl(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        git_provenance=git_provenance,
        preflight=preflight,
        require_production=False,
        authorization=_SYNTHETIC_TRAINING_AUTHORIZATION,
        policy=policy,
        fit=fit,
        assert_anchors_unchanged=assert_anchors_unchanged,
        after_bundle_published=after_bundle_published,
    )


def build_verified_probe_v2_preflight_gate_reference(
    *,
    context: ProbeV2ExecutionContext,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    paths = ProbeV2PreflightPaths.production(project_root)
    relative_evidence = paths.tracked_evidence.relative_to(project_root).as_posix()
    tracked = _run_git(
        project_root,
        ["ls-files", "--error-unmatch", "--", relative_evidence],
        check=False,
    )
    if (
        tracked.returncode != 0
        or tracked.stderr
        or tracked.stdout.decode("utf-8", errors="strict").strip()
        != relative_evidence
    ):
        raise ProbeTrainingArtifactError(
            "passed preflight evidence is not committed in the current HEAD"
        )
    committed_evidence = _run_git(
        project_root, ["show", f"HEAD:{relative_evidence}"]
    ).stdout
    if (
        paths.tracked_evidence.is_symlink()
        or not paths.tracked_evidence.is_file()
        or paths.tracked_evidence.read_bytes() != committed_evidence
    ):
        raise ProbeTrainingArtifactError(
            "passed preflight evidence bytes differ from the current HEAD"
        )
    decision = inspect_probe_v2_preflight_state(
        paths=paths,
        context=context,
        require_production=True,
    )
    if decision.action != "skip":
        raise ProbeTrainingArtifactError(
            "v2 production training requires finalized preflight evidence"
        )
    evidence = verify_probe_v2_preflight_evidence(paths=paths, context=context)
    if evidence.report.outcome_kind != "preflight-passed":
        raise ProbeTrainingArtifactError(
            "v2 production training requires a passed preflight"
        )
    if {entry.name for entry in paths.final_directory.iterdir()} != {
        PREFLIGHT_REPORT_FILE_NAME
    }:
        raise ProbeTrainingArtifactError("preflight final inventory differs")
    report = _load_json(paths.final_report, "passed preflight report")
    result = {
        "evidence": {
            **_file_reference(paths.tracked_evidence, project_root),
            "semantic_sha256": evidence.semantic_sha256,
        },
        "outcome": "preflight-passed",
        "report": {
            **_file_reference(paths.final_report, project_root),
            "semantic_sha256": report["semantic_sha256"],
        },
    }
    _validate_preflight_gate_reference(result)
    return result


def run_production_probe_training_transaction(
    *, project_root: Path = PROJECT_ROOT
) -> ProbeTrainingTransactionSummary:
    """Run the fixed production transaction with mandatory current recapture."""

    if project_root.resolve() != PROJECT_ROOT.resolve():
        raise ProbeTrainingArtifactError("production training root differs")
    paths = ProbeTrainingArtifactPaths.production(project_root)
    execution = (
        build_probe_v2_training_verification_context(project_root)
        if paths.final_report.exists() and not paths.final_report.is_symlink()
        else build_probe_v2_execution_context(project_root)
    )
    preflight = build_verified_probe_v2_preflight_gate_reference(
        context=execution, project_root=project_root
    )
    context = verify_production_probe_context(project_root)
    if canonical_json_bytes(context.runtime) != canonical_json_bytes(
        execution.runtime_identity
    ):
        raise ProbeTrainingArtifactError("production context runtime differs")
    anchors = execution.execution_anchors

    def recapture() -> None:
        if paths.final_report.exists() and not paths.final_report.is_symlink():
            _validate_production_envelope_anchors(
                anchors=anchors,
                git_provenance=execution.git_provenance,
                input_anchors_sha256=execution.input_anchors_sha256,
                runtime_identity=execution.runtime_identity,
                label="training post-publication anchors",
            )
        else:
            _fatal_artifact_numeric_call(
                lambda: assert_probe_training_execution_anchors_unchanged(
                    anchors,
                    project_root=project_root,
                    runtime=context.runtime,
                ),
                "training execution-anchor state validation",
            )
        if not paths.tracked_evidence.exists():
            current_git = capture_probe_v2_git_provenance(project_root)
            if canonical_json_bytes(current_git) != canonical_json_bytes(
                execution.git_provenance
            ):
                raise ProbeTrainingArtifactError("Git provenance changed during training")
        else:
            _assert_only_expected_evidence_dirty(
                project_root=project_root,
                evidence_path=paths.tracked_evidence,
            )
            validate_probe_v2_git_provenance(
                execution.git_provenance,
                project_root=project_root,
            )
        current_preflight = build_verified_probe_v2_preflight_gate_reference(
            context=execution, project_root=project_root
        )
        if canonical_json_bytes(current_preflight) != canonical_json_bytes(preflight):
            raise ProbeTrainingArtifactError("preflight gate changed during training")

    recapture()
    return _run_probe_training_transaction_impl(
        paths=paths,
        dataset=context.dataset,
        anchors=anchors,
        git_provenance=execution.git_provenance,
        preflight=preflight,
        require_production=True,
        authorization=_PRODUCTION_TRAINING_AUTHORIZATION,
        policy=PRODUCTION_ARTIFACT_POLICY,
        fit=fit_probe_candidates,
        assert_anchors_unchanged=recapture,
    )
