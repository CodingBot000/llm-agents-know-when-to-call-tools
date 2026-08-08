"""Fail-closed persistence for the preregistered Phase 1-H linear probe.

The local checkpoint and report are published as one directory rename.  A
durable marker is created before the first scaler fit; an interrupted attempt
is deliberately preserved and blocks automatic retry.  The tracked evidence
contains only aggregate metrics, counts, and cryptographic references.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from agent_tool_reliability.models.probe_training import (
    CLASSIFIER_MAX_ITER,
    C_CANDIDATES,
    EXPECTED_PROBE_CONTRACT_SHA256,
    CandidateScore,
    FittedProbeCandidate,
    ProbeDataset,
    ProbeProductionContext,
    ProbeTrainingRun,
    evaluate_split,
    fit_probe_candidates,
    flatten_hidden_states,
    quantize_metric_q12,
    select_candidate_index,
    validate_probe_runtime_environment,
)
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v1"
)
TRACKED_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v1.json"
)
CHECKPOINT_FILE_NAME = "checkpoint.v1.safetensors"
REPORT_FILE_NAME = "report.v1.json"
CANDIDATE_DIRECTORY_NAME = ".linear_probe_v1.candidate"
ATTEMPT_FILE_NAME = "attempt.v1.json"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v1.json"
)
ROOT_UV_LOCK_RELATIVE_PATH = "uv.lock"
PROBE_PROJECT_RELATIVE_PATH = "environments/probe/pyproject.toml"
PROBE_UV_LOCK_RELATIVE_PATH = "environments/probe/uv.lock"
PROBE_PYTHON_VERSION_RELATIVE_PATH = "environments/probe/.python-version"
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
    "scripts/train_probe.py",
    "src/agent_tool_reliability/models/probe_training.py",
    "src/agent_tool_reliability/models/probe_training_artifacts.py",
)

ARTIFACT_NAMESPACE = "project_independent_validation_v1"
ATTEMPT_SCOPE = "phase1h-qwen3-linear-probe-attempt-v1"
REPORT_SCOPE = "phase1h-qwen3-linear-probe-report-v1"
EVIDENCE_SCOPE = "phase1h-qwen3-linear-probe-evidence-v1"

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


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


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


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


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
    _require_exact_keys(
        value,
        {
            "contract_sha256",
            "compact_feature_report_sha256",
            "compact_feature_tensors_sha256",
            "compact_labels_sha256",
            "files",
            "files_sha256",
            "probe_environment",
            "probe_project_sha256",
            "probe_python_version_sha256",
            "probe_uv_lock_sha256",
            "readiness_evidence_sha256",
            "readiness_report_sha256",
            "root_uv_lock_sha256",
        },
        "execution anchors",
    )
    files = value.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ProbeTrainingArtifactError("execution anchor files are missing")
    for relative, digest in files.items():
        if type(relative) is not str or not relative or Path(relative).is_absolute():
            raise ProbeTrainingArtifactError("execution anchor path is invalid")
        _require_sha256(digest, f"execution anchor {relative}")
    if value.get("files_sha256") != sha256_bytes(canonical_json_bytes(files)):
        raise ProbeTrainingArtifactError("execution anchor aggregate differs")
    for key in (
        "contract_sha256",
        "compact_feature_report_sha256",
        "compact_feature_tensors_sha256",
        "compact_labels_sha256",
        "probe_project_sha256",
        "probe_python_version_sha256",
        "probe_uv_lock_sha256",
        "readiness_evidence_sha256",
        "readiness_report_sha256",
        "root_uv_lock_sha256",
    ):
        _require_sha256(value.get(key), key)
    if not isinstance(value.get("probe_environment"), Mapping):
        raise ProbeTrainingArtifactError("probe runtime anchor is missing")


def capture_probe_training_execution_anchors(
    project_root: Path = PROJECT_ROOT,
    *,
    implementation_relative_paths: Sequence[str] = IMPLEMENTATION_RELATIVE_PATHS,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture code, contracts, locks, and the already-validated probe runtime."""

    project_root = project_root.absolute()
    if tuple(implementation_relative_paths) != IMPLEMENTATION_RELATIVE_PATHS:
        raise ProbeTrainingArtifactError(
            "production execution anchor implementation inventory differs"
        )
    files: dict[str, str] = {}
    for relative in implementation_relative_paths:
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, "implementation")
        if not path.is_file() or path.is_symlink():
            raise ProbeTrainingArtifactError(f"implementation file is missing: {relative}")
        files[relative] = sha256_file(path)
    current_runtime = dict(validate_probe_runtime_environment())
    if runtime is not None and canonical_json_bytes(runtime) != canonical_json_bytes(
        current_runtime
    ):
        raise ProbeTrainingArtifactError("supplied runtime anchor is not current")
    runtime_value = current_runtime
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
    }
    for relative in references.values():
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, "execution anchor")
        if path.is_symlink() or not path.is_file():
            raise ProbeTrainingArtifactError(
                f"execution anchor file is missing: {relative}"
            )
    contract = _load_json(
        project_root / CONTRACT_RELATIVE_PATH, "probe training contract"
    )
    if sha256_file(project_root / CONTRACT_RELATIVE_PATH) != EXPECTED_PROBE_CONTRACT_SHA256:
        raise ProbeTrainingArtifactError("fixed probe training contract hash differs")
    input_anchor = contract.get("input_anchor")
    if not isinstance(input_anchor, Mapping):
        raise ProbeTrainingArtifactError("probe contract input anchor is missing")
    compact = input_anchor.get("compact_artifacts")
    if not isinstance(compact, Mapping):
        raise ProbeTrainingArtifactError("probe compact input anchors are missing")
    contract_references = {
        "feature_report": (
            compact.get("feature_report"),
            COMPACT_FEATURE_REPORT_RELATIVE_PATH,
        ),
        "feature_tensors": (
            compact.get("feature_tensors"),
            COMPACT_FEATURE_TENSORS_RELATIVE_PATH,
        ),
        "labels": (compact.get("labels"), COMPACT_LABELS_RELATIVE_PATH),
        "readiness_evidence": (
            input_anchor.get("readiness_evidence"),
            READINESS_EVIDENCE_RELATIVE_PATH,
        ),
        "readiness_report": (
            input_anchor.get("readiness_report"),
            READINESS_REPORT_RELATIVE_PATH,
        ),
    }
    for label, (reference, relative) in contract_references.items():
        if not isinstance(reference, Mapping):
            raise ProbeTrainingArtifactError(f"contract {label} reference is missing")
        path = project_root / relative
        if (
            reference.get("relative_path") != relative
            or reference.get("file_sha256") != sha256_file(path)
            or reference.get("size_bytes") != path.stat().st_size
        ):
            raise ProbeTrainingArtifactError(
                f"contract {label} reference differs from current bytes"
            )
    result: dict[str, Any] = {
        key: sha256_file(project_root / relative)
        for key, relative in references.items()
    }
    result.update(
        {
            "files": dict(sorted(files.items())),
            "files_sha256": sha256_bytes(
                canonical_json_bytes(dict(sorted(files.items())))
            ),
            "probe_environment": runtime_value,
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
        raise ProbeTrainingArtifactError("execution anchors changed during training")


def _array_sha256(value: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(value).tobytes(order="C")).hexdigest()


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
        "dataset": build_probe_dataset_anchor(dataset),
        "persistence": {
            "candidate_parameter_sets_persisted": len(run.candidates),
            "checkpoint_format": "safetensors-no-pickle-or-joblib",
            "metadata_empty": True,
            "per_row_values_persisted": False,
            "single_train_fitted_scaler_persisted": True,
        },
        "report_version": 1,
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
    return _with_semantic(value)


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def rebuild_probe_training_run_without_fit(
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


def _validate_binary_metrics_json(value: Any, label: str) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError(f"{label} must be an object")
    _require_exact_keys(value, _BINARY_METRICS_KEYS, label)
    confusion = value.get("confusion_tn_fp_fn_tp")
    if (
        not isinstance(confusion, list)
        or len(confusion) != 4
        or any(type(item) is not int or item < 0 for item in confusion)
    ):
        raise ProbeTrainingArtifactError(f"{label} confusion schema differs")
    reasons = value.get("undefined_reasons")
    if not isinstance(reasons, Mapping) or any(
        type(key) is not str or type(reason) is not str
        for key, reason in reasons.items()
    ):
        raise ProbeTrainingArtifactError(f"{label} undefined reasons differ")
    for key, item in value.items():
        if key in {"confusion_tn_fp_fn_tp", "undefined_reasons"}:
            continue
        if key in {"assigned_count", "binary_valid_count"}:
            if type(item) is not int or item < 0:
                raise ProbeTrainingArtifactError(f"{label} count differs")
        elif item is not None and (type(item) is not float or not math.isfinite(item)):
            raise ProbeTrainingArtifactError(f"{label} metric differs: {key}")


def _validate_split_evaluation_json(value: Any, label: str) -> None:
    if not isinstance(value, Mapping):
        raise ProbeTrainingArtifactError(f"{label} must be an object")
    _require_exact_keys(value, _SPLIT_EVALUATION_KEYS, label)
    _validate_binary_metrics_json(value.get("overall"), f"{label} overall")
    subgroups = value.get("subgroups")
    if not isinstance(subgroups, list):
        raise ProbeTrainingArtifactError(f"{label} subgroups must be an array")
    for index, subgroup in enumerate(subgroups):
        if not isinstance(subgroup, Mapping):
            raise ProbeTrainingArtifactError(f"{label} subgroup must be an object")
        _require_exact_keys(
            subgroup, _SUBGROUP_METRICS_KEYS, f"{label} subgroup {index}"
        )
        if (
            type(subgroup.get("dimension")) is not str
            or type(subgroup.get("value")) is not str
        ):
            raise ProbeTrainingArtifactError(f"{label} subgroup identity differs")
        _validate_binary_metrics_json(
            subgroup.get("metrics"), f"{label} subgroup {index} metrics"
        )


def _validate_report_structure(
    report: Mapping[str, Any],
    *,
    checkpoint_path: Path,
    checkpoint_reference_path: Path,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy,
) -> ProbeTrainingBundleSummary:
    _require_exact_keys(
        report,
        {
            "anchors",
            "artifact_namespace",
            "boundaries",
            "candidates",
            "checkpoint",
            "dataset",
            "persistence",
            "report_version",
            "scope",
            "selection",
            "semantic_sha256",
            "status",
        },
        "probe report",
    )
    if (
        report.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or report.get("report_version") != 1
        or report.get("scope") != REPORT_SCOPE
        or report.get("status") != "complete"
        or report.get("semantic_sha256") != _semantic_sha256(report)
    ):
        raise ProbeTrainingArtifactError("probe report envelope differs")
    _walk_forbidden_raw_keys(report)
    if canonical_json_bytes(report.get("anchors")) != canonical_json_bytes(anchors):
        raise ProbeTrainingArtifactError("probe report execution anchors differ")
    if canonical_json_bytes(report.get("dataset")) != canonical_json_bytes(
        build_probe_dataset_anchor(dataset)
    ):
        raise ProbeTrainingArtifactError("probe report dataset anchor differs")
    boundaries = report.get("boundaries")
    if boundaries != {
        "final_refit_performed": False,
        "official_test_rows_accessed": False,
        "predictions_persisted": False,
        "probe_training_performed": True,
        "raw_text_persisted": False,
        "strict_replay_uses_saved_parameters_without_fit": True,
    }:
        raise ProbeTrainingArtifactError("probe report boundary differs")
    persistence = report.get("persistence")
    if persistence != {
        "candidate_parameter_sets_persisted": policy.candidate_count,
        "checkpoint_format": "safetensors-no-pickle-or-joblib",
        "metadata_empty": True,
        "per_row_values_persisted": False,
        "single_train_fitted_scaler_persisted": True,
    }:
        raise ProbeTrainingArtifactError("probe report persistence policy differs")
    arrays, checkpoint_semantic = _load_checkpoint(checkpoint_path, policy)
    checkpoint = report.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise ProbeTrainingArtifactError("probe checkpoint reference is missing")
    _require_exact_keys(
        checkpoint,
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"},
        "probe checkpoint reference",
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
            candidate.get("train_metrics"), f"candidate {index} train metrics"
        )
        _validate_split_evaluation_json(
            candidate.get("validation_metrics"),
            f"candidate {index} validation metrics",
        )
        if (
            candidate.get("candidate_index") != index
            or candidate.get("c") != c_value
            or candidate.get("n_iter") != int(arrays["candidate_n_iter"][index])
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
    if not isinstance(selection, Mapping) or selection != {
        "selected_c": policy.c_candidates[selected_index],
        "selected_candidate_index": selected_index,
        "validation_auroc_q12": format(
            quantize_metric_q12(scores[selected_index].validation_auroc), "f"
        ),
        "validation_log_loss_q12": format(
            quantize_metric_q12(scores[selected_index].validation_log_loss), "f"
        ),
    }:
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


def _project_root_from_paths(paths: ProbeTrainingArtifactPaths) -> Path:
    return paths.project_root.absolute()


def verify_probe_training_bundle(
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
    expected_names = {CHECKPOINT_FILE_NAME, REPORT_FILE_NAME}
    try:
        names = {entry.name for entry in bundle.iterdir()}
    except OSError as error:
        raise ProbeTrainingArtifactError("probe bundle cannot be inspected") from error
    if names != expected_names:
        raise ProbeTrainingArtifactError("probe bundle file inventory differs")
    checkpoint_path = bundle / CHECKPOINT_FILE_NAME
    report_path = bundle / REPORT_FILE_NAME
    report = _load_json(report_path, "probe report")
    summary = _validate_report_structure(
        report,
        checkpoint_path=checkpoint_path,
        checkpoint_reference_path=paths.final_checkpoint,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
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


def strict_replay_probe_training(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    bundle_path: Path | None = None,
) -> ProbeTrainingBundleSummary:
    """Recompute every metric and winner from saved arrays without fitting."""

    summary = verify_probe_training_bundle(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
        bundle_path=bundle_path,
    )
    bundle = paths.final_bundle if bundle_path is None else bundle_path
    arrays, _ = _load_checkpoint(bundle / CHECKPOINT_FILE_NAME, policy)
    replayed = rebuild_probe_training_run_without_fit(
        arrays=arrays, dataset=dataset, policy=policy
    )
    expected = build_probe_training_report(
        run=replayed,
        dataset=dataset,
        anchors=anchors,
        checkpoint_path=bundle / CHECKPOINT_FILE_NAME,
        checkpoint_reference_path=paths.final_checkpoint,
        project_root=paths.project_root,
        policy=policy,
    )
    actual = _load_json(bundle / REPORT_FILE_NAME, "probe report")
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeTrainingArtifactError("strict no-fit replay differs from report")
    return summary


def _attempt_value(
    *, dataset: ProbeDataset, anchors: Mapping[str, Any]
) -> dict[str, Any]:
    return _with_semantic(
        {
            "anchors": dict(anchors),
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_version": 1,
            "boundary": {
                "automatic_retry_after_marker": False,
                "fit_may_start_after_marker_fsync": True,
                "official_test_rows_accessed": False,
            },
            "dataset": build_probe_dataset_anchor(dataset),
            "scope": ATTEMPT_SCOPE,
            "status": "fit_boundary_armed",
        }
    )


def begin_probe_training_attempt(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> Mapping[str, Any]:
    """Durably arm the no-retry boundary before the first scaler fit."""

    validate_probe_training_artifact_paths(paths)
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
    marker = _attempt_value(dataset=dataset, anchors=anchors)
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


def publish_probe_training_bundle_atomic(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    run: ProbeTrainingRun,
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingBundleSummary:
    """Verify the hidden pair and publish it with one directory rename."""

    validate_probe_training_artifact_paths(paths)
    expected_marker = _attempt_value(dataset=dataset, anchors=anchors)
    actual_marker = _load_json(paths.attempt_marker, "probe attempt marker")
    if canonical_json_bytes(actual_marker) != canonical_json_bytes(expected_marker):
        raise ProbeTrainingArtifactError("probe attempt marker differs")
    if paths.final_bundle.exists() or paths.final_bundle.is_symlink():
        raise ProbeTrainingArtifactError("final bundle appeared during training")
    arrays = _checkpoint_arrays(run)
    _validate_checkpoint_arrays(arrays, policy)
    if paths.candidate_checkpoint.exists() or paths.candidate_report.exists():
        raise ProbeTrainingArtifactError("candidate bundle is already partial")
    save_file(arrays, str(paths.candidate_checkpoint), metadata=None)
    with paths.candidate_checkpoint.open("r+b") as source:
        os.fsync(source.fileno())
    persisted_arrays, _ = _load_checkpoint(paths.candidate_checkpoint, policy)
    replayed_run = rebuild_probe_training_run_without_fit(
        arrays=persisted_arrays,
        dataset=dataset,
        policy=policy,
    )
    if replayed_run.selected_candidate_index != run.selected_candidate_index:
        raise ProbeTrainingArtifactError(
            "persisted candidate selection differs from completed run"
        )
    report = build_probe_training_report(
        run=replayed_run,
        dataset=dataset,
        anchors=anchors,
        checkpoint_path=paths.candidate_checkpoint,
        checkpoint_reference_path=paths.final_checkpoint,
        project_root=paths.project_root,
        policy=policy,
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
    # Removing the marker does not re-arm retry: the candidate directory itself
    # remains the durable orphan signal until the directory rename succeeds.
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_bundle)
    summary = strict_replay_probe_training(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
        bundle_path=paths.candidate_bundle,
    )
    if paths.final_bundle.exists() or paths.final_bundle.is_symlink():
        raise ProbeTrainingArtifactError("final bundle appeared before publication")
    os.rename(paths.candidate_bundle, paths.final_bundle)
    _fsync_directory(paths.bundle_parent)
    return verify_probe_training_bundle(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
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
) -> dict[str, Any]:
    report = _load_json(paths.final_report, "probe report")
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
    value = {
        "anchors": dict(anchors),
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "boundaries": {
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "strict_replay_verified": True,
        },
        "candidate_metrics_q12": candidate_metrics,
        "dataset": build_probe_dataset_anchor(dataset),
        "evidence_version": 1,
        "local_bundle": {
            "checkpoint": {
                **_file_reference(paths.final_checkpoint, paths.project_root),
                "semantic_sha256": bundle.checkpoint_semantic_sha256,
            },
            "report": {
                **_file_reference(paths.final_report, paths.project_root),
                "semantic_sha256": bundle.report_semantic_sha256,
            },
        },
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
) -> None:
    _walk_evidence_safety(value)
    _require_exact_keys(
        value,
        {
            "anchors",
            "artifact_namespace",
            "boundaries",
            "candidate_metrics_q12",
            "dataset",
            "evidence_version",
            "local_bundle",
            "scope",
            "selection",
            "semantic_sha256",
            "status",
        },
        "tracked probe evidence",
    )
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("evidence_version") != 1
        or value.get("scope") != EVIDENCE_SCOPE
        or value.get("status") != "verified_complete"
        or value.get("semantic_sha256") != _semantic_sha256(value)
        or canonical_json_bytes(value) != canonical_json_bytes(expected)
    ):
        raise ProbeTrainingArtifactError("tracked probe evidence differs")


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
    _validate_evidence_value(actual, expected=expected)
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
    _validate_evidence_value(actual, expected=expected)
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


def _bundle_orphan_candidates(
    paths: ProbeTrainingArtifactPaths,
) -> tuple[Path, ...]:
    if not paths.bundle_parent.exists():
        return ()
    return tuple(
        sorted(paths.bundle_parent.glob(".linear_probe_v1*candidate*"))
    )


def write_probe_training_evidence_atomic(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
) -> ProbeTrainingEvidenceSummary:
    """Publish exact tracked evidence last; never overwrite unrelated bytes."""

    validate_probe_training_artifact_paths(paths)
    bundle = strict_replay_probe_training(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    value = build_probe_training_evidence(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        bundle=bundle,
        policy=policy,
    )
    payload = _json_bytes(value)
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(
        paths.project_root, paths.tracked_evidence.parent, "manifest directory"
    )
    orphans = _evidence_orphan_candidates(paths.tracked_evidence)
    if orphans:
        raise ProbeTrainingArtifactError(
            f"orphan tracked evidence candidate requires inspection: {orphans[0]}"
        )
    if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
        existing = verify_probe_training_evidence(
            paths=paths, dataset=dataset, anchors=anchors, policy=policy
        )
        if paths.tracked_evidence.read_bytes() != payload:
            raise ProbeTrainingArtifactError(
                "existing tracked evidence formatting differs; refusing overwrite"
            )
        return existing
    candidate: Path | None = None
    try:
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
        actual = _load_json(candidate, "tracked evidence candidate")
        _validate_evidence_value(actual, expected=value)
        if paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink():
            raise ProbeTrainingArtifactError(
                "tracked evidence appeared during publication"
            )
        os.replace(candidate, paths.tracked_evidence)
        candidate = None
        _fsync_directory(paths.tracked_evidence.parent)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
    return verify_probe_training_evidence(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )


def check_probe_training_resume(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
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
    # A present bundle must be strict-valid even when evidence is absent.
    strict_replay_probe_training(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    if not evidence_present:
        return ProbeTrainingResumeDecision(
            "finalize_evidence", "verified bundle exists without tracked evidence"
        )
    verify_probe_training_evidence(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    return ProbeTrainingResumeDecision("skip", "bundle and evidence are exact")


def _run_probe_training_transaction_impl(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
    policy: ProbeTrainingArtifactPolicy = PRODUCTION_ARTIFACT_POLICY,
    fit: Callable[..., ProbeTrainingRun] = fit_probe_candidates,
    assert_anchors_unchanged: Callable[[], None] | None = None,
    after_bundle_published: Callable[[], None] | None = None,
) -> ProbeTrainingTransactionSummary:
    """Run once, recover evidence only, or skip without ever auto-refitting."""

    decision = check_probe_training_resume(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    if decision.action == "skip":
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        evidence = verify_probe_training_evidence(
            paths=paths, dataset=dataset, anchors=anchors, policy=policy
        )
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        return ProbeTrainingTransactionSummary("skip", evidence.bundle, evidence, False)
    if decision.action == "finalize_evidence":
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        evidence = write_probe_training_evidence_atomic(
            paths=paths, dataset=dataset, anchors=anchors, policy=policy
        )
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        return ProbeTrainingTransactionSummary(
            "finalize_evidence", evidence.bundle, evidence, False
        )

    armed = False

    def arm_before_first_fit() -> None:
        nonlocal armed
        if armed:
            raise ProbeTrainingArtifactError("attempt boundary was armed twice")
        if assert_anchors_unchanged is not None:
            assert_anchors_unchanged()
        begin_probe_training_attempt(
            paths=paths, dataset=dataset, anchors=anchors, policy=policy
        )
        armed = True

    run = fit(dataset, before_first_fit=arm_before_first_fit)
    if not armed:
        raise ProbeTrainingArtifactError("fit returned without arming attempt boundary")
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    bundle = publish_probe_training_bundle_atomic(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        run=run,
        policy=policy,
    )
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    if after_bundle_published is not None:
        after_bundle_published()
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    evidence = write_probe_training_evidence_atomic(
        paths=paths, dataset=dataset, anchors=anchors, policy=policy
    )
    if assert_anchors_unchanged is not None:
        assert_anchors_unchanged()
    return ProbeTrainingTransactionSummary("run", bundle, evidence, True)


def run_probe_training_transaction(
    *,
    paths: ProbeTrainingArtifactPaths,
    dataset: ProbeDataset,
    anchors: Mapping[str, Any],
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
    return _run_probe_training_transaction_impl(
        paths=paths,
        dataset=dataset,
        anchors=anchors,
        policy=policy,
        fit=fit,
        assert_anchors_unchanged=assert_anchors_unchanged,
        after_bundle_published=after_bundle_published,
    )


def run_production_probe_training_transaction(
    context: ProbeProductionContext,
    *,
    project_root: Path = PROJECT_ROOT,
) -> ProbeTrainingTransactionSummary:
    """Run the fixed production transaction with mandatory current recapture."""

    paths = ProbeTrainingArtifactPaths.production(project_root)
    anchors = capture_probe_training_execution_anchors(
        project_root, runtime=context.runtime
    )

    def recapture() -> None:
        assert_probe_training_execution_anchors_unchanged(
            anchors,
            project_root=project_root,
            runtime=context.runtime,
        )

    recapture()
    return _run_probe_training_transaction_impl(
        paths=paths,
        dataset=context.dataset,
        anchors=anchors,
        policy=PRODUCTION_ARTIFACT_POLICY,
        fit=fit_probe_candidates,
        assert_anchors_unchanged=recapture,
    )
