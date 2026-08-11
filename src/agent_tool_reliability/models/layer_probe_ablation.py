"""Fixed two-fit runner for the preregistered Phase 12 layer ablation.

The production transaction is deliberately narrow: it fits tuple indices 14
and 28, in that order, with one train-only scaler and one fresh fixed-C
classifier per representation.  A durable attempt marker is published before
the production feature tensor is decoded.  Tests use explicit synthetic paths,
contexts, datasets, and factories; those injection points cannot alter the
production policy.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Literal, Mapping, Sequence
import warnings

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save as save_safetensors_bytes
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agent_tool_reliability.evaluation import layer_probe_ablation_contract as contract
from agent_tool_reliability.evaluation import unified_eval_harness as raw_free
from agent_tool_reliability.models import probe_training_v2 as probe
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "phase12_qwen3_single_layer_probe_ablation_v1"
REPORT_SCOPE = "phase12-qwen3-single-layer-probe-ablation-report-v1"
EVIDENCE_SCOPE = "phase12-qwen3-single-layer-probe-ablation-evidence-v1"
ATTEMPT_SCOPE = "phase12-qwen3-single-layer-probe-ablation-attempt-v1"

EXPECTED_CONTRACT_FILE_SHA256 = (
    "abb929554b2db03b01d95c2c1b8d2e8a645f22e2b6c831e0840b6aeef458e84b"
)
EXPECTED_CONTRACT_SEMANTIC_SHA256 = (
    "619417344c9b4bc42e45257931ca84180056f0c58e52e7b28bd3b8eac5e073f5"
)
PREREGISTRATION_COMMIT = "624dac329c5728223e33fc73d397a437f88a9db4"
PREREGISTRATION_TREE = "7fdd3b51190c299cf79ee53ccf5b21a1c4e01424"
RUNNER_RELATIVE_PATHS = contract.PLANNED_RUNNER_RELATIVE_PATHS

CANDIDATE_DIRECTORY_NAME = ".layer_probe_ablation_v1.candidate"
FINAL_DIRECTORY_NAME = "layer_probe_ablation_v1"
ATTEMPT_FILE_NAME = "attempt.v1.json"
CHECKPOINT_FILE_NAME = "checkpoint.v1.safetensors"
REPORT_FILE_NAME = "report.v1.json"
EVIDENCE_FILE_NAME = Path(contract.TRACKED_EVIDENCE_RELATIVE_PATH).name

CLASSIFIER_C = 0.0001
CLASSIFIER_TOL = 1e-6
CLASSIFIER_MAX_ITER = 5_000
Q12_PATTERN = re.compile(r"-?[0-9]+\.[0-9]{12}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class LayerProbeAblationError(RuntimeError):
    """A fixed Phase 12 fit, persistence, or verification invariant failed."""


@dataclass(frozen=True, slots=True)
class LayerRepresentation:
    representation_id: str
    checkpoint_prefix: str
    tuple_index: int


REPRESENTATIONS = (
    LayerRepresentation(
        representation_id="middle_hidden_tuple_index_14",
        checkpoint_prefix="middle_14",
        tuple_index=14,
    ),
    LayerRepresentation(
        representation_id="last_hidden_tuple_index_28",
        checkpoint_prefix="last_28",
        tuple_index=28,
    ),
)


@dataclass(frozen=True, slots=True)
class LayerProbeAblationPolicy:
    """Exact data and tensor dimensions accepted by one transaction."""

    source_row_count: int = 900
    layer_count: int = 29
    hidden_size: int = 2_048
    development_smoke_assigned_count: int = 12
    development_smoke_binary_count: int = 10
    train_assigned_count: int = 708
    train_binary_count: int = 602
    train_label_zero_count: int = 215
    train_label_one_count: int = 387
    validation_assigned_count: int = 180
    validation_binary_count: int = 167
    validation_label_zero_count: int = 73
    validation_label_one_count: int = 94
    unresolved_null_count: int = 121

    def __post_init__(self) -> None:
        values = tuple(getattr(self, name) for name in self.__dataclass_fields__)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("ablation policy values must be non-negative integers")
        if self.source_row_count <= 0 or self.layer_count != 29 or self.hidden_size <= 0:
            raise ValueError("ablation tensor dimensions differ")
        if (
            self.development_smoke_assigned_count
            + self.train_assigned_count
            + self.validation_assigned_count
            != self.source_row_count
        ):
            raise ValueError("ablation assigned counts must total source rows")
        if (
            self.development_smoke_binary_count
            + self.train_binary_count
            + self.validation_binary_count
            + self.unresolved_null_count
            != self.source_row_count
        ):
            raise ValueError("ablation binary and null counts must total source rows")
        if (
            self.train_label_zero_count + self.train_label_one_count
            != self.train_binary_count
            or self.validation_label_zero_count + self.validation_label_one_count
            != self.validation_binary_count
        ):
            raise ValueError("ablation class counts differ")
        if min(
            self.train_label_zero_count,
            self.train_label_one_count,
            self.validation_label_zero_count,
            self.validation_label_one_count,
        ) <= 0:
            raise ValueError("ablation train and validation must contain both classes")
        if (
            self.development_smoke_binary_count
            > self.development_smoke_assigned_count
            or self.train_binary_count > self.train_assigned_count
            or self.validation_binary_count > self.validation_assigned_count
        ):
            raise ValueError("ablation binary counts exceed assigned counts")


PRODUCTION_POLICY = LayerProbeAblationPolicy()


@dataclass(frozen=True, slots=True)
class FittedLayerProbe:
    representation: LayerRepresentation
    scaler_mean: np.ndarray
    scaler_var: np.ndarray
    scaler_scale: np.ndarray
    scaler_n_samples_seen: int
    classes: np.ndarray
    coefficients: np.ndarray
    intercept: float
    n_iter: int
    train_evaluation: probe.SplitEvaluation
    validation_evaluation: probe.SplitEvaluation


@dataclass(frozen=True, slots=True)
class LayerProbeAblationRun:
    layers: tuple[FittedLayerProbe, ...]


@dataclass(frozen=True, slots=True)
class LayerProbeExecutionContext:
    contract_value: Mapping[str, Any]
    runtime_identity: Mapping[str, Any]
    execution_provenance: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class LayerProbeArtifactPaths:
    project_root: Path
    bundle_parent: Path
    candidate_bundle: Path
    final_bundle: Path
    attempt_marker: Path
    candidate_checkpoint: Path
    candidate_report: Path
    final_marker: Path
    final_checkpoint: Path
    final_report: Path
    tracked_evidence: Path
    evidence_candidate: Path

    @classmethod
    def production(
        cls, project_root: Path = PROJECT_ROOT
    ) -> "LayerProbeArtifactPaths":
        root = project_root.absolute()
        final = root / contract.LOCAL_FINAL_DIRECTORY_RELATIVE_PATH
        candidate = root / contract.LOCAL_CANDIDATE_DIRECTORY_RELATIVE_PATH
        evidence = root / contract.TRACKED_EVIDENCE_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_bundle=candidate,
            final_bundle=final,
            attempt_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_checkpoint=candidate / CHECKPOINT_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_marker=final / ATTEMPT_FILE_NAME,
            final_checkpoint=final / CHECKPOINT_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_evidence=evidence,
            evidence_candidate=evidence.parent / f".{evidence.name}.candidate",
        )

    @classmethod
    def synthetic(cls, root: Path) -> "LayerProbeArtifactPaths":
        project_root = root.absolute()
        parent = project_root / "local"
        final = parent / FINAL_DIRECTORY_NAME
        candidate = parent / CANDIDATE_DIRECTORY_NAME
        evidence = project_root / "manifests" / EVIDENCE_FILE_NAME
        return cls(
            project_root=project_root,
            bundle_parent=parent,
            candidate_bundle=candidate,
            final_bundle=final,
            attempt_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_checkpoint=candidate / CHECKPOINT_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_marker=final / ATTEMPT_FILE_NAME,
            final_checkpoint=final / CHECKPOINT_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_evidence=evidence,
            evidence_candidate=evidence.parent / f".{evidence.name}.candidate",
        )


@dataclass(frozen=True, slots=True)
class LayerProbeBundleSummary:
    marker_sha256: str
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    checkpoint_semantic_sha256: str
    report_sha256: str
    report_size_bytes: int
    report_semantic_sha256: str


@dataclass(frozen=True, slots=True)
class LayerProbeEvidenceSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    bundle: LayerProbeBundleSummary


@dataclass(frozen=True, slots=True)
class LayerProbeTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    bundle: LayerProbeBundleSummary
    evidence: LayerProbeEvidenceSummary
    fit_performed: bool
    strict_replay_performed: bool


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(canonical_json_bytes(value).decode("utf-8"))
    result["semantic_sha256"] = _semantic_sha256(result)
    return result


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise LayerProbeAblationError(f"{label} is missing or not a regular file")
    try:
        value = load_strict_json(path)
    except Exception as error:
        raise LayerProbeAblationError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise LayerProbeAblationError(f"{label} must be an object")
    return value


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise LayerProbeAblationError(f"{label} schema differs")


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise LayerProbeAblationError(f"{label} must be a lowercase SHA-256")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise LayerProbeAblationError(f"output appeared concurrently: {path.name}") from None
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
    except BaseException:
        # The partial file is intentionally retained as a no-retry signal.
        raise
    _fsync_directory(path.parent)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing a competing leaf."""

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        result = function(os.fsencode(source), os.fsencode(destination), 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        function = libc.renameat2
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        function.restype = ctypes.c_int
        result = function(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
    else:  # pragma: no cover - fail-closed portability boundary
        raise LayerProbeAblationError("exclusive directory rename is unavailable")
    if result != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists() or destination.is_symlink():
            raise LayerProbeAblationError("competing final directory appeared")
        raise LayerProbeAblationError(
            f"exclusive directory rename failed: errno={number}"
        )


def _assert_below_root(path: Path, root: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise LayerProbeAblationError(f"{label} escapes project root") from None
    cursor = root
    if cursor.is_symlink():
        raise LayerProbeAblationError("project root cannot be a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise LayerProbeAblationError(f"{label} contains a symlink")


def validate_artifact_paths(
    paths: LayerProbeArtifactPaths, *, require_production: bool
) -> None:
    values = tuple(getattr(paths, name) for name in paths.__dataclass_fields__)
    if any(not isinstance(path, Path) or not path.is_absolute() for path in values):
        raise LayerProbeAblationError("artifact paths must be absolute Path values")
    for name, path in zip(paths.__dataclass_fields__, values, strict=True):
        _assert_below_root(path, paths.project_root, f"artifact path {name}")
    if (
        paths.candidate_bundle.parent != paths.bundle_parent
        or paths.final_bundle.parent != paths.bundle_parent
        or paths.attempt_marker.parent != paths.candidate_bundle
        or paths.candidate_checkpoint.parent != paths.candidate_bundle
        or paths.candidate_report.parent != paths.candidate_bundle
        or paths.final_marker.parent != paths.final_bundle
        or paths.final_checkpoint.parent != paths.final_bundle
        or paths.final_report.parent != paths.final_bundle
        or paths.evidence_candidate.parent != paths.tracked_evidence.parent
        or paths.candidate_bundle == paths.final_bundle
    ):
        raise LayerProbeAblationError("artifact path relationships differ")
    if require_production and paths != LayerProbeArtifactPaths.production(PROJECT_ROOT):
        raise LayerProbeAblationError("production artifact paths differ")


def _validate_dataset(
    dataset: probe.ProbeDataset, policy: LayerProbeAblationPolicy
) -> None:
    if not isinstance(dataset, probe.ProbeDataset):
        raise LayerProbeAblationError("ablation dataset type differs")
    if (
        dataset.source_row_count != policy.source_row_count
        or dataset.excluded_development_smoke_count
        != policy.development_smoke_assigned_count
        or dataset.unresolved_null_count != policy.unresolved_null_count
    ):
        raise LayerProbeAblationError("ablation dataset aggregate counts differ")
    for split, name, binary_count, assigned_count, zeros, ones in (
        (
            dataset.train,
            "train",
            policy.train_binary_count,
            policy.train_assigned_count,
            policy.train_label_zero_count,
            policy.train_label_one_count,
        ),
        (
            dataset.validation,
            "validation",
            policy.validation_binary_count,
            policy.validation_assigned_count,
            policy.validation_label_zero_count,
            policy.validation_label_one_count,
        ),
    ):
        if (
            split.name != name
            or len(split.labels) != binary_count
            or split.assigned_count != assigned_count
            or split.hidden_states.shape
            != (binary_count, policy.layer_count, policy.hidden_size)
            or split.hidden_states.dtype != np.float32
            or Counter(int(item) for item in split.labels) != {0: zeros, 1: ones}
        ):
            raise LayerProbeAblationError(f"ablation {name} split differs")
        if not bool(np.isfinite(split.hidden_states).all()):
            raise LayerProbeAblationError(f"ablation {name} features are non-finite")


def _select_layer_features(
    split: probe.ProbeSplitData,
    representation: LayerRepresentation,
    policy: LayerProbeAblationPolicy,
) -> np.ndarray:
    if split.hidden_states.shape[1:] != (policy.layer_count, policy.hidden_size):
        raise LayerProbeAblationError("ablation hidden-state shape differs")
    selected = np.ascontiguousarray(
        split.hidden_states[:, representation.tuple_index, :], dtype=np.float64
    )
    if (
        selected.shape != (len(split.labels), policy.hidden_size)
        or selected.dtype != np.float64
        or not selected.flags.c_contiguous
        or not bool(np.isfinite(selected).all())
    ):
        raise LayerProbeAblationError("selected layer features are invalid")
    return selected


def _fatal_warning_call(operation: Callable[[], Any], label: str) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise LayerProbeAblationError(
            f"{label} emitted fatal {type(warning).__name__}"
        ) from None


def _validate_predictions(
    classifier: Any, features: np.ndarray, label: str
) -> tuple[np.ndarray, np.ndarray]:
    decision = np.asarray(classifier.decision_function(features), dtype=np.float64)
    probabilities = np.asarray(classifier.predict_proba(features), dtype=np.float64)
    if decision.shape != (features.shape[0],) or probabilities.shape != (
        features.shape[0],
        2,
    ):
        raise LayerProbeAblationError(f"{label} prediction shape differs")
    if (
        not bool(np.isfinite(decision).all())
        or not bool(np.isfinite(probabilities).all())
        or bool(np.any(probabilities < 0.0))
        or bool(np.any(probabilities > 1.0))
        or not bool(
            np.array_equal(
                probabilities.sum(axis=1),
                np.ones(features.shape[0], dtype=np.float64),
            )
        )
    ):
        raise LayerProbeAblationError(f"{label} predictions are invalid")
    return decision, probabilities[:, 1]


def fit_layer_probes(
    dataset: probe.ProbeDataset,
    *,
    policy: LayerProbeAblationPolicy = PRODUCTION_POLICY,
    scaler_factory: Callable[..., Any] | None = None,
    classifier_factory: Callable[..., Any] | None = None,
) -> LayerProbeAblationRun:
    """Fit exactly the preregistered middle and last representations."""

    _validate_dataset(dataset, policy)
    scaler_constructor = StandardScaler if scaler_factory is None else scaler_factory
    classifier_constructor = (
        LogisticRegression if classifier_factory is None else classifier_factory
    )
    layers: list[FittedLayerProbe] = []
    scaler_instances: list[Any] = []
    classifier_instances: list[Any] = []
    for representation in REPRESENTATIONS:
        train = _select_layer_features(dataset.train, representation, policy)
        validation = _select_layer_features(dataset.validation, representation, policy)
        scaler = _fatal_warning_call(
            lambda: scaler_constructor(copy=True, with_mean=True, with_std=True),
            f"{representation.representation_id} scaler initialization",
        )
        if any(scaler is earlier for earlier in scaler_instances):
            raise LayerProbeAblationError("scaler factory reused an estimator instance")
        scaler_instances.append(scaler)

        def scale_and_validate() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
            train_scaled = np.asarray(scaler.fit_transform(train))
            validation_scaled = np.asarray(scaler.transform(validation))
            mean = np.asarray(getattr(scaler, "mean_", None), dtype=np.float64)
            variance = np.asarray(getattr(scaler, "var_", None), dtype=np.float64)
            scale = np.asarray(getattr(scaler, "scale_", None), dtype=np.float64)
            seen = np.asarray(getattr(scaler, "n_samples_seen_", None))
            if (
                train_scaled.dtype != np.float64
                or validation_scaled.dtype != np.float64
                or train_scaled.shape != train.shape
                or validation_scaled.shape != validation.shape
                or not bool(np.isfinite(train_scaled).all())
                or not bool(np.isfinite(validation_scaled).all())
                or mean.shape != (policy.hidden_size,)
                or variance.shape != (policy.hidden_size,)
                or scale.shape != (policy.hidden_size,)
                or not bool(np.isfinite(mean).all())
                or not bool(np.isfinite(variance).all())
                or not bool(np.isfinite(scale).all())
                or bool(np.any(variance < 0.0))
                or bool(np.any(scale <= 0.0))
                or seen.ndim != 0
                or int(seen) != policy.train_binary_count
                or getattr(scaler, "n_features_in_", None) != policy.hidden_size
            ):
                raise LayerProbeAblationError("fitted scaler state is invalid")
            return train_scaled, validation_scaled, mean, variance, scale, int(seen)

        train_scaled, validation_scaled, mean, variance, scale, seen = (
            _fatal_warning_call(
                scale_and_validate,
                f"{representation.representation_id} StandardScaler",
            )
        )
        classifier = _fatal_warning_call(
            lambda: classifier_constructor(
                C=CLASSIFIER_C,
                l1_ratio=0.0,
                dual=False,
                tol=CLASSIFIER_TOL,
                fit_intercept=True,
                class_weight=None,
                solver="lbfgs",
                max_iter=CLASSIFIER_MAX_ITER,
                warm_start=False,
            ),
            f"{representation.representation_id} classifier initialization",
        )
        if any(classifier is earlier for earlier in classifier_instances):
            raise LayerProbeAblationError(
                "classifier factory reused an estimator instance"
            )
        classifier_instances.append(classifier)

        def fit_predict_validate() -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            int,
        ]:
            classifier.fit(train_scaled, dataset.train.labels)
            train_logits, train_p1 = _validate_predictions(
                classifier, train_scaled, f"{representation.representation_id} train"
            )
            validation_logits, validation_p1 = _validate_predictions(
                classifier,
                validation_scaled,
                f"{representation.representation_id} validation",
            )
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
                or coefficients.shape != (1, policy.hidden_size)
                or intercepts.shape != (1,)
                or iterations.shape != (1,)
                or not bool(np.isfinite(coefficients).all())
                or not bool(np.isfinite(intercepts).all())
            ):
                raise LayerProbeAblationError("fitted classifier state is invalid")
            n_iter = int(iterations[0])
            if n_iter <= 0 or n_iter >= CLASSIFIER_MAX_ITER:
                raise LayerProbeAblationError("classifier did not converge before max_iter")
            return (
                train_logits,
                train_p1,
                validation_logits,
                validation_p1,
                classes,
                np.ascontiguousarray(coefficients[0]).copy(),
                float(intercepts[0]),
                n_iter,
            )

        (
            train_logits,
            train_p1,
            validation_logits,
            validation_p1,
            classes,
            coefficients,
            intercept,
            n_iter,
        ) = _fatal_warning_call(
            fit_predict_validate, representation.representation_id
        )
        train_evaluation = _fatal_warning_call(
            lambda: probe.evaluate_split(dataset.train, train_logits, train_p1),
            f"{representation.representation_id} train metrics",
        )
        validation_evaluation = _fatal_warning_call(
            lambda: probe.evaluate_split(
                dataset.validation, validation_logits, validation_p1
            ),
            f"{representation.representation_id} validation metrics",
        )
        if (
            validation_evaluation.overall.auroc is None
            or validation_evaluation.overall.log_loss is None
        ):
            raise LayerProbeAblationError("validation selection metrics are undefined")
        layers.append(
            FittedLayerProbe(
                representation=representation,
                scaler_mean=np.ascontiguousarray(mean).copy(),
                scaler_var=np.ascontiguousarray(variance).copy(),
                scaler_scale=np.ascontiguousarray(scale).copy(),
                scaler_n_samples_seen=seen,
                classes=np.ascontiguousarray(classes).copy(),
                coefficients=coefficients,
                intercept=intercept,
                n_iter=n_iter,
                train_evaluation=train_evaluation,
                validation_evaluation=validation_evaluation,
            )
        )
    if tuple(item.representation for item in layers) != REPRESENTATIONS:
        raise LayerProbeAblationError("representation execution order differs")
    return LayerProbeAblationRun(tuple(layers))


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def rebuild_layer_probe_run_without_fit(
    *,
    arrays: Mapping[str, np.ndarray],
    dataset: probe.ProbeDataset,
    policy: LayerProbeAblationPolicy = PRODUCTION_POLICY,
) -> LayerProbeAblationRun:
    """Recompute scores and metrics from saved arrays without estimator fit."""

    _validate_dataset(dataset, policy)
    _validate_checkpoint_arrays(arrays, policy)

    def rebuild() -> LayerProbeAblationRun:
        layers: list[FittedLayerProbe] = []
        for representation in REPRESENTATIONS:
            prefix = representation.checkpoint_prefix
            train = _select_layer_features(dataset.train, representation, policy)
            validation = _select_layer_features(
                dataset.validation, representation, policy
            )
            mean = arrays[f"{prefix}.scaler_mean"]
            scale = arrays[f"{prefix}.scaler_scale"]
            coefficients = arrays[f"{prefix}.coefficients"]
            intercept = float(arrays[f"{prefix}.intercept"])
            train_scaled = (train - mean) / scale
            validation_scaled = (validation - mean) / scale
            train_logits = train_scaled @ coefficients + intercept
            validation_logits = validation_scaled @ coefficients + intercept
            train_p1 = _stable_sigmoid(train_logits)
            validation_p1 = _stable_sigmoid(validation_logits)
            if not all(
                bool(np.isfinite(value).all())
                for value in (
                    train_scaled,
                    validation_scaled,
                    train_logits,
                    validation_logits,
                    train_p1,
                    validation_p1,
                )
            ):
                raise LayerProbeAblationError("strict replay values are non-finite")
            layers.append(
                FittedLayerProbe(
                    representation=representation,
                    scaler_mean=np.ascontiguousarray(mean).copy(),
                    scaler_var=np.ascontiguousarray(
                        arrays[f"{prefix}.scaler_var"]
                    ).copy(),
                    scaler_scale=np.ascontiguousarray(scale).copy(),
                    scaler_n_samples_seen=int(
                        arrays[f"{prefix}.scaler_n_samples_seen"]
                    ),
                    classes=np.ascontiguousarray(
                        arrays[f"{prefix}.classes"]
                    ).copy(),
                    coefficients=np.ascontiguousarray(coefficients).copy(),
                    intercept=intercept,
                    n_iter=int(arrays[f"{prefix}.n_iter"]),
                    train_evaluation=probe.evaluate_split(
                        dataset.train, train_logits, train_p1
                    ),
                    validation_evaluation=probe.evaluate_split(
                        dataset.validation, validation_logits, validation_p1
                    ),
                )
            )
        return LayerProbeAblationRun(tuple(layers))

    return _fatal_warning_call(rebuild, "saved-parameter strict replay")


def _checkpoint_key(representation: LayerRepresentation, suffix: str) -> str:
    return f"{representation.checkpoint_prefix}.{suffix}"


CHECKPOINT_SUFFIXES = (
    "scaler_mean",
    "scaler_var",
    "scaler_scale",
    "scaler_n_samples_seen",
    "classes",
    "coefficients",
    "intercept",
    "n_iter",
)
CHECKPOINT_TENSOR_KEYS = frozenset(
    _checkpoint_key(representation, suffix)
    for representation in REPRESENTATIONS
    for suffix in CHECKPOINT_SUFFIXES
)


def checkpoint_arrays(run: LayerProbeAblationRun) -> dict[str, np.ndarray]:
    if tuple(item.representation for item in run.layers) != REPRESENTATIONS:
        raise LayerProbeAblationError("checkpoint layer inventory differs")
    arrays: dict[str, np.ndarray] = {}
    for item in run.layers:
        prefix = item.representation.checkpoint_prefix
        arrays.update(
            {
                f"{prefix}.scaler_mean": np.ascontiguousarray(
                    item.scaler_mean, dtype=np.float64
                ),
                f"{prefix}.scaler_var": np.ascontiguousarray(
                    item.scaler_var, dtype=np.float64
                ),
                f"{prefix}.scaler_scale": np.ascontiguousarray(
                    item.scaler_scale, dtype=np.float64
                ),
                f"{prefix}.scaler_n_samples_seen": np.asarray(
                    item.scaler_n_samples_seen, dtype=np.int64
                ),
                f"{prefix}.classes": np.ascontiguousarray(
                    item.classes, dtype=np.int64
                ),
                f"{prefix}.coefficients": np.ascontiguousarray(
                    item.coefficients, dtype=np.float64
                ),
                f"{prefix}.intercept": np.asarray(item.intercept, dtype=np.float64),
                f"{prefix}.n_iter": np.asarray(item.n_iter, dtype=np.int64),
            }
        )
    return arrays


def _array_sha256(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return sha256(memoryview(contiguous).cast("B")).hexdigest()


def checkpoint_semantic_sha256(arrays: Mapping[str, np.ndarray]) -> str:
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
    arrays: Mapping[str, np.ndarray], policy: LayerProbeAblationPolicy
) -> None:
    if frozenset(arrays) != CHECKPOINT_TENSOR_KEYS or len(arrays) != 16:
        raise LayerProbeAblationError("checkpoint must contain exactly 16 tensors")
    for representation in REPRESENTATIONS:
        prefix = representation.checkpoint_prefix
        expected = {
            f"{prefix}.scaler_mean": (np.dtype("float64"), (policy.hidden_size,)),
            f"{prefix}.scaler_var": (np.dtype("float64"), (policy.hidden_size,)),
            f"{prefix}.scaler_scale": (np.dtype("float64"), (policy.hidden_size,)),
            f"{prefix}.scaler_n_samples_seen": (np.dtype("int64"), ()),
            f"{prefix}.classes": (np.dtype("int64"), (2,)),
            f"{prefix}.coefficients": (np.dtype("float64"), (policy.hidden_size,)),
            f"{prefix}.intercept": (np.dtype("float64"), ()),
            f"{prefix}.n_iter": (np.dtype("int64"), ()),
        }
        for name, (dtype, shape) in expected.items():
            value = arrays[name]
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
                raise LayerProbeAblationError(f"checkpoint tensor schema differs: {name}")
            if np.issubdtype(dtype, np.floating) and not bool(np.isfinite(value).all()):
                raise LayerProbeAblationError(f"checkpoint tensor is non-finite: {name}")
        variance = arrays[f"{prefix}.scaler_var"]
        scale = arrays[f"{prefix}.scaler_scale"]
        if (
            int(arrays[f"{prefix}.scaler_n_samples_seen"])
            != policy.train_binary_count
            or not np.array_equal(
                arrays[f"{prefix}.classes"], np.asarray([0, 1], dtype=np.int64)
            )
            or bool(np.any(variance < 0.0))
            or bool(np.any(scale <= 0.0))
            or int(arrays[f"{prefix}.n_iter"]) <= 0
            or int(arrays[f"{prefix}.n_iter"]) >= CLASSIFIER_MAX_ITER
        ):
            raise LayerProbeAblationError("checkpoint fitted state differs")
        if not bool(
            np.array_equal(
                scale[variance == 0.0],
                np.ones(np.count_nonzero(variance == 0.0)),
            )
        ):
            raise LayerProbeAblationError("zero-variance scale must equal one")
        positive = variance > 0.0
        if bool(np.any(positive)) and not bool(
            np.allclose(scale[positive], np.sqrt(variance[positive]), rtol=1e-12, atol=0.0)
        ):
            raise LayerProbeAblationError("positive-variance scale differs")


def load_checkpoint(
    path: Path, policy: LayerProbeAblationPolicy
) -> tuple[dict[str, np.ndarray], str]:
    if path.is_symlink() or not path.is_file():
        raise LayerProbeAblationError("checkpoint is missing or not a regular file")
    try:
        with safe_open(str(path), framework="np") as source:
            if source.metadata() is not None:
                raise LayerProbeAblationError("checkpoint metadata must be empty")
            if frozenset(source.keys()) != CHECKPOINT_TENSOR_KEYS:
                raise LayerProbeAblationError("checkpoint tensor inventory differs")
            arrays = {name: source.get_tensor(name) for name in source.keys()}
    except LayerProbeAblationError:
        raise
    except Exception as error:
        raise LayerProbeAblationError(
            f"checkpoint cannot be loaded: {type(error).__name__}"
        ) from None
    _validate_checkpoint_arrays(arrays, policy)
    return arrays, checkpoint_semantic_sha256(arrays)


def _q12(value: float) -> str:
    return format(probe.quantize_metric_q12(value), "f")


def _metrics_json(evaluation: probe.SplitEvaluation) -> dict[str, Any]:
    return evaluation.overall.to_json_value()


def representation_metrics(run: LayerProbeAblationRun) -> list[dict[str, Any]]:
    if tuple(item.representation for item in run.layers) != REPRESENTATIONS:
        raise LayerProbeAblationError("representation result inventory differs")
    reference_auroc = float(contract.ALL_LAYER_REFERENCE["validation_auroc_raw"])
    reference_loss = float(contract.ALL_LAYER_REFERENCE["validation_log_loss_raw"])
    result: list[dict[str, Any]] = []
    for item in run.layers:
        auroc = item.validation_evaluation.overall.auroc
        loss = item.validation_evaluation.overall.log_loss
        if auroc is None or loss is None:
            raise LayerProbeAblationError("validation metrics must be defined")
        auroc_delta = float(auroc - reference_auroc)
        loss_delta = float(loss - reference_loss)
        result.append(
            {
                "c": CLASSIFIER_C,
                "feature_dimension": len(item.coefficients),
                "n_iter": item.n_iter,
                "representation_id": item.representation.representation_id,
                "train_metrics": _metrics_json(item.train_evaluation),
                "tuple_index": item.representation.tuple_index,
                "validation_auroc_delta_vs_all_layer_q12": _q12(auroc_delta),
                "validation_auroc_delta_vs_all_layer_raw": auroc_delta,
                "validation_auroc_q12": _q12(auroc),
                "validation_auroc_raw": auroc,
                "validation_log_loss_delta_vs_all_layer_q12": _q12(loss_delta),
                "validation_log_loss_delta_vs_all_layer_raw": loss_delta,
                "validation_log_loss_q12": _q12(loss),
                "validation_log_loss_raw": loss,
                "validation_metrics": _metrics_json(item.validation_evaluation),
            }
        )
    return result


def build_dataset_anchor(
    dataset: probe.ProbeDataset, policy: LayerProbeAblationPolicy
) -> dict[str, Any]:
    _validate_dataset(dataset, policy)

    def split_anchor(split: probe.ProbeSplitData) -> dict[str, Any]:
        pairs = [
            {"class_value": int(label), "row_identifier": task_id}
            for task_id, label in zip(split.task_ids, split.labels, strict=True)
        ]
        return {
            "assigned_count": split.assigned_count,
            "binary_valid_count": len(split.labels),
            "class_one_count": int(np.sum(split.labels == 1)),
            "class_zero_count": int(np.sum(split.labels == 0)),
            "feature_payload_sha256": _array_sha256(split.hidden_states),
            "id_array_sha256": sha256_bytes(
                canonical_json_bytes(list(split.task_ids))
            ),
            "id_class_pairs_sha256": sha256_bytes(canonical_json_bytes(pairs)),
            "target_payload_sha256": _array_sha256(split.labels),
        }

    return _with_semantic(
        {
            "development_smoke_assigned_count": dataset.excluded_development_smoke_count,
            "development_smoke_binary_count": policy.development_smoke_binary_count,
            "source_row_count": dataset.source_row_count,
            "train": split_anchor(dataset.train),
            "unresolved_null_count": dataset.unresolved_null_count,
            "validation": split_anchor(dataset.validation),
        }
    )


def _run_git(root: Path, arguments: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=check,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LayerProbeAblationError("Git provenance command failed") from error


def _git_text(root: Path, arguments: Sequence[str]) -> str:
    result = _run_git(root, arguments)
    if result.stderr:
        raise LayerProbeAblationError("Git provenance command wrote stderr")
    return result.stdout.rstrip("\n")


def _git_file_bytes(root: Path, commit_sha: str, relative_path: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "show", f"{commit_sha}:{relative_path}"],
            cwd=root,
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LayerProbeAblationError(
            f"Git object is missing: {commit_sha}:{relative_path}"
        ) from error
    if result.stderr:
        raise LayerProbeAblationError("Git object lookup wrote stderr")
    return result.stdout


def capture_production_execution_provenance(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root.absolute()
    if root != PROJECT_ROOT.absolute():
        raise LayerProbeAblationError("production project root differs")
    status = _git_text(root, ["status", "--porcelain=v1", "--untracked-files=all"])
    if status:
        raise LayerProbeAblationError("production runner requires a clean Git status")
    head = _git_text(root, ["rev-parse", "HEAD"])
    tree = _git_text(root, ["rev-parse", "HEAD^{tree}"])
    prereg_tree = _git_text(root, ["rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}"])
    if prereg_tree != PREREGISTRATION_TREE:
        raise LayerProbeAblationError("preregistration Git tree differs")
    ancestor = _run_git(
        root,
        ["merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        check=False,
    )
    if ancestor.returncode != 0:
        raise LayerProbeAblationError("runner commit does not descend from preregistration")
    if sha256(_git_file_bytes(root, PREREGISTRATION_COMMIT, contract.CONTRACT_RELATIVE_PATH)).hexdigest() != EXPECTED_CONTRACT_FILE_SHA256:
        raise LayerProbeAblationError("preregistered contract Git object differs")
    for relative in RUNNER_RELATIVE_PATHS:
        absent = _run_git(
            root, ["cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"], check=False
        )
        if absent.returncode == 0:
            raise LayerProbeAblationError("runner existed in preregistration commit")
    implementation: list[dict[str, Any]] = []
    for relative in RUNNER_RELATIVE_PATHS:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise LayerProbeAblationError(f"runner file is missing: {relative}")
        committed = _git_file_bytes(root, head, relative)
        working = path.read_bytes()
        if working != committed:
            raise LayerProbeAblationError(f"runner file differs from HEAD: {relative}")
        implementation.append(
            {
                "file_sha256": sha256(working).hexdigest(),
                "relative_path": relative,
                "size_bytes": len(working),
            }
        )
    return _with_semantic(
        {
            "implementation_files": implementation,
            "preregistration_commit_sha": PREREGISTRATION_COMMIT,
            "preregistration_tree_sha": PREREGISTRATION_TREE,
            "runner_commit_sha": head,
            "runner_tree_sha": tree,
            "status_at_attempt_start": "clean",
        }
    )


def validate_execution_provenance(
    value: Mapping[str, Any], project_root: Path = PROJECT_ROOT
) -> None:
    if not isinstance(value, Mapping):
        raise LayerProbeAblationError("execution provenance must be an object")
    _require_exact_keys(
        value,
        {
            "implementation_files",
            "preregistration_commit_sha",
            "preregistration_tree_sha",
            "runner_commit_sha",
            "runner_tree_sha",
            "semantic_sha256",
            "status_at_attempt_start",
        },
        "execution provenance",
    )
    if value.get("semantic_sha256") != _semantic_sha256(value):
        raise LayerProbeAblationError("execution provenance semantic differs")
    if (
        value.get("preregistration_commit_sha") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree_sha") != PREREGISTRATION_TREE
        or value.get("status_at_attempt_start") != "clean"
    ):
        raise LayerProbeAblationError("execution provenance boundary differs")
    head = _require_sha256(value.get("runner_commit_sha"), "runner commit")
    tree = _require_sha256(value.get("runner_tree_sha"), "runner tree")
    root = project_root.absolute()
    if _git_text(root, ["rev-parse", f"{head}^{{tree}}"]) != tree:
        raise LayerProbeAblationError("stored runner tree differs")
    ancestor = _run_git(
        root,
        ["merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        check=False,
    )
    if ancestor.returncode != 0:
        raise LayerProbeAblationError("stored runner ancestry differs")
    files = value.get("implementation_files")
    if not isinstance(files, list) or len(files) != len(RUNNER_RELATIVE_PATHS):
        raise LayerProbeAblationError("execution implementation inventory differs")
    if [item.get("relative_path") for item in files if isinstance(item, Mapping)] != list(RUNNER_RELATIVE_PATHS):
        raise LayerProbeAblationError("execution implementation order differs")
    for item, relative in zip(files, RUNNER_RELATIVE_PATHS, strict=True):
        if not isinstance(item, Mapping):
            raise LayerProbeAblationError("execution implementation entry differs")
        _require_exact_keys(item, {"file_sha256", "relative_path", "size_bytes"}, "execution implementation")
        payload = _git_file_bytes(root, head, relative)
        if (
            item.get("relative_path") != relative
            or item.get("file_sha256") != sha256(payload).hexdigest()
            or item.get("size_bytes") != len(payload)
        ):
            raise LayerProbeAblationError("stored runner source binding differs")


def _validate_runtime_against_contract(
    runtime: Mapping[str, Any], contract_value: Mapping[str, Any]
) -> None:
    expected = contract_value.get("ablation_protocol", {}).get("runtime", {})
    if (
        runtime.get("environment_variables") != expected.get("environment_variables")
        or runtime.get("packages") != expected.get("packages")
        or runtime.get("python") != expected.get("python")
        or runtime.get("network_access_allowed") is not False
        or runtime.get("offline") is not True
    ):
        raise LayerProbeAblationError("ablation runtime differs from contract")


def _validate_production_policy_against_contract(
    contract_value: Mapping[str, Any],
) -> None:
    protocol = contract_value.get("ablation_protocol")
    if not isinstance(protocol, Mapping):
        raise LayerProbeAblationError("ablation protocol is missing")
    data = protocol.get("data")
    fit = protocol.get("fit")
    preprocessing = protocol.get("preprocessing")
    representations = protocol.get("representations")
    if (
        not isinstance(data, Mapping)
        or not isinstance(fit, Mapping)
        or not isinstance(preprocessing, Mapping)
        or not isinstance(representations, list)
    ):
        raise LayerProbeAblationError("ablation protocol sections differ")
    expected_representations = [
        {
            "feature_dimension": PRODUCTION_POLICY.hidden_size,
            "feature_operation": "select_exact_tuple_index_without_pooling",
            "representation_id": representation.representation_id,
            "selection_rationale": rationale,
            "tuple_index": representation.tuple_index,
        }
        for representation, rationale in zip(
            REPRESENTATIONS,
            (
                "arithmetic_midpoint_of_inclusive_indices_0_through_28",
                "last_available_hidden_tuple_index",
            ),
            strict=True,
        )
    ]
    if representations != expected_representations:
        raise LayerProbeAblationError("production representation policy differs")
    if (
        data.get("development_smoke_excluded")
        != PRODUCTION_POLICY.development_smoke_assigned_count
        or data.get("null_outcomes_preserved_and_excluded")
        != PRODUCTION_POLICY.unresolved_null_count
        or data.get("train_binary_count") != PRODUCTION_POLICY.train_binary_count
        or data.get("validation_binary_count")
        != PRODUCTION_POLICY.validation_binary_count
        or data.get("train_binary_class_counts")
        != {
            "class_one": PRODUCTION_POLICY.train_label_one_count,
            "class_zero": PRODUCTION_POLICY.train_label_zero_count,
        }
        or data.get("validation_binary_class_counts")
        != {
            "class_one": PRODUCTION_POLICY.validation_label_one_count,
            "class_zero": PRODUCTION_POLICY.validation_label_zero_count,
        }
        or fit.get("c") != "0.0001"
        or fit.get("fit_count") != 2
        or fit.get("max_iter") != CLASSIFIER_MAX_ITER
        or fit.get("solver") != "lbfgs"
        or fit.get("tol") != "0.000001"
        or fit.get("new_c_search_allowed") is not False
        or preprocessing.get("fit_scope")
        != "separately_on_train_602_for_each_single_layer"
        or preprocessing.get("input_dtype")
        != "float64_cast_from_stored_float32"
    ):
        raise LayerProbeAblationError("production fit or data policy differs")


def build_production_execution_context(
    project_root: Path = PROJECT_ROOT,
) -> LayerProbeExecutionContext:
    if project_root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationError("production project root differs")
    contract_value = contract.verify_contract_file(project_root)
    if (
        contract.contract_file_sha256(project_root) != EXPECTED_CONTRACT_FILE_SHA256
        or contract_value.get("semantic_sha256")
        != EXPECTED_CONTRACT_SEMANTIC_SHA256
    ):
        raise LayerProbeAblationError("Phase 12 contract identity differs")
    _validate_production_policy_against_contract(contract_value)
    _prior_contract, runtime = probe.verify_probe_v2_metadata_context(project_root)
    _validate_runtime_against_contract(runtime, contract_value)
    provenance = capture_production_execution_provenance(project_root)
    return LayerProbeExecutionContext(contract_value, runtime, provenance)


def _contract_reference(value: Mapping[str, Any]) -> dict[str, Any]:
    if value.get("semantic_sha256") != EXPECTED_CONTRACT_SEMANTIC_SHA256:
        raise LayerProbeAblationError("execution contract semantic differs")
    return {
        "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
        "scope": contract.CONTRACT_SCOPE,
        "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
    }


def _attempt_value(context: LayerProbeExecutionContext) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "attempt_version": 1,
            "boundary": {
                "automatic_retry_after_marker": False,
                "numeric_tensor_decode_allowed_after_marker_fsync": True,
                "official_test_rows_accessed": False,
            },
            "contract": _contract_reference(context.contract_value),
            "created_at_utc": datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "execution_provenance": json.loads(
                canonical_json_bytes(context.execution_provenance)
            ),
            "runtime_identity": json.loads(canonical_json_bytes(context.runtime_identity)),
            "scope": ATTEMPT_SCOPE,
            "status": "numeric_boundary_armed",
        }
    )


def _validate_attempt(value: Mapping[str, Any]) -> None:
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_number",
            "attempt_version",
            "boundary",
            "contract",
            "created_at_utc",
            "execution_provenance",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
        },
        "ablation attempt marker",
    )
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("attempt_number") != 1
        or value.get("attempt_version") != 1
        or value.get("scope") != ATTEMPT_SCOPE
        or value.get("status") != "numeric_boundary_armed"
        or value.get("semantic_sha256") != _semantic_sha256(value)
        or value.get("contract")
        != {
            "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
            "scope": contract.CONTRACT_SCOPE,
            "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
        }
        or value.get("boundary")
        != {
            "automatic_retry_after_marker": False,
            "numeric_tensor_decode_allowed_after_marker_fsync": True,
            "official_test_rows_accessed": False,
        }
        or type(value.get("created_at_utc")) is not str
        or not value["created_at_utc"].endswith("Z")
    ):
        raise LayerProbeAblationError("ablation attempt marker differs")


def _begin_attempt(
    paths: LayerProbeArtifactPaths, context: LayerProbeExecutionContext
) -> dict[str, Any]:
    if paths.candidate_bundle.exists() or paths.candidate_bundle.is_symlink():
        raise LayerProbeAblationError("earlier candidate blocks same-version retry")
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    _fsync_directory(paths.bundle_parent.parent)
    try:
        paths.candidate_bundle.mkdir(mode=0o700)
    except FileExistsError:
        raise LayerProbeAblationError("earlier candidate blocks same-version retry") from None
    _fsync_directory(paths.bundle_parent)
    marker = _attempt_value(context)
    _write_exclusive(paths.attempt_marker, _json_bytes(marker))
    actual = _load_json(paths.attempt_marker, "ablation attempt marker")
    _validate_attempt(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(marker):
        raise LayerProbeAblationError("persisted ablation marker differs")
    return actual


def _file_reference(path: Path, relative_path: str, *, semantic: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "file_sha256": sha256_file(path),
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
    }
    if semantic is not None:
        result["semantic_sha256"] = semantic
    return result


def _marker_reference(paths: LayerProbeArtifactPaths, marker: Mapping[str, Any]) -> dict[str, Any]:
    return _file_reference(
        paths.attempt_marker,
        paths.final_marker.relative_to(paths.project_root).as_posix(),
        semantic=_require_sha256(marker.get("semantic_sha256"), "marker semantic"),
    )


def build_report(
    *,
    run: LayerProbeAblationRun,
    dataset: probe.ProbeDataset,
    policy: LayerProbeAblationPolicy,
    context: LayerProbeExecutionContext,
    marker_reference: Mapping[str, Any],
    checkpoint_path: Path,
    final_checkpoint_path: Path,
    project_root: Path,
) -> dict[str, Any]:
    arrays = checkpoint_arrays(run)
    _validate_checkpoint_arrays(arrays, policy)
    checkpoint = _file_reference(
        checkpoint_path,
        final_checkpoint_path.relative_to(project_root).as_posix(),
        semantic=checkpoint_semantic_sha256(arrays),
    )
    value = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "attempt_marker": json.loads(canonical_json_bytes(marker_reference)),
        "boundaries": {
            "causal_or_mechanistic_claim_made": False,
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "representation_or_policy_winner_selected": False,
            "saved_parameter_strict_replay_completed_before_publish": True,
        },
        "checkpoint": checkpoint,
        "contract": _contract_reference(context.contract_value),
        "dataset": build_dataset_anchor(dataset, policy),
        "execution_provenance": json.loads(
            canonical_json_bytes(context.execution_provenance)
        ),
        "fit_protocol": {
            "c": CLASSIFIER_C,
            "classifier": "sklearn.linear_model.LogisticRegression",
            "fit_count": 2,
            "max_iter": CLASSIFIER_MAX_ITER,
            "one_train_only_scaler_per_representation": True,
            "solver": "lbfgs",
            "threshold": 0.5,
            "tol": CLASSIFIER_TOL,
        },
        "persistence": {
            "checkpoint_format": "safetensors-no-pickle-or-joblib",
            "checkpoint_tensor_count": 16,
            "metadata_empty": True,
            "model_parameter_sets_persisted": 2,
        },
        "report_version": 1,
        "representation_metrics": representation_metrics(run),
        "runtime_identity": json.loads(canonical_json_bytes(context.runtime_identity)),
        "scientific_role": "result_informed_validation_only_descriptive_ablation",
        "scope": REPORT_SCOPE,
        "source_references": json.loads(
            canonical_json_bytes(context.contract_value["source_references"])
        ),
        "status": "complete",
    }
    result = _with_semantic(value)
    try:
        raw_free._scan_raw_free(result)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationError(str(error)) from error
    return result


def _metric_subset(value: Mapping[str, Any]) -> dict[str, Any]:
    validation = value.get("validation_metrics")
    if not isinstance(validation, Mapping):
        raise LayerProbeAblationError("validation metrics are missing")
    return {
        "c": value.get("c"),
        "feature_dimension": value.get("feature_dimension"),
        "n_iter": value.get("n_iter"),
        "representation_id": value.get("representation_id"),
        "tuple_index": value.get("tuple_index"),
        "validation_accuracy": validation.get("accuracy"),
        "validation_auroc_delta_vs_all_layer_q12": value.get(
            "validation_auroc_delta_vs_all_layer_q12"
        ),
        "validation_auroc_q12": value.get("validation_auroc_q12"),
        "validation_balanced_accuracy": validation.get("balanced_accuracy"),
        "validation_confusion_tn_fp_fn_tp": validation.get(
            "confusion_tn_fp_fn_tp"
        ),
        "validation_log_loss_delta_vs_all_layer_q12": value.get(
            "validation_log_loss_delta_vs_all_layer_q12"
        ),
        "validation_log_loss_q12": value.get("validation_log_loss_q12"),
    }


def build_evidence(
    *,
    paths: LayerProbeArtifactPaths,
    report: Mapping[str, Any],
    bundle: LayerProbeBundleSummary,
) -> dict[str, Any]:
    metrics = report.get("representation_metrics")
    if not isinstance(metrics, list) or len(metrics) != 2:
        raise LayerProbeAblationError("report representation inventory differs")
    value = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "boundaries": {
            "causal_or_mechanistic_claim_made": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "production_router_or_policy_changed": False,
            "representation_or_hyperparameter_winner_selected": False,
            "saved_parameter_strict_replay_verified": True,
        },
        "contract": report["contract"],
        "evidence_version": 1,
        "execution_provenance": report["execution_provenance"],
        "local_bundle": {
            "attempt_marker": _file_reference(
                paths.final_marker,
                paths.final_marker.relative_to(paths.project_root).as_posix(),
                semantic=_load_json(paths.final_marker, "final marker")[
                    "semantic_sha256"
                ],
            ),
            "checkpoint": _file_reference(
                paths.final_checkpoint,
                paths.final_checkpoint.relative_to(paths.project_root).as_posix(),
                semantic=bundle.checkpoint_semantic_sha256,
            ),
            "report": _file_reference(
                paths.final_report,
                paths.final_report.relative_to(paths.project_root).as_posix(),
                semantic=bundle.report_semantic_sha256,
            ),
        },
        "representation_metrics": [_metric_subset(item) for item in metrics],
        "runtime_identity": report["runtime_identity"],
        "scientific_role": report["scientific_role"],
        "scope": EVIDENCE_SCOPE,
        "source_references": report["source_references"],
        "status": "verified_complete",
    }
    result = _with_semantic(value)
    try:
        raw_free._scan_raw_free(result)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationError(str(error)) from error
    return result


def _validate_binary_metrics(
    value: Any,
    *,
    assigned_count: int,
    binary_count: int,
    zero_count: int,
    one_count: int,
    label: str,
) -> None:
    expected_keys = set(probe.BinaryMetrics.__dataclass_fields__) - {
        "confusion_tn",
        "confusion_fp",
        "confusion_fn",
        "confusion_tp",
    }
    expected_keys.add("confusion_tn_fp_fn_tp")
    if not isinstance(value, Mapping):
        raise LayerProbeAblationError(f"{label} must be an object")
    _require_exact_keys(value, expected_keys, label)
    confusion = value.get("confusion_tn_fp_fn_tp")
    if (
        value.get("assigned_count") != assigned_count
        or value.get("binary_valid_count") != binary_count
        or not isinstance(confusion, list)
        or len(confusion) != 4
        or any(type(item) is not int or item < 0 for item in confusion)
    ):
        raise LayerProbeAblationError(f"{label} count schema differs")
    tn, fp, fn, tp = confusion
    if tn + fp != zero_count or fn + tp != one_count:
        raise LayerProbeAblationError(f"{label} confusion counts differ")
    reasons = value.get("undefined_reasons")
    if not isinstance(reasons, Mapping):
        raise LayerProbeAblationError(f"{label} undefined reasons differ")
    for key in (
        "accuracy",
        "balanced_accuracy",
        "binary_coverage",
        "f1",
        "log_loss",
        "majority_class_accuracy_baseline",
        "precision",
        "prevalence",
        "recall",
        "specificity",
        "auroc",
    ):
        metric = value.get(key)
        if metric is not None and (type(metric) is not float or not math.isfinite(metric)):
            raise LayerProbeAblationError(f"{label} metric differs: {key}")
    expected_accuracy = (tn + tp) / binary_count
    expected_recall = tp / one_count
    expected_specificity = tn / zero_count
    expected_balanced = (expected_recall + expected_specificity) / 2.0
    relations = {
        "accuracy": expected_accuracy,
        "balanced_accuracy": expected_balanced,
        "binary_coverage": binary_count / assigned_count,
        "majority_class_accuracy_baseline": max(zero_count, one_count) / binary_count,
        "prevalence": one_count / binary_count,
        "recall": expected_recall,
        "specificity": expected_specificity,
    }
    for key, expected in relations.items():
        if value.get(key) != expected:
            raise LayerProbeAblationError(f"{label} derived metric differs: {key}")
    if value.get("auroc") is None or value.get("log_loss") is None:
        raise LayerProbeAblationError(f"{label} AUROC or log loss is undefined")


def _validate_representation_metrics(
    values: Any, policy: LayerProbeAblationPolicy
) -> None:
    if not isinstance(values, list) or len(values) != 2:
        raise LayerProbeAblationError("representation metrics must contain two entries")
    expected_keys = {
        "c",
        "feature_dimension",
        "n_iter",
        "representation_id",
        "train_metrics",
        "tuple_index",
        "validation_auroc_delta_vs_all_layer_q12",
        "validation_auroc_delta_vs_all_layer_raw",
        "validation_auroc_q12",
        "validation_auroc_raw",
        "validation_log_loss_delta_vs_all_layer_q12",
        "validation_log_loss_delta_vs_all_layer_raw",
        "validation_log_loss_q12",
        "validation_log_loss_raw",
        "validation_metrics",
    }
    reference_auroc = float(contract.ALL_LAYER_REFERENCE["validation_auroc_raw"])
    reference_loss = float(contract.ALL_LAYER_REFERENCE["validation_log_loss_raw"])
    for value, representation in zip(values, REPRESENTATIONS, strict=True):
        if not isinstance(value, Mapping):
            raise LayerProbeAblationError("representation metric entry differs")
        _require_exact_keys(value, expected_keys, "representation metric")
        if (
            value.get("c") != CLASSIFIER_C
            or value.get("feature_dimension") != policy.hidden_size
            or value.get("representation_id") != representation.representation_id
            or value.get("tuple_index") != representation.tuple_index
            or type(value.get("n_iter")) is not int
            or value["n_iter"] <= 0
            or value["n_iter"] >= CLASSIFIER_MAX_ITER
        ):
            raise LayerProbeAblationError("representation metric identity differs")
        _validate_binary_metrics(
            value.get("train_metrics"),
            assigned_count=policy.train_assigned_count,
            binary_count=policy.train_binary_count,
            zero_count=policy.train_label_zero_count,
            one_count=policy.train_label_one_count,
            label="train aggregate metrics",
        )
        _validate_binary_metrics(
            value.get("validation_metrics"),
            assigned_count=policy.validation_assigned_count,
            binary_count=policy.validation_binary_count,
            zero_count=policy.validation_label_zero_count,
            one_count=policy.validation_label_one_count,
            label="validation aggregate metrics",
        )
        validation = value["validation_metrics"]
        auroc = validation["auroc"]
        loss = validation["log_loss"]
        if (
            value.get("validation_auroc_raw") != auroc
            or value.get("validation_log_loss_raw") != loss
            or value.get("validation_auroc_q12") != _q12(auroc)
            or value.get("validation_log_loss_q12") != _q12(loss)
            or value.get("validation_auroc_delta_vs_all_layer_raw")
            != float(auroc - reference_auroc)
            or value.get("validation_log_loss_delta_vs_all_layer_raw")
            != float(loss - reference_loss)
            or value.get("validation_auroc_delta_vs_all_layer_q12")
            != _q12(float(auroc - reference_auroc))
            or value.get("validation_log_loss_delta_vs_all_layer_q12")
            != _q12(float(loss - reference_loss))
        ):
            raise LayerProbeAblationError("representation metric derivation differs")
        for key in (
            "validation_auroc_q12",
            "validation_log_loss_q12",
            "validation_auroc_delta_vs_all_layer_q12",
            "validation_log_loss_delta_vs_all_layer_q12",
        ):
            if type(value.get(key)) is not str or Q12_PATTERN.fullmatch(value[key]) is None:
                raise LayerProbeAblationError("representation Q12 format differs")


def _validate_dataset_anchor(
    value: Any, policy: LayerProbeAblationPolicy
) -> None:
    if not isinstance(value, Mapping):
        raise LayerProbeAblationError("dataset anchor must be an object")
    _require_exact_keys(
        value,
        {
            "development_smoke_assigned_count",
            "development_smoke_binary_count",
            "semantic_sha256",
            "source_row_count",
            "train",
            "unresolved_null_count",
            "validation",
        },
        "dataset anchor",
    )
    if (
        value.get("semantic_sha256") != _semantic_sha256(value)
        or value.get("development_smoke_assigned_count")
        != policy.development_smoke_assigned_count
        or value.get("development_smoke_binary_count")
        != policy.development_smoke_binary_count
        or value.get("source_row_count") != policy.source_row_count
        or value.get("unresolved_null_count") != policy.unresolved_null_count
    ):
        raise LayerProbeAblationError("dataset anchor aggregate differs")
    for name, assigned, binary, zeros, ones in (
        (
            "train",
            policy.train_assigned_count,
            policy.train_binary_count,
            policy.train_label_zero_count,
            policy.train_label_one_count,
        ),
        (
            "validation",
            policy.validation_assigned_count,
            policy.validation_binary_count,
            policy.validation_label_zero_count,
            policy.validation_label_one_count,
        ),
    ):
        split = value.get(name)
        if not isinstance(split, Mapping):
            raise LayerProbeAblationError(f"dataset anchor {name} differs")
        _require_exact_keys(
            split,
            {
                "assigned_count",
                "binary_valid_count",
                "class_one_count",
                "class_zero_count",
                "feature_payload_sha256",
                "id_array_sha256",
                "id_class_pairs_sha256",
                "target_payload_sha256",
            },
            f"dataset anchor {name}",
        )
        if (
            split.get("assigned_count") != assigned
            or split.get("binary_valid_count") != binary
            or split.get("class_zero_count") != zeros
            or split.get("class_one_count") != ones
        ):
            raise LayerProbeAblationError(f"dataset anchor {name} counts differ")
        for key in (
            "feature_payload_sha256",
            "id_array_sha256",
            "id_class_pairs_sha256",
            "target_payload_sha256",
        ):
            _require_sha256(split.get(key), f"dataset anchor {name} {key}")


def _validate_report_envelope(
    report: Mapping[str, Any], policy: LayerProbeAblationPolicy
) -> None:
    _require_exact_keys(
        report,
        {
            "artifact_namespace",
            "attempt_marker",
            "boundaries",
            "checkpoint",
            "contract",
            "dataset",
            "execution_provenance",
            "fit_protocol",
            "persistence",
            "report_version",
            "representation_metrics",
            "runtime_identity",
            "scientific_role",
            "scope",
            "semantic_sha256",
            "source_references",
            "status",
        },
        "ablation report",
    )
    if (
        report.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or report.get("report_version") != 1
        or report.get("scope") != REPORT_SCOPE
        or report.get("status") != "complete"
        or report.get("semantic_sha256") != _semantic_sha256(report)
        or report.get("scientific_role")
        != "result_informed_validation_only_descriptive_ablation"
        or report.get("boundaries")
        != {
            "causal_or_mechanistic_claim_made": False,
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "representation_or_policy_winner_selected": False,
            "saved_parameter_strict_replay_completed_before_publish": True,
        }
        or report.get("contract")
        != {
            "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
            "scope": contract.CONTRACT_SCOPE,
            "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
        }
        or report.get("fit_protocol")
        != {
            "c": CLASSIFIER_C,
            "classifier": "sklearn.linear_model.LogisticRegression",
            "fit_count": 2,
            "max_iter": CLASSIFIER_MAX_ITER,
            "one_train_only_scaler_per_representation": True,
            "solver": "lbfgs",
            "threshold": 0.5,
            "tol": CLASSIFIER_TOL,
        }
        or report.get("persistence")
        != {
            "checkpoint_format": "safetensors-no-pickle-or-joblib",
            "checkpoint_tensor_count": 16,
            "metadata_empty": True,
            "model_parameter_sets_persisted": 2,
        }
    ):
        raise LayerProbeAblationError("ablation report envelope differs")
    _validate_dataset_anchor(report.get("dataset"), policy)
    _validate_representation_metrics(report.get("representation_metrics"), policy)
    try:
        raw_free._scan_raw_free(report)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationError(str(error)) from error


def _validate_context_from_report(
    report: Mapping[str, Any], *, require_production: bool, project_root: Path
) -> None:
    contract_reference = report.get("contract")
    if contract_reference != {
        "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
        "scope": contract.CONTRACT_SCOPE,
        "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
    }:
        raise LayerProbeAblationError("report contract reference differs")
    if require_production:
        current_contract = contract.verify_contract_file(project_root)
        if contract.contract_file_sha256(project_root) != EXPECTED_CONTRACT_FILE_SHA256:
            raise LayerProbeAblationError("current contract file differs")
        _validate_production_policy_against_contract(current_contract)
        _prior, current_runtime = probe.verify_probe_v2_metadata_context(project_root)
        _validate_runtime_against_contract(current_runtime, current_contract)
        if canonical_json_bytes(current_runtime) != canonical_json_bytes(
            report.get("runtime_identity")
        ):
            raise LayerProbeAblationError("stored runtime identity differs")
        provenance = report.get("execution_provenance")
        if not isinstance(provenance, Mapping):
            raise LayerProbeAblationError("stored execution provenance is missing")
        validate_execution_provenance(provenance, project_root)
        if report.get("source_references") != current_contract.get("source_references"):
            raise LayerProbeAblationError("report source references differ")


def verify_bundle_structural(
    *,
    paths: LayerProbeArtifactPaths,
    policy: LayerProbeAblationPolicy = PRODUCTION_POLICY,
    require_production: bool,
) -> tuple[LayerProbeBundleSummary, dict[str, Any]]:
    validate_artifact_paths(paths, require_production=require_production)
    if paths.final_bundle.is_symlink() or not paths.final_bundle.is_dir():
        raise LayerProbeAblationError("final ablation bundle is missing")
    if {entry.name for entry in paths.final_bundle.iterdir()} != {
        ATTEMPT_FILE_NAME,
        CHECKPOINT_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise LayerProbeAblationError("final ablation bundle inventory differs")
    marker = _load_json(paths.final_marker, "final ablation marker")
    _validate_attempt(marker)
    report = _load_json(paths.final_report, "final ablation report")
    _validate_report_envelope(report, policy)
    if canonical_json_bytes(marker.get("runtime_identity")) != canonical_json_bytes(
        report.get("runtime_identity")
    ) or canonical_json_bytes(marker.get("execution_provenance")) != canonical_json_bytes(
        report.get("execution_provenance")
    ):
        raise LayerProbeAblationError("marker/report execution context differs")
    _validate_context_from_report(
        report, require_production=require_production, project_root=paths.project_root
    )
    arrays, checkpoint_semantic = load_checkpoint(paths.final_checkpoint, policy)
    del arrays
    checkpoint = report.get("checkpoint")
    marker_reference = report.get("attempt_marker")
    if not isinstance(checkpoint, Mapping) or not isinstance(marker_reference, Mapping):
        raise LayerProbeAblationError("report file references are missing")
    expected_checkpoint = _file_reference(
        paths.final_checkpoint,
        paths.final_checkpoint.relative_to(paths.project_root).as_posix(),
        semantic=checkpoint_semantic,
    )
    expected_marker = _file_reference(
        paths.final_marker,
        paths.final_marker.relative_to(paths.project_root).as_posix(),
        semantic=marker["semantic_sha256"],
    )
    if checkpoint != expected_checkpoint or marker_reference != expected_marker:
        raise LayerProbeAblationError("report local file references differ")
    summary = LayerProbeBundleSummary(
        marker_sha256=expected_marker["file_sha256"],
        checkpoint_sha256=expected_checkpoint["file_sha256"],
        checkpoint_size_bytes=expected_checkpoint["size_bytes"],
        checkpoint_semantic_sha256=checkpoint_semantic,
        report_sha256=sha256_file(paths.final_report),
        report_size_bytes=paths.final_report.stat().st_size,
        report_semantic_sha256=report["semantic_sha256"],
    )
    return summary, report


def verify_evidence_structural(
    *,
    paths: LayerProbeArtifactPaths,
    policy: LayerProbeAblationPolicy = PRODUCTION_POLICY,
    require_production: bool,
) -> LayerProbeEvidenceSummary:
    bundle, report = verify_bundle_structural(
        paths=paths, policy=policy, require_production=require_production
    )
    evidence = _load_json(paths.tracked_evidence, "ablation evidence")
    if evidence.get("scope") != EVIDENCE_SCOPE or evidence.get("status") != "verified_complete":
        raise LayerProbeAblationError("ablation evidence envelope differs")
    if evidence.get("semantic_sha256") != _semantic_sha256(evidence):
        raise LayerProbeAblationError("ablation evidence semantic differs")
    expected = build_evidence(paths=paths, report=report, bundle=bundle)
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise LayerProbeAblationError("ablation evidence content differs")
    if paths.tracked_evidence.read_bytes() != _json_bytes(expected):
        raise LayerProbeAblationError("ablation evidence formatting differs")
    return LayerProbeEvidenceSummary(
        file_sha256=sha256_file(paths.tracked_evidence),
        size_bytes=paths.tracked_evidence.stat().st_size,
        semantic_sha256=evidence["semantic_sha256"],
        bundle=bundle,
    )


def strict_replay(
    *,
    paths: LayerProbeArtifactPaths,
    dataset: probe.ProbeDataset,
    policy: LayerProbeAblationPolicy = PRODUCTION_POLICY,
    require_production: bool,
) -> LayerProbeBundleSummary:
    bundle, report = verify_bundle_structural(
        paths=paths, policy=policy, require_production=require_production
    )
    if report.get("dataset") != build_dataset_anchor(dataset, policy):
        raise LayerProbeAblationError("strict replay dataset anchor differs")
    arrays, _semantic = load_checkpoint(paths.final_checkpoint, policy)
    replayed = rebuild_layer_probe_run_without_fit(
        arrays=arrays, dataset=dataset, policy=policy
    )
    marker = _load_json(paths.final_marker, "strict replay marker")
    context = LayerProbeExecutionContext(
        contract_value=(
            contract.verify_contract_file(paths.project_root)
            if require_production
            else {
                "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
                "source_references": report["source_references"],
            }
        ),
        runtime_identity=report["runtime_identity"],
        execution_provenance=report["execution_provenance"],
    )
    expected = build_report(
        run=replayed,
        dataset=dataset,
        policy=policy,
        context=context,
        marker_reference=_file_reference(
            paths.final_marker,
            paths.final_marker.relative_to(paths.project_root).as_posix(),
            semantic=marker["semantic_sha256"],
        ),
        checkpoint_path=paths.final_checkpoint,
        final_checkpoint_path=paths.final_checkpoint,
        project_root=paths.project_root,
    )
    if canonical_json_bytes(expected) != canonical_json_bytes(report):
        raise LayerProbeAblationError("saved-parameter strict replay differs from report")
    return bundle


def _publish_evidence(
    paths: LayerProbeArtifactPaths,
    value: Mapping[str, Any],
) -> None:
    paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
    _fsync_directory(paths.tracked_evidence.parent.parent)
    if paths.evidence_candidate.exists() or paths.evidence_candidate.is_symlink():
        raise LayerProbeAblationError("earlier evidence candidate blocks publication")
    payload = _json_bytes(value)
    _write_exclusive(paths.evidence_candidate, payload)
    candidate_stat = paths.evidence_candidate.stat(follow_symlinks=False)
    try:
        os.link(paths.evidence_candidate, paths.tracked_evidence, follow_symlinks=False)
    except FileExistsError:
        raise LayerProbeAblationError("competing tracked evidence appeared") from None
    published_stat = paths.tracked_evidence.stat(follow_symlinks=False)
    if (
        candidate_stat.st_dev != published_stat.st_dev
        or candidate_stat.st_ino != published_stat.st_ino
    ):
        raise LayerProbeAblationError("published evidence inode differs")
    _fsync_directory(paths.tracked_evidence.parent)
    paths.evidence_candidate.unlink()
    _fsync_directory(paths.tracked_evidence.parent)


def inspect_resume_state(
    *,
    paths: LayerProbeArtifactPaths,
    policy: LayerProbeAblationPolicy = PRODUCTION_POLICY,
    require_production: bool,
) -> Literal["start", "finalize_evidence", "skip"]:
    validate_artifact_paths(paths, require_production=require_production)
    if paths.evidence_candidate.exists() or paths.evidence_candidate.is_symlink():
        raise LayerProbeAblationError("earlier evidence candidate requires inspection")
    if paths.candidate_bundle.exists() or paths.candidate_bundle.is_symlink():
        raise LayerProbeAblationError("earlier candidate blocks same-version retry")
    final_exists = paths.final_bundle.exists() or paths.final_bundle.is_symlink()
    evidence_exists = paths.tracked_evidence.exists() or paths.tracked_evidence.is_symlink()
    if not final_exists and not evidence_exists:
        return "start"
    if evidence_exists and not final_exists:
        raise LayerProbeAblationError("tracked evidence exists without final bundle")
    if paths.tracked_evidence.is_symlink():
        raise LayerProbeAblationError("tracked evidence cannot be a symlink")
    if not evidence_exists:
        verify_bundle_structural(
            paths=paths, policy=policy, require_production=require_production
        )
        return "finalize_evidence"
    verify_evidence_structural(
        paths=paths, policy=policy, require_production=require_production
    )
    return "skip"


def _write_checkpoint(
    path: Path,
    run: LayerProbeAblationRun,
    policy: LayerProbeAblationPolicy,
) -> tuple[dict[str, np.ndarray], str]:
    arrays = checkpoint_arrays(run)
    _validate_checkpoint_arrays(arrays, policy)
    payload = _fatal_warning_call(
        lambda: save_safetensors_bytes(arrays, metadata=None),
        "ablation checkpoint serialization",
    )
    _write_exclusive(path, payload)
    persisted, semantic = load_checkpoint(path, policy)
    return persisted, semantic


def _publish_candidate_bundle(paths: LayerProbeArtifactPaths) -> None:
    if paths.final_bundle.exists() or paths.final_bundle.is_symlink():
        raise LayerProbeAblationError("final bundle appeared before publication")
    _rename_directory_no_replace(paths.candidate_bundle, paths.final_bundle)
    _fsync_directory(paths.bundle_parent)


def _run_transaction(
    *,
    paths: LayerProbeArtifactPaths,
    context: LayerProbeExecutionContext | None,
    dataset_loader: Callable[[], probe.ProbeDataset],
    policy: LayerProbeAblationPolicy,
    require_production: bool,
    fit_function: Callable[..., LayerProbeAblationRun],
    assert_unchanged: Callable[[], None],
) -> LayerProbeTransactionSummary:
    action = inspect_resume_state(
        paths=paths, policy=policy, require_production=require_production
    )
    if action == "skip":
        evidence = verify_evidence_structural(
            paths=paths, policy=policy, require_production=require_production
        )
        return LayerProbeTransactionSummary("skip", evidence.bundle, evidence, False, False)
    if action == "finalize_evidence":
        bundle, report = verify_bundle_structural(
            paths=paths, policy=policy, require_production=require_production
        )
        evidence_value = build_evidence(paths=paths, report=report, bundle=bundle)
        _publish_evidence(paths, evidence_value)
        evidence = verify_evidence_structural(
            paths=paths, policy=policy, require_production=require_production
        )
        return LayerProbeTransactionSummary(
            "finalize_evidence", bundle, evidence, False, False
        )
    if context is None:
        raise LayerProbeAblationError("fresh ablation attempt requires execution context")
    assert_unchanged()
    marker = _begin_attempt(paths, context)
    assert_unchanged()
    # The loader is intentionally invoked only after marker write + fsync + reload.
    dataset = dataset_loader()
    _validate_dataset(dataset, policy)
    assert_unchanged()
    run = fit_function(dataset, policy=policy)
    persisted_arrays, _checkpoint_semantic = _write_checkpoint(
        paths.candidate_checkpoint, run, policy
    )
    replayed = rebuild_layer_probe_run_without_fit(
        arrays=persisted_arrays, dataset=dataset, policy=policy
    )
    if canonical_json_bytes(representation_metrics(run)) != canonical_json_bytes(
        representation_metrics(replayed)
    ):
        raise LayerProbeAblationError("persisted saved-state replay differs from fit")
    report = build_report(
        run=replayed,
        dataset=dataset,
        policy=policy,
        context=context,
        marker_reference=_marker_reference(paths, marker),
        checkpoint_path=paths.candidate_checkpoint,
        final_checkpoint_path=paths.final_checkpoint,
        project_root=paths.project_root,
    )
    _write_exclusive(paths.candidate_report, _json_bytes(report))
    # Rebuild once more from the persisted candidate before atomic publication.
    candidate_arrays, _semantic = load_checkpoint(paths.candidate_checkpoint, policy)
    candidate_replay = rebuild_layer_probe_run_without_fit(
        arrays=candidate_arrays, dataset=dataset, policy=policy
    )
    if canonical_json_bytes(representation_metrics(candidate_replay)) != canonical_json_bytes(
        report["representation_metrics"]
    ):
        raise LayerProbeAblationError("candidate strict replay differs from report")
    assert_unchanged()
    _publish_candidate_bundle(paths)
    bundle, published_report = verify_bundle_structural(
        paths=paths, policy=policy, require_production=require_production
    )
    evidence_value = build_evidence(
        paths=paths, report=published_report, bundle=bundle
    )
    _publish_evidence(paths, evidence_value)
    evidence = verify_evidence_structural(
        paths=paths, policy=policy, require_production=require_production
    )
    return LayerProbeTransactionSummary("run", bundle, evidence, True, True)


def run_synthetic_ablation_transaction(
    *,
    paths: LayerProbeArtifactPaths,
    context: LayerProbeExecutionContext,
    dataset_loader: Callable[[], probe.ProbeDataset],
    policy: LayerProbeAblationPolicy,
    fit_function: Callable[..., LayerProbeAblationRun] = fit_layer_probes,
    assert_unchanged: Callable[[], None] = lambda: None,
) -> LayerProbeTransactionSummary:
    """Exercise the full lifecycle with explicitly injected synthetic data."""

    return _run_transaction(
        paths=paths,
        context=context,
        dataset_loader=dataset_loader,
        policy=policy,
        require_production=False,
        fit_function=fit_function,
        assert_unchanged=assert_unchanged,
    )


def run_production_ablation_transaction(
    *, project_root: Path = PROJECT_ROOT
) -> LayerProbeTransactionSummary:
    """Run the fixed one-shot production ablation or perform safe recovery/no-op."""

    if project_root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationError("production project root differs")
    paths = LayerProbeArtifactPaths.production(project_root)
    shallow_start = not (
        paths.final_bundle.exists()
        or paths.final_bundle.is_symlink()
        or paths.tracked_evidence.exists()
        or paths.tracked_evidence.is_symlink()
        or paths.candidate_bundle.exists()
        or paths.candidate_bundle.is_symlink()
        or paths.evidence_candidate.exists()
        or paths.evidence_candidate.is_symlink()
    )
    context = build_production_execution_context(project_root) if shallow_start else None

    def assert_unchanged() -> None:
        if context is None:
            return
        current_contract = contract.verify_contract_file(project_root)
        if contract.contract_file_sha256(project_root) != EXPECTED_CONTRACT_FILE_SHA256:
            raise LayerProbeAblationError("contract changed during ablation")
        _prior, runtime = probe.verify_probe_v2_metadata_context(project_root)
        if canonical_json_bytes(runtime) != canonical_json_bytes(context.runtime_identity):
            raise LayerProbeAblationError("runtime changed during ablation")
        provenance = context.execution_provenance
        if _git_text(project_root, ["rev-parse", "HEAD"]) != provenance["runner_commit_sha"]:
            raise LayerProbeAblationError("Git HEAD changed during ablation")
        for item in provenance["implementation_files"]:
            path = project_root / item["relative_path"]
            if sha256_file(path) != item["file_sha256"]:
                raise LayerProbeAblationError("runner source changed during ablation")
        if current_contract.get("semantic_sha256") != EXPECTED_CONTRACT_SEMANTIC_SHA256:
            raise LayerProbeAblationError("contract semantic changed during ablation")

    return _run_transaction(
        paths=paths,
        context=context,
        dataset_loader=lambda: probe.verify_production_probe_context(
            project_root
        ).dataset,
        policy=PRODUCTION_POLICY,
        require_production=True,
        fit_function=fit_layer_probes,
        assert_unchanged=assert_unchanged,
    )


def verify_production_input_state(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Metadata-only preflight; never decodes the Phase 1-G feature tensor."""

    context = build_production_execution_context(project_root)
    paths = LayerProbeArtifactPaths.production(project_root)
    action = inspect_resume_state(
        paths=paths, policy=PRODUCTION_POLICY, require_production=True
    )
    return {
        "contract_file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
        "contract_semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
        "execution_provenance": context.execution_provenance,
        "resume_action": action,
        "runtime_identity": context.runtime_identity,
    }


def verify_production_ablation_structural(
    project_root: Path = PROJECT_ROOT,
) -> LayerProbeEvidenceSummary:
    return verify_evidence_structural(
        paths=LayerProbeArtifactPaths.production(project_root),
        policy=PRODUCTION_POLICY,
        require_production=True,
    )


def strict_replay_production_ablation(
    project_root: Path = PROJECT_ROOT,
) -> LayerProbeBundleSummary:
    paths = LayerProbeArtifactPaths.production(project_root)
    # Reject missing/tampered result artifacts before decoding the source tensor.
    verify_evidence_structural(
        paths=paths,
        policy=PRODUCTION_POLICY,
        require_production=True,
    )
    dataset = probe.verify_production_probe_context(project_root).dataset
    return strict_replay(
        paths=paths,
        dataset=dataset,
        policy=PRODUCTION_POLICY,
        require_production=True,
    )
