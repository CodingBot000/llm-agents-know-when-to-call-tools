"""Leakage-free core for the preregistered Phase 1-H linear probe v2.

The production entry point uses the fixed Phase 1-G consolidated artifacts,
while tests may inject an explicit path bundle and explicit row-count
expectations.  This module intentionally has no artifact writer and no access
to the sealed official test split.
"""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from hashlib import sha256
from importlib import metadata
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence
import warnings

import numpy as np
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PRODUCTION_LABELS_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json"
)
PRODUCTION_FEATURE_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json"
)
PRODUCTION_FEATURE_TENSORS_RELATIVE_PATH = (
    "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.safetensors"
)
PROBE_CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
)
EXPECTED_PROBE_CONTRACT_SHA256 = (
    "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20"
)
READINESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
)
ROOT_UV_LOCK_RELATIVE_PATH = "uv.lock"
PROBE_PROJECT_RELATIVE_PATH = "environments/probe_v2/pyproject.toml"
PROBE_UV_LOCK_RELATIVE_PATH = "environments/probe_v2/uv.lock"
PROBE_PYTHON_VERSION_RELATIVE_PATH = "environments/probe_v2/.python-version"

LOCAL_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2"
)
CHECKPOINT_FILENAME = "checkpoint.v2.safetensors"
REPORT_FILENAME = "report.v2.json"
ATTEMPT_FILENAME = "attempt.v2.json"
RESULT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json"
)
EXPECTED_RUN_IMPLEMENTATION_PATHS = (
    "scripts/train_probe_v2.py",
    "src/agent_tool_reliability/models/probe_training_v2.py",
    "src/agent_tool_reliability/models/probe_training_artifacts_v2.py",
)
REQUIRED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
EXPECTED_PACKAGE_VERSIONS = {
    "joblib": "1.5.3",
    "narwhals": "2.24.0",
    "numpy": "2.3.1",
    "safetensors": "0.5.3",
    "scikit-learn": "1.9.0",
    "scipy": "1.17.1",
    "threadpoolctl": "3.6.0",
}

COMPACT_LABEL_SCOPE = "phase1g-qwen3-single-hop900-compact-labels-v1"
COMPACT_FEATURE_SCOPE = "phase1g-qwen3-single-hop900-compact-features-v1"
DEVELOPMENT_SMOKE_SPLIT = "development_smoke"
TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
ALLOWED_SPLITS = frozenset(
    {DEVELOPMENT_SMOKE_SPLIT, TRAIN_SPLIT, VALIDATION_SPLIT}
)
SUBGROUP_DIMENSIONS = ("category", "environment", "difficulty")

C_CANDIDATES = (1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001)
CLASSIFICATION_THRESHOLD = 0.5
CLASSIFIER_MAX_ITER = 5_000
CLASSIFIER_TOL = 1e-6
Q12_QUANTUM = Decimal("0.000000000001")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_LABEL_RECORD_KEYS = {
    "category",
    "derived_tool_necessary",
    "difficulty",
    "environment",
    "source_semantic_sha256",
    "split",
    "status",
    "task_id",
}
_FEATURE_RECORD_KEYS = {
    "all_finite",
    "any_nonzero",
    "category",
    "difficulty",
    "environment",
    "feature_shape",
    "feature_values_sha256",
    "source_semantic_sha256",
    "split",
    "task_id",
}
_LABEL_REPORT_KEYS = {
    "anchors",
    "artifact_version",
    "official_test_rows_accessed",
    "persistence",
    "probe_training_performed",
    "records",
    "records_sha256",
    "scope",
    "semantic_sha256",
    "shard_count",
    "shard_inventory_sha256",
    "source",
    "status",
    "summary",
    "upstream_label_evidence",
}
_FEATURE_REPORT_KEYS = {
    "anchors",
    "artifact",
    "artifact_version",
    "official_test_rows_accessed",
    "persistence",
    "probe_training_performed",
    "records",
    "records_sha256",
    "scope",
    "semantic_sha256",
    "shard_count",
    "shard_inventory_sha256",
    "source",
    "status",
    "summary",
    "upstream_feature_evidence",
}
_FEATURE_TENSOR_KEYS = frozenset(
    {"hidden_states", "input_token_counts", "layer_indices", "task_ids"}
)
_STATUS_BY_LABEL = {0: "correct", 1: "wrong_value", None: "unresolved"}


class ProbeTrainingError(RuntimeError):
    """A Phase 1-H data, fit, prediction, or metric invariant failed."""


class ProbeTrainingDataError(ProbeTrainingError):
    """The joined Phase 1-G inputs are incomplete, stale, or inconsistent."""


class ProbeCandidateFailureError(ProbeTrainingError):
    """A candidate warning, convergence, or numeric check failed the run."""


@dataclass(frozen=True, slots=True)
class ProbeInputPaths:
    """The three Phase 1-G inputs consumed by the probe runtime."""

    labels: Path
    feature_report: Path
    feature_tensors: Path

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "ProbeInputPaths":
        """Return the fixed production input paths below ``project_root``."""

        return cls(
            labels=project_root / PRODUCTION_LABELS_RELATIVE_PATH,
            feature_report=project_root / PRODUCTION_FEATURE_REPORT_RELATIVE_PATH,
            feature_tensors=project_root / PRODUCTION_FEATURE_TENSORS_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class ProbeDataExpectations:
    """Exact counts and feature shape required from one input bundle."""

    row_count: int
    layer_count: int
    hidden_size: int
    development_smoke_assigned_count: int
    train_assigned_count: int
    validation_assigned_count: int
    development_smoke_binary_count: int
    train_binary_count: int
    validation_binary_count: int
    train_label_zero_count: int
    train_label_one_count: int
    validation_label_zero_count: int
    validation_label_one_count: int
    unresolved_null_count: int

    def __post_init__(self) -> None:
        values = {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
        }
        if any(type(value) is not int or value < 0 for value in values.values()):
            raise ValueError("probe data expectations must be non-negative integers")
        if self.row_count <= 0 or self.layer_count <= 0 or self.hidden_size <= 0:
            raise ValueError("row count and feature dimensions must be positive")
        if (
            self.development_smoke_assigned_count
            + self.train_assigned_count
            + self.validation_assigned_count
            != self.row_count
        ):
            raise ValueError("assigned split counts must total row_count")
        binary_total = (
            self.development_smoke_binary_count
            + self.train_binary_count
            + self.validation_binary_count
        )
        if binary_total + self.unresolved_null_count != self.row_count:
            raise ValueError("binary and unresolved counts must total row_count")
        if (
            self.train_label_zero_count + self.train_label_one_count
            != self.train_binary_count
            or self.validation_label_zero_count
            + self.validation_label_one_count
            != self.validation_binary_count
        ):
            raise ValueError("binary class counts differ from split counts")
        if (
            self.development_smoke_binary_count
            > self.development_smoke_assigned_count
            or self.train_binary_count > self.train_assigned_count
            or self.validation_binary_count > self.validation_assigned_count
        ):
            raise ValueError("binary count cannot exceed assigned count")

    @classmethod
    def production(cls) -> "ProbeDataExpectations":
        """Return the preregistered 900-row Phase 1-H expectations."""

        return cls(
            row_count=900,
            layer_count=29,
            hidden_size=2_048,
            development_smoke_assigned_count=12,
            train_assigned_count=708,
            validation_assigned_count=180,
            development_smoke_binary_count=10,
            train_binary_count=602,
            validation_binary_count=167,
            train_label_zero_count=215,
            train_label_one_count=387,
            validation_label_zero_count=73,
            validation_label_one_count=94,
            unresolved_null_count=121,
        )


@dataclass(frozen=True, slots=True)
class AssignedGroupCount:
    dimension: str
    value: str
    assigned_count: int


@dataclass(frozen=True, slots=True)
class ProbeSplitData:
    """Binary-valid in-memory rows plus their original assigned denominators."""

    name: str
    hidden_states: np.ndarray
    labels: np.ndarray
    task_ids: tuple[int, ...]
    categories: tuple[str, ...]
    environments: tuple[str, ...]
    difficulties: tuple[str, ...]
    assigned_count: int
    assigned_group_counts: tuple[AssignedGroupCount, ...]

    def __post_init__(self) -> None:
        row_count = len(self.labels)
        if self.name not in {TRAIN_SPLIT, VALIDATION_SPLIT}:
            raise ValueError("training split data must be train or validation")
        if not isinstance(self.hidden_states, np.ndarray):
            raise TypeError("hidden_states must be a NumPy array")
        if self.hidden_states.ndim != 3 or self.hidden_states.shape[0] != row_count:
            raise ValueError("hidden_states must have shape [rows,layers,hidden]")
        if not isinstance(self.labels, np.ndarray) or self.labels.shape != (row_count,):
            raise ValueError("labels must have shape [rows]")
        if self.labels.dtype != np.int64 or not np.isin(self.labels, (0, 1)).all():
            raise ValueError("labels must be binary int64")
        if any(
            len(values) != row_count
            for values in (
                self.task_ids,
                self.categories,
                self.environments,
                self.difficulties,
            )
        ):
            raise ValueError("split metadata row counts differ")
        if type(self.assigned_count) is not int or self.assigned_count < row_count:
            raise ValueError("assigned_count must cover every binary-valid row")
        if len(set(self.task_ids)) != row_count:
            raise ValueError("split task IDs must be unique")


@dataclass(frozen=True, slots=True)
class ProbeDataset:
    """The only rows allowed to reach fitting and validation selection."""

    train: ProbeSplitData
    validation: ProbeSplitData
    source_row_count: int
    excluded_development_smoke_count: int
    unresolved_null_count: int


@dataclass(frozen=True, slots=True)
class ProbeProductionContext:
    """Current fixed inputs and runtime validated before an attempt starts."""

    dataset: ProbeDataset
    contract: Mapping[str, Any]
    input_anchor: Mapping[str, Any]
    runtime: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    assigned_count: int
    binary_valid_count: int
    binary_coverage: float | None
    accuracy: float | None
    balanced_accuracy: float | None
    precision: float | None
    recall: float | None
    specificity: float | None
    f1: float | None
    auroc: float | None
    log_loss: float | None
    prevalence: float | None
    majority_class_accuracy_baseline: float | None
    confusion_tn: int
    confusion_fp: int
    confusion_fn: int
    confusion_tp: int
    undefined_reasons: tuple[tuple[str, str], ...]

    def to_json_value(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "assigned_count": self.assigned_count,
            "auroc": self.auroc,
            "balanced_accuracy": self.balanced_accuracy,
            "binary_coverage": self.binary_coverage,
            "binary_valid_count": self.binary_valid_count,
            "confusion_tn_fp_fn_tp": [
                self.confusion_tn,
                self.confusion_fp,
                self.confusion_fn,
                self.confusion_tp,
            ],
            "f1": self.f1,
            "log_loss": self.log_loss,
            "majority_class_accuracy_baseline": (
                self.majority_class_accuracy_baseline
            ),
            "precision": self.precision,
            "prevalence": self.prevalence,
            "recall": self.recall,
            "specificity": self.specificity,
            "undefined_reasons": dict(self.undefined_reasons),
        }


@dataclass(frozen=True, slots=True)
class SubgroupMetrics:
    dimension: str
    value: str
    metrics: BinaryMetrics

    def to_json_value(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "value": self.value,
            "metrics": self.metrics.to_json_value(),
        }


@dataclass(frozen=True, slots=True)
class SplitEvaluation:
    overall: BinaryMetrics
    subgroups: tuple[SubgroupMetrics, ...]

    def to_json_value(self) -> dict[str, Any]:
        return {
            "overall": self.overall.to_json_value(),
            "subgroups": [item.to_json_value() for item in self.subgroups],
        }


@dataclass(frozen=True, slots=True)
class CandidateScore:
    candidate_index: int
    c: float
    validation_auroc: float
    validation_log_loss: float

    def __post_init__(self) -> None:
        if type(self.candidate_index) is not int or self.candidate_index < 0:
            raise ValueError("candidate_index must be a non-negative integer")
        if (
            type(self.c) is not float
            or not math.isfinite(self.c)
            or self.c <= 0.0
        ):
            raise ValueError("candidate C must be a finite positive float")
        if (
            type(self.validation_auroc) is not float
            or not math.isfinite(self.validation_auroc)
            or not 0.0 <= self.validation_auroc <= 1.0
        ):
            raise ValueError("validation AUROC must be a finite float in [0,1]")
        if (
            type(self.validation_log_loss) is not float
            or not math.isfinite(self.validation_log_loss)
            or self.validation_log_loss < 0.0
        ):
            raise ValueError("validation log loss must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class FittedProbeCandidate:
    candidate_index: int
    c: float
    coefficients: np.ndarray
    intercept: float
    n_iter: int
    train_evaluation: SplitEvaluation
    validation_evaluation: SplitEvaluation

    @property
    def score(self) -> CandidateScore:
        auroc = self.validation_evaluation.overall.auroc
        loss = self.validation_evaluation.overall.log_loss
        if auroc is None or loss is None:
            raise ProbeCandidateFailureError(
                "validation AUROC and log loss must be defined for selection"
            )
        return CandidateScore(
            candidate_index=self.candidate_index,
            c=self.c,
            validation_auroc=auroc,
            validation_log_loss=loss,
        )


@dataclass(frozen=True, slots=True)
class ProbeTrainingRun:
    scaler_mean: np.ndarray
    scaler_var: np.ndarray
    scaler_scale: np.ndarray
    scaler_n_samples_seen: int
    classes: np.ndarray
    candidates: tuple[FittedProbeCandidate, ...]
    selected_candidate_index: int

    @property
    def selected_candidate(self) -> FittedProbeCandidate:
        return self.candidates[self.selected_candidate_index]


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProbeTrainingDataError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise ProbeTrainingDataError(f"{label} schema differs")


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeTrainingDataError(f"{label} must be a lowercase SHA-256")
    return value


def _load_report(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ProbeTrainingDataError(f"{label} is missing or a symlink: {path}")
    try:
        value = load_strict_json(path)
    except Exception as error:
        raise ProbeTrainingDataError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    return _require_mapping(value, label)


def _verify_report_envelope(
    value: Mapping[str, Any],
    *,
    expected_keys: set[str],
    expected_scope: str,
    label: str,
) -> Sequence[Mapping[str, Any]]:
    _require_exact_keys(value, expected_keys, label)
    if (
        value.get("artifact_version") != 1
        or value.get("scope") != expected_scope
        or value.get("status") != "complete"
        or value.get("official_test_rows_accessed") is not False
        or value.get("probe_training_performed") is not False
    ):
        raise ProbeTrainingDataError(f"{label} completion boundary differs")
    records = value.get("records")
    if not isinstance(records, list):
        raise ProbeTrainingDataError(f"{label} records must be an array")
    if value.get("records_sha256") != sha256_bytes(canonical_json_bytes(records)):
        raise ProbeTrainingDataError(f"{label} records SHA-256 differs")
    semantic_payload = {
        key: item for key, item in value.items() if key != "semantic_sha256"
    }
    if value.get("semantic_sha256") != sha256_bytes(
        canonical_json_bytes(semantic_payload)
    ):
        raise ProbeTrainingDataError(f"{label} semantic SHA-256 differs")
    normalized: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        normalized.append(_require_mapping(record, f"{label} record {index}"))
    return tuple(normalized)


def _require_nonempty_text(value: Any, label: str) -> str:
    if type(value) is not str or not value:
        raise ProbeTrainingDataError(f"{label} must be non-empty text")
    return value


def _validate_label_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    task_ids: set[int] = set()
    for index, record in enumerate(records):
        label = f"label record {index}"
        _require_exact_keys(record, _LABEL_RECORD_KEYS, label)
        task_id = record.get("task_id")
        if type(task_id) is not int or task_id <= 0 or task_id in task_ids:
            raise ProbeTrainingDataError(f"{label} task_id is invalid or duplicated")
        task_ids.add(task_id)
        split = _require_nonempty_text(record.get("split"), f"{label} split")
        if split not in ALLOWED_SPLITS:
            raise ProbeTrainingDataError(f"{label} split is unsupported")
        target = record.get("derived_tool_necessary")
        if target is not None and (type(target) is not int or target not in (0, 1)):
            raise ProbeTrainingDataError(f"{label} target must be 0, 1, or null")
        if record.get("status") != _STATUS_BY_LABEL[target]:
            raise ProbeTrainingDataError(f"{label} status differs from target")
        normalized = {
            "task_id": task_id,
            "split": split,
            "derived_tool_necessary": target,
            "status": record.get("status"),
            "category": _require_nonempty_text(
                record.get("category"), f"{label} category"
            ),
            "environment": _require_nonempty_text(
                record.get("environment"), f"{label} environment"
            ),
            "difficulty": _require_nonempty_text(
                record.get("difficulty"), f"{label} difficulty"
            ),
            "source_semantic_sha256": _require_sha256(
                record.get("source_semantic_sha256"),
                f"{label} source semantic SHA-256",
            ),
        }
        result.append(normalized)
    return tuple(result)


def _validate_feature_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expectations: ProbeDataExpectations,
) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    task_ids: set[int] = set()
    for index, record in enumerate(records):
        label = f"feature record {index}"
        _require_exact_keys(record, _FEATURE_RECORD_KEYS, label)
        task_id = record.get("task_id")
        if type(task_id) is not int or task_id <= 0 or task_id in task_ids:
            raise ProbeTrainingDataError(f"{label} task_id is invalid or duplicated")
        task_ids.add(task_id)
        split = _require_nonempty_text(record.get("split"), f"{label} split")
        if split not in ALLOWED_SPLITS:
            raise ProbeTrainingDataError(f"{label} split is unsupported")
        if (
            record.get("all_finite") is not True
            or record.get("any_nonzero") is not True
            or record.get("feature_shape")
            != [expectations.layer_count, expectations.hidden_size]
        ):
            raise ProbeTrainingDataError(f"{label} feature validity differs")
        result.append(
            {
                "task_id": task_id,
                "split": split,
                "category": _require_nonempty_text(
                    record.get("category"), f"{label} category"
                ),
                "environment": _require_nonempty_text(
                    record.get("environment"), f"{label} environment"
                ),
                "difficulty": _require_nonempty_text(
                    record.get("difficulty"), f"{label} difficulty"
                ),
                "source_semantic_sha256": _require_sha256(
                    record.get("source_semantic_sha256"),
                    f"{label} source semantic SHA-256",
                ),
                "feature_values_sha256": _require_sha256(
                    record.get("feature_values_sha256"),
                    f"{label} feature values SHA-256",
                ),
            }
        )
    return tuple(result)


def _verify_report_summaries(
    labels: Mapping[str, Any],
    features: Mapping[str, Any],
    *,
    label_records: Sequence[Mapping[str, Any]],
    expectations: ProbeDataExpectations,
) -> None:
    targets = [item["derived_tool_necessary"] for item in label_records]
    expected_label_summary = {
        "label_one_count": sum(item == 1 for item in targets),
        "label_zero_count": sum(item == 0 for item in targets),
        "row_count": expectations.row_count,
        "unresolved_null_count": sum(item is None for item in targets),
    }
    if labels.get("summary") != expected_label_summary:
        raise ProbeTrainingDataError("label report summary differs")
    if features.get("summary") != {
        "all_finite": True,
        "all_rows_nonzero": True,
        "row_count": expectations.row_count,
    }:
        raise ProbeTrainingDataError("feature report summary differs")
    if (
        labels.get("anchors") != features.get("anchors")
        or labels.get("source") != features.get("source")
        or labels.get("persistence") != features.get("persistence")
    ):
        raise ProbeTrainingDataError("label and feature report anchors differ")


def _verify_expected_counts(
    label_records: Sequence[Mapping[str, Any]],
    expectations: ProbeDataExpectations,
) -> None:
    assigned = Counter(item["split"] for item in label_records)
    binary = Counter(
        item["split"]
        for item in label_records
        if item["derived_tool_necessary"] in (0, 1)
    )
    classes = Counter(
        (item["split"], item["derived_tool_necessary"])
        for item in label_records
        if item["derived_tool_necessary"] in (0, 1)
    )
    expected_assigned = {
        DEVELOPMENT_SMOKE_SPLIT: expectations.development_smoke_assigned_count,
        TRAIN_SPLIT: expectations.train_assigned_count,
        VALIDATION_SPLIT: expectations.validation_assigned_count,
    }
    expected_binary = {
        DEVELOPMENT_SMOKE_SPLIT: expectations.development_smoke_binary_count,
        TRAIN_SPLIT: expectations.train_binary_count,
        VALIDATION_SPLIT: expectations.validation_binary_count,
    }
    if dict(assigned) != {key: value for key, value in expected_assigned.items() if value}:
        raise ProbeTrainingDataError("assigned split counts differ")
    if dict(binary) != {key: value for key, value in expected_binary.items() if value}:
        raise ProbeTrainingDataError("binary-valid split counts differ")
    if sum(item["derived_tool_necessary"] is None for item in label_records) != (
        expectations.unresolved_null_count
    ):
        raise ProbeTrainingDataError("unresolved null count differs")
    expected_classes = {
        (TRAIN_SPLIT, 0): expectations.train_label_zero_count,
        (TRAIN_SPLIT, 1): expectations.train_label_one_count,
        (VALIDATION_SPLIT, 0): expectations.validation_label_zero_count,
        (VALIDATION_SPLIT, 1): expectations.validation_label_one_count,
    }
    for key, expected in expected_classes.items():
        if classes[key] != expected:
            raise ProbeTrainingDataError(f"class count differs for {key}")


def _load_feature_tensors(
    path: Path,
    *,
    feature_report: Mapping[str, Any],
    feature_records: Sequence[Mapping[str, Any]],
    expectations: ProbeDataExpectations,
) -> np.ndarray:
    if path.is_symlink() or not path.is_file():
        raise ProbeTrainingDataError(
            f"feature Safetensors is missing or a symlink: {path}"
        )
    try:
        with safe_open(str(path), framework="np", device="cpu") as source:
            if frozenset(source.keys()) != _FEATURE_TENSOR_KEYS:
                raise ProbeTrainingDataError("feature tensor key set differs")
            if source.metadata() is not None:
                raise ProbeTrainingDataError("feature Safetensors metadata must be empty")
            tensors = {name: source.get_tensor(name) for name in source.keys()}
    except ProbeTrainingDataError:
        raise
    except Exception as error:
        raise ProbeTrainingDataError(
            f"feature Safetensors is invalid: {type(error).__name__}"
        ) from None

    hidden = tensors["hidden_states"]
    task_ids = tensors["task_ids"]
    input_counts = tensors["input_token_counts"]
    layer_indices = tensors["layer_indices"]
    expected_shape = (
        expectations.row_count,
        expectations.layer_count,
        expectations.hidden_size,
    )
    record_ids = tuple(item["task_id"] for item in feature_records)
    if hidden.dtype != np.float32 or hidden.shape != expected_shape:
        raise ProbeTrainingDataError("hidden states dtype or shape differs")
    if (
        task_ids.dtype != np.int64
        or task_ids.shape != (expectations.row_count,)
        or tuple(int(item) for item in task_ids.tolist()) != record_ids
    ):
        raise ProbeTrainingDataError("feature tensor task IDs differ")
    if (
        input_counts.dtype != np.int64
        or input_counts.shape != (expectations.row_count,)
        or bool(np.any(input_counts <= 0))
    ):
        raise ProbeTrainingDataError("input token counts dtype, shape, or values differ")
    if (
        layer_indices.dtype != np.int64
        or layer_indices.shape != (expectations.layer_count,)
        or not np.array_equal(
            layer_indices, np.arange(expectations.layer_count, dtype=np.int64)
        )
    ):
        raise ProbeTrainingDataError("layer index tensor differs")
    if not bool(np.isfinite(hidden).all()):
        raise ProbeTrainingDataError("hidden states contain non-finite values")

    row_hashes: list[str] = []
    for index in range(expectations.row_count):
        row = np.ascontiguousarray(hidden[index])
        if not bool(np.any(row != 0.0)):
            raise ProbeTrainingDataError(f"hidden state row is all-zero: {index}")
        row_hashes.append(sha256(row.tobytes(order="C")).hexdigest())
    if tuple(row_hashes) != tuple(
        item["feature_values_sha256"] for item in feature_records
    ):
        raise ProbeTrainingDataError("hidden state row hashes differ")

    artifact = _require_mapping(feature_report.get("artifact"), "feature artifact")
    if (
        artifact.get("file_sha256") != sha256_file(path)
        or artifact.get("size_bytes") != path.stat().st_size
        or artifact.get("hidden_shape") != list(expected_shape)
        or artifact.get("stored_dtype") != "float32"
        or artifact.get("metadata_empty") is not True
    ):
        raise ProbeTrainingDataError("feature report artifact reference differs")
    return np.ascontiguousarray(hidden)


def _group_counts(
    records: Sequence[Mapping[str, Any]], split: str
) -> tuple[AssignedGroupCount, ...]:
    groups: list[AssignedGroupCount] = []
    split_records = [item for item in records if item["split"] == split]
    for dimension in SUBGROUP_DIMENSIONS:
        counts = Counter(item[dimension] for item in split_records)
        groups.extend(
            AssignedGroupCount(dimension, value, count)
            for value, count in sorted(counts.items())
        )
    return tuple(groups)


def _build_split(
    name: str,
    *,
    label_records: Sequence[Mapping[str, Any]],
    hidden_states: np.ndarray,
) -> ProbeSplitData:
    indices = [
        index
        for index, item in enumerate(label_records)
        if item["split"] == name and item["derived_tool_necessary"] in (0, 1)
    ]
    rows = [label_records[index] for index in indices]
    selected = np.ascontiguousarray(hidden_states[indices], dtype=np.float32)
    selected.setflags(write=False)
    labels = np.asarray(
        [item["derived_tool_necessary"] for item in rows], dtype=np.int64
    )
    labels.setflags(write=False)
    return ProbeSplitData(
        name=name,
        hidden_states=selected,
        labels=labels,
        task_ids=tuple(item["task_id"] for item in rows),
        categories=tuple(item["category"] for item in rows),
        environments=tuple(item["environment"] for item in rows),
        difficulties=tuple(item["difficulty"] for item in rows),
        assigned_count=sum(item["split"] == name for item in label_records),
        assigned_group_counts=_group_counts(label_records, name),
    )


def load_probe_dataset(
    paths: ProbeInputPaths | None = None,
    *,
    expectations: ProbeDataExpectations | None = None,
) -> ProbeDataset:
    """Strictly join compact labels, feature metadata, and feature tensors.

    Omitting ``paths`` selects the fixed production paths and production
    counts.  A custom path bundle requires explicit expectations, preventing a
    synthetic or redirected input from silently inheriting production trust.
    Development-smoke and unresolved rows are validated but never returned to
    fitting or selection.
    """

    if paths is None:
        paths = ProbeInputPaths.production()
        if expectations is None:
            expectations = ProbeDataExpectations.production()
    elif expectations is None:
        raise ProbeTrainingDataError(
            "custom probe input paths require explicit data expectations"
        )
    if expectations is None:  # pragma: no cover - narrowed above
        raise ProbeTrainingDataError("probe data expectations are missing")

    label_report = _load_report(paths.labels, "compact label report")
    feature_report = _load_report(paths.feature_report, "compact feature report")
    raw_labels = _verify_report_envelope(
        label_report,
        expected_keys=_LABEL_REPORT_KEYS,
        expected_scope=COMPACT_LABEL_SCOPE,
        label="compact label report",
    )
    raw_features = _verify_report_envelope(
        feature_report,
        expected_keys=_FEATURE_REPORT_KEYS,
        expected_scope=COMPACT_FEATURE_SCOPE,
        label="compact feature report",
    )
    if len(raw_labels) != expectations.row_count or len(raw_features) != (
        expectations.row_count
    ):
        raise ProbeTrainingDataError("compact report row count differs")
    label_records = _validate_label_records(raw_labels)
    feature_records = _validate_feature_records(
        raw_features, expectations=expectations
    )
    for index, (label_record, feature_record) in enumerate(
        zip(label_records, feature_records, strict=True)
    ):
        for key in (
            "task_id",
            "split",
            "category",
            "environment",
            "difficulty",
            "source_semantic_sha256",
        ):
            if label_record[key] != feature_record[key]:
                raise ProbeTrainingDataError(
                    f"label/feature exact join differs at row {index}: {key}"
                )
    _verify_expected_counts(label_records, expectations)
    _verify_report_summaries(
        label_report,
        feature_report,
        label_records=label_records,
        expectations=expectations,
    )
    hidden_states = _load_feature_tensors(
        paths.feature_tensors,
        feature_report=feature_report,
        feature_records=feature_records,
        expectations=expectations,
    )
    train = _build_split(
        TRAIN_SPLIT, label_records=label_records, hidden_states=hidden_states
    )
    validation = _build_split(
        VALIDATION_SPLIT, label_records=label_records, hidden_states=hidden_states
    )
    return ProbeDataset(
        train=train,
        validation=validation,
        source_row_count=expectations.row_count,
        excluded_development_smoke_count=(
            expectations.development_smoke_assigned_count
        ),
        unresolved_null_count=expectations.unresolved_null_count,
    )


def validate_probe_runtime_environment(
    environment: Mapping[str, str] | None = None,
    *,
    machine_model_reader: Callable[[], str] | None = None,
    threadpool_reader: Callable[[], list[dict[str, Any]]] | None = None,
    uv_version_reader: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Verify the exact v2 interpreter, package, BLAS, and thread identity."""

    from threadpoolctl import threadpool_info

    observed = os.environ if environment is None else environment
    required: dict[str, str] = {}
    for name, expected in REQUIRED_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise ProbeTrainingDataError(
                f"required process environment differs: {name}={actual!r}"
            )
        required[name] = actual
    if (
        platform.python_version() != "3.11.15"
        or sys.platform != "darwin"
        or platform.machine() != "arm64"
    ):
        raise ProbeTrainingDataError("probe Python or platform differs")
    packages: dict[str, str] = {}
    for name, expected in EXPECTED_PACKAGE_VERSIONS.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise ProbeTrainingDataError(f"probe package is missing: {name}") from None
        if actual != expected:
            raise ProbeTrainingDataError(
                f"probe package version differs: {name}={actual}"
            )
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
        raise ProbeTrainingDataError("NumPy BLAS/LAPACK is not Apple Accelerate")
    machine_reader = _read_machine_model if machine_model_reader is None else machine_model_reader
    machine_model = machine_reader()
    if machine_model != "Apple M4 Max":
        raise ProbeTrainingDataError("probe machine model differs")
    pool_reader = threadpool_info if threadpool_reader is None else threadpool_reader
    pools: list[dict[str, Any]] = []
    for item in pool_reader():
        threads = item.get("num_threads")
        if type(threads) is not int or threads != 1:
            raise ProbeTrainingDataError("effective native thread count differs")
        pools.append(
            {
                "architecture": item.get("architecture"),
                "internal_api": item.get("internal_api"),
                "num_threads": threads,
                "prefix": item.get("prefix"),
                "user_api": item.get("user_api"),
                "version": item.get("version"),
            }
        )
    pools.sort(
        key=lambda item: (
            str(item["user_api"]),
            str(item["internal_api"]),
            str(item["prefix"]),
        )
    )
    uv_reader = _read_uv_version if uv_version_reader is None else uv_version_reader
    uv_version = uv_reader()
    if uv_version != "0.11.19":
        raise ProbeTrainingDataError("uv version differs")
    runtime = {
        "blas_lapack": "Apple Accelerate",
        "environment_variables": required,
        "machine_model": machine_model,
        "network_access_allowed": False,
        "offline": True,
        "packages": packages,
        "platform_machine": platform.machine(),
        "python": platform.python_version(),
        "sys_platform": sys.platform,
        "threadpools": pools,
        "uv": uv_version,
    }
    return runtime


def _read_machine_model() -> str:
    """Read Apple's CPU brand through libc without invoking a shell."""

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
        raise ProbeTrainingDataError("machine model lookup failed")
    buffer = ctypes.create_string_buffer(size.value)
    if function(name, buffer, ctypes.byref(size), None, 0) != 0:
        raise ProbeTrainingDataError("machine model lookup failed")
    try:
        return buffer.value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProbeTrainingDataError("machine model is not UTF-8") from error


def _read_uv_version() -> str:
    """Return the exact configured uv version without a shell."""

    try:
        completed = subprocess.run(
            ["uv", "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ProbeTrainingDataError("uv version lookup failed") from error
    match = re.fullmatch(
        r"uv ([0-9]+\.[0-9]+\.[0-9]+)(?: \([^\r\n()]+\))?\n?",
        completed.stdout,
    )
    if match is None or completed.stderr:
        raise ProbeTrainingDataError("uv version output differs")
    return match.group(1)


def _row_value_sha256(row: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(row, dtype=np.float32).tobytes(order="C")).hexdigest()


def verify_probe_v2_metadata_context(
    project_root: Path = PROJECT_ROOT,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Verify the frozen v2 contract and exact runtime without loading data."""

    from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
        EXPECTED_IMPLEMENTATION_PATHS as CONTRACT_IMPLEMENTATION_PATHS,
        ProbeTrainingV2ContractError,
        load_and_verify_probe_training_v2_contract,
    )

    if project_root.absolute() != PROJECT_ROOT.absolute():
        raise ProbeTrainingDataError("production project root differs")
    try:
        contract = load_and_verify_probe_training_v2_contract(
            project_root=project_root,
            implementation_paths={
                relative: project_root / relative
                for relative in CONTRACT_IMPLEMENTATION_PATHS
            },
        )
    except ProbeTrainingV2ContractError as error:
        raise ProbeTrainingDataError(str(error)) from error
    if sha256_file(project_root / PROBE_CONTRACT_RELATIVE_PATH) != (
        EXPECTED_PROBE_CONTRACT_SHA256
    ):
        raise ProbeTrainingDataError("probe v2 contract file SHA-256 differs")
    runtime = validate_probe_runtime_environment()
    expected_runtime = contract.get("runtime_policy")
    if canonical_json_bytes(runtime) != canonical_json_bytes(expected_runtime):
        raise ProbeTrainingDataError("probe v2 runtime differs from frozen contract")
    return contract, runtime


def verify_production_probe_context(
    project_root: Path = PROJECT_ROOT,
) -> ProbeProductionContext:
    """Verify v2 metadata, then load only the exact Phase 1-G handoff."""

    from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
        ProbeTrainingV2ContractError,
        require_fixed_project_path,
    )

    contract, runtime = verify_probe_v2_metadata_context(project_root)
    paths = ProbeInputPaths.production(project_root)
    for path, relative, label in (
        (paths.labels, PRODUCTION_LABELS_RELATIVE_PATH, "compact labels"),
        (
            paths.feature_report,
            PRODUCTION_FEATURE_REPORT_RELATIVE_PATH,
            "compact feature report",
        ),
        (
            paths.feature_tensors,
            PRODUCTION_FEATURE_TENSORS_RELATIVE_PATH,
            "compact feature tensors",
        ),
    ):
        try:
            require_fixed_project_path(
                path,
                project_root=project_root,
                expected_relative_path=relative,
                label=label,
            )
        except ProbeTrainingV2ContractError as error:
            raise ProbeTrainingDataError(str(error)) from error
    dataset = load_probe_dataset(
        paths, expectations=ProbeDataExpectations.production()
    )
    input_anchors = _require_mapping(
        contract.get("input_anchors"), "v2 input anchors"
    )
    phase1g = _require_mapping(
        _require_mapping(
            input_anchors.get("phase1g_and_probe_v1"),
            "v2 Phase 1-G and v1 input anchors",
        ).get("phase1g"),
        "v2 Phase 1-G input anchors",
    )
    partitions = _require_mapping(
        phase1g.get("id_partitions"), "v2 ID partitions"
    )
    for name, split in (
        ("train_binary", dataset.train),
        ("validation_binary", dataset.validation),
    ):
        expected = _require_mapping(partitions.get(name), f"{name} anchor")
        ids = list(split.task_ids)
        label_pairs = [
            {"label": int(label), "task_id": task_id}
            for task_id, label in zip(split.task_ids, split.labels, strict=True)
        ]
        feature_pairs = [
            {
                "feature_values_sha256": _row_value_sha256(row),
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
            raise ProbeTrainingDataError(
                f"production partition anchor differs: {name}"
            )
    return ProbeProductionContext(
        dataset=dataset,
        contract=contract,
        input_anchor=input_anchors,
        runtime=runtime,
    )


def flatten_hidden_states(hidden_states: np.ndarray) -> np.ndarray:
    """Convert ``[row, layer, hidden]`` float32 values to C-order float64."""

    if not isinstance(hidden_states, np.ndarray) or hidden_states.ndim != 3:
        raise ProbeTrainingDataError(
            "hidden states must be a rank-three NumPy array"
        )
    if hidden_states.dtype != np.float32:
        raise ProbeTrainingDataError("stored hidden states must be float32")
    if hidden_states.shape[0] <= 0 or hidden_states.shape[1] <= 0 or (
        hidden_states.shape[2] <= 0
    ):
        raise ProbeTrainingDataError("hidden state dimensions must be positive")
    if not bool(np.isfinite(hidden_states).all()):
        raise ProbeTrainingDataError("hidden states contain non-finite values")
    working = np.ascontiguousarray(hidden_states, dtype=np.float64)
    flattened = working.reshape(working.shape[0], -1, order="C")
    if flattened.dtype != np.float64 or not flattened.flags.c_contiguous:
        raise ProbeTrainingDataError("flattened features must be C-contiguous float64")
    return flattened


def compute_binary_metrics(
    labels: np.ndarray,
    decision_logits: np.ndarray,
    class_one_probabilities: np.ndarray,
    *,
    assigned_count: int,
) -> BinaryMetrics:
    """Compute fixed binary metrics with explicit undefined-null reasons."""

    y_true = np.asarray(labels)
    logits = np.asarray(decision_logits, dtype=np.float64)
    probabilities = np.asarray(class_one_probabilities, dtype=np.float64)
    if y_true.ndim != 1 or logits.shape != y_true.shape or probabilities.shape != (
        y_true.shape
    ):
        raise ProbeCandidateFailureError("metric input shapes differ")
    if y_true.dtype != np.int64 or not np.isin(y_true, (0, 1)).all():
        raise ProbeCandidateFailureError("metric labels must be binary int64")
    if type(assigned_count) is not int or assigned_count < len(y_true):
        raise ProbeCandidateFailureError(
            "metric assigned denominator cannot be smaller than binary rows"
        )
    if (
        not bool(np.isfinite(logits).all())
        or not bool(np.isfinite(probabilities).all())
        or bool(np.any(probabilities < 0.0))
        or bool(np.any(probabilities > 1.0))
    ):
        raise ProbeCandidateFailureError("metric scores are non-finite or unbounded")

    row_count = len(y_true)
    reasons: dict[str, str] = {}
    coverage: float | None
    if assigned_count == 0:
        coverage = None
        reasons["binary_coverage"] = "undefined-zero-denominator"
    else:
        coverage = row_count / assigned_count
    if row_count == 0:
        for name in (
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "auroc",
            "log_loss",
            "prevalence",
            "majority_class_accuracy_baseline",
        ):
            reasons[name] = "undefined-zero-denominator"
        return BinaryMetrics(
            assigned_count=assigned_count,
            binary_valid_count=0,
            binary_coverage=coverage,
            accuracy=None,
            balanced_accuracy=None,
            precision=None,
            recall=None,
            specificity=None,
            f1=None,
            auroc=None,
            log_loss=None,
            prevalence=None,
            majority_class_accuracy_baseline=None,
            confusion_tn=0,
            confusion_fp=0,
            confusion_fn=0,
            confusion_tp=0,
            undefined_reasons=tuple(sorted(reasons.items())),
        )

    predicted = (probabilities >= CLASSIFICATION_THRESHOLD).astype(np.int64)
    tn = int(np.sum((y_true == 0) & (predicted == 0)))
    fp = int(np.sum((y_true == 0) & (predicted == 1)))
    fn = int(np.sum((y_true == 1) & (predicted == 0)))
    tp = int(np.sum((y_true == 1) & (predicted == 1)))
    accuracy = (tn + tp) / row_count
    prevalence = (tp + fn) / row_count
    majority = max(tn + fp, tp + fn) / row_count

    if tp + fp == 0:
        precision = None
        reasons["precision"] = "undefined-zero-denominator"
    else:
        precision = tp / (tp + fp)
    if tp + fn == 0:
        recall = None
        reasons["recall"] = "undefined-zero-denominator"
    else:
        recall = tp / (tp + fn)
    if tn + fp == 0:
        specificity = None
        reasons["specificity"] = "undefined-zero-denominator"
    else:
        specificity = tn / (tn + fp)
    if recall is None or specificity is None:
        balanced_accuracy = None
        reasons["balanced_accuracy"] = "undefined-zero-denominator"
    else:
        balanced_accuracy = (recall + specificity) / 2.0
    if 2 * tp + fp + fn == 0:
        f1 = None
        reasons["f1"] = "undefined-zero-denominator"
    else:
        f1 = 2 * tp / (2 * tp + fp + fn)

    if len(np.unique(y_true)) < 2:
        auroc = None
        reasons["auroc"] = "undefined-one-class-subgroup"
    else:
        auroc = float(roc_auc_score(y_true, logits))
    loss = float(log_loss(y_true, y_proba=probabilities, labels=[0, 1]))
    numeric_values = (
        accuracy,
        prevalence,
        majority,
        loss,
        *(value for value in (precision, recall, specificity, f1, auroc) if value is not None),
    )
    if not all(math.isfinite(value) for value in numeric_values):
        raise ProbeCandidateFailureError("computed metric is non-finite")
    return BinaryMetrics(
        assigned_count=assigned_count,
        binary_valid_count=row_count,
        binary_coverage=coverage,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        precision=precision,
        recall=recall,
        specificity=specificity,
        f1=f1,
        auroc=auroc,
        log_loss=loss,
        prevalence=prevalence,
        majority_class_accuracy_baseline=majority,
        confusion_tn=tn,
        confusion_fp=fp,
        confusion_fn=fn,
        confusion_tp=tp,
        undefined_reasons=tuple(sorted(reasons.items())),
    )


def evaluate_split(
    split: ProbeSplitData,
    decision_logits: np.ndarray,
    class_one_probabilities: np.ndarray,
) -> SplitEvaluation:
    """Compute overall and descriptive subgroup metrics for one split."""

    logits = np.asarray(decision_logits, dtype=np.float64)
    probabilities = np.asarray(class_one_probabilities, dtype=np.float64)
    overall = compute_binary_metrics(
        split.labels,
        logits,
        probabilities,
        assigned_count=split.assigned_count,
    )
    metadata = {
        "category": split.categories,
        "environment": split.environments,
        "difficulty": split.difficulties,
    }
    subgroups: list[SubgroupMetrics] = []
    for group in split.assigned_group_counts:
        values = metadata[group.dimension]
        mask = np.fromiter(
            (value == group.value for value in values),
            count=len(values),
            dtype=np.bool_,
        )
        metrics = compute_binary_metrics(
            split.labels[mask],
            logits[mask],
            probabilities[mask],
            assigned_count=group.assigned_count,
        )
        subgroups.append(
            SubgroupMetrics(
                dimension=group.dimension,
                value=group.value,
                metrics=metrics,
            )
        )
    return SplitEvaluation(overall=overall, subgroups=tuple(subgroups))


def quantize_metric_q12(value: float) -> Decimal:
    """Quantize a Python-float shortest string to 1e-12, half-even."""

    if type(value) is not float or not math.isfinite(value):
        raise ProbeCandidateFailureError("Q12 input must be a finite Python float")
    try:
        return Decimal(str(value)).quantize(Q12_QUANTUM, rounding=ROUND_HALF_EVEN)
    except InvalidOperation:
        raise ProbeCandidateFailureError("Q12 metric cannot be quantized") from None


def select_candidate_index(scores: Sequence[CandidateScore]) -> int:
    """Apply AUROC-max, log-loss-min, then smaller-C total ordering."""

    if len(scores) != len(C_CANDIDATES):
        raise ProbeCandidateFailureError("selection requires all six candidates")
    for expected_index, (score, expected_c) in enumerate(
        zip(scores, C_CANDIDATES, strict=True)
    ):
        if score.candidate_index != expected_index or score.c != expected_c:
            raise ProbeCandidateFailureError(
                "candidate indices or C execution order differ"
            )
    selected = min(
        scores,
        key=lambda score: (
            -quantize_metric_q12(score.validation_auroc),
            quantize_metric_q12(score.validation_log_loss),
            Decimal(str(score.c)),
        ),
    )
    return selected.candidate_index


def _fatal_warning_call(operation: Callable[[], Any], label: str) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise ProbeCandidateFailureError(
            f"{label} emitted fatal {type(warning).__name__}"
        ) from None


def _validate_probability_output(
    classifier: Any,
    features: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(classifier.decision_function(features), dtype=np.float64)
    probabilities = np.asarray(classifier.predict_proba(features), dtype=np.float64)
    if logits.shape != (features.shape[0],):
        raise ProbeCandidateFailureError(f"{label} decision logits shape differs")
    if probabilities.shape != (features.shape[0], 2):
        raise ProbeCandidateFailureError(f"{label} probability shape differs")
    if (
        not bool(np.isfinite(logits).all())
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
        raise ProbeCandidateFailureError(
            f"{label} prediction output is non-finite or invalid"
        )
    return logits, probabilities[:, 1]


def fit_probe_candidates(
    dataset: ProbeDataset,
    *,
    scaler_factory: Callable[..., Any] | None = None,
    classifier_factory: Callable[..., Any] | None = None,
    before_first_fit: Callable[[], None] | None = None,
) -> ProbeTrainingRun:
    """Fit one train-only scaler and the exact six fresh candidates.

    Factories are injectable solely to make the fail-closed paths testable.
    The production call omits them and therefore uses scikit-learn 1.9's
    ``StandardScaler`` and ``LogisticRegression`` directly.
    """

    scaler_constructor = StandardScaler if scaler_factory is None else scaler_factory
    classifier_constructor = (
        LogisticRegression if classifier_factory is None else classifier_factory
    )
    if before_first_fit is not None:
        before_first_fit()

    def prepare_numeric_state() -> tuple[np.ndarray, np.ndarray, Any]:
        train_flat = flatten_hidden_states(dataset.train.hidden_states)
        validation_flat = flatten_hidden_states(dataset.validation.hidden_states)
        if train_flat.shape[1] != validation_flat.shape[1]:
            raise ProbeTrainingDataError(
                "train and validation feature dimensions differ"
            )
        scaler = scaler_constructor(copy=True, with_mean=True, with_std=True)
        return train_flat, validation_flat, scaler

    train_flat, validation_flat, scaler = _fatal_warning_call(
        prepare_numeric_state, "probe preprocessing"
    )

    feature_count = train_flat.shape[1]

    def scale_once_and_validate() -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        train_scaled = scaler.fit_transform(train_flat)
        validation_scaled = scaler.transform(validation_flat)
        train_scaled = np.asarray(train_scaled)
        validation_scaled = np.asarray(validation_scaled)
        if (
            train_scaled.dtype != np.float64
            or validation_scaled.dtype != np.float64
            or train_scaled.shape != train_flat.shape
            or validation_scaled.shape != validation_flat.shape
            or not bool(np.isfinite(train_scaled).all())
            or not bool(np.isfinite(validation_scaled).all())
        ):
            raise ProbeCandidateFailureError("scaled features are invalid")
        mean = np.asarray(getattr(scaler, "mean_", None), dtype=np.float64)
        variance = np.asarray(getattr(scaler, "var_", None), dtype=np.float64)
        scale = np.asarray(getattr(scaler, "scale_", None), dtype=np.float64)
        if (
            mean.shape != (feature_count,)
            or variance.shape != (feature_count,)
            or scale.shape != (feature_count,)
            or not bool(np.isfinite(mean).all())
            or not bool(np.isfinite(variance).all())
            or not bool(np.isfinite(scale).all())
            or bool(np.any(variance < 0.0))
            or bool(np.any(scale <= 0.0))
        ):
            raise ProbeCandidateFailureError("fitted scaler state is invalid")
        n_samples_seen_array = np.asarray(getattr(scaler, "n_samples_seen_", None))
        if (
            n_samples_seen_array.ndim != 0
            or int(n_samples_seen_array) != train_scaled.shape[0]
            or getattr(scaler, "n_features_in_", None) != feature_count
        ):
            raise ProbeCandidateFailureError("scaler n_samples_seen_ differs")
        return (
            train_scaled,
            validation_scaled,
            mean,
            variance,
            scale,
            n_samples_seen_array,
        )

    (
        train_scaled,
        validation_scaled,
        mean,
        variance,
        scale,
        n_samples_seen_array,
    ) = _fatal_warning_call(scale_once_and_validate, "StandardScaler")

    candidates: list[FittedProbeCandidate] = []
    classifier_instances: list[Any] = []
    classes: np.ndarray | None = None
    for index, c_value in enumerate(C_CANDIDATES):
        classifier = _fatal_warning_call(
            lambda: classifier_constructor(
                C=c_value,
                l1_ratio=0.0,
                dual=False,
                tol=CLASSIFIER_TOL,
                fit_intercept=True,
                class_weight=None,
                solver="lbfgs",
                max_iter=CLASSIFIER_MAX_ITER,
                warm_start=False,
            ),
            f"candidate {index} initialization",
        )
        if any(classifier is previous for previous in classifier_instances):
            raise ProbeCandidateFailureError(
                "classifier factory reused an estimator instance"
            )
        # Retain strong references until the whole grid completes.  Comparing
        # integer ``id`` values alone is unsafe because CPython may reuse an ID
        # after an earlier estimator is collected.
        classifier_instances.append(classifier)

        def fit_predict_and_validate() -> tuple[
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
            train_logits, train_p1 = _validate_probability_output(
                classifier, train_scaled, label=f"candidate {index} train"
            )
            validation_logits, validation_p1 = _validate_probability_output(
                classifier,
                validation_scaled,
                label=f"candidate {index} validation",
            )
            candidate_classes = np.asarray(getattr(classifier, "classes_", None))
            coefficients = np.asarray(
                getattr(classifier, "coef_", None), dtype=np.float64
            )
            intercepts = np.asarray(
                getattr(classifier, "intercept_", None), dtype=np.float64
            )
            n_iter_values = np.asarray(getattr(classifier, "n_iter_", None))
            if (
                candidate_classes.dtype != np.int64
                or candidate_classes.shape != (2,)
                or not np.array_equal(
                    candidate_classes, np.asarray([0, 1], dtype=np.int64)
                )
            ):
                raise ProbeCandidateFailureError(f"candidate {index} classes differ")
            if (
                coefficients.shape != (1, feature_count)
                or intercepts.shape != (1,)
                or not bool(np.isfinite(coefficients).all())
                or not bool(np.isfinite(intercepts).all())
            ):
                raise ProbeCandidateFailureError(
                    f"candidate {index} coefficient state is invalid"
                )
            if n_iter_values.shape != (1,):
                raise ProbeCandidateFailureError(
                    f"candidate {index} n_iter_ shape differs"
                )
            n_iter = int(n_iter_values[0])
            if n_iter <= 0 or n_iter >= CLASSIFIER_MAX_ITER:
                raise ProbeCandidateFailureError(
                    f"candidate {index} did not converge before max_iter"
                )
            if classes is not None and not np.array_equal(
                classes, candidate_classes
            ):
                raise ProbeCandidateFailureError(
                    "candidate classes changed across C grid"
                )
            frozen_coefficients = np.ascontiguousarray(coefficients[0]).copy()
            frozen_coefficients.setflags(write=False)
            return (
                train_logits,
                train_p1,
                validation_logits,
                validation_p1,
                candidate_classes,
                frozen_coefficients,
                float(intercepts[0]),
                n_iter,
            )

        (
            train_logits,
            train_p1,
            validation_logits,
            validation_p1,
            candidate_classes,
            frozen_coefficients,
            frozen_intercept,
            n_iter,
        ) = _fatal_warning_call(fit_predict_and_validate, f"candidate {index}")
        train_evaluation = _fatal_warning_call(
            lambda: evaluate_split(dataset.train, train_logits, train_p1),
            f"candidate {index} train metrics",
        )
        validation_evaluation = _fatal_warning_call(
            lambda: evaluate_split(
                dataset.validation, validation_logits, validation_p1
            ),
            f"candidate {index} validation metrics",
        )
        candidates.append(
            FittedProbeCandidate(
                candidate_index=index,
                c=c_value,
                coefficients=frozen_coefficients,
                intercept=frozen_intercept,
                n_iter=n_iter,
                train_evaluation=train_evaluation,
                validation_evaluation=validation_evaluation,
            )
        )
        if classes is None:
            classes = candidate_classes.copy()

    scores = tuple(candidate.score for candidate in candidates)
    selected_index = select_candidate_index(scores)

    def freeze_validated_state() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        frozen_mean = np.ascontiguousarray(mean).copy()
        frozen_variance = np.ascontiguousarray(variance).copy()
        frozen_scale = np.ascontiguousarray(scale).copy()
        frozen_classes = np.ascontiguousarray(classes).copy()
        for value in (frozen_mean, frozen_variance, frozen_scale, frozen_classes):
            value.setflags(write=False)
        return frozen_mean, frozen_variance, frozen_scale, frozen_classes

    frozen_mean, frozen_variance, frozen_scale, frozen_classes = _fatal_warning_call(
        freeze_validated_state, "completed fitted state"
    )
    return ProbeTrainingRun(
        scaler_mean=frozen_mean,
        scaler_var=frozen_variance,
        scaler_scale=frozen_scale,
        scaler_n_samples_seen=int(n_samples_seen_array),
        classes=frozen_classes,
        candidates=tuple(candidates),
        selected_candidate_index=selected_index,
    )
