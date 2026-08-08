"""Record the first Phase 1-H production failure without numeric imports.

This module is intentionally limited to filesystem, JSON, and SHA-256 checks.
It never imports or calls the probe training, prediction, replay, or metric code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ARTIFACT_NAMESPACE = "project_independent_validation_v1"
FAILURE_EVIDENCE_SCOPE = "phase1h-qwen3-linear-probe-attempt1-failure-v1"
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_linear_probe_attempt1_failure.v1.json"
)
SUCCESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v1.json"
)
CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/.linear_probe_v1.candidate"
)
MARKER_RELATIVE_PATH = f"{CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
CANDIDATE_CHECKPOINT_RELATIVE_PATH = (
    f"{CANDIDATE_DIRECTORY_RELATIVE_PATH}/checkpoint.v1.safetensors"
)
CANDIDATE_REPORT_RELATIVE_PATH = (
    f"{CANDIDATE_DIRECTORY_RELATIVE_PATH}/report.v1.json"
)
FINAL_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v1"
)
FINAL_CHECKPOINT_RELATIVE_PATH = (
    f"{FINAL_BUNDLE_RELATIVE_PATH}/checkpoint.v1.safetensors"
)
FINAL_REPORT_RELATIVE_PATH = f"{FINAL_BUNDLE_RELATIVE_PATH}/report.v1.json"

RECORDER_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/record_probe_training_failure.py",
    "src/agent_tool_reliability/evaluation/probe_training_failure.py",
)
HB_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/train_probe.py",
    "src/agent_tool_reliability/models/probe_training.py",
    "src/agent_tool_reliability/models/probe_training_artifacts.py",
)

ANCHOR_FILE_RELATIVE_PATHS = {
    "compact_feature_report_sha256": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json"
    ),
    "compact_feature_tensors_sha256": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/"
        "features.v1.safetensors"
    ),
    "compact_labels_sha256": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json"
    ),
    "contract_sha256": (
        "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v1.json"
    ),
    "probe_project_sha256": "environments/probe/pyproject.toml",
    "probe_python_version_sha256": "environments/probe/.python-version",
    "probe_uv_lock_sha256": "environments/probe/uv.lock",
    "readiness_evidence_sha256": (
        "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
    ),
    "readiness_report_sha256": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/readiness.v1.json"
    ),
    "root_uv_lock_sha256": "uv.lock",
}

EXPECTED_MARKER_FILE_SHA256 = (
    "31c415b83363d3b2c3e8e1d2f63ec4be71dc1fc75cec80b3dbe7482a7963779a"
)
EXPECTED_MARKER_SEMANTIC_SHA256 = (
    "ffedde22c616d00a0608545584a6b1e8c66cfca39ce973dd3d28e4e82101a424"
)
EXPECTED_MARKER_SIZE_BYTES = 3_874
EXPECTED_HB_IMPLEMENTATION_HASHES = {
    "scripts/train_probe.py": (
        "474f3eb525856cc69f253e16fe6d23cdf54552c23cacefc9ca1f106c2daf18b4"
    ),
    "src/agent_tool_reliability/models/probe_training.py": (
        "ad9992b47dc7d7360f4699c8efee1fe4af9ad2fe8da8a9fb5a76a080a327d9cb"
    ),
    "src/agent_tool_reliability/models/probe_training_artifacts.py": (
        "fc5900d0a77a548925b24dd52ec87d7617113ca708864a9c063d1152ef7499ff"
    ),
}
EXPECTED_HB_IMPLEMENTATION_AGGREGATE_SHA256 = (
    "c532b901691d6322eb87418892a5df91d6e2a0115356f834c5a9c557937af113"
)

PROCESS_OBSERVATION = {
    "attempt_number": 1,
    "capture_kind": "operator-captured-process-observation-not-marker-derived",
    "exit_code": 2,
    "maximum_resident_set_size_bytes": 1_364_819_968,
    "normalized_error": "candidate 0 emitted fatal RuntimeWarning",
    "original_warning_message_preserved": False,
    "timing_seconds": {
        "real_elapsed": 2.65,
        "system_cpu": 0.45,
        "user_cpu": 1.96,
    },
}

UNPREREGISTERED_DIAGNOSTIC_OBSERVATION = {
    "conditioning_summary_only": True,
    "computation_count": 1,
    "model_api_fit_called": False,
    "performed_after_failed_attempt": True,
    "prediction_called": False,
    "preregistered": False,
    "project_metric_called": False,
    "scaler_api_fit_called": False,
    "source_partition": "binary-valid-train-602",
    "summary": {
        "feature_value_maximum": 1452.0,
        "feature_value_minimum": -311.0,
        "positive_variance_maximum": 31854.694196945948,
        "positive_variance_minimum": 4.787521862767659e-05,
        "scale_maximum": 178.4788340306658,
        "scale_minimum": 0.0069191920502090845,
        "standardized_maximum_absolute_value": 10.237038148565311,
        "standardized_row_l2_maximum": 461.34089688891845,
        "standardized_row_l2_median": 216.84346579406315,
        "zero_variance_feature_count": 2_048,
    },
    "warning_cause_established": False,
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "argv",
    "coefficient",
    "coefficients",
    "cwd",
    "decoded_output",
    "feature_values",
    "hidden_states",
    "hostname",
    "input_ids",
    "instruction",
    "instructions",
    "intercept",
    "intercepts",
    "label",
    "labels",
    "logits",
    "messages",
    "metrics",
    "predictions",
    "probabilities",
    "prompt",
    "prompts",
    "records",
    "row_ids",
    "stderr",
    "stdout",
    "task_id",
    "task_ids",
    "token_ids",
    "traceback",
    "user",
}


class ProbeTrainingFailureEvidenceError(RuntimeError):
    """The preserved attempt or its raw-free failure evidence is inconsistent."""


@dataclass(frozen=True, slots=True)
class FailureEvidencePolicy:
    marker_file_sha256: str
    marker_semantic_sha256: str
    marker_size_bytes: int
    hb_implementation_hashes: Mapping[str, str]
    hb_implementation_aggregate_sha256: str


PRODUCTION_POLICY = FailureEvidencePolicy(
    marker_file_sha256=EXPECTED_MARKER_FILE_SHA256,
    marker_semantic_sha256=EXPECTED_MARKER_SEMANTIC_SHA256,
    marker_size_bytes=EXPECTED_MARKER_SIZE_BYTES,
    hb_implementation_hashes=EXPECTED_HB_IMPLEMENTATION_HASHES,
    hb_implementation_aggregate_sha256=(
        EXPECTED_HB_IMPLEMENTATION_AGGREGATE_SHA256
    ),
)


@dataclass(frozen=True, slots=True)
class FailureEvidencePaths:
    project_root: Path
    candidate_directory: Path
    marker: Path
    candidate_checkpoint: Path
    candidate_report: Path
    final_bundle: Path
    final_checkpoint: Path
    final_report: Path
    success_evidence: Path
    failure_evidence: Path

    @classmethod
    def fixed(cls, project_root: Path = PROJECT_ROOT) -> "FailureEvidencePaths":
        if not project_root.is_absolute():
            raise ProbeTrainingFailureEvidenceError(
                "project root must be an absolute fixed path"
            )
        return cls(
            project_root=project_root,
            candidate_directory=project_root / CANDIDATE_DIRECTORY_RELATIVE_PATH,
            marker=project_root / MARKER_RELATIVE_PATH,
            candidate_checkpoint=project_root / CANDIDATE_CHECKPOINT_RELATIVE_PATH,
            candidate_report=project_root / CANDIDATE_REPORT_RELATIVE_PATH,
            final_bundle=project_root / FINAL_BUNDLE_RELATIVE_PATH,
            final_checkpoint=project_root / FINAL_CHECKPOINT_RELATIVE_PATH,
            final_report=project_root / FINAL_REPORT_RELATIVE_PATH,
            success_evidence=project_root / SUCCESS_EVIDENCE_RELATIVE_PATH,
            failure_evidence=project_root / FAILURE_EVIDENCE_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class MarkerSnapshot:
    device: int
    inode: int
    mode: int
    size_bytes: int
    modified_time_ns: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class FailureEvidenceSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    marker_file_sha256: str


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ProbeTrainingFailureEvidenceError(
            f"value is not canonical JSON: {error}"
        ) from error


def _json_file_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_strict_json_bytes(payload: bytes, label: str) -> Mapping[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate object key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant: {token}")
            ),
        )
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
        raise ProbeTrainingFailureEvidenceError(
            f"{label} is not strict UTF-8 JSON: {error}"
        ) from error
    if not isinstance(value, Mapping):
        raise ProbeTrainingFailureEvidenceError(f"{label} must be a JSON object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise ProbeTrainingFailureEvidenceError(f"{label} schema differs")


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeTrainingFailureEvidenceError(
            f"{label} must be a lowercase SHA-256"
        )
    return value


def _path_lexists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _assert_no_symlink_components(root: Path, target: Path, label: str) -> None:
    try:
        relative = target.relative_to(root)
    except ValueError:
        raise ProbeTrainingFailureEvidenceError(
            f"{label} escapes the fixed project root"
        ) from None
    current = root
    if current.is_symlink():
        raise ProbeTrainingFailureEvidenceError("project root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeTrainingFailureEvidenceError(
                f"{label} path contains a symlink: {current}"
            )


def _snapshot_regular_file(path: Path, label: str) -> tuple[MarkerSnapshot, bytes]:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ProbeTrainingFailureEvidenceError(
            f"{label} is missing, a symlink, or unreadable"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ProbeTrainingFailureEvidenceError(
                f"{label} is not a regular file"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(descriptor)
    payload = b"".join(chunks)
    snapshot = MarkerSnapshot(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        mode=stat.S_IMODE(metadata.st_mode),
        size_bytes=metadata.st_size,
        modified_time_ns=metadata.st_mtime_ns,
        file_sha256=_sha256_bytes(payload),
    )
    return snapshot, payload


def _validate_raw_free(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower() in _FORBIDDEN_KEYS:
        raise ProbeTrainingFailureEvidenceError(
            f"failure evidence contains forbidden key: {key}"
        )
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise ProbeTrainingFailureEvidenceError(
                    "failure evidence keys must be text"
                )
            _validate_raw_free(child, key=child_key)
    elif isinstance(value, list):
        if len(value) > 16:
            raise ProbeTrainingFailureEvidenceError(
                "failure evidence array is too large"
            )
        for child in value:
            _validate_raw_free(child)
    elif value is not None and type(value) not in {str, int, float, bool}:
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence contains an unsafe value type"
        )
    elif type(value) is float and not math.isfinite(value):
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence contains a non-finite value"
        )


def _validate_marker(
    marker: Mapping[str, Any],
    snapshot: MarkerSnapshot,
    *,
    policy: FailureEvidencePolicy,
) -> None:
    _require_exact_keys(
        marker,
        {
            "anchors",
            "artifact_namespace",
            "attempt_version",
            "boundary",
            "dataset",
            "scope",
            "semantic_sha256",
            "status",
        },
        "attempt marker",
    )
    if (
        snapshot.file_sha256 != policy.marker_file_sha256
        or snapshot.size_bytes != policy.marker_size_bytes
        or snapshot.mode != 0o600
        or marker.get("semantic_sha256") != policy.marker_semantic_sha256
        or marker.get("semantic_sha256") != _semantic_sha256(marker)
        or marker.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or marker.get("attempt_version") != 1
        or marker.get("scope") != "phase1h-qwen3-linear-probe-attempt-v1"
        or marker.get("status") != "fit_boundary_armed"
        or marker.get("boundary")
        != {
            "automatic_retry_after_marker": False,
            "fit_may_start_after_marker_fsync": True,
            "official_test_rows_accessed": False,
        }
    ):
        raise ProbeTrainingFailureEvidenceError("attempt marker differs")
    dataset = marker.get("dataset")
    if not isinstance(dataset, Mapping):
        raise ProbeTrainingFailureEvidenceError("attempt dataset anchor is missing")
    train = dataset.get("train")
    validation = dataset.get("validation")
    if (
        not isinstance(train, Mapping)
        or not isinstance(validation, Mapping)
        or dataset.get("source_row_count") != 900
        or dataset.get("excluded_development_smoke_count") != 12
        or dataset.get("unresolved_null_count") != 121
        or train.get("assigned_count") != 708
        or train.get("binary_valid_count") != 602
        or validation.get("assigned_count") != 180
        or validation.get("binary_valid_count") != 167
        or dataset.get("semantic_sha256") != _semantic_sha256(dataset)
    ):
        raise ProbeTrainingFailureEvidenceError(
            "attempt dataset aggregate differs"
        )
    anchors = marker.get("anchors")
    if not isinstance(anchors, Mapping):
        raise ProbeTrainingFailureEvidenceError("attempt anchors are missing")
    files = anchors.get("files")
    expected_files = dict(policy.hb_implementation_hashes)
    if (
        files != expected_files
        or tuple(sorted(expected_files)) != tuple(sorted(HB_IMPLEMENTATION_RELATIVE_PATHS))
        or anchors.get("files_sha256")
        != policy.hb_implementation_aggregate_sha256
        or anchors.get("files_sha256")
        != _sha256_bytes(canonical_json_bytes(expected_files))
    ):
        raise ProbeTrainingFailureEvidenceError(
            "attempt H-B implementation anchors differ"
        )


def _verify_current_anchors(
    project_root: Path,
    marker: Mapping[str, Any],
    *,
    policy: FailureEvidencePolicy,
) -> None:
    anchors = marker["anchors"]
    if not isinstance(anchors, Mapping):  # pragma: no cover - narrowed by marker
        raise ProbeTrainingFailureEvidenceError("attempt anchors are missing")
    for relative, expected in policy.hb_implementation_hashes.items():
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, "H-B implementation")
        if path.is_symlink() or not path.is_file() or _sha256_file(path) != expected:
            raise ProbeTrainingFailureEvidenceError(
                f"current H-B implementation differs: {relative}"
            )
    for anchor_key, relative in ANCHOR_FILE_RELATIVE_PATHS.items():
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, "attempt anchor")
        expected = anchors.get(anchor_key)
        _require_sha256(expected, anchor_key)
        if path.is_symlink() or not path.is_file() or _sha256_file(path) != expected:
            raise ProbeTrainingFailureEvidenceError(
                f"current attempt anchor differs: {relative}"
            )


def capture_recorder_implementation(project_root: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for relative in RECORDER_IMPLEMENTATION_RELATIVE_PATHS:
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, "recorder implementation")
        if path.is_symlink() or not path.is_file():
            raise ProbeTrainingFailureEvidenceError(
                f"recorder implementation is missing: {relative}"
            )
        files[relative] = _sha256_file(path)
    files = dict(sorted(files.items()))
    return {
        "files": files,
        "files_sha256": _sha256_bytes(canonical_json_bytes(files)),
    }


def _assert_absent(path: Path, label: str) -> None:
    if _path_lexists(path):
        raise ProbeTrainingFailureEvidenceError(f"{label} must remain absent")


def _inspect_preserved_state(
    paths: FailureEvidencePaths,
    *,
    policy: FailureEvidencePolicy,
) -> tuple[MarkerSnapshot, Mapping[str, Any]]:
    for field in paths.__dataclass_fields__:
        value = getattr(paths, field)
        if field == "project_root":
            continue
        _assert_no_symlink_components(paths.project_root, value, field)
    if paths.candidate_directory.is_symlink() or not paths.candidate_directory.is_dir():
        raise ProbeTrainingFailureEvidenceError(
            "preserved candidate directory is missing or not a real directory"
        )
    candidate_stat = paths.candidate_directory.stat()
    if stat.S_IMODE(candidate_stat.st_mode) != 0o700:
        raise ProbeTrainingFailureEvidenceError("candidate directory mode differs")
    try:
        inventory = sorted(child.name for child in paths.candidate_directory.iterdir())
    except OSError as error:
        raise ProbeTrainingFailureEvidenceError(
            "candidate directory cannot be inspected"
        ) from error
    if inventory != ["attempt.v1.json"]:
        raise ProbeTrainingFailureEvidenceError(
            "candidate directory inventory differs"
        )
    sibling_candidates = sorted(
        path.name
        for path in paths.candidate_directory.parent.glob(
            ".linear_probe_v1*candidate*"
        )
    )
    if sibling_candidates != [paths.candidate_directory.name]:
        raise ProbeTrainingFailureEvidenceError(
            "additional candidate attempt or orphan exists"
        )
    snapshot, payload = _snapshot_regular_file(paths.marker, "attempt marker")
    marker = _load_strict_json_bytes(payload, "attempt marker")
    _validate_marker(marker, snapshot, policy=policy)
    _verify_current_anchors(paths.project_root, marker, policy=policy)
    for path, label in (
        (paths.candidate_checkpoint, "candidate checkpoint"),
        (paths.candidate_report, "candidate report"),
        (paths.final_bundle, "final bundle"),
        (paths.final_checkpoint, "final checkpoint"),
        (paths.final_report, "final report"),
        (paths.success_evidence, "tracked success evidence"),
    ):
        _assert_absent(path, label)
    return snapshot, marker


def _output_state() -> dict[str, str]:
    return {
        "candidate_checkpoint": "absent",
        "candidate_report": "absent",
        "final_bundle": "absent",
        "final_checkpoint": "absent",
        "final_report": "absent",
        "tracked_success_evidence": "absent",
    }


def build_failure_evidence(
    *,
    paths: FailureEvidencePaths,
    marker: Mapping[str, Any],
    marker_snapshot: MarkerSnapshot,
    recording_implementation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one exact aggregate-only failure record from verified state."""

    anchors = marker["anchors"]
    if not isinstance(anchors, Mapping):  # pragma: no cover - narrowed earlier
        raise ProbeTrainingFailureEvidenceError("attempt anchors are missing")
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "attempt_anchors": dict(anchors),
        "code_path_conclusions": {
            "candidate_indices_not_attempted": [1, 2, 3, 4, 5],
            "candidate_zero_c": 1.0,
            "candidate_zero_fit_call_entered": True,
            "candidate_zero_fit_completion_known": False,
            "candidate_zero_parameter_state_persisted": False,
            "candidate_zero_score_generation_completion_known": False,
            "official_test_rows_accessed": False,
            "project_metric_evaluation_started": False,
            "scaler_fit_transform_and_state_checks_completed": True,
            "v1_retry_allowed": False,
            "warning_cause_established": False,
            "warning_exact_operation_known": False,
            "winner_selected": False,
        },
        "durable_state": {
            "candidate_directory": {
                "inventory": ["attempt.v1.json"],
                "mode": "0700",
                "relative_path": CANDIDATE_DIRECTORY_RELATIVE_PATH,
            },
            "marker": {
                "file_sha256": marker_snapshot.file_sha256,
                "mode": "0600",
                "relative_path": MARKER_RELATIVE_PATH,
                "semantic_sha256": marker["semantic_sha256"],
                "size_bytes": marker_snapshot.size_bytes,
                "status": "fit_boundary_armed",
            },
            "output_state": _output_state(),
        },
        "failure_evidence_version": 1,
        "process_observation": dict(PROCESS_OBSERVATION),
        "recording_boundaries": {
            "automatic_retry_performed": False,
            "candidate_marker_modified": False,
            "final_refit_performed": False,
            "model_or_scaler_api_fit_called": False,
            "official_test_rows_accessed": False,
            "prediction_or_project_metric_called": False,
            "raw_or_per_row_values_persisted": False,
        },
        "recording_implementation": dict(recording_implementation),
        "scope": FAILURE_EVIDENCE_SCOPE,
        "status": "failed_attempt_recorded",
        "unpreregistered_diagnostic_observation": dict(
            UNPREREGISTERED_DIAGNOSTIC_OBSERVATION
        ),
    }
    value["semantic_sha256"] = _semantic_sha256(value)
    _validate_raw_free(value)
    return value


def _validate_evidence_envelope(value: Mapping[str, Any]) -> None:
    _validate_raw_free(value)
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_anchors",
            "code_path_conclusions",
            "durable_state",
            "failure_evidence_version",
            "process_observation",
            "recording_boundaries",
            "recording_implementation",
            "scope",
            "semantic_sha256",
            "status",
            "unpreregistered_diagnostic_observation",
        },
        "failure evidence",
    )
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("failure_evidence_version") != 1
        or value.get("scope") != FAILURE_EVIDENCE_SCOPE
        or value.get("status") != "failed_attempt_recorded"
        or value.get("semantic_sha256") != _semantic_sha256(value)
    ):
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence envelope differs"
        )


def _summary(path: Path, value: Mapping[str, Any]) -> FailureEvidenceSummary:
    durable = value.get("durable_state")
    marker = durable.get("marker") if isinstance(durable, Mapping) else None
    if not isinstance(marker, Mapping):
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence marker reference is missing"
        )
    return FailureEvidenceSummary(
        file_sha256=_sha256_file(path),
        semantic_sha256=_require_sha256(
            value.get("semantic_sha256"), "failure evidence semantic hash"
        ),
        size_bytes=path.stat().st_size,
        marker_file_sha256=_require_sha256(
            marker.get("file_sha256"), "attempt marker file hash"
        ),
    )


def _verify_failure_evidence(
    paths: FailureEvidencePaths,
    *,
    policy: FailureEvidencePolicy,
) -> FailureEvidenceSummary:
    snapshot, marker = _inspect_preserved_state(paths, policy=policy)
    implementation = capture_recorder_implementation(paths.project_root)
    if paths.failure_evidence.is_symlink() or not paths.failure_evidence.is_file():
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence is missing or not a regular file"
        )
    actual_snapshot, payload = _snapshot_regular_file(
        paths.failure_evidence, "failure evidence"
    )
    if actual_snapshot.mode != 0o600:
        raise ProbeTrainingFailureEvidenceError("failure evidence mode differs")
    actual = _load_strict_json_bytes(payload, "failure evidence")
    _validate_evidence_envelope(actual)
    expected = build_failure_evidence(
        paths=paths,
        marker=marker,
        marker_snapshot=snapshot,
        recording_implementation=implementation,
    )
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence differs from current preserved state"
        )
    if payload != _json_file_bytes(expected):
        raise ProbeTrainingFailureEvidenceError(
            "failure evidence formatting differs"
        )
    after, _ = _snapshot_regular_file(paths.marker, "attempt marker")
    if after != snapshot:
        raise ProbeTrainingFailureEvidenceError(
            "attempt marker changed during failure verification"
        )
    return _summary(paths.failure_evidence, actual)


def verify_failure_evidence(
    project_root: Path = PROJECT_ROOT,
) -> FailureEvidenceSummary:
    """Verify the fixed record without importing any numeric or probe module."""

    return _verify_failure_evidence(
        FailureEvidencePaths.fixed(project_root), policy=PRODUCTION_POLICY
    )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _evidence_orphans(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def _author_failure_evidence(
    paths: FailureEvidencePaths,
    *,
    policy: FailureEvidencePolicy,
    before_publish: Callable[[], None] | None = None,
) -> FailureEvidenceSummary:
    _assert_no_symlink_components(
        paths.project_root, paths.failure_evidence.parent, "manifest directory"
    )
    paths.failure_evidence.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(
        paths.project_root, paths.failure_evidence.parent, "manifest directory"
    )
    orphans = _evidence_orphans(paths.failure_evidence)
    if orphans:
        raise ProbeTrainingFailureEvidenceError(
            f"orphan failure evidence candidate requires inspection: {orphans[0]}"
        )
    if _path_lexists(paths.failure_evidence):
        return _verify_failure_evidence(paths, policy=policy)

    marker_before, marker = _inspect_preserved_state(paths, policy=policy)
    implementation = capture_recorder_implementation(paths.project_root)
    value = build_failure_evidence(
        paths=paths,
        marker=marker,
        marker_snapshot=marker_before,
        recording_implementation=implementation,
    )
    payload = _json_file_bytes(value)
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=paths.failure_evidence.parent,
            prefix=f".{paths.failure_evidence.name}.",
            suffix=".candidate",
            delete=False,
        ) as temporary:
            os.fchmod(temporary.fileno(), 0o600)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            candidate = Path(temporary.name)
        candidate_snapshot, candidate_payload = _snapshot_regular_file(
            candidate, "failure evidence candidate"
        )
        if candidate_snapshot.mode != 0o600 or candidate_payload != payload:
            raise ProbeTrainingFailureEvidenceError(
                "failure evidence candidate differs"
            )
        candidate_value = _load_strict_json_bytes(
            candidate_payload, "failure evidence candidate"
        )
        _validate_evidence_envelope(candidate_value)
        if canonical_json_bytes(candidate_value) != canonical_json_bytes(value):
            raise ProbeTrainingFailureEvidenceError(
                "failure evidence candidate semantic content differs"
            )
        if before_publish is not None:
            before_publish()
        marker_after, _ = _snapshot_regular_file(paths.marker, "attempt marker")
        if marker_after != marker_before:
            raise ProbeTrainingFailureEvidenceError(
                "attempt marker changed before failure evidence publication"
            )
        if capture_recorder_implementation(paths.project_root) != implementation:
            raise ProbeTrainingFailureEvidenceError(
                "recorder implementation changed before publication"
            )
        try:
            os.link(candidate, paths.failure_evidence, follow_symlinks=False)
        except FileExistsError:
            raise ProbeTrainingFailureEvidenceError(
                "failure evidence appeared during publication; refusing overwrite"
            ) from None
        _fsync_directory(paths.failure_evidence.parent)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
            _fsync_directory(paths.failure_evidence.parent)
    result = _verify_failure_evidence(paths, policy=policy)
    marker_final, _ = _snapshot_regular_file(paths.marker, "attempt marker")
    if marker_final != marker_before:
        raise ProbeTrainingFailureEvidenceError(
            "attempt marker changed during failure evidence authoring"
        )
    return result


def author_failure_evidence(
    project_root: Path = PROJECT_ROOT,
) -> FailureEvidenceSummary:
    """Atomically create the fixed failure record without overwriting bytes."""

    return _author_failure_evidence(
        FailureEvidencePaths.fixed(project_root), policy=PRODUCTION_POLICY
    )
