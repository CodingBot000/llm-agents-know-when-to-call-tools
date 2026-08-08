"""Preregister the one-shot Phase 1-H warning-localization diagnostic.

This module is intentionally structural and stdlib-only apart from existing
project provenance helpers.  Authoring or verifying the contract hashes and
parses already-materialized evidence; it never imports NumPy, SciPy, or
scikit-learn and never fits, predicts, or evaluates a probe.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

from agent_tool_reliability.evaluation.probe_training_contract import (
    EXPECTED_ID_PARTITIONS,
    EXPECTED_PROBE_PACKAGE_VERSIONS,
    ProbeTrainingContractError,
    capture_probe_environment,
    verify_probe_training_input,
)
from agent_tool_reliability.evaluation.probe_training_failure import (
    ProbeTrainingFailureEvidenceError,
    verify_failure_evidence,
)
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONTRACT_VERSION = 1
CONTRACT_SCOPE = (
    "phase1h-qwen3-single-hop900-warning-diagnostic-contract-v1"
)
ARTIFACT_NAMESPACE = (
    "project_independent_validation_v1_warning_diagnostic_v1"
)

CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_warning_diagnostic.v1.json"
)
PHASE1G_READINESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
)
ROOT_UV_LOCK_RELATIVE_PATH = "uv.lock"
PROBE_PROJECT_RELATIVE_PATH = "environments/probe/pyproject.toml"
PROBE_UV_LOCK_RELATIVE_PATH = "environments/probe/uv.lock"
PROBE_PYTHON_VERSION_RELATIVE_PATH = "environments/probe/.python-version"
V1_CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v1.json"
)
V1_FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_linear_probe_attempt1_failure.v1.json"
)
V1_MARKER_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".linear_probe_v1.candidate/attempt.v1.json"
)

DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".warning_diagnostic_v1.candidate"
)
DIAGNOSTIC_MARKER_RELATIVE_PATH = (
    f"{DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
)
DIAGNOSTIC_CANDIDATE_REPORT_RELATIVE_PATH = (
    f"{DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH}/diagnostic.v1.json"
)
DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/warning_diagnostic_v1"
)
DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH = (
    f"{DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH}/diagnostic.v1.json"
)
DIAGNOSTIC_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_warning_diagnostic.v1.json"
)

EXPECTED_IMPLEMENTATION_PATHS = (
    "scripts/prepare_probe_warning_diagnostic.py",
    "src/agent_tool_reliability/evaluation/"
    "probe_warning_diagnostic_contract.py",
)
PLANNED_NUMERIC_RUNNER_PATHS = (
    "scripts/run_probe_warning_diagnostic.py",
    "src/agent_tool_reliability/models/probe_warning_diagnostic.py",
)

DIAGNOSTIC_OPERATION_ORDER = (
    "scaler_fit_transform",
    "validation_scaler_transform",
    "scaler_output_validation",
    "scaler_state_validation",
    "classifier_fit",
    "train_decision",
    "train_decision_output_validation",
    "train_predict_proba",
    "train_probability_output_validation",
    "validation_decision",
    "validation_decision_output_validation",
    "validation_predict_proba",
    "validation_probability_output_validation",
    "candidate0_state_validation",
)

LOCAL_REPORT_SCOPE = "phase1h-qwen3-warning-diagnostic-result-v1"
TRACKED_EVIDENCE_SCOPE = "phase1h-qwen3-warning-diagnostic-evidence-v1"
LOCAL_REPORT_EXACT_FIELDS = (
    "artifact_namespace",
    "attempt_marker",
    "attempt_number",
    "boundaries",
    "contract",
    "diagnostic_version",
    "execution_anchors",
    "input_anchors_sha256",
    "outcome",
    "runtime_identity",
    "scope",
    "semantic_sha256",
    "status",
)
TRACKED_EVIDENCE_EXACT_FIELDS = (
    "artifact_namespace",
    "attempt_marker",
    "attempt_number",
    "boundaries",
    "contract",
    "evidence_version",
    "execution_anchors",
    "input_anchors_sha256",
    "outcome",
    "runtime_identity",
    "scope",
    "semantic_sha256",
    "status",
    "terminal_report",
)
WARNING_METADATA_EXACT_FIELDS = (
    "category",
    "message_exact",
    "message_sha256",
    "operation",
    "sanitized_trace",
    "source_line",
    "source_path_normalized",
)
RESULT_BOUNDARIES = {
    "candidate_indices_one_through_five_executed": False,
    "candidate_or_scaler_state_persisted": False,
    "checkpoint_persisted": False,
    "coefficient_or_intercept_persisted": False,
    "official_test_rows_accessed": False,
    "output_array_persisted_or_used_as_result": False,
    "post_warning_numeric_operation_continuation_performed": False,
    "production_v1_warning_cause_established": False,
    "project_metric_api_called": False,
    "selection_or_refit_performed": False,
    "timing_or_rss_persisted": False,
}

EXPECTED_V1_CONTRACT_SHA256 = (
    "406bdf056ad7f369116782d765146621c7f25d02fc32920feb435e00ff76d644"
)
EXPECTED_V1_FAILURE_EVIDENCE_SHA256 = (
    "ef92768aa29213f55b85bed55e5b1c29dfe484e3fb3439aef64bdafa91fa7074"
)
EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256 = (
    "65203ae7eb8f0116b4708e63495050b1d82de9222b1a011308b6c901fc3cb2fe"
)
EXPECTED_V1_MARKER_SHA256 = (
    "31c415b83363d3b2c3e8e1d2f63ec4be71dc1fc75cec80b3dbe7482a7963779a"
)
EXPECTED_V1_MARKER_SEMANTIC_SHA256 = (
    "ffedde22c616d00a0608545584a6b1e8c66cfca39ce973dd3d28e4e82101a424"
)
EXPECTED_V1_EXECUTION_FILES_SHA256 = (
    "c532b901691d6322eb87418892a5df91d6e2a0115356f834c5a9c557937af113"
)
EXPECTED_V1_EXECUTION_FILES = {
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

EXPECTED_FILE_REFERENCES = {
    "compact_feature_report": {
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/"
            "features.v1.json"
        ),
        "file_sha256": (
            "e15a7cc504fecf185113618cf89fffb30c6c5045f26fce792f3011e244d852c2"
        ),
        "size_bytes": 436_521,
    },
    "compact_feature_tensors": {
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/"
            "features.v1.safetensors"
        ),
        "file_sha256": (
            "e8ee4719d460d4b8f6c62dc71dbc3cb5eff76f04998892148ef24b33c2d19407"
        ),
        "size_bytes": 213_826_144,
    },
    "compact_labels": {
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json"
        ),
        "file_sha256": (
            "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1"
        ),
        "size_bytes": 304_444,
    },
    "readiness_report": {
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/readiness.v1.json"
        ),
        "file_sha256": (
            "423c73c8f7af509617ff4fd375edf8d5a6debf75d1eef2653a85453743930798"
        ),
        "semantic_sha256": (
            "c914bd84bd8d549cccd8b78b2bd9b0d0b0861c0291a27a3d4975b8d39e628648"
        ),
        "size_bytes": 11_743,
    },
    "readiness_evidence": {
        "relative_path": PHASE1G_READINESS_EVIDENCE_RELATIVE_PATH,
        "file_sha256": (
            "6087f83038a0dfeccd05f21d6c94bb76dc0ff65327ce2b8ca045311b35c74e47"
        ),
        "semantic_sha256": (
            "426b90d9938b0dda30032314f84712191fc315c04024e9c27df7077f45021b36"
        ),
        "size_bytes": 4_487,
    },
}

EXPECTED_ROOT_UV_LOCK_REFERENCE = {
    "relative_path": ROOT_UV_LOCK_RELATIVE_PATH,
    "file_sha256": (
        "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18"
    ),
    "size_bytes": 59_475,
}
EXPECTED_PROBE_ENVIRONMENT_REFERENCES = {
    "project": {
        "relative_path": PROBE_PROJECT_RELATIVE_PATH,
        "file_sha256": (
            "15a5d97522843ae2cebc8539128bce24638afc75d43077463c28c04cf6c76218"
        ),
        "size_bytes": 531,
    },
    "uv_lock": {
        "relative_path": PROBE_UV_LOCK_RELATIVE_PATH,
        "file_sha256": (
            "14d6bbbc7befe4de378542eb487c078e39740ca9bc8770ee2bcdb5aed4314aee"
        ),
        "size_bytes": 7_617,
    },
    "python_version": {
        "relative_path": PROBE_PYTHON_VERSION_RELATIVE_PATH,
        "file_sha256": (
            "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
        ),
        "size_bytes": 8,
    },
}

EXPECTED_V1_FAILURE_EVIDENCE_SIZE_BYTES = 6_229
EXPECTED_V1_MARKER_SIZE_BYTES = 3_874
EXPECTED_V1_CONTRACT_SIZE_BYTES = 14_049

_SHA256 = re.compile(r"[0-9a-f]{64}")
_QUALIFIED_WARNING_CATEGORY = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*\.)+[A-Za-z_][A-Za-z0-9_]*"
)
_ANGLE_SOURCE = re.compile(r"<[A-Za-z0-9_.:-]+>")
_FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "argv",
    "checkpoint",
    "checkpoints",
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
    "label_values",
    "logit",
    "logits",
    "messages",
    "metric",
    "metrics",
    "n_iter",
    "parameters",
    "prediction",
    "predictions",
    "probabilities",
    "probability",
    "prompt",
    "prompts",
    "raw_rows",
    "records",
    "row_ids",
    "scaler_mean",
    "scaler_scale",
    "scaler_var",
    "selected_candidate",
    "stderr",
    "stdout",
    "task_id",
    "task_ids",
    "token_ids",
    "winner",
}


class ProbeWarningDiagnosticContractError(RuntimeError):
    """The one-shot warning diagnostic contract is unsafe or stale."""


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProbeWarningDiagnosticContractError(f"{label} must be an object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise ProbeWarningDiagnosticContractError(f"{label} schema differs")


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeWarningDiagnosticContractError(
            f"{label} must be a lowercase SHA-256"
        )
    return value


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root_absolute = root.expanduser().absolute()
    path_absolute = path.expanduser().absolute()
    try:
        relative = path_absolute.relative_to(root_absolute)
    except ValueError:
        raise ProbeWarningDiagnosticContractError(
            f"{label} must remain below the project root"
        ) from None
    current = root_absolute
    if current.is_symlink():
        raise ProbeWarningDiagnosticContractError(
            f"{label} project root is a symlink"
        )
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeWarningDiagnosticContractError(
                f"{label} contains a symlink component: {current}"
            )
    try:
        path_absolute.resolve().relative_to(root_absolute.resolve())
    except ValueError:
        raise ProbeWarningDiagnosticContractError(
            f"{label} resolves outside the project root"
        ) from None


def _assert_no_symlink_in_absolute_path(
    path: Path, *, include_leaf: bool, label: str
) -> None:
    """Reject symlinks in every existing absolute path component."""

    absolute = path.expanduser().absolute()
    parts = absolute.parts
    if not parts or not absolute.is_absolute():
        raise ProbeWarningDiagnosticContractError(f"{label} must be absolute")
    current = Path(parts[0])
    limit = len(parts) if include_leaf else len(parts) - 1
    for part in parts[1:limit]:
        current = current / part
        if current.is_symlink():
            raise ProbeWarningDiagnosticContractError(
                f"{label} contains a symlink component: {current}"
            )


def _read_regular_file_no_follow(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ProbeWarningDiagnosticContractError(
            f"{label} is missing, unreadable, or a symlink"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ProbeWarningDiagnosticContractError(
                f"{label} is not a regular file"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def require_fixed_project_path(
    path: Path,
    *,
    project_root: Path,
    expected_relative_path: str,
    label: str,
) -> Path:
    """Require one exact project-relative path with no symlink traversal."""

    expected = project_root / expected_relative_path
    _assert_no_symlink_components(project_root, expected, label)
    _assert_no_symlink_components(project_root, path, label)
    if path.expanduser().absolute() != expected.expanduser().absolute():
        raise ProbeWarningDiagnosticContractError(
            f"{label} must be the fixed path {expected.expanduser().absolute()}"
        )
    return expected


def _verify_reference(
    *, project_root: Path, name: str, expected: Mapping[str, Any]
) -> dict[str, Any]:
    relative_path = expected["relative_path"]
    path = require_fixed_project_path(
        project_root / relative_path,
        project_root=project_root,
        expected_relative_path=relative_path,
        label=name,
    )
    if not path.is_file() or path.is_symlink():
        raise ProbeWarningDiagnosticContractError(f"{name} is missing")
    if path.stat().st_size != expected["size_bytes"]:
        raise ProbeWarningDiagnosticContractError(f"{name} size differs")
    if sha256_file(path) != expected["file_sha256"]:
        raise ProbeWarningDiagnosticContractError(f"{name} hash differs")
    return dict(expected)


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _load_mapping(path: Path, label: str) -> Mapping[str, Any]:
    try:
        return _require_mapping(load_strict_json(path), label)
    except ModelSourceIntegrityError as error:
        raise ProbeWarningDiagnosticContractError(str(error)) from error


def _expected_probe_environment() -> dict[str, Any]:
    versions = dict(EXPECTED_PROBE_PACKAGE_VERSIONS)
    return {
        "direct_dependencies": [
            f"{name}=={version}" for name, version in sorted(versions.items())
        ],
        "direct_package_versions": dict(sorted(versions.items())),
        "execution": {
            "command_prefix": (
                "uv run --project environments/probe --locked --offline "
                "--no-build --python 3.11.15"
            ),
            "no_build": True,
            "package_project": False,
            "platform_machine": "arm64",
            "python": "3.11.15",
            "sys_platform": "darwin",
            "uv": "0.11.19",
        },
        "project": dict(EXPECTED_PROBE_ENVIRONMENT_REFERENCES["project"]),
        "python_version": dict(
            EXPECTED_PROBE_ENVIRONMENT_REFERENCES["python_version"]
        ),
        "requires_python": "==3.11.15",
        "uv_lock": dict(EXPECTED_PROBE_ENVIRONMENT_REFERENCES["uv_lock"]),
    }


def _expected_v1_failure_anchor() -> dict[str, Any]:
    return {
        "failure_evidence": {
            "file_sha256": EXPECTED_V1_FAILURE_EVIDENCE_SHA256,
            "relative_path": V1_FAILURE_EVIDENCE_RELATIVE_PATH,
            "semantic_sha256": EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256,
            "size_bytes": EXPECTED_V1_FAILURE_EVIDENCE_SIZE_BYTES,
        },
        "marker": {
            "automatic_retry_after_marker": False,
            "candidate_directory_inventory": ["attempt.v1.json"],
            "file_sha256": EXPECTED_V1_MARKER_SHA256,
            "relative_path": V1_MARKER_RELATIVE_PATH,
            "semantic_sha256": EXPECTED_V1_MARKER_SEMANTIC_SHA256,
            "size_bytes": EXPECTED_V1_MARKER_SIZE_BYTES,
            "status": "fit_boundary_armed",
        },
        "normalized_failure": {
            "candidate_zero_c": 1.0,
            "candidate_zero_fit_call_entered": True,
            "candidate_zero_fit_completion_known": False,
            "candidate_zero_score_generation_completion_known": False,
            "candidate_zero_state_persisted": False,
            "candidate_indices_not_attempted": [1, 2, 3, 4, 5],
            "exact_warning_message_preserved": False,
            "exact_warning_operation_known": False,
            "normalized_error": "candidate 0 emitted fatal RuntimeWarning",
            "official_test_rows_accessed": False,
            "project_metric_evaluation_started": False,
            "validation_metric_observed": False,
            "warning_cause_established": False,
            "winner_selected": False,
        },
        "output_state": {
            "candidate_checkpoint": "absent",
            "candidate_report": "absent",
            "final_bundle": "absent",
            "final_checkpoint": "absent",
            "final_report": "absent",
            "tracked_success_evidence": "absent",
        },
        "v1_retry_allowed": False,
    }


def _expected_input_anchors() -> dict[str, Any]:
    return {
        "phase1g": {
            "five_input_files": {
                key: dict(value) for key, value in EXPECTED_FILE_REFERENCES.items()
            },
            "id_partitions": json.loads(
                canonical_json_bytes(EXPECTED_ID_PARTITIONS).decode("utf-8")
            ),
        },
        "probe_v1": {
            "contract": {
                "file_sha256": EXPECTED_V1_CONTRACT_SHA256,
                "relative_path": V1_CONTRACT_RELATIVE_PATH,
                "size_bytes": EXPECTED_V1_CONTRACT_SIZE_BYTES,
            },
            "execution": {
                "files": dict(EXPECTED_V1_EXECUTION_FILES),
                "files_sha256": EXPECTED_V1_EXECUTION_FILES_SHA256,
            },
            "failed_attempt": _expected_v1_failure_anchor(),
        },
        "toolchain": {
            "materialization_root_environment": {
                "role": "verify-phase1g-inputs-only",
                "uv_lock": dict(EXPECTED_ROOT_UV_LOCK_REFERENCE),
            },
            "probe_environment": _expected_probe_environment(),
            "root_and_probe_locks_have_distinct_roles": True,
        },
    }


def verify_warning_diagnostic_inputs(*, project_root: Path) -> dict[str, Any]:
    """Verify every frozen predecessor without invoking numeric APIs."""

    if not project_root.is_absolute():
        raise ProbeWarningDiagnosticContractError(
            "project root must be an absolute fixed path"
        )

    for name, reference in EXPECTED_FILE_REFERENCES.items():
        _verify_reference(project_root=project_root, name=name, expected=reference)
    _verify_reference(
        project_root=project_root,
        name="root uv.lock",
        expected=EXPECTED_ROOT_UV_LOCK_REFERENCE,
    )
    for name, reference in EXPECTED_PROBE_ENVIRONMENT_REFERENCES.items():
        _verify_reference(
            project_root=project_root,
            name=f"probe environment {name}",
            expected=reference,
        )
    _verify_reference(
        project_root=project_root,
        name="v1 training contract",
        expected={
            "relative_path": V1_CONTRACT_RELATIVE_PATH,
            "file_sha256": EXPECTED_V1_CONTRACT_SHA256,
            "size_bytes": EXPECTED_V1_CONTRACT_SIZE_BYTES,
        },
    )
    _verify_reference(
        project_root=project_root,
        name="v1 failure evidence",
        expected={
            "relative_path": V1_FAILURE_EVIDENCE_RELATIVE_PATH,
            "file_sha256": EXPECTED_V1_FAILURE_EVIDENCE_SHA256,
            "size_bytes": EXPECTED_V1_FAILURE_EVIDENCE_SIZE_BYTES,
        },
    )
    _verify_reference(
        project_root=project_root,
        name="v1 durable marker",
        expected={
            "relative_path": V1_MARKER_RELATIVE_PATH,
            "file_sha256": EXPECTED_V1_MARKER_SHA256,
            "size_bytes": EXPECTED_V1_MARKER_SIZE_BYTES,
        },
    )
    for relative_path, digest in EXPECTED_V1_EXECUTION_FILES.items():
        path = project_root / relative_path
        if not path.is_file() or path.is_symlink() or sha256_file(path) != digest:
            raise ProbeWarningDiagnosticContractError(
                f"v1 execution source changed: {relative_path}"
            )

    try:
        phase1g = verify_probe_training_input(
            project_root=project_root,
            readiness_evidence_path=(
                project_root / PHASE1G_READINESS_EVIDENCE_RELATIVE_PATH
            ),
            root_uv_lock_path=project_root / ROOT_UV_LOCK_RELATIVE_PATH,
        )
        environment = capture_probe_environment(
            project_path=project_root / PROBE_PROJECT_RELATIVE_PATH,
            uv_lock_path=project_root / PROBE_UV_LOCK_RELATIVE_PATH,
            python_version_path=(
                project_root / PROBE_PYTHON_VERSION_RELATIVE_PATH
            ),
        )
    except ProbeTrainingContractError as error:
        raise ProbeWarningDiagnosticContractError(str(error)) from error
    if canonical_json_bytes(phase1g["id_partitions"]) != canonical_json_bytes(
        EXPECTED_ID_PARTITIONS
    ):
        raise ProbeWarningDiagnosticContractError(
            "Phase 1-G ID partitions changed"
        )
    if canonical_json_bytes(environment) != canonical_json_bytes(
        _expected_probe_environment()
    ):
        raise ProbeWarningDiagnosticContractError(
            "probe environment derivation changed"
        )

    try:
        failure_summary = verify_failure_evidence(project_root)
    except ProbeTrainingFailureEvidenceError as error:
        raise ProbeWarningDiagnosticContractError(str(error)) from error
    if (
        failure_summary.file_sha256 != EXPECTED_V1_FAILURE_EVIDENCE_SHA256
        or failure_summary.semantic_sha256
        != EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256
        or failure_summary.marker_file_sha256 != EXPECTED_V1_MARKER_SHA256
    ):
        raise ProbeWarningDiagnosticContractError(
            "preserved v1 failure evidence changed"
        )
    failure = _load_mapping(
        project_root / V1_FAILURE_EVIDENCE_RELATIVE_PATH,
        "v1 failure evidence",
    )
    if (
        failure.get("semantic_sha256")
        != EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256
        or _semantic_sha256(failure)
        != EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256
        or failure.get("unpreregistered_diagnostic_observation")
        != _conditioning_observation()
    ):
        raise ProbeWarningDiagnosticContractError(
            "v1 failure evidence semantics changed"
        )
    return _expected_input_anchors()


def capture_warning_diagnostic_contract_implementation(
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    """Hash the two stdlib-only contract-authoring files."""

    if tuple(sorted(paths)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeWarningDiagnosticContractError(
            "warning-diagnostic contract implementation inventory differs"
        )
    files: dict[str, str] = {}
    for relative_path in EXPECTED_IMPLEMENTATION_PATHS:
        path = paths[relative_path]
        if not isinstance(path, Path):
            raise ProbeWarningDiagnosticContractError(
                f"contract implementation path is invalid: {relative_path}"
            )
        fixed = require_fixed_project_path(
            path,
            project_root=PROJECT_ROOT,
            expected_relative_path=relative_path,
            label=f"contract implementation {relative_path}",
        )
        if not fixed.is_file() or fixed.is_symlink():
            raise ProbeWarningDiagnosticContractError(
                f"contract implementation is missing: {relative_path}"
            )
        files[relative_path] = sha256_file(fixed)
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def assert_warning_diagnostic_contract_implementation_unchanged(
    paths: Mapping[str, Path], expected: Mapping[str, Any]
) -> None:
    if canonical_json_bytes(
        capture_warning_diagnostic_contract_implementation(paths)
    ) != canonical_json_bytes(expected):
        raise ProbeWarningDiagnosticContractError(
            "contract implementation changed during derivation"
        )


def _conditioning_observation() -> dict[str, Any]:
    return {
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
            "positive_variance_minimum": 0.00004787521862767659,
            "scale_maximum": 178.4788340306658,
            "scale_minimum": 0.0069191920502090845,
            "standardized_maximum_absolute_value": 10.237038148565311,
            "standardized_row_l2_maximum": 461.34089688891845,
            "standardized_row_l2_median": 216.84346579406315,
            "zero_variance_feature_count": 2048,
        },
        "warning_cause_established": False,
    }


def _prior_observations() -> dict[str, Any]:
    return {
        "external_runtime_hypothesis_context": {
            "already_observed_before_contract": True,
            "diagnostic_design_informed": True,
            "production_warning_cause_established": False,
            "status": "source-backed-hypothesis-not-production-cause-proof",
            "sources": [
                "https://github.com/numpy/numpy/issues/28687",
                "https://numpy.org/doc/stable/release/2.3.1-notes.html",
                "https://github.com/scikit-learn/scikit-learn/issues/31395",
            ],
            "summary": (
                "M4-Accelerate matrix operations can emit false floating-point "
                "RuntimeWarnings in nearby NumPy/scikit-learn environments"
            ),
        },
        "precontract_synthetic_runtime_reproduction": {
            "diagnostic_design_informed": True,
            "execution_count": 1,
            "operation": "numpy.matmul-identity15-by-identity15",
            "performed_before_contract": True,
            "preregistered": False,
            "production_access": {
                "fit_calls": 0,
                "input_file_accesses": 0,
                "marker_accesses": 0,
                "prediction_calls": 0,
                "project_metric_calls": 0,
            },
            "production_warning_cause_established": False,
            "result": {
                "dtype": "float64",
                "exact_identity": True,
                "finite": True,
                "maximum_absolute_error": 0.0,
                "shape": [15, 15],
            },
            "runtime": {
                "blas_lapack": "Apple Accelerate",
                "environment": "locked-probe-environment",
                "machine_model": "Apple M4 Max",
                "numpy": "2.2.6",
                "platform_machine": "arm64",
                "sys_platform": "darwin",
            },
            "source_location": {"line": 8, "path": "<string>"},
            "source_kind": "precontract_synthetic_runtime_reproduction",
            "warnings_in_emission_order": [
                {
                    "category": "RuntimeWarning",
                    "message": "divide by zero encountered in matmul",
                },
                {
                    "category": "RuntimeWarning",
                    "message": "overflow encountered in matmul",
                },
                {
                    "category": "RuntimeWarning",
                    "message": "invalid value encountered in matmul",
                },
            ],
        },
        "production_v1_failure": {
            "candidate_zero_boundary_entered": True,
            "diagnostic_design_informed": True,
            "exact_warning_message_preserved": False,
            "exact_warning_operation_known": False,
            "normalized_error": "candidate 0 emitted fatal RuntimeWarning",
            "performed_before_contract": True,
            "production_warning_cause_established": False,
            "validation_metric_observed": False,
        },
        "unpreregistered_train_conditioning_summary": _conditioning_observation(),
    }


def _diagnostic_execution_policy() -> dict[str, Any]:
    return {
        "attempt": {
            "attempt_limit": 1,
            "automatic_retry_allowed": False,
            "diagnostic_namespace_is_separate_from_probe_v1": True,
            "probe_v1_marker_delete_modify_move_allowed": False,
            "probe_v1_retry": False,
            "relationship_to_probe_v1": (
                "failure-informed-warning-localization-not-baseline-retry"
            ),
        },
        "candidate_zero": {
            "c": 1.0,
            "class": "sklearn.linear_model.LogisticRegression",
            "constructor": {
                "class_weight": None,
                "dual": False,
                "fit_intercept": True,
                "l1_ratio": 0.0,
                "max_iter": 5000,
                "solver": "lbfgs",
                "tol": 0.000001,
                "warm_start": False,
            },
            "fresh_instance": True,
            "omitted_constructor_arguments": [
                "intercept_scaling",
                "multi_class",
                "n_jobs",
                "penalty",
                "random_state",
            ],
            "random_state": None,
            "resampling_or_class_reweighting": False,
        },
        "data": {
            "development_smoke_rows_used": 0,
            "null_rows_used": 0,
            "official_test_rows_used": 0,
            "train_binary_rows": 602,
            "train_class_counts": {"label_one": 387, "label_zero": 215},
            "validation_binary_rows": 167,
            "validation_class_counts": {"label_one": 94, "label_zero": 73},
            "validation_labels_passed_to_numeric_or_evaluation_api": False,
        },
        "operation_protocol": {
            "allowed_operation_enum": list(DIAGNOSTIC_OPERATION_ORDER),
            "execution_order": list(DIAGNOSTIC_OPERATION_ORDER),
            "each_operation_called_at_most_once": True,
            "fixed_operation_set_before_execution": True,
            "operation_details": {
                "candidate0_state_validation": [
                    "np.asarray-classes",
                    "np.asarray-coef-float64",
                    "np.asarray-intercept-float64",
                    "np.asarray-n-iter",
                    "classes-int64-shape-two-exact-zero-one",
                    "coef-intercept-shape-and-finite",
                    "n-iter-shape-one-and-strictly-between-zero-and-max-iter",
                ],
                "classifier_fit": [
                    "classifier.fit-train-scaled-train-labels"
                ],
                "scaler_fit_transform": [
                    "scaler.fit_transform-train-flat"
                ],
                "scaler_output_validation": [
                    "np.asarray-train-scaled",
                    "np.asarray-validation-scaled",
                    "dtype-float64",
                    "shape-equals-corresponding-flat-input",
                    "all-values-finite",
                ],
                "scaler_state_validation": [
                    "np.asarray-mean-float64",
                    "np.asarray-var-float64",
                    "np.asarray-scale-float64",
                    "state-shape-and-finite",
                    "variance-nonnegative-and-scale-strictly-positive",
                    "np.asarray-n-samples-seen-scalar-equals-602",
                    "n-features-in-equals-59392",
                ],
                "train_decision": [
                    "classifier.decision_function-train-scaled"
                ],
                "train_decision_output_validation": [
                    "np.asarray-decision-output-float64"
                ],
                "train_predict_proba": [
                    "classifier.predict_proba-train-scaled"
                ],
                "train_probability_output_validation": [
                    "np.asarray-probability-output-float64",
                    "decision-shape-row-count",
                    "probability-shape-row-count-by-two",
                    "decision-and-probability-all-finite",
                    "probability-bounds-inclusive-zero-one",
                    "exact-row-sum-via-np.array-equal-to-float64-ones",
                    "class-one-column-slice-then-discard",
                ],
                "validation_decision": [
                    "classifier.decision_function-validation-scaled"
                ],
                "validation_decision_output_validation": [
                    "np.asarray-decision-output-float64"
                ],
                "validation_predict_proba": [
                    "classifier.predict_proba-validation-scaled"
                ],
                "validation_probability_output_validation": [
                    "np.asarray-probability-output-float64",
                    "decision-shape-row-count",
                    "probability-shape-row-count-by-two",
                    "decision-and-probability-all-finite",
                    "probability-bounds-inclusive-zero-one",
                    "exact-row-sum-via-np.array-equal-to-float64-ones",
                    "class-one-column-slice-then-discard",
                ],
                "validation_scaler_transform": [
                    "scaler.transform-validation-flat"
                ],
            },
            "operation_enum_set_immediately_before_call": True,
            "diagnostic_warning_capture_scope": {
                operation: True for operation in DIAGNOSTIC_OPERATION_ORDER
            },
            "output_and_state_validation_is_metric_free": True,
            "output_shape_or_finiteness_inspection": (
                "required-only-in-fixed-validation-operations"
            ),
            "returned_arrays": (
                "memory-only-retain-only-until-required-use-or-immediately-"
                "following-validation-then-discard"
            ),
            "v1_fatal_warning_scope": {
                "candidate0_state_validation": False,
                "classifier_fit": True,
                "scaler_fit_transform": True,
                "scaler_output_validation": False,
                "scaler_state_validation": False,
                "train_decision": True,
                "train_decision_output_validation": True,
                "train_predict_proba": True,
                "train_probability_output_validation": True,
                "validation_decision": True,
                "validation_decision_output_validation": True,
                "validation_predict_proba": True,
                "validation_probability_output_validation": True,
                "validation_scaler_transform": True,
            },
            "warning_capture_scope": "one-operation-at-a-time",
        },
        "preprocessing": {
            "class": "sklearn.preprocessing.StandardScaler",
            "copy": True,
            "fit_count": 1,
            "fit_scope": "binary-valid-train-only-602",
            "mean_or_scale_fit_on_validation": False,
            "output_dtype": "float64",
            "second_scaler_or_double_transform": False,
            "with_mean": True,
            "with_std": True,
            "working_dtype_before_fit": "float64",
            "zero_variance_scale_behavior": "sklearn-standardscaler-scale-one",
        },
        "representation": {
            "flat_offset_formula": "layer-index-times-2048-plus-hidden-index",
            "flatten_order": "layer-major-row-major-c-order",
            "input_shape_per_row": [29, 2048],
            "operation": "reshape-without-layer-selection-averaging-or-pooling",
            "output_dimension": 59392,
            "stored_input_dtype": "float32",
            "working_dtype": "float64",
        },
        "runtime": {
            "environment_variables_required": {
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "17",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
            "offline": True,
            "package_versions": dict(EXPECTED_PROBE_PACKAGE_VERSIONS),
            "platform_machine": "arm64",
            "python": "3.11.15",
            "sys_platform": "darwin",
            "uv": "0.11.19",
        },
        "warning_trigger": {
            "all_warning_subclasses_are_errors": True,
            "capture_only_first_warning": True,
            "continue_current_or_later_numeric_operation_after_warning": False,
            "first_warning_is_terminal": True,
            "no_warning_outcome": "warning-not-reproduced",
            "no_warning_outcome_is_terminal_no_retry": True,
            "outside_v1_fatal_scope_warning_establishes_v1_cause": False,
            "raw_free_terminal_materialization_after_warning_required": True,
            "recorded_warning_fields": [
                "category",
                "message_exact",
                "message_sha256",
                "source_path_normalized",
                "source_line",
                "operation",
                "sanitized_trace",
            ],
            "warning_enforcement": "warnings-as-errors-not-record-and-continue",
            "warning_outcome": "warning-captured",
        },
    }


def _persistence_policy() -> dict[str, Any]:
    return {
        "fixed_paths": {
            "candidate_directory": DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH,
            "candidate_report": DIAGNOSTIC_CANDIDATE_REPORT_RELATIVE_PATH,
            "final_directory": DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH,
            "final_report": DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
            "marker": DIAGNOSTIC_MARKER_RELATIVE_PATH,
            "tracked_evidence": DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
        },
        "marker_contract": {
            "automatic_retry_after_marker": False,
            "durable_write_before_first_numeric_operation": True,
            "exact_fields": [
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
            ],
            "fsync_file_and_parent_directory": True,
            "marker_version": 1,
            "status": "diagnostic_boundary_armed",
        },
        "marker_lifecycle": {
            "candidate_directory_presence_is_no_retry_signal": True,
            "candidate_inventory_after_marker_write": ["attempt.v1.json"],
            "candidate_inventory_before_marker_unlink": [
                "attempt.v1.json",
                "diagnostic.v1.json",
            ],
            "candidate_inventory_before_rename": ["diagnostic.v1.json"],
            "final_directory_inventory": ["diagnostic.v1.json"],
            "final_marker_file_present": False,
            "marker_reference_in_report_and_evidence": (
                "historical-creation-path-file-hash-semantic-hash-and-status"
            ),
            "marker_unlink_allowed_before_complete_report_durable_and_verified": False,
            "marker_unlink_order": (
                "after-candidate-report-file-fsync-and-strict-verify-"
                "before-single-directory-rename"
            ),
            "post_unlink_candidate_directory_fsync_required": True,
            "single_candidate_to_final_directory_rename_required": True,
            "target_parent_fsync_after_rename_required": True,
        },
        "numeric_runner_binding": {
            "exact_planned_file_inventory": list(PLANNED_NUMERIC_RUNNER_PATHS),
            "hash_every_file_before_marker_and_after_numeric_path": True,
            "implementation_added_only_after_this_contract_is_frozen": True,
            "implementation_hashes_bound_in_marker_report_and_evidence": True,
            "source_change_after_marker": "fatal-no-retry",
        },
        "state_machine": {
            "absent": "write-and-fsync-marker-before-scaler",
            "candidate_report_complete_marker_present": (
                "verify-report-unlink-marker-fsync-candidate-then-rename-only"
            ),
            "candidate_report_complete_marker_absent": (
                "verify-report-and-rename-only-without-numeric-reexecution"
            ),
            "final_report_and_evidence_complete": "verify-and-no-op",
            "final_report_without_evidence": (
                "author-evidence-only-without-numeric-reexecution"
            ),
            "marker_or_partial_without_complete_report": (
                "blocked-forever-no-retry-requires-new-followup-protocol"
            ),
            "orphan_or_unexpected_inventory": "fatal-no-retry",
            "terminal_outcomes": ["warning-captured", "warning-not-reproduced"],
            "tracked_evidence_write_order": "last-after-final-report",
        },
        "storage": {
            "checkpoint_file_allowed": False,
            "coefficient_or_estimator_state_persisted": False,
            "detailed_local_result_git_tracked": False,
            "intermediate_array_persisted": False,
            "raw_source_or_model_text_persisted": False,
            "terminal_report_atomic": True,
            "tracked_evidence_raw_free": True,
        },
    }


def _result_contract() -> dict[str, Any]:
    return {
        "allowed_outcomes": ["warning-captured", "warning-not-reproduced"],
        "local_report": {
            "exact_top_level_fields": list(LOCAL_REPORT_EXACT_FIELDS),
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_number": 1,
                "diagnostic_version": 1,
                "scope": LOCAL_REPORT_SCOPE,
                "status": "complete",
            },
            "warning_captured_outcome": {
                "exact_fields": ["kind", "warning"],
                "kind": "warning-captured",
                "warning_required": True,
            },
            "warning_not_reproduced_outcome": {
                "exact_fields": ["kind"],
                "kind": "warning-not-reproduced",
                "warning_forbidden": True,
            },
        },
        "forbidden_field_names_recursive": sorted(_FORBIDDEN_KEYS),
        "nested_exact_schemas": {
            "attempt_marker_fields": [
                "file_sha256",
                "relative_path",
                "semantic_sha256",
                "status",
            ],
            "boundaries": dict(RESULT_BOUNDARIES),
            "contract_fields": ["file_sha256", "relative_path"],
            "execution_anchors_fields": ["files", "files_sha256"],
            "execution_file_inventory": list(PLANNED_NUMERIC_RUNNER_PATHS),
            "reference_fields": [
                "file_sha256",
                "relative_path",
                "semantic_sha256",
                "size_bytes",
            ],
            "runtime_identity_fields": [
                "blas_lapack",
                "environment_variables",
                "machine_model",
                "packages",
                "platform_machine",
                "python",
                "sys_platform",
                "threadpools",
            ],
            "threadpool_entry_fields": [
                "architecture",
                "internal_api",
                "num_threads",
                "prefix",
                "user_api",
                "version",
            ],
        },
        "runtime_identity": {
            "elapsed_or_resource_timing_allowed": False,
            "environment_variable_values_required": True,
            "library_absolute_paths_allowed": False,
            "package_versions_required": True,
            "platform_identity_required": True,
            "threadpool_fields_allowed": [
                "architecture",
                "internal_api",
                "num_threads",
                "prefix",
                "user_api",
                "version",
            ],
        },
        "sanitized_trace": {
            "absolute_paths_allowed": False,
            "frame_exact_fields": ["function", "line", "path_normalized"],
            "locals_allowed": False,
            "maximum_frames": 16,
            "source_lines_allowed": False,
        },
        "source_location": {
            "absolute_paths_allowed": False,
            "allowed_path_forms": [
                "project-relative",
                "numpy-package-relative",
                "scipy-package-relative",
                "sklearn-package-relative",
                "python-stdlib-relative",
                "angle-bracket-runtime-source",
            ],
            "line_is_positive_integer": True,
        },
        "tracked_evidence": {
            "exact_top_level_fields": list(TRACKED_EVIDENCE_EXACT_FIELDS),
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_number": 1,
                "evidence_version": 1,
                "scope": TRACKED_EVIDENCE_SCOPE,
                "status": "recorded",
            },
            "outcome_schema_identical_to_local_report": True,
            "terminal_report_reference_required": True,
            "warning_metadata_duplicated_only_for_warning_captured": True,
            "written_only_after_final_report": True,
        },
        "warning_metadata": {
            "category_is_module_qualified_class_name": True,
            "exact_fields": list(WARNING_METADATA_EXACT_FIELDS),
            "message_control_characters_or_newlines_allowed": False,
            "message_maximum_utf8_bytes": 2048,
            "message_persisted_verbatim": True,
            "message_sha256_required": True,
            "operation_must_be_fixed_enum": True,
        },
    }


def _fixed_contract_sections() -> dict[str, Any]:
    return {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "feature_tensor_values_loaded": False,
            "model_or_scaler_api_fit_called": False,
            "network_access_allowed": False,
            "official_test_rows_accessed": False,
            "prediction_api_called": False,
            "project_metric_api_called": False,
            "subprocess_execution_allowed": False,
        },
        "diagnostic_execution": _diagnostic_execution_policy(),
        "official_test_boundary": {
            "access_allowed": False,
            "download_or_row_bytes_allowed": False,
            "status": "sealed",
        },
        "persistence": _persistence_policy(),
        "preregistration_boundary": {
            "conditioning_summary_already_observed": True,
            "diagnostic_is_failure_and_conditioning_informed": True,
            "production_diagnostic_warning_metadata_already_observed": False,
            "performance_blind_not_runtime_blind": True,
            "policy_change_after_diagnostic_requires_new_version": True,
            "post_fit_policy_change_cannot_overwrite_probe_v1_or_this_contract": True,
            "production_v1_runtime_failure_already_observed": True,
            "result_matching_or_paper_number_tuning_allowed": False,
            "synthetic_runtime_reproduction_already_observed": True,
            "train_or_validation_performance_already_observed": False,
        },
        "prohibitions": {
            "candidate_indices_one_through_five_allowed": False,
            "candidate_parameter_or_scaler_state_access_for_result_use": False,
            "candidate_selection_allowed": False,
            "checkpoint_persistence_allowed": False,
            "coefficient_or_intercept_access_for_result_use": False,
            "final_refit_allowed": False,
            "output_array_inspection_outside_fixed_validation_operations_allowed": False,
            "output_array_persistence_or_result_use_allowed": False,
            "post_warning_numeric_operation_continuation_allowed": False,
            "project_metric_evaluation_allowed": False,
            "threshold_or_hyperparameter_search_allowed": False,
            "timing_or_rss_persistence_allowed": False,
            "validation_metric_evaluation_allowed": False,
            "warning_suppression_allowed": False,
        },
        "result_contract": _result_contract(),
    }


def _validate_implementation(value: Any) -> None:
    implementation = _require_mapping(value, "contract implementation")
    _require_exact_keys(
        implementation, {"files", "files_sha256"}, "contract implementation"
    )
    files = _require_mapping(implementation.get("files"), "implementation files")
    if tuple(sorted(files)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeWarningDiagnosticContractError(
            "contract implementation file inventory differs"
        )
    for path, digest in files.items():
        if type(path) is not str:
            raise ProbeWarningDiagnosticContractError(
                "implementation path must be text"
            )
        _require_sha256(digest, f"implementation hash {path}")
    if implementation.get("files_sha256") != sha256_bytes(
        canonical_json_bytes(files)
    ):
        raise ProbeWarningDiagnosticContractError(
            "contract implementation aggregate differs"
        )
    current = capture_warning_diagnostic_contract_implementation(
        {
            relative_path: PROJECT_ROOT / relative_path
            for relative_path in EXPECTED_IMPLEMENTATION_PATHS
        }
    )
    if canonical_json_bytes(implementation) != canonical_json_bytes(current):
        raise ProbeWarningDiagnosticContractError(
            "contract implementation hashes do not match fixed current files"
        )


def _walk_raw_free(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower() in _FORBIDDEN_KEYS:
        raise ProbeWarningDiagnosticContractError(
            f"contract contains forbidden key: {key}"
        )
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise ProbeWarningDiagnosticContractError(
                    "contract keys must be text"
                )
            _walk_raw_free(child, key=child_key)
    elif isinstance(value, list):
        if len(value) > 64:
            raise ProbeWarningDiagnosticContractError(
                "contract contains an unexpectedly large array"
            )
        for child in value:
            _walk_raw_free(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ProbeWarningDiagnosticContractError(
            "contract contains a non-finite number"
        )


def _validate_normalized_source_path(value: Any, label: str) -> None:
    if (
        type(value) is not str
        or not value
        or not value.isprintable()
        or "\\" in value
        or len(value.encode("utf-8")) > 512
    ):
        raise ProbeWarningDiagnosticContractError(f"{label} path is invalid")
    if _ANGLE_SOURCE.fullmatch(value) is not None:
        return
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or str(path) != value
        or value in {".", ".."}
    ):
        raise ProbeWarningDiagnosticContractError(
            f"{label} path must be normalized and relative"
        )


def _validate_warning_metadata(value: Any) -> None:
    warning = _require_mapping(value, "warning metadata")
    _require_exact_keys(
        warning, set(WARNING_METADATA_EXACT_FIELDS), "warning metadata"
    )
    category = warning.get("category")
    message = warning.get("message_exact")
    if (
        type(category) is not str
        or _QUALIFIED_WARNING_CATEGORY.fullmatch(category) is None
        or len(category) > 256
    ):
        raise ProbeWarningDiagnosticContractError("warning category is invalid")
    if (
        type(message) is not str
        or not message
        or len(message.encode("utf-8")) > 2048
        or not message.isprintable()
    ):
        raise ProbeWarningDiagnosticContractError(
            "exact warning message is not bounded raw-free text"
        )
    if warning.get("message_sha256") != sha256_bytes(message.encode("utf-8")):
        raise ProbeWarningDiagnosticContractError("warning message hash differs")
    if warning.get("operation") not in DIAGNOSTIC_OPERATION_ORDER:
        raise ProbeWarningDiagnosticContractError("warning operation is not fixed")
    _validate_normalized_source_path(
        warning.get("source_path_normalized"), "warning source"
    )
    if type(warning.get("source_line")) is not int or warning.get("source_line") <= 0:
        raise ProbeWarningDiagnosticContractError("warning source line is invalid")
    trace = warning.get("sanitized_trace")
    if not isinstance(trace, list) or not trace or len(trace) > 16:
        raise ProbeWarningDiagnosticContractError("sanitized trace length differs")
    for index, frame_value in enumerate(trace):
        frame = _require_mapping(frame_value, f"sanitized trace frame {index}")
        _require_exact_keys(
            frame,
            {"function", "line", "path_normalized"},
            f"sanitized trace frame {index}",
        )
        if (
            type(frame.get("function")) is not str
            or not frame.get("function")
            or len(frame.get("function")) > 256
            or type(frame.get("line")) is not int
            or frame.get("line") <= 0
        ):
            raise ProbeWarningDiagnosticContractError(
                f"sanitized trace frame {index} is invalid"
            )
        _validate_normalized_source_path(
            frame.get("path_normalized"), f"sanitized trace frame {index}"
        )


def _validate_outcome(value: Any) -> None:
    outcome = _require_mapping(value, "diagnostic outcome")
    kind = outcome.get("kind")
    if kind == "warning-captured":
        _require_exact_keys(outcome, {"kind", "warning"}, "warning outcome")
        _validate_warning_metadata(outcome.get("warning"))
    elif kind == "warning-not-reproduced":
        _require_exact_keys(outcome, {"kind"}, "no-warning outcome")
    else:
        raise ProbeWarningDiagnosticContractError("diagnostic outcome kind differs")


def _validate_execution_anchors(value: Any) -> None:
    anchors = _require_mapping(value, "diagnostic execution anchors")
    _require_exact_keys(
        anchors, {"files", "files_sha256"}, "diagnostic execution anchors"
    )
    files = _require_mapping(anchors.get("files"), "numeric runner files")
    if tuple(sorted(files)) != tuple(sorted(PLANNED_NUMERIC_RUNNER_PATHS)):
        raise ProbeWarningDiagnosticContractError(
            "numeric runner file inventory differs"
        )
    for path, digest in files.items():
        if type(path) is not str:
            raise ProbeWarningDiagnosticContractError(
                "numeric runner path must be text"
            )
        _require_sha256(digest, f"numeric runner hash {path}")
    if anchors.get("files_sha256") != sha256_bytes(canonical_json_bytes(files)):
        raise ProbeWarningDiagnosticContractError(
            "numeric runner aggregate hash differs"
        )


def _validate_runtime_identity(value: Any) -> None:
    runtime = _require_mapping(value, "diagnostic runtime identity")
    expected_fields = {
        "blas_lapack",
        "environment_variables",
        "machine_model",
        "packages",
        "platform_machine",
        "python",
        "sys_platform",
        "threadpools",
    }
    _require_exact_keys(runtime, expected_fields, "diagnostic runtime identity")
    if (
        runtime.get("blas_lapack") != "Apple Accelerate"
        or runtime.get("machine_model") != "Apple M4 Max"
        or runtime.get("platform_machine") != "arm64"
        or runtime.get("python") != "3.11.15"
        or runtime.get("sys_platform") != "darwin"
        or runtime.get("packages") != EXPECTED_PROBE_PACKAGE_VERSIONS
        or runtime.get("environment_variables")
        != _diagnostic_execution_policy()["runtime"][
            "environment_variables_required"
        ]
    ):
        raise ProbeWarningDiagnosticContractError(
            "diagnostic runtime identity differs"
        )
    threadpools = runtime.get("threadpools")
    if not isinstance(threadpools, list) or len(threadpools) > 8:
        raise ProbeWarningDiagnosticContractError(
            "diagnostic threadpool inventory differs"
        )
    exact_fields = {
        "architecture",
        "internal_api",
        "num_threads",
        "prefix",
        "user_api",
        "version",
    }
    for index, entry_value in enumerate(threadpools):
        entry = _require_mapping(entry_value, f"threadpool entry {index}")
        _require_exact_keys(entry, exact_fields, f"threadpool entry {index}")
        if type(entry.get("num_threads")) is not int or entry.get("num_threads") != 1:
            raise ProbeWarningDiagnosticContractError(
                f"threadpool entry {index} thread count differs"
            )
        for key in exact_fields - {"num_threads"}:
            if entry.get(key) is not None and type(entry.get(key)) is not str:
                raise ProbeWarningDiagnosticContractError(
                    f"threadpool entry {index} {key} is invalid"
                )


def _validate_result_common(value: Mapping[str, Any]) -> None:
    if value.get("artifact_namespace") != ARTIFACT_NAMESPACE:
        raise ProbeWarningDiagnosticContractError(
            "diagnostic result namespace differs"
        )
    boundaries = _require_mapping(value.get("boundaries"), "result boundaries")
    if dict(boundaries) != RESULT_BOUNDARIES:
        raise ProbeWarningDiagnosticContractError("result boundaries differ")
    contract = _require_mapping(value.get("contract"), "result contract reference")
    _require_exact_keys(
        contract, {"file_sha256", "relative_path"}, "result contract reference"
    )
    if contract.get("relative_path") != CONTRACT_RELATIVE_PATH:
        raise ProbeWarningDiagnosticContractError("result contract path differs")
    contract_hash = _require_sha256(
        contract.get("file_sha256"), "result contract hash"
    )
    tracked_contract = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if tracked_contract.is_file() and sha256_file(tracked_contract) != contract_hash:
        raise ProbeWarningDiagnosticContractError("result contract hash is stale")
    marker = _require_mapping(value.get("attempt_marker"), "attempt marker reference")
    _require_exact_keys(
        marker,
        {"file_sha256", "relative_path", "semantic_sha256", "status"},
        "attempt marker reference",
    )
    if (
        marker.get("relative_path") != DIAGNOSTIC_MARKER_RELATIVE_PATH
        or marker.get("status") != "diagnostic_boundary_armed"
    ):
        raise ProbeWarningDiagnosticContractError("attempt marker identity differs")
    _require_sha256(marker.get("file_sha256"), "attempt marker file hash")
    _require_sha256(marker.get("semantic_sha256"), "attempt marker semantic hash")
    _validate_execution_anchors(value.get("execution_anchors"))
    expected_input_hash = sha256_bytes(
        canonical_json_bytes(_expected_input_anchors())
    )
    if value.get("input_anchors_sha256") != expected_input_hash:
        raise ProbeWarningDiagnosticContractError("result input anchor hash differs")
    _validate_outcome(value.get("outcome"))
    _validate_runtime_identity(value.get("runtime_identity"))
    semantic = _require_sha256(value.get("semantic_sha256"), "result semantic hash")
    if semantic != _semantic_sha256(value):
        raise ProbeWarningDiagnosticContractError("result semantic hash differs")


def validate_probe_warning_diagnostic_local_report(value: Any) -> None:
    """Validate one exact raw-free terminal local report schema."""

    report = _require_mapping(value, "warning diagnostic local report")
    _require_exact_keys(
        report, set(LOCAL_REPORT_EXACT_FIELDS), "warning diagnostic local report"
    )
    _walk_raw_free(report)
    if (
        type(report.get("attempt_number")) is not int
        or report.get("attempt_number") != 1
        or type(report.get("diagnostic_version")) is not int
        or report.get("diagnostic_version") != 1
        or report.get("scope") != LOCAL_REPORT_SCOPE
        or report.get("status") != "complete"
    ):
        raise ProbeWarningDiagnosticContractError(
            "warning diagnostic local report identity differs"
        )
    _validate_result_common(report)


def validate_probe_warning_diagnostic_tracked_evidence(value: Any) -> None:
    """Validate the exact raw-free tracked diagnostic evidence schema."""

    evidence = _require_mapping(value, "warning diagnostic tracked evidence")
    _require_exact_keys(
        evidence,
        set(TRACKED_EVIDENCE_EXACT_FIELDS),
        "warning diagnostic tracked evidence",
    )
    _walk_raw_free(evidence)
    if (
        type(evidence.get("attempt_number")) is not int
        or evidence.get("attempt_number") != 1
        or type(evidence.get("evidence_version")) is not int
        or evidence.get("evidence_version") != 1
        or evidence.get("scope") != TRACKED_EVIDENCE_SCOPE
        or evidence.get("status") != "recorded"
    ):
        raise ProbeWarningDiagnosticContractError(
            "warning diagnostic tracked evidence identity differs"
        )
    report = _require_mapping(
        evidence.get("terminal_report"), "terminal report reference"
    )
    _require_exact_keys(
        report,
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"},
        "terminal report reference",
    )
    if (
        report.get("relative_path") != DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH
        or type(report.get("size_bytes")) is not int
        or report.get("size_bytes") <= 0
    ):
        raise ProbeWarningDiagnosticContractError(
            "terminal report reference identity differs"
        )
    _require_sha256(report.get("file_sha256"), "terminal report file hash")
    _require_sha256(report.get("semantic_sha256"), "terminal report semantic hash")
    _validate_result_common(evidence)


def build_probe_warning_diagnostic_contract(
    *, input_anchors: Mapping[str, Any], implementation: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the complete metadata-only diagnostic preregistration."""

    _validate_implementation(implementation)
    if canonical_json_bytes(input_anchors) != canonical_json_bytes(
        _expected_input_anchors()
    ):
        raise ProbeWarningDiagnosticContractError("input anchors differ")
    value: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "scope": CONTRACT_SCOPE,
        "implementation": {
            "files": dict(implementation["files"]),
            "files_sha256": implementation["files_sha256"],
        },
        "input_anchors": json.loads(
            canonical_json_bytes(input_anchors).decode("utf-8")
        ),
        "prior_observations": _prior_observations(),
        **_fixed_contract_sections(),
    }
    validate_probe_warning_diagnostic_contract_safety(value)
    return value


def validate_probe_warning_diagnostic_contract_safety(value: Any) -> None:
    """Validate the exact policy and recursively reject result-like payloads."""

    contract = _require_mapping(value, "warning diagnostic contract")
    fixed = _fixed_contract_sections()
    _require_exact_keys(
        contract,
        {
            "contract_version",
            "scope",
            "implementation",
            "input_anchors",
            "prior_observations",
            *fixed.keys(),
        },
        "warning diagnostic contract",
    )
    if (
        type(contract.get("contract_version")) is not int
        or contract.get("contract_version") != CONTRACT_VERSION
        or contract.get("scope") != CONTRACT_SCOPE
    ):
        raise ProbeWarningDiagnosticContractError(
            "warning diagnostic contract identity differs"
        )
    _walk_raw_free(contract)
    for key, expected in fixed.items():
        if canonical_json_bytes(contract.get(key)) != canonical_json_bytes(expected):
            raise ProbeWarningDiagnosticContractError(f"fixed {key} policy differs")
    if canonical_json_bytes(contract.get("prior_observations")) != (
        canonical_json_bytes(_prior_observations())
    ):
        raise ProbeWarningDiagnosticContractError(
            "fixed prior-observation boundary differs"
        )
    if canonical_json_bytes(contract.get("input_anchors")) != canonical_json_bytes(
        _expected_input_anchors()
    ):
        raise ProbeWarningDiagnosticContractError("fixed input anchors differ")
    _validate_implementation(contract.get("implementation"))


def assert_probe_warning_diagnostic_contract_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    """Require a strict tracked contract to equal a fresh derivation."""

    if not path.is_file() or path.is_symlink():
        raise ProbeWarningDiagnosticContractError(
            f"tracked warning diagnostic contract is missing: {path}"
        )
    expected = _load_mapping(path, "tracked warning diagnostic contract")
    validate_probe_warning_diagnostic_contract_safety(expected)
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeWarningDiagnosticContractError(
            "tracked warning diagnostic contract differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def load_and_verify_probe_warning_diagnostic_contract(
    *,
    project_root: Path,
    implementation_paths: Mapping[str, Path],
) -> Mapping[str, Any]:
    """Re-derive and verify the frozen contract for a future numeric runner."""

    input_anchors = verify_warning_diagnostic_inputs(project_root=project_root)
    implementation = capture_warning_diagnostic_contract_implementation(
        implementation_paths
    )
    actual = build_probe_warning_diagnostic_contract(
        input_anchors=input_anchors, implementation=implementation
    )
    path = require_fixed_project_path(
        project_root / CONTRACT_RELATIVE_PATH,
        project_root=project_root,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="warning diagnostic contract",
    )
    assert_probe_warning_diagnostic_contract_matches(path, actual)
    return _load_mapping(path, "tracked warning diagnostic contract")


def write_probe_warning_diagnostic_contract_atomic(
    path: Path, value: Mapping[str, Any]
) -> None:
    """Create v1 atomically; never overwrite distinct preregistered bytes."""

    validate_probe_warning_diagnostic_contract_safety(value)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _assert_no_symlink_in_absolute_path(
        path, include_leaf=True, label="warning diagnostic contract path"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_in_absolute_path(
        path, include_leaf=True, label="warning diagnostic contract path"
    )
    if not path.parent.is_dir():
        raise ProbeWarningDiagnosticContractError(
            "warning diagnostic contract parent is not a directory"
        )
    orphan_pattern = f".{path.name}.*.candidate"
    if list(path.parent.glob(orphan_pattern)):
        raise ProbeWarningDiagnosticContractError(
            "orphan warning diagnostic contract candidate exists"
        )
    if path.exists() or path.is_symlink():
        existing = _read_regular_file_no_follow(
            path, "existing warning diagnostic contract"
        )
        if existing != payload:
            raise ProbeWarningDiagnosticContractError(
                "existing warning diagnostic contract differs; refusing overwrite"
            )
        return
    candidate: Path | None = None
    try:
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
        assert_probe_warning_diagnostic_contract_matches(candidate, value)
        if _read_regular_file_no_follow(candidate, "contract candidate") != payload:
            raise ProbeWarningDiagnosticContractError(
                "warning diagnostic contract candidate bytes differ"
            )
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError:
            existing = _read_regular_file_no_follow(
                path, "competing warning diagnostic contract"
            )
            if existing != payload:
                raise ProbeWarningDiagnosticContractError(
                    "competing warning diagnostic contract differs; refusing overwrite"
                ) from None
        else:
            if _read_regular_file_no_follow(
                path, "published warning diagnostic contract"
            ) != payload:
                raise ProbeWarningDiagnosticContractError(
                    "published warning diagnostic contract bytes differ"
                )
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
