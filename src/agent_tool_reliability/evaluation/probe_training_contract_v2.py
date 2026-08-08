"""Preregister the failure-informed Phase 1-H linear-probe v2 baseline.

The only allowed protocol change from the sealed v1 baseline is the isolated
probe runtime's NumPy pin (2.2.6 -> 2.3.1).  This module is deliberately
metadata-only and standard-library-only apart from the project's provenance
helpers: authoring or verifying the contract never imports a numeric package,
runs the mandatory identity-matmul preflight, fits a model, predicts, evaluates
a metric, or touches the official test split.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import NamedTemporaryFile
import tomllib
from typing import Any, Mapping

from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONTRACT_VERSION = 2
CONTRACT_SCOPE = (
    "phase1h-qwen3-single-hop900-linear-probe-training-selection-contract-v2"
)
ARTIFACT_NAMESPACE = "project_independent_validation_v2"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
)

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
V1_FINAL_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v1"
)
V1_SUCCESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v1.json"
)
WARNING_DIAGNOSTIC_CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_warning_diagnostic.v1.json"
)
WARNING_DIAGNOSTIC_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "warning_diagnostic_v1/diagnostic.v1.json"
)
WARNING_DIAGNOSTIC_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_warning_diagnostic.v1.json"
)

ROOT_UV_LOCK_RELATIVE_PATH = "uv.lock"
PROBE_V1_PROJECT_RELATIVE_PATH = "environments/probe/pyproject.toml"
PROBE_V1_UV_LOCK_RELATIVE_PATH = "environments/probe/uv.lock"
PROBE_V1_PYTHON_VERSION_RELATIVE_PATH = "environments/probe/.python-version"
PROBE_V2_PROJECT_RELATIVE_PATH = "environments/probe_v2/pyproject.toml"
PROBE_V2_UV_LOCK_RELATIVE_PATH = "environments/probe_v2/uv.lock"
PROBE_V2_PYTHON_VERSION_RELATIVE_PATH = "environments/probe_v2/.python-version"

PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".linear_probe_v2_preflight.candidate"
)
PREFLIGHT_MARKER_RELATIVE_PATH = (
    f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v2.json"
)
PREFLIGHT_CANDIDATE_REPORT_RELATIVE_PATH = (
    f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/preflight.v2.json"
)
PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2_preflight"
)
PREFLIGHT_FINAL_REPORT_RELATIVE_PATH = (
    f"{PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/preflight.v2.json"
)
PREFLIGHT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_linear_probe_preflight.v2.json"
)

PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/.linear_probe_v2.candidate"
)
PRODUCTION_MARKER_RELATIVE_PATH = (
    f"{PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v2.json"
)
PRODUCTION_CANDIDATE_CHECKPOINT_RELATIVE_PATH = (
    f"{PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH}/checkpoint.v2.safetensors"
)
PRODUCTION_CANDIDATE_REPORT_RELATIVE_PATH = (
    f"{PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH}/report.v2.json"
)
PRODUCTION_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2"
)
PRODUCTION_FINAL_CHECKPOINT_RELATIVE_PATH = (
    f"{PRODUCTION_FINAL_DIRECTORY_RELATIVE_PATH}/checkpoint.v2.safetensors"
)
PRODUCTION_FINAL_REPORT_RELATIVE_PATH = (
    f"{PRODUCTION_FINAL_DIRECTORY_RELATIVE_PATH}/report.v2.json"
)
PRODUCTION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json"
)

EXPECTED_IMPLEMENTATION_PATHS = (
    "scripts/prepare_probe_training_v2.py",
    "src/agent_tool_reliability/evaluation/probe_training_contract_v2.py",
)
PLANNED_NUMERIC_RUNNER_PATHS = (
    "scripts/train_probe_v2.py",
    "src/agent_tool_reliability/models/probe_training_v2.py",
    "src/agent_tool_reliability/models/probe_training_artifacts_v2.py",
)

EXPECTED_V1_CONTRACT_SHA256 = (
    "406bdf056ad7f369116782d765146621c7f25d02fc32920feb435e00ff76d644"
)
EXPECTED_V1_INHERITED_POLICY_SHA256 = (
    "d83d54e6bb7f33d98252c96333a54579cb4b78fdbd94f55e142d3045a6be3147"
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
EXPECTED_WARNING_DIAGNOSTIC_CONTRACT_SHA256 = (
    "021dba2c9424861450ba575afe4968514cf470792d7ebc94a5b7849c8c611cfc"
)
EXPECTED_WARNING_DIAGNOSTIC_REPORT_SHA256 = (
    "1265faf0356e21b14c67b90388776154854c50ee437ab576e53c9b9e88dd59c3"
)
EXPECTED_WARNING_DIAGNOSTIC_REPORT_SEMANTIC_SHA256 = (
    "b7fb6923d4f197ad3f8847089b8e180fcafdeee4524553e44ea0234db3094992"
)
EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SHA256 = (
    "9c64f01ea15902fe3c8250b4ce7e412873a36109ead7e81fcf0a7d5451b68bae"
)
EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SEMANTIC_SHA256 = (
    "e137286400b699b5ca14a302cc8a9ab9502390d58f747fd7899b49b1bb3a95d8"
)
EXPECTED_WARNING_DIAGNOSTIC_EXECUTION_SHA256 = (
    "727332ec62f9f848cfa020c4804d828d260a8c264df14cfb6dbd41d524a12f62"
)
EXPECTED_WARNING_MESSAGE = "divide by zero encountered in matmul"
EXPECTED_WARNING_MESSAGE_SHA256 = (
    "896264c2d6d90ee8375ce85842e1c5826f9e959da136d30cba59148772e60f0b"
)
EXPECTED_WARNING_SOURCE_PATH = (
    "environments/probe/.venv/lib/python3.11/site-packages/"
    "sklearn/linear_model/_linear_loss.py"
)

EXPECTED_ROOT_UV_LOCK_SHA256 = (
    "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18"
)
EXPECTED_PROBE_V1_PROJECT_SHA256 = (
    "15a5d97522843ae2cebc8539128bce24638afc75d43077463c28c04cf6c76218"
)
EXPECTED_PROBE_V1_UV_LOCK_SHA256 = (
    "14d6bbbc7befe4de378542eb487c078e39740ca9bc8770ee2bcdb5aed4314aee"
)
EXPECTED_PROBE_V2_PROJECT_SHA256 = (
    "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c"
)
EXPECTED_PROBE_V2_UV_LOCK_SHA256 = (
    "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa"
)
EXPECTED_PYTHON_VERSION_SHA256 = (
    "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
)

EXPECTED_PROBE_V1_PACKAGE_VERSIONS = {
    "joblib": "1.5.3",
    "narwhals": "2.24.0",
    "numpy": "2.2.6",
    "safetensors": "0.5.3",
    "scikit-learn": "1.9.0",
    "scipy": "1.17.1",
    "threadpoolctl": "3.6.0",
}
EXPECTED_PROBE_V2_PACKAGE_VERSIONS = {
    **EXPECTED_PROBE_V1_PACKAGE_VERSIONS,
    "numpy": "2.3.1",
}

EXPECTED_ID_PARTITIONS = {
    "development_smoke_all": {
        "count": 12,
        "id_array_sha256": (
            "764b78ea258e93612b73ea36cc8abe59c67dc3c8885cdabd53fba9e7cbc7ea3d"
        ),
    },
    "null_all": {
        "count": 121,
        "id_array_sha256": (
            "70a9c86d51b226afa9bee258529859041767984b3f08f17a7b859aa61fd7c7d1"
        ),
    },
    "train_binary": {
        "count": 602,
        "id_array_sha256": (
            "fd2572d0903c2f9128f5320f9eee6c8a0c15d09f0a89a544586a0a1437894b01"
        ),
        "id_feature_hash_pairs_sha256": (
            "949e028d110f4c62d401b4aad5c0862321111a1495f7dc9de75ed003845f764f"
        ),
        "id_label_pairs_sha256": (
            "593ef9b25344da7dd5b3004de7738d78821408f9a097e500469f7e739fab0cff"
        ),
    },
    "validation_binary": {
        "count": 167,
        "id_array_sha256": (
            "beeee9b69800e05975a73562a1deac375249f4ac52115934d98497e47f818fcb"
        ),
        "id_feature_hash_pairs_sha256": (
            "29bd34199a2546f663b3cbe35d6a48d476560d0c5f0c4136da94c8967049d34c"
        ),
        "id_label_pairs_sha256": (
            "3dca0aa201fc9abb19420f2d277ea3574b4de02e16d128e30f4ab1b3adba29c8"
        ),
    },
}

EXPECTED_FILE_REFERENCES = {
    "compact_feature_report": {
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json"
        ),
        "file_sha256": (
            "e15a7cc504fecf185113618cf89fffb30c6c5045f26fce792f3011e244d852c2"
        ),
        "size_bytes": 436_521,
    },
    "compact_feature_tensors": {
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.safetensors"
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
        "relative_path": (
            "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
        ),
        "file_sha256": (
            "6087f83038a0dfeccd05f21d6c94bb76dc0ff65327ce2b8ca045311b35c74e47"
        ),
        "semantic_sha256": (
            "426b90d9938b0dda30032314f84712191fc315c04024e9c27df7077f45021b36"
        ),
        "size_bytes": 4_487,
    },
}

_V1_POLICY_KEYS = (
    "input_anchor",
    "candidate_search",
    "classifier",
    "data_roles",
    "evaluation",
    "persistence",
    "preprocessing",
    "representation",
    "reproducibility",
    "selection",
    "test_boundary",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_EXACT_DEPENDENCY = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?:\[[A-Za-z0-9_,.-]+\])?=="
    r"(?P<version>[A-Za-z0-9][A-Za-z0-9._+-]*)"
)
_CONTRACT_FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "decoded_output",
    "feature_values",
    "generated_text",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "instructions",
    "label_values",
    "logits",
    "messages",
    "predictions",
    "probabilities",
    "prompt",
    "prompts",
    "raw_rows",
    "records",
    "row_ids",
    "task_id",
    "task_ids",
    "token_ids",
}
_RESULT_FORBIDDEN_KEYS = {
    *_CONTRACT_FORBIDDEN_KEYS,
    "candidate_coefficients",
    "candidate_intercepts",
    "classes",
    "coefficient",
    "coefficients",
    "feature_payload",
    "features",
    "hidden_state",
    "intercept",
    "intercepts",
    "label",
    "label_payload",
    "labels",
    "observations",
    "scaler_mean",
    "scaler_n_samples_seen",
    "scaler_scale",
    "scaler_var",
}


class ProbeTrainingV2ContractError(RuntimeError):
    """The v2 preregistration or one of its frozen predecessors is unsafe."""


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProbeTrainingV2ContractError(f"{label} must be an object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise ProbeTrainingV2ContractError(f"{label} schema differs")


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeTrainingV2ContractError(f"{label} must be a lowercase SHA-256")
    return value


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _assert_no_symlink_in_absolute_path(
    path: Path, *, include_leaf: bool, label: str
) -> None:
    absolute = path.expanduser().absolute()
    parts = absolute.parts if include_leaf else absolute.parent.parts
    if not parts:
        raise ProbeTrainingV2ContractError(f"{label} path is empty")
    current = Path(parts[0])
    for part in parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            raise ProbeTrainingV2ContractError(
                f"{label} contains a symlink component: {current}"
            )


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root_absolute = root.expanduser().absolute()
    path_absolute = path.expanduser().absolute()
    try:
        relative = path_absolute.relative_to(root_absolute)
    except ValueError:
        raise ProbeTrainingV2ContractError(
            f"{label} must remain below the project root"
        ) from None
    current = root_absolute
    if current.is_symlink():
        raise ProbeTrainingV2ContractError(f"{label} project root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeTrainingV2ContractError(
                f"{label} contains a symlink component: {current}"
            )
    try:
        path_absolute.resolve().relative_to(root_absolute.resolve())
    except ValueError:
        raise ProbeTrainingV2ContractError(
            f"{label} resolves outside the project root"
        ) from None


def require_fixed_project_path(
    path: Path,
    *,
    project_root: Path,
    expected_relative_path: str,
    label: str,
) -> Path:
    """Require one exact project-relative path without symlink traversal."""

    expected = project_root / expected_relative_path
    _assert_no_symlink_components(project_root, expected, label)
    _assert_no_symlink_components(project_root, path, label)
    if path.expanduser().absolute() != expected.expanduser().absolute():
        raise ProbeTrainingV2ContractError(
            f"{label} must be the fixed path {expected.expanduser().absolute()}"
        )
    return expected


def _read_regular_file_no_follow(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ProbeTrainingV2ContractError(f"{label} is not a safe file: {error}") from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ProbeTrainingV2ContractError(f"{label} is not a regular file")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _verify_reference(
    *, project_root: Path, label: str, expected: Mapping[str, Any]
) -> Path:
    relative = expected.get("relative_path")
    if type(relative) is not str:
        raise ProbeTrainingV2ContractError(f"{label} relative path differs")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ProbeTrainingV2ContractError(f"{label} relative path is unsafe")
    path = project_root.joinpath(*pure.parts)
    require_fixed_project_path(
        path,
        project_root=project_root,
        expected_relative_path=relative,
        label=label,
    )
    if not path.is_file() or path.is_symlink():
        raise ProbeTrainingV2ContractError(f"{label} is missing")
    if path.stat().st_size != expected.get("size_bytes"):
        raise ProbeTrainingV2ContractError(f"{label} size differs")
    if sha256_file(path) != expected.get("file_sha256"):
        raise ProbeTrainingV2ContractError(f"{label} file hash differs")
    return path


def _load_mapping(path: Path, label: str) -> Mapping[str, Any]:
    try:
        return _require_mapping(load_strict_json(path), label)
    except ModelSourceIntegrityError as error:
        raise ProbeTrainingV2ContractError(str(error)) from error


def _reference(
    relative_path: str,
    file_sha256: str,
    size_bytes: int,
    *,
    semantic_sha256: str | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "file_sha256": file_sha256,
        "relative_path": relative_path,
        "size_bytes": size_bytes,
    }
    if semantic_sha256 is not None:
        value["semantic_sha256"] = semantic_sha256
    return value


def _historical_references() -> dict[str, Any]:
    return {
        "linear_probe_v1_contract": _reference(
            V1_CONTRACT_RELATIVE_PATH,
            EXPECTED_V1_CONTRACT_SHA256,
            14_049,
        ),
        "linear_probe_v1_failure_evidence": _reference(
            V1_FAILURE_EVIDENCE_RELATIVE_PATH,
            EXPECTED_V1_FAILURE_EVIDENCE_SHA256,
            6_229,
            semantic_sha256=EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256,
        ),
        "linear_probe_v1_marker": _reference(
            V1_MARKER_RELATIVE_PATH,
            EXPECTED_V1_MARKER_SHA256,
            3_874,
            semantic_sha256=EXPECTED_V1_MARKER_SEMANTIC_SHA256,
        ),
        "warning_diagnostic_contract": _reference(
            WARNING_DIAGNOSTIC_CONTRACT_RELATIVE_PATH,
            EXPECTED_WARNING_DIAGNOSTIC_CONTRACT_SHA256,
            33_142,
        ),
        "warning_diagnostic_report": _reference(
            WARNING_DIAGNOSTIC_REPORT_RELATIVE_PATH,
            EXPECTED_WARNING_DIAGNOSTIC_REPORT_SHA256,
            6_357,
            semantic_sha256=EXPECTED_WARNING_DIAGNOSTIC_REPORT_SEMANTIC_SHA256,
        ),
        "warning_diagnostic_evidence": _reference(
            WARNING_DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
            EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SHA256,
            6_688,
            semantic_sha256=EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SEMANTIC_SHA256,
        ),
    }


def _load_verified_v1_contract(project_root: Path) -> Mapping[str, Any]:
    reference = _historical_references()["linear_probe_v1_contract"]
    path = _verify_reference(
        project_root=project_root,
        label="linear-probe v1 contract",
        expected=reference,
    )
    value = _load_mapping(path, "linear-probe v1 contract")
    if (
        value.get("contract_version") != 1
        or value.get("scope")
        != "phase1h-qwen3-single-hop900-linear-probe-training-selection-contract-v1"
        or value.get("artifact_namespace") != "project_independent_validation_v1"
    ):
        raise ProbeTrainingV2ContractError("linear-probe v1 contract identity differs")
    inherited = {key: value.get(key) for key in _V1_POLICY_KEYS}
    if sha256_bytes(canonical_json_bytes(inherited)) != (
        EXPECTED_V1_INHERITED_POLICY_SHA256
    ):
        raise ProbeTrainingV2ContractError("linear-probe v1 inherited policy differs")
    return value


def _verify_historical_failure_chain(
    project_root: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    references = _historical_references()
    loaded: dict[str, Mapping[str, Any]] = {}
    for name in (
        "linear_probe_v1_failure_evidence",
        "linear_probe_v1_marker",
        "warning_diagnostic_contract",
        "warning_diagnostic_report",
        "warning_diagnostic_evidence",
    ):
        path = _verify_reference(
            project_root=project_root,
            label=name.replace("_", " "),
            expected=references[name],
        )
        loaded[name] = _load_mapping(path, name.replace("_", " "))

    failure = loaded["linear_probe_v1_failure_evidence"]
    marker = loaded["linear_probe_v1_marker"]
    diagnostic_contract = loaded["warning_diagnostic_contract"]
    report = loaded["warning_diagnostic_report"]
    evidence = loaded["warning_diagnostic_evidence"]
    if (
        failure.get("scope")
        != "phase1h-qwen3-linear-probe-attempt1-failure-v1"
        or failure.get("status") != "failed_attempt_recorded"
        or failure.get("semantic_sha256")
        != EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256
        or _semantic_sha256(failure)
        != EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256
    ):
        raise ProbeTrainingV2ContractError("v1 failure evidence semantics differ")
    if (
        marker.get("status") != "fit_boundary_armed"
        or marker.get("semantic_sha256") != EXPECTED_V1_MARKER_SEMANTIC_SHA256
        or _semantic_sha256(marker) != EXPECTED_V1_MARKER_SEMANTIC_SHA256
    ):
        raise ProbeTrainingV2ContractError("v1 durable marker semantics differ")
    if (
        diagnostic_contract.get("scope")
        != "phase1h-qwen3-single-hop900-warning-diagnostic-contract-v1"
        or diagnostic_contract.get("contract_version") != 1
    ):
        raise ProbeTrainingV2ContractError("warning diagnostic contract differs")
    if (
        report.get("scope") != "phase1h-qwen3-warning-diagnostic-result-v1"
        or report.get("status") != "complete"
        or report.get("semantic_sha256")
        != EXPECTED_WARNING_DIAGNOSTIC_REPORT_SEMANTIC_SHA256
        or _semantic_sha256(report)
        != EXPECTED_WARNING_DIAGNOSTIC_REPORT_SEMANTIC_SHA256
    ):
        raise ProbeTrainingV2ContractError("warning diagnostic report differs")
    if (
        evidence.get("scope")
        != "phase1h-qwen3-warning-diagnostic-evidence-v1"
        or evidence.get("status") != "recorded"
        or evidence.get("semantic_sha256")
        != EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SEMANTIC_SHA256
        or _semantic_sha256(evidence)
        != EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SEMANTIC_SHA256
    ):
        raise ProbeTrainingV2ContractError("warning diagnostic evidence differs")

    expected_warning = {
        "category": "builtins.RuntimeWarning",
        "message_exact": EXPECTED_WARNING_MESSAGE,
        "message_sha256": EXPECTED_WARNING_MESSAGE_SHA256,
        "operation": "classifier_fit",
        "source_line": 219,
        "source_path_normalized": EXPECTED_WARNING_SOURCE_PATH,
    }
    report_outcome = _require_mapping(report.get("outcome"), "diagnostic outcome")
    report_warning = _require_mapping(
        report_outcome.get("warning"), "diagnostic warning"
    )
    if report_outcome.get("kind") != "warning-captured" or any(
        report_warning.get(key) != expected for key, expected in expected_warning.items()
    ):
        raise ProbeTrainingV2ContractError("diagnostic warning localization differs")
    if sha256_bytes(EXPECTED_WARNING_MESSAGE.encode("utf-8")) != (
        EXPECTED_WARNING_MESSAGE_SHA256
    ):
        raise ProbeTrainingV2ContractError("diagnostic warning message hash differs")
    boundaries = _require_mapping(report.get("boundaries"), "diagnostic boundaries")
    required_false = (
        "candidate_indices_one_through_five_executed",
        "official_test_rows_accessed",
        "production_v1_warning_cause_established",
        "project_metric_api_called",
        "selection_or_refit_performed",
        "timing_or_rss_persisted",
    )
    if any(boundaries.get(key) is not False for key in required_false):
        raise ProbeTrainingV2ContractError("diagnostic result boundary differs")
    execution = _require_mapping(
        report.get("execution_anchors"), "diagnostic execution anchors"
    )
    if execution.get("files_sha256") != EXPECTED_WARNING_DIAGNOSTIC_EXECUTION_SHA256:
        raise ProbeTrainingV2ContractError("diagnostic execution anchor differs")
    terminal = _require_mapping(evidence.get("terminal_report"), "terminal report")
    if terminal != references["warning_diagnostic_report"]:
        raise ProbeTrainingV2ContractError("diagnostic report/evidence linkage differs")
    for key in (
        "artifact_namespace",
        "attempt_marker",
        "attempt_number",
        "boundaries",
        "contract",
        "execution_anchors",
        "input_anchors_sha256",
        "outcome",
        "runtime_identity",
    ):
        if canonical_json_bytes(evidence.get(key)) != canonical_json_bytes(
            report.get(key)
        ):
            raise ProbeTrainingV2ContractError(
                f"diagnostic report/evidence field differs: {key}"
            )

    v1_candidate = project_root / Path(V1_MARKER_RELATIVE_PATH).parent
    _assert_no_symlink_components(
        project_root, v1_candidate, "preserved v1 candidate directory"
    )
    if not v1_candidate.is_dir() or v1_candidate.is_symlink():
        raise ProbeTrainingV2ContractError("preserved v1 candidate is not a directory")
    if sorted(path.name for path in v1_candidate.iterdir()) != ["attempt.v1.json"]:
        raise ProbeTrainingV2ContractError("preserved v1 candidate inventory differs")
    for relative, label in (
        (V1_FINAL_BUNDLE_RELATIVE_PATH, "v1 final success bundle"),
        (V1_SUCCESS_EVIDENCE_RELATIVE_PATH, "v1 tracked success evidence"),
    ):
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, label)
        if path.exists() or path.is_symlink():
            raise ProbeTrainingV2ContractError(
                f"{label} exists despite the terminal v1 failure"
            )
    diagnostic_candidate = project_root / (
        "experiments/local/phase1h/qwen3_1_7b/.warning_diagnostic_v1.candidate"
    )
    diagnostic_final = project_root / Path(
        WARNING_DIAGNOSTIC_REPORT_RELATIVE_PATH
    ).parent
    if diagnostic_candidate.exists() or diagnostic_candidate.is_symlink():
        raise ProbeTrainingV2ContractError("warning diagnostic candidate reappeared")
    if sorted(path.name for path in diagnostic_final.iterdir()) != [
        "diagnostic.v1.json"
    ]:
        raise ProbeTrainingV2ContractError("warning diagnostic final inventory differs")
    return diagnostic_contract, report, evidence


def _expected_input_anchors(
    *,
    v1_contract: Mapping[str, Any],
    diagnostic_contract: Mapping[str, Any],
    diagnostic_report: Mapping[str, Any],
) -> dict[str, Any]:
    report_warning = diagnostic_report["outcome"]["warning"]
    return {
        "historical_chain": {
            "current_v1_failure_state": {
                "candidate_inventory": ["attempt.v1.json"],
                "final_success_bundle_absent": True,
                "final_success_bundle_relative_path": (
                    V1_FINAL_BUNDLE_RELATIVE_PATH
                ),
                "tracked_success_evidence_absent": True,
                "tracked_success_evidence_relative_path": (
                    V1_SUCCESS_EVIDENCE_RELATIVE_PATH
                ),
            },
            "references": _historical_references(),
            "warning_diagnostic_execution_files_sha256": (
                EXPECTED_WARNING_DIAGNOSTIC_EXECUTION_SHA256
            ),
        },
        "phase1g_and_probe_v1": json.loads(
            canonical_json_bytes(diagnostic_contract["input_anchors"]).decode("utf-8")
        ),
        "v1_inherited_policy": {
            "canonical_sections": list(_V1_POLICY_KEYS),
            "sections_sha256": EXPECTED_V1_INHERITED_POLICY_SHA256,
        },
        "warning_diagnostic_result": {
            "boundary": {
                "diagnostic_warning_localization_established": True,
                "m4_accelerate_low_level_root_cause_established": False,
                "original_v1_warning_same_cause_established": False,
                "production_v1_warning_cause_established": False,
                "train_or_validation_performance_observed": False,
            },
            "exact_localization": {
                "category": report_warning["category"],
                "message_exact": report_warning["message_exact"],
                "message_sha256": report_warning["message_sha256"],
                "operation": report_warning["operation"],
                "source_line": report_warning["source_line"],
                "source_path_normalized": report_warning[
                    "source_path_normalized"
                ],
            },
            "prior_observations": json.loads(
                canonical_json_bytes(diagnostic_contract["prior_observations"]).decode(
                    "utf-8"
                )
            ),
        },
        "v1_input_anchor": json.loads(
            canonical_json_bytes(v1_contract["input_anchor"]).decode("utf-8")
        ),
    }


def verify_probe_training_v2_inputs(*, project_root: Path) -> dict[str, Any]:
    """Verify all frozen v1/H-C/H-D predecessors without numeric imports."""

    if not project_root.is_absolute():
        raise ProbeTrainingV2ContractError("project root must be an absolute path")
    for name, reference in EXPECTED_FILE_REFERENCES.items():
        _verify_reference(project_root=project_root, label=name, expected=reference)
        if "semantic_sha256" in reference:
            value = _load_mapping(project_root / reference["relative_path"], name)
            if (
                value.get("semantic_sha256") != reference["semantic_sha256"]
                or _semantic_sha256(value) != reference["semantic_sha256"]
            ):
                raise ProbeTrainingV2ContractError(f"{name} semantic hash differs")
    _verify_reference(
        project_root=project_root,
        label="root materialization uv.lock",
        expected=_reference(
            ROOT_UV_LOCK_RELATIVE_PATH, EXPECTED_ROOT_UV_LOCK_SHA256, 59_475
        ),
    )
    for label, expected in (
        (
            "probe v1 project",
            _reference(
                PROBE_V1_PROJECT_RELATIVE_PATH,
                EXPECTED_PROBE_V1_PROJECT_SHA256,
                531,
            ),
        ),
        (
            "probe v1 uv.lock",
            _reference(
                PROBE_V1_UV_LOCK_RELATIVE_PATH,
                EXPECTED_PROBE_V1_UV_LOCK_SHA256,
                7_617,
            ),
        ),
        (
            "probe v1 Python pin",
            _reference(
                PROBE_V1_PYTHON_VERSION_RELATIVE_PATH,
                EXPECTED_PYTHON_VERSION_SHA256,
                8,
            ),
        ),
    ):
        _verify_reference(project_root=project_root, label=label, expected=expected)
    v1_contract = _load_verified_v1_contract(project_root)
    diagnostic_contract, diagnostic_report, _ = _verify_historical_failure_chain(
        project_root
    )
    input_anchor = _require_mapping(v1_contract.get("input_anchor"), "v1 input anchor")
    if canonical_json_bytes(input_anchor.get("id_partitions")) != canonical_json_bytes(
        EXPECTED_ID_PARTITIONS
    ):
        raise ProbeTrainingV2ContractError("v1 ID partition anchors differ")
    return _expected_input_anchors(
        v1_contract=v1_contract,
        diagnostic_contract=diagnostic_contract,
        diagnostic_report=diagnostic_report,
    )


def _normalize_dependency_name(value: str) -> str:
    return value.lower().replace("_", "-").replace(".", "-")


def _parse_exact_dependencies(value: Any, label: str) -> tuple[list[str], dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ProbeTrainingV2ContractError(f"{label} must be a nonempty list")
    dependencies: list[str] = []
    versions: dict[str, str] = {}
    for item in value:
        if type(item) is not str:
            raise ProbeTrainingV2ContractError(f"{label} entry must be text")
        match = _EXACT_DEPENDENCY.fullmatch(item)
        if match is None:
            raise ProbeTrainingV2ContractError(f"{label} entry is not exact: {item}")
        name = _normalize_dependency_name(match.group("name"))
        if name in versions:
            raise ProbeTrainingV2ContractError(f"{label} duplicate: {name}")
        versions[name] = match.group("version")
        dependencies.append(item)
    return sorted(dependencies), dict(sorted(versions.items()))


def _parse_environment_files(
    *, project_path: Path, uv_lock_path: Path, python_version_path: Path, label: str
) -> tuple[list[str], dict[str, str], Mapping[str, Any], Mapping[str, Any]]:
    try:
        project = tomllib.loads(project_path.read_text(encoding="utf-8"))
        lock = tomllib.loads(uv_lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise ProbeTrainingV2ContractError(f"{label} TOML is invalid: {error}") from error
    project_section = _require_mapping(project.get("project"), f"{label} project")
    if (
        project_section.get("name")
        != "agent-tool-reliability-probe-environment"
        or project_section.get("version") != "0.1.0"
        or project_section.get("requires-python") != "==3.11.15"
    ):
        raise ProbeTrainingV2ContractError(f"{label} project identity differs")
    dependencies, versions = _parse_exact_dependencies(
        project_section.get("dependencies"), f"{label} dependencies"
    )
    tool = _require_mapping(project.get("tool"), f"{label} tool")
    uv = _require_mapping(tool.get("uv"), f"{label} uv policy")
    if dict(uv) != {
        "environments": [
            "sys_platform == 'darwin' and platform_machine == 'arm64'"
        ],
        "no-build": True,
        "package": False,
        "required-version": "==0.11.19",
    }:
        raise ProbeTrainingV2ContractError(f"{label} uv policy differs")
    if python_version_path.read_text(encoding="utf-8") != "3.11.15\n":
        raise ProbeTrainingV2ContractError(f"{label} Python pin differs")
    if (
        lock.get("version") != 1
        or lock.get("revision") != 3
        or lock.get("requires-python") != "==3.11.15"
        or lock.get("resolution-markers")
        != ["platform_machine == 'arm64' and sys_platform == 'darwin'"]
        or lock.get("supported-markers")
        != ["platform_machine == 'arm64' and sys_platform == 'darwin'"]
    ):
        raise ProbeTrainingV2ContractError(f"{label} lock policy differs")
    packages = lock.get("package")
    if not isinstance(packages, list) or len(packages) != 8:
        raise ProbeTrainingV2ContractError(f"{label} lock inventory differs")
    locked: dict[str, str] = {}
    for package in packages:
        package = _require_mapping(package, f"{label} lock package")
        name = package.get("name")
        version = package.get("version")
        if type(name) is not str or type(version) is not str:
            raise ProbeTrainingV2ContractError(f"{label} lock package differs")
        normalized = _normalize_dependency_name(name)
        if normalized in locked:
            raise ProbeTrainingV2ContractError(f"{label} lock duplicate: {normalized}")
        locked[normalized] = version
    expected_locked = {
        "agent-tool-reliability-probe-environment": "0.1.0",
        **versions,
    }
    if dict(sorted(locked.items())) != dict(sorted(expected_locked.items())):
        raise ProbeTrainingV2ContractError(f"{label} lock versions differ")
    return dependencies, versions, project, lock


def _normalize_numpy_requirement(value: Any) -> Any:
    if type(value) is str and value in {"numpy==2.2.6", "numpy==2.3.1"}:
        return "numpy==<allowed-version-delta>"
    if isinstance(value, list):
        return [_normalize_numpy_requirement(item) for item in value]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if key == "specifier" and item in {"==2.2.6", "==2.3.1"} and (
                value.get("name") == "numpy"
            ):
                normalized[key] = "==<allowed-version-delta>"
            else:
                normalized[key] = _normalize_numpy_requirement(item)
        return normalized
    return value


def _validate_numpy_only_environment_delta(
    *,
    v1_project: Mapping[str, Any],
    v2_project: Mapping[str, Any],
    v1_lock: Mapping[str, Any],
    v2_lock: Mapping[str, Any],
) -> None:
    """Prove that lock metadata/edges/stanzas changed only for NumPy artifacts."""

    if canonical_json_bytes(_normalize_numpy_requirement(v1_project)) != (
        canonical_json_bytes(_normalize_numpy_requirement(v2_project))
    ):
        raise ProbeTrainingV2ContractError(
            "probe projects differ beyond the exact NumPy requirement"
        )
    v1_top = {key: value for key, value in v1_lock.items() if key != "package"}
    v2_top = {key: value for key, value in v2_lock.items() if key != "package"}
    if canonical_json_bytes(v1_top) != canonical_json_bytes(v2_top):
        raise ProbeTrainingV2ContractError("probe lock top-level policy changed")
    v1_packages = v1_lock.get("package")
    v2_packages = v2_lock.get("package")
    if not isinstance(v1_packages, list) or not isinstance(v2_packages, list):
        raise ProbeTrainingV2ContractError("probe lock packages are missing")
    if [item.get("name") for item in v1_packages if isinstance(item, Mapping)] != [
        item.get("name") for item in v2_packages if isinstance(item, Mapping)
    ]:
        raise ProbeTrainingV2ContractError("probe lock package order changed")
    for v1_package, v2_package in zip(v1_packages, v2_packages, strict=True):
        v1_package = _require_mapping(v1_package, "probe v1 lock package")
        v2_package = _require_mapping(v2_package, "probe v2 lock package")
        name = v1_package.get("name")
        if name != v2_package.get("name"):
            raise ProbeTrainingV2ContractError("probe lock package identity changed")
        if name == "numpy":
            if (
                v1_package.get("version") != "2.2.6"
                or v2_package.get("version") != "2.3.1"
                or set(v1_package) != set(v2_package)
            ):
                raise ProbeTrainingV2ContractError("NumPy lock stanza shape differs")
            v1_stable = {
                key: value
                for key, value in v1_package.items()
                if key not in {"version", "sdist", "wheels"}
            }
            v2_stable = {
                key: value
                for key, value in v2_package.items()
                if key not in {"version", "sdist", "wheels"}
            }
            if canonical_json_bytes(v1_stable) != canonical_json_bytes(v2_stable):
                raise ProbeTrainingV2ContractError(
                    "NumPy dependency edges or source changed"
                )
        elif name == "agent-tool-reliability-probe-environment":
            if canonical_json_bytes(
                _normalize_numpy_requirement(v1_package)
            ) != canonical_json_bytes(_normalize_numpy_requirement(v2_package)):
                raise ProbeTrainingV2ContractError(
                    "probe root package edges or metadata changed"
                )
        elif canonical_json_bytes(v1_package) != canonical_json_bytes(v2_package):
            raise ProbeTrainingV2ContractError(
                f"non-NumPy lock stanza changed: {name}"
            )


def capture_probe_v2_environment(
    *,
    v1_project_path: Path,
    v1_uv_lock_path: Path,
    v1_python_version_path: Path,
    v2_project_path: Path,
    v2_uv_lock_path: Path,
    v2_python_version_path: Path,
) -> dict[str, Any]:
    """Capture the isolated v2 lock and prove its NumPy-only semantic delta."""

    paths = (
        (
            v1_project_path,
            PROBE_V1_PROJECT_RELATIVE_PATH,
            EXPECTED_PROBE_V1_PROJECT_SHA256,
            531,
            "probe v1 project",
        ),
        (
            v1_uv_lock_path,
            PROBE_V1_UV_LOCK_RELATIVE_PATH,
            EXPECTED_PROBE_V1_UV_LOCK_SHA256,
            7_617,
            "probe v1 uv.lock",
        ),
        (
            v1_python_version_path,
            PROBE_V1_PYTHON_VERSION_RELATIVE_PATH,
            EXPECTED_PYTHON_VERSION_SHA256,
            8,
            "probe v1 Python pin",
        ),
        (
            v2_project_path,
            PROBE_V2_PROJECT_RELATIVE_PATH,
            EXPECTED_PROBE_V2_PROJECT_SHA256,
            531,
            "probe v2 project",
        ),
        (
            v2_uv_lock_path,
            PROBE_V2_UV_LOCK_RELATIVE_PATH,
            EXPECTED_PROBE_V2_UV_LOCK_SHA256,
            7_934,
            "probe v2 uv.lock",
        ),
        (
            v2_python_version_path,
            PROBE_V2_PYTHON_VERSION_RELATIVE_PATH,
            EXPECTED_PYTHON_VERSION_SHA256,
            8,
            "probe v2 Python pin",
        ),
    )
    for path, relative, digest, size, label in paths:
        fixed = require_fixed_project_path(
            path,
            project_root=PROJECT_ROOT,
            expected_relative_path=relative,
            label=label,
        )
        if (
            not fixed.is_file()
            or fixed.is_symlink()
            or fixed.stat().st_size != size
            or sha256_file(fixed) != digest
        ):
            raise ProbeTrainingV2ContractError(f"{label} fixed bytes differ")
    v1_dependencies, v1_versions, v1_project, v1_lock = _parse_environment_files(
        project_path=v1_project_path,
        uv_lock_path=v1_uv_lock_path,
        python_version_path=v1_python_version_path,
        label="probe v1 environment",
    )
    v2_dependencies, v2_versions, v2_project, v2_lock = _parse_environment_files(
        project_path=v2_project_path,
        uv_lock_path=v2_uv_lock_path,
        python_version_path=v2_python_version_path,
        label="probe v2 environment",
    )
    _validate_numpy_only_environment_delta(
        v1_project=v1_project,
        v2_project=v2_project,
        v1_lock=v1_lock,
        v2_lock=v2_lock,
    )
    numpy_v2 = next(
        item
        for item in v2_lock["package"]
        if isinstance(item, Mapping) and item.get("name") == "numpy"
    )
    expected_wheel = {
        "hash": (
            "sha256:0bb3a4a61e1d327e035275d2a993c96fa786e4913aa089843e6a2d9dd205c66a"
        ),
        "size": 5_378_989,
        "url": (
            "https://files.pythonhosted.org/packages/7d/31/"
            "6e35a247acb1bfc19226791dfc7d4c30002cd4e620e11e58b0ddf836fe52/"
            "numpy-2.3.1-cp311-cp311-macosx_14_0_arm64.whl"
        ),
    }
    wheels = numpy_v2.get("wheels")
    if not isinstance(wheels, list) or not any(
        isinstance(item, Mapping)
        and all(item.get(key) == expected for key, expected in expected_wheel.items())
        for item in wheels
    ):
        raise ProbeTrainingV2ContractError("required NumPy arm64 wheel differs")
    if v1_versions != EXPECTED_PROBE_V1_PACKAGE_VERSIONS:
        raise ProbeTrainingV2ContractError("probe v1 package versions differ")
    if v2_versions != EXPECTED_PROBE_V2_PACKAGE_VERSIONS:
        raise ProbeTrainingV2ContractError("probe v2 package versions differ")
    if {
        key: value for key, value in v1_versions.items() if key != "numpy"
    } != {key: value for key, value in v2_versions.items() if key != "numpy"}:
        raise ProbeTrainingV2ContractError("a non-NumPy package changed")
    if set(v1_versions) != set(v2_versions) or (
        v1_versions["numpy"], v2_versions["numpy"]
    ) != ("2.2.6", "2.3.1"):
        raise ProbeTrainingV2ContractError("NumPy-only environment delta differs")
    for section in ("name", "version", "description", "requires-python"):
        if v1_project["project"].get(section) != v2_project["project"].get(section):
            raise ProbeTrainingV2ContractError("probe project metadata changed")
    if v1_project.get("tool") != v2_project.get("tool"):
        raise ProbeTrainingV2ContractError("probe uv policy changed")
    v1_names = [item.get("name") for item in v1_lock["package"]]
    v2_names = [item.get("name") for item in v2_lock["package"]]
    if v1_names != v2_names:
        raise ProbeTrainingV2ContractError("probe lock package order changed")
    return {
        "change": {
            "allowed_dependency_change_count": 1,
            "from": "numpy==2.2.6",
            "non_numpy_direct_versions_unchanged": True,
            "package_names_and_dependency_edges_unchanged": True,
            "to": "numpy==2.3.1",
        },
        "direct_dependencies": v2_dependencies,
        "direct_package_versions": v2_versions,
        "execution": {
            "command_prefix": (
                "uv run --project environments/probe_v2 --locked --offline "
                "--no-build --python 3.11.15"
            ),
            "no_build": True,
            "package_project": False,
            "platform_machine": "arm64",
            "python": "3.11.15",
            "sys_platform": "darwin",
            "uv": "0.11.19",
        },
        "installed_numpy_wheel_required": {
            "sha256": (
                "0bb3a4a61e1d327e035275d2a993c96fa786e4913aa089843e6a2d9dd205c66a"
            ),
            "size_bytes": 5_378_989,
            "tag": "cp311-cp311-macosx_14_0_arm64",
        },
        "project": _reference(
            PROBE_V2_PROJECT_RELATIVE_PATH,
            EXPECTED_PROBE_V2_PROJECT_SHA256,
            531,
        ),
        "python_version": _reference(
            PROBE_V2_PYTHON_VERSION_RELATIVE_PATH,
            EXPECTED_PYTHON_VERSION_SHA256,
            8,
        ),
        "requires_python": "==3.11.15",
        "uv_lock": _reference(
            PROBE_V2_UV_LOCK_RELATIVE_PATH,
            EXPECTED_PROBE_V2_UV_LOCK_SHA256,
            7_934,
        ),
    }


def capture_probe_training_v2_contract_implementation(
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    """Hash the two fixed metadata-only authoring files."""

    if tuple(sorted(paths)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeTrainingV2ContractError("v2 contract implementation inventory differs")
    files: dict[str, str] = {}
    for relative in EXPECTED_IMPLEMENTATION_PATHS:
        path = paths[relative]
        if not isinstance(path, Path):
            raise ProbeTrainingV2ContractError(
                f"v2 implementation path is invalid: {relative}"
            )
        fixed = require_fixed_project_path(
            path,
            project_root=PROJECT_ROOT,
            expected_relative_path=relative,
            label=f"v2 contract implementation {relative}",
        )
        if not fixed.is_file() or fixed.is_symlink():
            raise ProbeTrainingV2ContractError(
                f"v2 contract implementation is missing: {relative}"
            )
        files[relative] = sha256_file(fixed)
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def assert_probe_training_v2_contract_implementation_unchanged(
    paths: Mapping[str, Path], expected: Mapping[str, Any]
) -> None:
    if canonical_json_bytes(
        capture_probe_training_v2_contract_implementation(paths)
    ) != canonical_json_bytes(expected):
        raise ProbeTrainingV2ContractError(
            "v2 contract implementation changed during derivation"
        )


def _v1_protocol_sections(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    v1 = _load_verified_v1_contract(project_root)
    return {
        key: json.loads(canonical_json_bytes(v1[key]).decode("utf-8"))
        for key in _V1_POLICY_KEYS
        if key != "input_anchor"
    }


def _failure_justification() -> dict[str, Any]:
    return {
        "allowed_remediation": {
            "dependency": "numpy",
            "from_version": "2.2.6",
            "reason": (
                "fixed diagnostic localized a RuntimeWarning to classifier_fit "
                "at sklearn/_linear_loss.py matrix multiplication; a precontract "
                "identity matmul reproduced spurious warnings under NumPy 2.2.6"
            ),
            "to_version": "2.3.1",
        },
        "diagnostic_fact": {
            "category": "builtins.RuntimeWarning",
            "message_exact": EXPECTED_WARNING_MESSAGE,
            "message_sha256": EXPECTED_WARNING_MESSAGE_SHA256,
            "operation": "classifier_fit",
            "source_line": 219,
            "source_path_normalized": EXPECTED_WARNING_SOURCE_PATH,
        },
        "epistemic_boundary": {
            "diagnostic_classifier_fit_matmul_warning_localized": True,
            "diagnostic_support_for_runtime_anomaly_is_strong": True,
            "m4_accelerate_low_level_root_cause_established": False,
            "original_v1_exact_warning_cause_established": False,
            "paper_result_matching_used_as_justification": False,
            "validation_performance_observed": False,
        },
        "failure_informed_not_result_tuned": True,
        "historical_reference_keys": [
            "linear_probe_v1_contract",
            "linear_probe_v1_failure_evidence",
            "linear_probe_v1_marker",
            "warning_diagnostic_contract",
            "warning_diagnostic_report",
            "warning_diagnostic_evidence",
        ],
        "official_primary_sources": [
            {
                "claim": (
                    "NumPy issue 28687 reports that identity(15) matmul on "
                    "macOS M4 emits divide-by-zero, overflow, and invalid-value "
                    "RuntimeWarnings while identity(14) does not"
                ),
                "local_production_cause_established": False,
                "source_kind": "official-numpy-github-issue",
                "url": "https://github.com/numpy/numpy/issues/28687",
            },
            {
                "claim": (
                    "NumPy 2.3.1 release notes list a fix for Accelerate "
                    "runtime warnings on M4 hardware and include backport PR 29235"
                ),
                "local_production_cause_established": False,
                "source_kind": "official-numpy-release-notes",
                "url": "https://numpy.org/doc/stable/release/2.3.1-notes.html",
            },
        ],
        "source_handling": {
            "checked_before_contract_freeze": True,
            "network_refetch_during_offline_author_or_verify_allowed": False,
            "source_claims_are_justification_not_local_cause_proof": True,
        },
    }


def _change_control() -> dict[str, Any]:
    return {
        "allowed_scientific_runtime_change_count": 1,
        "allowed_scientific_runtime_change_exact": (
            "numpy==2.2.6-to-numpy==2.3.1"
        ),
        "candidate_grid_unchanged": True,
        "classifier_unchanged": True,
        "data_and_id_partitions_unchanged": True,
        "evaluation_and_selection_unchanged": True,
        "feature_bytes_and_representation_unchanged": True,
        "no_refit_and_test_boundary_unchanged": True,
        "non_numpy_dependencies_unchanged": True,
        "numpy_release_contains_other_changes": True,
        "causal_attribution_to_specific_upstream_code_change_established": False,
        "persistence_schema_unchanged": True,
        "preprocessing_and_scaler_unchanged": True,
        "runtime_warning_policy_unchanged": True,
        "single_change_means_one_package_version_variable_not_one_upstream_code_hunk": (
            True
        ),
        "source_change_after_preregistration_requires_new_contract": True,
        "versioned_namespace_contract_runner_and_provenance_changes_are_bookkeeping": (
            True
        ),
        "v1_inherited_policy_sections_sha256": (
            EXPECTED_V1_INHERITED_POLICY_SHA256
        ),
    }


def _runtime_policy() -> dict[str, Any]:
    return {
        "blas_lapack": "Apple Accelerate",
        "environment_variables": {
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONHASHSEED": "17",
            "VECLIB_MAXIMUM_THREADS": "1",
        },
        "machine_model": "Apple M4 Max",
        "network_access_allowed": False,
        "offline": True,
        "packages": dict(EXPECTED_PROBE_V2_PACKAGE_VERSIONS),
        "platform_machine": "arm64",
        "python": "3.11.15",
        "sys_platform": "darwin",
        "threadpools": [
            {
                "architecture": None,
                "internal_api": "openmp",
                "num_threads": 1,
                "prefix": "libomp",
                "user_api": "openmp",
                "version": None,
            }
        ],
        "uv": "0.11.19",
    }


def _preflight_protocol() -> dict[str, Any]:
    return {
        "attempt": {
            "attempt_limit": 1,
            "automatic_retry_allowed": False,
            "manual_retry_allowed": False,
            "preflight_executed_during_contract_authoring_or_verification": False,
            "relationship_to_production": (
                "mandatory-one-shot-gate-before-production-attempt-marker"
            ),
        },
        "checks": {
            "all_finite_required": True,
            "dtype_required": "float64",
            "exact_identity_comparator": "numpy.array_equal",
            "exact_identity_required": True,
            "shape_required": [15, 15],
            "warning_count_required": 0,
        },
        "failure_policy": {
            "any_warning_category_is_fatal": True,
            "first_warning_capture_only_then_stop": True,
            "preflight_failure_is_terminal_for_v2": True,
            "production_attempt_marker_allowed_after_failure": False,
            "result_mismatch_is_fatal": True,
            "retry_requires_new_contract_version": True,
            "unexpected_exception_leaves_durable_orphan_and_blocks_retry": True,
            "warning_suppression_allowed": False,
        },
        "operation": {
            "call_count": 1,
            "left_operand": "numpy.identity(15,dtype=numpy.float64)",
            "operator": "numpy.matmul-via-at",
            "result_use": "fixed-aggregate-checks-only",
            "right_operand": "numpy.identity(15,dtype=numpy.float64)",
            "warning_capture": {
                "display_origin_fields_used": ["filename", "lineno"],
                "first_warning_hook_raises_private_terminal_sentinel": True,
                "hook_signature": (
                    "showwarning(message,category,filename,lineno,file=None,line=None)"
                ),
                "record_and_continue_allowed": False,
                "source_is_traceback_exception_origin": False,
                "source_is_warnings_showwarning_display_origin": True,
                "warning_filter": "always-for-every-Warning-subclass",
                "warning_hook_installed_before_identity-allocation": True,
                "warning_ignored_or_suppressed": False,
            },
        },
        "persistence": {
            "array_or_per_element_value_persisted": False,
            "elapsed_or_resource_timing_persisted": False,
            "fixed_aggregate_boolean_checks_only": True,
            "raw_text_or_production_data_persisted": False,
        },
        "required_runner_synthetic_tests": [
            "stacklevel-display-origin-preserved",
            "first-warning-terminal-no-second-operation",
            "warning-free-exact-identity-pass",
            "warning-free-result-mismatch-terminal",
        ],
    }


def _fixed_paths() -> dict[str, Any]:
    return {
        "preflight": {
            "candidate_directory": PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH,
            "candidate_report": PREFLIGHT_CANDIDATE_REPORT_RELATIVE_PATH,
            "final_directory": PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH,
            "final_report": PREFLIGHT_FINAL_REPORT_RELATIVE_PATH,
            "marker": PREFLIGHT_MARKER_RELATIVE_PATH,
            "tracked_evidence": PREFLIGHT_EVIDENCE_RELATIVE_PATH,
        },
        "production": {
            "candidate_checkpoint": PRODUCTION_CANDIDATE_CHECKPOINT_RELATIVE_PATH,
            "candidate_directory": PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH,
            "candidate_report": PRODUCTION_CANDIDATE_REPORT_RELATIVE_PATH,
            "final_checkpoint": PRODUCTION_FINAL_CHECKPOINT_RELATIVE_PATH,
            "final_directory": PRODUCTION_FINAL_DIRECTORY_RELATIVE_PATH,
            "final_report": PRODUCTION_FINAL_REPORT_RELATIVE_PATH,
            "marker": PRODUCTION_MARKER_RELATIVE_PATH,
            "tracked_evidence": PRODUCTION_EVIDENCE_RELATIVE_PATH,
        },
    }


def _marker_lifecycle() -> dict[str, Any]:
    return {
        "candidate_directory_presence_is_no_retry_signal": True,
        "complete_payload_file_fsync_and_strict_verify_before_marker_unlink": True,
        "existing_distinct_leaf_never_overwritten": True,
        "final_directory_created_by_single_no_replace_directory_rename": True,
        "marker_reference_in_terminal_artifacts_is_historical": True,
        "marker_unlink_does_not_rearm_retry": True,
        "parent_directory_fsync_after_publish": True,
        "post_unlink_candidate_directory_fsync": True,
        "preflight_candidate_inventory_after_marker": ["attempt.v2.json"],
        "preflight_candidate_inventory_before_marker_unlink": [
            "attempt.v2.json",
            "preflight.v2.json",
        ],
        "preflight_final_inventory": ["preflight.v2.json"],
        "production_candidate_inventory_after_marker": ["attempt.v2.json"],
        "production_candidate_inventory_before_marker_unlink": [
            "attempt.v2.json",
            "checkpoint.v2.safetensors",
            "report.v2.json",
        ],
        "production_final_inventory": [
            "checkpoint.v2.safetensors",
            "report.v2.json",
        ],
        "symlink_components_forbidden": True,
        "tracked_evidence_written_last": True,
    }


def _attempt_protocol() -> dict[str, Any]:
    return {
        "attempt_limit": {
            "automatic_retry_allowed": False,
            "manual_retry_allowed": False,
            "production_attempts": 1,
            "retry_after_any_armed_marker_requires_new_contract": True,
        },
        "execution_binding": {
            "exact_planned_file_inventory": list(PLANNED_NUMERIC_RUNNER_PATHS),
            "future_runner_hashes_not_observed_at_preregistration": True,
            "hash_all_runner_files_before_each_marker_and_after_numeric_path": True,
            "hashes_bound_in_markers_reports_and_evidence": True,
            "runner_implemented_only_after_contract_freeze": True,
            "source_change_after_marker": "fatal-no-retry",
        },
        "fixed_paths": _fixed_paths(),
        "marker_lifecycle": _marker_lifecycle(),
        "preregistration_commit_gate": {
            "commit_must_predate_every_numeric_preflight_operation": True,
            "contract_authoring_cannot_fill_future_commit_identity": True,
            "exact_files_required_in_preregistration_tree": [
                CONTRACT_RELATIVE_PATH,
                "scripts/prepare_probe_training_v2.py",
                "src/agent_tool_reliability/evaluation/probe_training_contract_v2.py",
                PROBE_V2_PROJECT_RELATIVE_PATH,
                PROBE_V2_PYTHON_VERSION_RELATIVE_PATH,
                PROBE_V2_UV_LOCK_RELATIVE_PATH,
            ],
            "git_object_format": "sha1-lowercase-40-hex",
            "planned_numeric_runner_paths_absent_in_preregistration_tree": True,
            "preflight_marker_binds_preregistration_commit_and_tree": True,
            "preflight_report_and_evidence_repeat_exact_git_provenance": True,
            "preregistration_commit_is_ancestor_of_execution_commit": True,
            "preregistration_tree_bytes_must_match_current_contract_and_env": True,
            "production_marker_reverifies_and_repeats_exact_git_provenance": True,
            "runner_execution_commit_is_later_and_separately_anchored": True,
            "tracked_worktree_must_be_clean_before_each_marker": True,
        },
        "preflight_state_machine": {
            "absent": (
                "verify-exact-runtime-identity-then-arm-durable-preflight-marker-"
                "before-identity-matmul"
            ),
            "candidate_or_partial": "terminal-blocked-no-retry",
            "failed_final": "terminal-failed-production-marker-forbidden",
            "final_report_and_evidence_complete": "verify-and-no-op",
            "final_report_without_evidence": "finalize-evidence-only-no-reexecution",
            "passed_final": "production-marker-eligible-after-strict-verification",
            "terminal_outcomes": [
                "preflight-passed",
                "preflight-failed-warning",
                "preflight-failed-result",
            ],
        },
        "production_gate": {
            "preflight_contract_and_environment_match_required": True,
            "preflight_final_inventory_report_only_required": True,
            "preflight_outcome_required": "preflight-passed",
            "preflight_report_and_evidence_strict_verification_required": True,
            "production_marker_before_preflight_pass_allowed": False,
            "runtime_identity_reverified_before_production_marker": True,
        },
        "runtime_gate": {
            "preflight_marker_requires_exact_runtime_policy": True,
            "preflight_report_and_evidence_repeat_exact_runtime_identity": True,
            "production_marker_requires_fresh_exact_runtime_policy_check": True,
            "production_report_and_evidence_repeat_exact_runtime_identity": True,
            "runtime_mismatch_before_marker_is_fatal_without_arming_attempt": True,
        },
        "production_warning_policy": {
            "all_warning_subclasses_fatal": True,
            "candidate_skip_after_warning_allowed": False,
            "first_warning_terminates_numeric_path": True,
            "scope": (
                "every-scaler-fit-transform-classifier-fit-predict-metric-"
                "state-validation-and-strict-replay-numeric-operation"
            ),
            "warning_after_marker_leaves_terminal-no-retry-candidate": True,
            "warning_filter_or_suppression_allowed": False,
        },
        "production_state_machine": {
            "absent_after_passed_preflight": (
                "arm-durable-production-marker-before-scaler-fit"
            ),
            "candidate_or_partial": "terminal-blocked-no-retry",
            "final_bundle_and_evidence_complete": "verify-and-no-op",
            "final_bundle_without_evidence": "finalize-evidence-only-no-fit",
            "marker_or_numeric_failure": (
                "preserve-candidate-and-marker-no-retry-new-failure-protocol-required"
            ),
        },
    }


def _preflight_result_contract() -> dict[str, Any]:
    return {
        "attempt_marker": {
            "exact_fields": [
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
            ],
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_number": 1,
                "attempt_version": 2,
                "scope": "phase1h-qwen3-linear-probe-preflight-attempt-v2",
                "status": "preflight_boundary_armed",
            },
            "runtime_identity_must_equal_common_exact_value": True,
        },
        "boundaries": {
            "array_or_per_element_value_persisted": False,
            "elapsed_or_resource_timing_persisted": False,
            "official_test_rows_accessed": False,
            "production_data_loaded": False,
            "production_marker_armed": False,
            "project_metric_api_called": False,
            "scaler_or_classifier_fit_called": False,
        },
        "checks_exact_fields": [
            "all_finite",
            "dtype_is_float64",
            "exact_identity",
            "shape_is_15_by_15",
            "warning_count",
        ],
        "local_report": {
            "exact_top_level_fields": [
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
            ],
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_number": 1,
                "preflight_version": 2,
                "scope": "phase1h-qwen3-linear-probe-preflight-result-v2",
                "status": "complete",
            },
            "runtime_identity_must_equal_common_exact_value": True,
        },
        "outcomes": {
            "preflight-failed-result": {
                "at_least_one_false_required_among": [
                    "all_finite",
                    "dtype_is_float64",
                    "exact_identity",
                    "shape_is_15_by_15",
                ],
                "all_listed_checks_true_is_invalid": True,
                "exact_fields": ["checks", "kind", "operation"],
                "kind": "preflight-failed-result",
                "operation": "numpy.identity15-matmul-identity15",
                "warning_count_must_equal_zero": True,
            },
            "preflight-failed-warning": {
                "exact_fields": ["kind", "operation", "warning"],
                "kind": "preflight-failed-warning",
                "operation": "numpy.identity15-matmul-identity15",
                "warning_metadata_exact_fields": [
                    "category",
                    "message_exact",
                    "message_sha256",
                    "source_line",
                    "source_path_normalized",
                ],
            },
            "preflight-passed": {
                "checks": {
                    "all_finite": True,
                    "dtype_is_float64": True,
                    "exact_identity": True,
                    "shape_is_15_by_15": True,
                    "warning_count": 0,
                },
                "exact_fields": ["checks", "kind", "operation"],
                "kind": "preflight-passed",
                "operation": "numpy.identity15-matmul-identity15",
            },
        },
        "tracked_evidence": {
            "exact_top_level_fields": [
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
            ],
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_number": 1,
                "evidence_version": 2,
                "scope": "phase1h-qwen3-linear-probe-preflight-evidence-v2",
                "status": "recorded",
            },
            "outcome_and_boundaries_identical_to_local_report": True,
            "runtime_identity_must_equal_common_exact_value": True,
            "written_only_after_final_report": True,
        },
    }


def _production_result_contract() -> dict[str, Any]:
    metric_fields = [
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
    ]
    return {
        "attempt_marker": {
            "exact_fields": [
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
            ],
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "attempt_number": 1,
                "attempt_version": 2,
                "scope": "phase1h-qwen3-linear-probe-attempt-v2",
                "status": "fit_boundary_armed",
            },
            "runtime_identity_must_equal_common_exact_value": True,
        },
        "checkpoint": {
            "format": "safetensors-no-pickle-or-joblib",
            "metadata_empty": True,
            "reference_exact_fields": [
                "file_sha256",
                "relative_path",
                "semantic_sha256",
                "size_bytes",
            ],
            "tensor_schema": {
                "candidate_coefficients": {"dtype": "float64", "shape": [6, 59392]},
                "candidate_intercepts": {"dtype": "float64", "shape": [6]},
                "candidate_n_iter": {"dtype": "int64", "shape": [6]},
                "classes": {"dtype": "int64", "shape": [2]},
                "scaler_mean": {"dtype": "float64", "shape": [59392]},
                "scaler_n_samples_seen": {"dtype": "int64", "shape": []},
                "scaler_scale": {"dtype": "float64", "shape": [59392]},
                "scaler_var": {"dtype": "float64", "shape": [59392]},
            },
        },
        "local_report": {
            "candidate_exact_fields": [
                "c",
                "candidate_index",
                "n_iter",
                "train_metrics",
                "validation_auroc_q12",
                "validation_log_loss_q12",
                "validation_metrics",
            ],
            "candidate_count": 6,
            "exact_top_level_fields": [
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
            ],
            "fixed_boundaries": {
                "final_refit_performed": False,
                "official_test_rows_accessed": False,
                "predictions_persisted": False,
                "probe_training_performed": True,
                "raw_text_persisted": False,
                "strict_replay_uses_saved_parameters_without_fit": True,
            },
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "report_version": 2,
                "scope": "phase1h-qwen3-linear-probe-report-v2",
                "status": "complete",
            },
            "fixed_persistence": {
                "candidate_parameter_sets_persisted": 6,
                "checkpoint_format": "safetensors-no-pickle-or-joblib",
                "metadata_empty": True,
                "per_row_values_persisted": False,
                "single_train_fitted_scaler_persisted": True,
            },
            "metric_exact_fields": metric_fields,
            "runtime_identity_must_equal_common_exact_value": True,
            "selection_exact_fields": [
                "selected_c",
                "selected_candidate_index",
                "validation_auroc_q12",
                "validation_log_loss_q12",
            ],
            "split_evaluation_exact_fields": ["overall", "subgroups"],
            "subgroup_exact_fields": ["dimension", "metrics", "value"],
        },
        "tracked_evidence": {
            "candidate_metric_exact_fields": [
                "c",
                "candidate_index",
                "validation_auroc_q12",
                "validation_log_loss_q12",
            ],
            "candidate_metric_count": 6,
            "exact_top_level_fields": [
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
            ],
            "fixed_boundaries": {
                "final_refit_performed": False,
                "official_test_rows_accessed": False,
                "per_row_values_persisted": False,
                "strict_replay_verified": True,
            },
            "fixed_identity": {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "evidence_version": 2,
                "scope": "phase1h-qwen3-linear-probe-evidence-v2",
                "status": "verified_complete",
            },
            "local_bundle_exact_fields": ["checkpoint", "report"],
            "runtime_identity_must_equal_common_exact_value": True,
            "selection_exact_fields": ["selected_c", "selected_candidate_index"],
            "written_only_after_final_bundle": True,
        },
    }


def _result_contract() -> dict[str, Any]:
    return {
        "common": {
            "dataset_anchor_exact_fields": [
                "excluded_development_smoke_count",
                "semantic_sha256",
                "source_row_count",
                "train",
                "unresolved_null_count",
                "validation",
            ],
            "execution_anchors_exact_fields": [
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
            ],
            "file_reference_exact_fields": [
                "file_sha256",
                "relative_path",
                "semantic_sha256",
                "size_bytes",
            ],
            "forbidden_field_names_recursive": sorted(_RESULT_FORBIDDEN_KEYS),
            "git_provenance_exact_fields": [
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
            ],
            "git_provenance_value_constraints": {
                "contract_and_environment_bytes_match_preregistration_tree": True,
                "planned_runner_paths_absent_in_preregistration_tree": True,
                "preregistration_is_ancestor_of_execution": True,
                "tracked_worktree_clean": True,
            },
            "historical_marker_reference_exact_fields": [
                "file_sha256",
                "relative_path",
                "semantic_sha256",
                "status",
            ],
            "preflight_gate_reference_exact_fields": [
                "evidence",
                "outcome",
                "report",
            ],
            "runtime_identity_exact_fields": [
                "blas_lapack",
                "environment_variables",
                "machine_model",
                "network_access_allowed",
                "offline",
                "packages",
                "platform_machine",
                "python",
                "sys_platform",
                "threadpools",
                "uv",
            ],
            "runtime_identity_exact_value": _runtime_policy(),
            "runtime_identity_must_equal_contract_runtime_policy": True,
            "semantic_hash_rule": (
                "sha256-canonical-json-object-with-semantic-sha256-field-omitted"
            ),
            "split_dataset_anchor_exact_fields": [
                "assigned_count",
                "binary_valid_count",
                "feature_payload_sha256",
                "id_array_sha256",
                "id_label_pairs_sha256",
                "label_payload_sha256",
            ],
            "timing_or_rss_fields_allowed": False,
            "undefined_reasons_policy": {
                "allowed_metric_keys": [
                    "auroc",
                    "balanced_accuracy",
                    "f1",
                    "precision",
                    "recall",
                    "specificity",
                ],
                "allowed_reason_values": [
                    "undefined-one-class-subgroup",
                    "undefined-zero-denominator",
                ],
                "extra_keys_allowed": False,
                "reason_present_iff_corresponding_metric_is_null": True,
            },
            "warning_metadata_policy": {
                "absolute_source_paths_allowed": False,
                "category_is_module_qualified_class_name": True,
                "control_characters_or_newlines_allowed": False,
                "message_maximum_utf8_bytes": 2048,
                "message_sha256_required": True,
                "source_line_is_positive_integer": True,
                "source_path_must_be_normalized": True,
            },
        },
        "preflight": _preflight_result_contract(),
        "production": _production_result_contract(),
    }


def _fixed_contract_sections() -> dict[str, Any]:
    return {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "attempt_protocol": _attempt_protocol(),
        "authoring_boundary": {
            "feature_tensor_values_decoded": False,
            "identity_matmul_preflight_executed": False,
            "model_or_scaler_fit_called": False,
            "network_access_allowed": False,
            "numeric_packages_imported": False,
            "official_test_rows_accessed": False,
            "prediction_api_called": False,
            "project_metric_api_called": False,
            "preregistration_git_commit_existed_at_contract_authoring": False,
            "subprocess_execution_allowed": False,
        },
        "change_control": _change_control(),
        "failure_justification": _failure_justification(),
        "preflight": _preflight_protocol(),
        "preregistration_boundary": {
            "diagnostic_warning_metadata_already_observed": True,
            "failure_and_diagnostic_informed": True,
            "label_distribution_already_observed": True,
            "validation_metric_blind_not_label_or_failure_blind": True,
            "result_matching_or_post_hoc_paper_number_tuning_allowed": False,
            "v1_candidate_zero_fit_call_already_observed": True,
            "v1_overwrite_or_retry_allowed": False,
            "v1_train_or_validation_performance_already_observed": False,
            "v2_candidate_fit_already_observed": False,
            "v2_identity_preflight_already_observed": False,
            "v2_predictions_already_observed": False,
            "v2_train_or_validation_metrics_already_observed": False,
            "v2_warning_outcome_already_observed": False,
        },
        "result_contract": _result_contract(),
        "runtime_policy": _runtime_policy(),
        **_v1_protocol_sections(),
    }


def _expected_toolchain(environment: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "materialization_root_environment": {
            "role": "verify-frozen-phase1g-inputs-only",
            "uv_lock": _reference(
                ROOT_UV_LOCK_RELATIVE_PATH,
                EXPECTED_ROOT_UV_LOCK_SHA256,
                59_475,
            ),
        },
        "probe_v1_failure_runtime": {
            "direct_package_versions": dict(EXPECTED_PROBE_V1_PACKAGE_VERSIONS),
            "project": _reference(
                PROBE_V1_PROJECT_RELATIVE_PATH,
                EXPECTED_PROBE_V1_PROJECT_SHA256,
                531,
            ),
            "python_version": _reference(
                PROBE_V1_PYTHON_VERSION_RELATIVE_PATH,
                EXPECTED_PYTHON_VERSION_SHA256,
                8,
            ),
            "role": "historical-failed-v1-and-diagnostic-runtime-only",
            "uv_lock": _reference(
                PROBE_V1_UV_LOCK_RELATIVE_PATH,
                EXPECTED_PROBE_V1_UV_LOCK_SHA256,
                7_617,
            ),
        },
        "probe_v2_planned_runtime": json.loads(
            canonical_json_bytes(environment).decode("utf-8")
        ),
        "root_v1_and_v2_locks_have_distinct_roles": True,
    }


def _walk_contract_safety(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower() in _CONTRACT_FORBIDDEN_KEYS:
        raise ProbeTrainingV2ContractError(f"contract contains forbidden key: {key}")
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise ProbeTrainingV2ContractError("contract key must be text")
            _walk_contract_safety(child, key=child_key)
    elif isinstance(value, list):
        if len(value) > 64:
            raise ProbeTrainingV2ContractError("contract array is unexpectedly large")
        for child in value:
            _walk_contract_safety(child)
    elif value is not None and type(value) not in {str, int, float, bool}:
        raise ProbeTrainingV2ContractError("contract value type is unsafe")
    elif type(value) is float and not math.isfinite(value):
        raise ProbeTrainingV2ContractError("contract contains a non-finite number")


def validate_probe_training_v2_result_json_safety(
    value: Any, *, key: str | None = None
) -> None:
    """Reject raw/per-row/state fields from future report/evidence JSON.

    Checkpoint tensor names are intentionally outside this validator: they are
    permitted only inside the separately validated safetensors checkpoint, not
    as keys in persisted JSON reports or tracked evidence.
    """

    if key is not None and key.lower() in _RESULT_FORBIDDEN_KEYS:
        raise ProbeTrainingV2ContractError(
            f"persisted v2 result JSON contains forbidden key: {key}"
        )
    if isinstance(value, Mapping):
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise ProbeTrainingV2ContractError(
                    "persisted v2 result JSON key must be text"
                )
            validate_probe_training_v2_result_json_safety(child, key=child_key)
    elif isinstance(value, list):
        for child in value:
            validate_probe_training_v2_result_json_safety(child)
    elif value is not None and type(value) not in {str, int, float, bool}:
        raise ProbeTrainingV2ContractError(
            "persisted v2 result JSON value type is unsafe"
        )
    elif type(value) is float and not math.isfinite(value):
        raise ProbeTrainingV2ContractError(
            "persisted v2 result JSON contains a non-finite number"
        )


def _validate_implementation(value: Any) -> None:
    implementation = _require_mapping(value, "v2 contract implementation")
    _require_exact_keys(
        implementation, {"files", "files_sha256"}, "v2 contract implementation"
    )
    files = _require_mapping(implementation.get("files"), "implementation files")
    if tuple(sorted(files)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeTrainingV2ContractError("implementation inventory differs")
    for path, digest in files.items():
        if type(path) is not str:
            raise ProbeTrainingV2ContractError("implementation path must be text")
        _require_sha256(digest, f"implementation hash {path}")
    if implementation.get("files_sha256") != sha256_bytes(
        canonical_json_bytes(files)
    ):
        raise ProbeTrainingV2ContractError("implementation aggregate hash differs")
    current = capture_probe_training_v2_contract_implementation(
        {
            relative: PROJECT_ROOT / relative
            for relative in EXPECTED_IMPLEMENTATION_PATHS
        }
    )
    if canonical_json_bytes(implementation) != canonical_json_bytes(current):
        raise ProbeTrainingV2ContractError(
            "implementation hashes do not match fixed current files"
        )


def _capture_current_environment() -> dict[str, Any]:
    return capture_probe_v2_environment(
        v1_project_path=PROJECT_ROOT / PROBE_V1_PROJECT_RELATIVE_PATH,
        v1_uv_lock_path=PROJECT_ROOT / PROBE_V1_UV_LOCK_RELATIVE_PATH,
        v1_python_version_path=(
            PROJECT_ROOT / PROBE_V1_PYTHON_VERSION_RELATIVE_PATH
        ),
        v2_project_path=PROJECT_ROOT / PROBE_V2_PROJECT_RELATIVE_PATH,
        v2_uv_lock_path=PROJECT_ROOT / PROBE_V2_UV_LOCK_RELATIVE_PATH,
        v2_python_version_path=(
            PROJECT_ROOT / PROBE_V2_PYTHON_VERSION_RELATIVE_PATH
        ),
    )


def build_probe_training_v2_contract(
    *,
    input_anchors: Mapping[str, Any],
    implementation: Mapping[str, Any],
    probe_v2_environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a complete v2 contract without executing a numeric operation."""

    _validate_implementation(implementation)
    current_input = verify_probe_training_v2_inputs(project_root=PROJECT_ROOT)
    if canonical_json_bytes(input_anchors) != canonical_json_bytes(current_input):
        raise ProbeTrainingV2ContractError("v2 predecessor input anchors differ")
    current_environment = _capture_current_environment()
    if canonical_json_bytes(probe_v2_environment) != canonical_json_bytes(
        current_environment
    ):
        raise ProbeTrainingV2ContractError("probe v2 environment capture differs")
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
        "toolchain": _expected_toolchain(probe_v2_environment),
        **_fixed_contract_sections(),
    }
    validate_probe_training_v2_contract_safety(value)
    return value


def validate_probe_training_v2_contract_safety(value: Any) -> None:
    """Validate exact v2 policy, provenance, and no-result-tuning boundaries."""

    contract = _require_mapping(value, "linear-probe v2 contract")
    fixed = _fixed_contract_sections()
    _require_exact_keys(
        contract,
        {
            "contract_version",
            "scope",
            "implementation",
            "input_anchors",
            "toolchain",
            *fixed.keys(),
        },
        "linear-probe v2 contract",
    )
    if (
        type(contract.get("contract_version")) is not int
        or contract.get("contract_version") != CONTRACT_VERSION
        or contract.get("scope") != CONTRACT_SCOPE
    ):
        raise ProbeTrainingV2ContractError("v2 contract identity differs")
    _walk_contract_safety(contract)
    for key, expected in fixed.items():
        if canonical_json_bytes(contract.get(key)) != canonical_json_bytes(expected):
            raise ProbeTrainingV2ContractError(f"fixed {key} policy differs")
    _validate_implementation(contract.get("implementation"))
    current_input = verify_probe_training_v2_inputs(project_root=PROJECT_ROOT)
    if canonical_json_bytes(contract.get("input_anchors")) != canonical_json_bytes(
        current_input
    ):
        raise ProbeTrainingV2ContractError("v2 input anchors differ")
    environment = _capture_current_environment()
    if canonical_json_bytes(contract.get("toolchain")) != canonical_json_bytes(
        _expected_toolchain(environment)
    ):
        raise ProbeTrainingV2ContractError("v2 toolchain differs")


def assert_probe_training_v2_output_state_clean(
    *, project_root: Path = PROJECT_ROOT
) -> None:
    """Require every v2 result leaf absent at the preregistration boundary."""

    if project_root.expanduser().absolute() != PROJECT_ROOT.expanduser().absolute():
        raise ProbeTrainingV2ContractError("v2 output-state project root differs")
    for relative in (
        PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH,
        PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH,
        PREFLIGHT_EVIDENCE_RELATIVE_PATH,
        PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH,
        PRODUCTION_FINAL_DIRECTORY_RELATIVE_PATH,
        PRODUCTION_EVIDENCE_RELATIVE_PATH,
    ):
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, f"v2 output {relative}")
        if path.exists() or path.is_symlink():
            raise ProbeTrainingV2ContractError(
                f"v2 preregistration output already exists: {relative}"
            )


def _assert_probe_training_v2_contract_matches_unbound(
    path: Path, actual: Mapping[str, Any]
) -> None:
    """Verify strict bytes at an already-authorized path or private candidate."""

    _assert_no_symlink_in_absolute_path(
        path, include_leaf=True, label="tracked v2 contract"
    )
    if not path.is_file() or path.is_symlink():
        raise ProbeTrainingV2ContractError(f"tracked v2 contract is missing: {path}")
    expected = _load_mapping(path, "tracked v2 contract")
    validate_probe_training_v2_contract_safety(expected)
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeTrainingV2ContractError(
            "tracked v2 contract differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def assert_probe_training_v2_contract_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    """Require the exact fixed tracked contract to equal a fresh derivation."""

    fixed = require_fixed_project_path(
        path,
        project_root=PROJECT_ROOT,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="tracked linear-probe v2 contract",
    )
    _assert_probe_training_v2_contract_matches_unbound(fixed, actual)


def load_and_verify_probe_training_v2_contract(
    *, project_root: Path, implementation_paths: Mapping[str, Path]
) -> Mapping[str, Any]:
    """Re-derive the contract for a future runner without checking v2 outputs."""

    if project_root.expanduser().absolute() != PROJECT_ROOT.expanduser().absolute():
        raise ProbeTrainingV2ContractError("v2 project root differs")
    input_anchors = verify_probe_training_v2_inputs(project_root=project_root)
    implementation = capture_probe_training_v2_contract_implementation(
        implementation_paths
    )
    environment = _capture_current_environment()
    actual = build_probe_training_v2_contract(
        input_anchors=input_anchors,
        implementation=implementation,
        probe_v2_environment=environment,
    )
    contract_path = require_fixed_project_path(
        project_root / CONTRACT_RELATIVE_PATH,
        project_root=project_root,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="linear-probe v2 contract",
    )
    assert_probe_training_v2_contract_matches(contract_path, actual)
    return _load_mapping(contract_path, "tracked v2 contract")


def _write_probe_training_v2_contract_no_clobber(
    path: Path, value: Mapping[str, Any]
) -> None:
    """Private no-clobber publisher for one already-authorized path."""

    validate_probe_training_v2_contract_safety(value)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _assert_no_symlink_in_absolute_path(
        path, include_leaf=True, label="linear-probe v2 contract path"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_in_absolute_path(
        path, include_leaf=True, label="linear-probe v2 contract path"
    )
    if not path.parent.is_dir():
        raise ProbeTrainingV2ContractError("v2 contract parent is not a directory")
    orphan_pattern = f".{path.name}.*.candidate"
    if list(path.parent.glob(orphan_pattern)):
        raise ProbeTrainingV2ContractError("orphan v2 contract candidate exists")
    if path.exists() or path.is_symlink():
        existing = _read_regular_file_no_follow(path, "existing v2 contract")
        if existing != payload:
            raise ProbeTrainingV2ContractError(
                "existing v2 contract differs; refusing overwrite"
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
        _assert_probe_training_v2_contract_matches_unbound(candidate, value)
        if _read_regular_file_no_follow(candidate, "v2 contract candidate") != payload:
            raise ProbeTrainingV2ContractError("v2 contract candidate bytes differ")
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError:
            existing = _read_regular_file_no_follow(path, "competing v2 contract")
            if existing != payload:
                raise ProbeTrainingV2ContractError(
                    "competing v2 contract differs; refusing overwrite"
                ) from None
        else:
            if _read_regular_file_no_follow(path, "published v2 contract") != payload:
                raise ProbeTrainingV2ContractError("published v2 contract bytes differ")
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def write_probe_training_v2_contract_atomic(
    path: Path, value: Mapping[str, Any]
) -> None:
    """Publish only the exact tracked v2 contract path without replacement."""

    fixed = require_fixed_project_path(
        path,
        project_root=PROJECT_ROOT,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="linear-probe v2 contract destination",
    )
    if not fixed.exists() and not fixed.is_symlink():
        assert_probe_training_v2_output_state_clean(project_root=PROJECT_ROOT)
    _write_probe_training_v2_contract_no_clobber(fixed, value)
