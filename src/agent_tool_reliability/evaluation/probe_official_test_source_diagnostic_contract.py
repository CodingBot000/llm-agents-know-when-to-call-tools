"""Preregister the one-shot official-test source download diagnostic.

The first fixed source campaign stopped inside ``hf_hub_download`` after a
fatal ``DeprecationWarning``.  Its wrapper retained only the warning class, so
the exact message and display origin are unknown.  This module freezes a
separate, bounded diagnostic before any second network operation is allowed.

Contract authoring and verification are deliberately standard-library-only.
They hash existing metadata, verify the preserved failed-attempt marker and
absence of successful outputs, and define future result schemas.  They never
import Hugging Face Hub, download a shard, parse a row, or run a model/metric.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONTRACT_VERSION = 1
CONTRACT_SCOPE = (
    "phase1h-qwen3-official-test-source-download-diagnostic-contract-v1"
)
ARTIFACT_NAMESPACE = (
    "project_independent_official_test_source_download_diagnostic_v1"
)
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_source_download_diagnostic.v1.json"
)

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_official_test_source_diagnostic.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_source_diagnostic_contract.py"
    ),
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_official_test_source_diagnostic.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_source_diagnostic.py"
    ),
)

SOURCE_REPO_ID = "cesun/When2Tool"
SOURCE_REPO_TYPE = "dataset"
SOURCE_REVISION = "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
SOURCE_FILE = "single_hop/test-00000-of-00001.parquet"
EXPECTED_REPOSITORY_TREE_FILE_COUNT = 6

V1_MARKER_DIRECTORY_RELATIVE_PATH = (
    "data/processed/.when2tool_single_hop_official_test_source.v1.candidate"
)
V1_MARKER_RELATIVE_PATH = (
    f"{V1_MARKER_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
)
V1_FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_attempt1_failure.v1.json"
)
V1_INCOMPLETE_CACHE_RELATIVE_PATH = (
    "data/cache/huggingface/hub/datasets--cesun--When2Tool/blobs/"
    "d8e4997be7bf697a1d8ffa9b273c7f81c30f47a70d92d2fad40b2ad7c20cfc55."
    "incomplete"
)

DIAGNOSTIC_CACHE_RELATIVE_PATH = (
    "data/cache/phase1h/official_test_source_download_diagnostic_v1/"
    "huggingface/hub"
)
DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_source_download_diagnostic_v1.candidate"
)
DIAGNOSTIC_MARKER_RELATIVE_PATH = (
    f"{DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
)
DIAGNOSTIC_CANDIDATE_REPORT_RELATIVE_PATH = (
    f"{DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH}/diagnostic.v1.json"
)
DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "official_test_source_download_diagnostic_v1"
)
DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH = (
    f"{DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH}/diagnostic.v1.json"
)
DIAGNOSTIC_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_download_diagnostic.v1.json"
)

V1_SUCCESS_AND_DOWNSTREAM_RELATIVE_PATHS = (
    "data/manifests/when2tool_single_hop_official_test_source.v1.json",
    "data/processed/when2tool_single_hop_official_test_index.v1.json",
    "experiments/local/phase1h/qwen3_1_7b/official_test_v1",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_preflight.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_labels.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_features.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_readiness.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_evaluation.v1.json",
)
DIAGNOSTIC_OUTPUT_RELATIVE_PATHS = (
    DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH,
    DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH,
    DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
    DIAGNOSTIC_CACHE_RELATIVE_PATH,
)

SOURCE_RUNNER_COMMIT = "f0082f957e7bd00f3ef08e2cfb928aecef200f90"
SOURCE_RUNNER_TREE = "ffd0bd9df71829aa122bd4968b5b806c8b52011a"
FAILURE_RECORD_COMMIT = "2d601160090125d4ecac6e94a1f181f6ef249d05"
FAILURE_RECORD_TREE = "bd0546940e28c777179d11c1f1d318892eda242f"
OFFICIAL_TEST_CONTRACT_SHA256 = (
    "074a5d6b3c2182fd734d7c4d04b4a770165d0d41d4540b72a2c9b65d0414354b"
)
V1_MARKER_FILE_SHA256 = (
    "4b9062de209210535de28ad5b3161028c01bc1bd316d9f613203795862f5ccfb"
)
V1_MARKER_SEMANTIC_SHA256 = (
    "0cbccdacb5dad8b8fa3dcd1383e437bb9ab29044390c067bbfd5aa4b5e616edc"
)
V1_FAILURE_EVIDENCE_FILE_SHA256 = (
    "3aaf9068f648daa11478a742e76e13bb8ce93b72699a0623bb000e6219438f0b"
)
V1_FAILURE_EVIDENCE_SEMANTIC_SHA256 = (
    "f45be6e912a126686c34b3f6fdcb9fe1cac869b65634e9436161d07833342150"
)

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "official_test_contract": {
        "relative_path": (
            "configs/probes/"
            "qwen3_1_7b_single_hop_official_test_evaluation.v1.json"
        ),
        "file_sha256": OFFICIAL_TEST_CONTRACT_SHA256,
        "size_bytes": 17_424,
    },
    "source_runner_cli": {
        "relative_path": "scripts/materialize_probe_official_test.py",
        "file_sha256": (
            "c7caf1386ed469d81de931364a6ea3c1325ac99eabb229f0170b4552b0c3ede6"
        ),
        "size_bytes": 10_394,
    },
    "evaluation_runner_cli": {
        "relative_path": "scripts/evaluate_probe_official_test.py",
        "file_sha256": (
            "d85259d01ff154eb242d020c4b211e39a6dcd6c7bfd4f5c299ff1109f5f71615"
        ),
        "size_bytes": 5_848,
    },
    "official_test_runner_core": {
        "relative_path": (
            "src/agent_tool_reliability/evaluation/probe_official_test.py"
        ),
        "file_sha256": (
            "057741499b3864c25b07e53819c3729fd04355e2982756d3224a2059365afea2"
        ),
        "size_bytes": 126_992,
    },
    "failure_recorder_cli": {
        "relative_path": "scripts/record_official_test_source_failure.py",
        "file_sha256": (
            "16210564a92ddbf836e55c333dcb540513ed0b95bdfcb5dd5715e18ec3ff0342"
        ),
        "size_bytes": 2_452,
    },
    "failure_recorder_core": {
        "relative_path": (
            "src/agent_tool_reliability/evaluation/"
            "probe_official_test_source_failure.py"
        ),
        "file_sha256": (
            "58d35d1920903a2407bd83353ce4761cb9b869ab6645c9e69fff032886c69ca6"
        ),
        "size_bytes": 24_286,
    },
    "failure_evidence": {
        "relative_path": V1_FAILURE_EVIDENCE_RELATIVE_PATH,
        "file_sha256": V1_FAILURE_EVIDENCE_FILE_SHA256,
        "semantic_sha256": V1_FAILURE_EVIDENCE_SEMANTIC_SHA256,
        "size_bytes": 4_150,
    },
    "root_python_version": {
        "relative_path": ".python-version",
        "file_sha256": (
            "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
        ),
        "size_bytes": 8,
    },
    "root_project": {
        "relative_path": "pyproject.toml",
        "file_sha256": (
            "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88"
        ),
        "size_bytes": 674,
    },
    "root_lock": {
        "relative_path": "uv.lock",
        "file_sha256": (
            "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18"
        ),
        "size_bytes": 59_475,
    },
}

DIAGNOSTIC_OPERATION_ORDER = (
    "metadata_lookup",
    "metadata_validation",
    "shard_download",
    "downloaded_file_validation",
)
DIAGNOSTIC_OUTCOMES = (
    "warning-captured",
    "no-warning-download-complete",
    "operation-failed-without-warning",
)

LOCAL_REPORT_SCOPE = (
    "phase1h-official-test-source-download-diagnostic-result-v1"
)
TRACKED_EVIDENCE_SCOPE = (
    "phase1h-official-test-source-download-diagnostic-evidence-v1"
)
RESULT_BOUNDARIES = {
    "automatic_retry_after_marker": False,
    "dependency_or_warning_policy_changed": False,
    "downstream_preflight_or_materialization_started": False,
    "fit_prediction_or_metric_performed": False,
    "official_test_performance_observed": False,
    "official_test_row_parser_imported_or_called": False,
    "official_test_row_values_read": False,
    "original_v1_warning_identity_or_cause_established": False,
    "original_v1_marker_or_cache_modified": False,
    "same_diagnostic_version_retry_allowed": False,
    "source_index_or_success_manifest_built": False,
}
NO_WARNING_CHECKS = {
    "download_returned_regular_file": True,
    "local_sha256_matches_remote_lfs_sha256": True,
    "local_size_matches_remote_size": True,
    "warning_count": 0,
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_QUALIFIED_CLASS = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*\.)+[A-Za-z_][A-Za-z0-9_]*"
)
_ANGLE_SOURCE = re.compile(r"<[A-Za-z0-9_.:-]+>")
_FORBIDDEN_RESULT_KEYS = {
    "answer",
    "answers",
    "authorization",
    "decoded_output",
    "feature_values",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "instructions",
    "label",
    "labels",
    "logit",
    "logits",
    "messages",
    "observations",
    "prediction",
    "predictions",
    "probabilities",
    "probability",
    "prompt",
    "prompts",
    "raw_rows",
    "records",
    "row_ids",
    "stderr",
    "stdout",
    "task_id",
    "task_ids",
    "token",
    "tokens",
    "traceback",
}


class OfficialTestSourceDiagnosticContractError(RuntimeError):
    """The diagnostic preregistration or its predecessor state is unsafe."""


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
        raise OfficialTestSourceDiagnosticContractError(
            "value is not canonical JSON"
        ) from error


def pretty_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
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


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def _assert_json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestSourceDiagnosticContractError(
                f"non-finite float at {path}"
            )
        return
    if type(value) is list:
        if len(value) > 128:
            raise OfficialTestSourceDiagnosticContractError(
                f"oversized JSON array at {path}"
            )
        for index, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestSourceDiagnosticContractError(
                    f"non-string JSON key at {path}"
                )
            _assert_json_safe(item, f"{path}.{key}")
        return
    raise OfficialTestSourceDiagnosticContractError(
        f"unsupported JSON type at {path}: {type(value).__name__}"
    )


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} must be an exact JSON object"
        )
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} schema differs"
        )


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} must be a lowercase SHA-256"
        )
    return value


def _strict_json(path: Path, label: str) -> dict[str, Any]:
    def reject_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise OfficialTestSourceDiagnosticContractError(
                    f"duplicate key in {label}: {key}"
                )
            result[key] = value
        return result

    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} is not strict JSON"
        ) from error
    return dict(_require_mapping(value, label))


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} escapes the fixed project root"
        ) from None
    current = root
    if root.is_symlink():
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} project root is a symlink"
        )
    for part in relative.parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            raise OfficialTestSourceDiagnosticContractError(
                f"{label} contains a symlink component"
            )


def require_fixed_project_path(
    path: Path, *, expected_relative_path: str, label: str
) -> Path:
    expected = (PROJECT_ROOT / expected_relative_path).absolute()
    actual = path.expanduser().absolute()
    if actual != expected:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} must use the sole fixed path"
        )
    _assert_no_symlink_components(PROJECT_ROOT, actual, label)
    return actual


def _regular_file(path: Path, root: Path, label: str) -> os.stat_result:
    _assert_no_symlink_components(root, path, label)
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} is absent"
        ) from error
    if not stat.S_ISREG(info.st_mode):
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} must be a regular file"
        )
    return info


def _verify_reference(
    project_root: Path, name: str, expected: Mapping[str, Any]
) -> dict[str, Any]:
    path = project_root / str(expected["relative_path"])
    info = _regular_file(path, project_root, name)
    if (
        info.st_size != expected["size_bytes"]
        or sha256_file(path) != expected["file_sha256"]
    ):
        raise OfficialTestSourceDiagnosticContractError(
            f"fixed reference changed: {name}"
        )
    result = {
        "file_sha256": expected["file_sha256"],
        "relative_path": expected["relative_path"],
        "size_bytes": expected["size_bytes"],
    }
    if "semantic_sha256" in expected:
        value = _strict_json(path, name)
        if (
            value.get("semantic_sha256") != expected["semantic_sha256"]
            or semantic_sha256(value) != expected["semantic_sha256"]
        ):
            raise OfficialTestSourceDiagnosticContractError(
                f"fixed semantic reference changed: {name}"
            )
        result["semantic_sha256"] = expected["semantic_sha256"]
    return result


def _assert_absent(project_root: Path, relative_path: str, label: str) -> None:
    path = project_root / relative_path
    _assert_no_symlink_components(project_root, path, label)
    if path.exists() or path.is_symlink():
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} must remain absent"
        )


def _validate_v1_marker(project_root: Path) -> dict[str, Any]:
    directory = project_root / V1_MARKER_DIRECTORY_RELATIVE_PATH
    if not directory.is_dir() or directory.is_symlink():
        raise OfficialTestSourceDiagnosticContractError(
            "preserved v1 marker directory differs"
        )
    if sorted(item.name for item in directory.iterdir()) != ["attempt.v1.json"]:
        raise OfficialTestSourceDiagnosticContractError(
            "preserved v1 candidate inventory differs"
        )
    marker_path = project_root / V1_MARKER_RELATIVE_PATH
    info = _regular_file(marker_path, project_root, "preserved v1 marker")
    if (
        info.st_size != 1_565
        or sha256_file(marker_path) != V1_MARKER_FILE_SHA256
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "preserved v1 marker bytes differ"
        )
    marker = _strict_json(marker_path, "preserved v1 marker")
    if (
        set(marker)
        != {
            "attempt_version",
            "automatic_retry_after_marker",
            "context_sha256",
            "execution",
            "semantic_sha256",
            "stage",
            "status",
        }
        or type(marker.get("attempt_version")) is not int
        or marker.get("attempt_version") != 1
        or marker.get("automatic_retry_after_marker") is not False
        or marker.get("context_sha256") != OFFICIAL_TEST_CONTRACT_SHA256
        or marker.get("stage") != "index-source"
        or marker.get("status") != "attempt-armed"
        or marker.get("semantic_sha256") != V1_MARKER_SEMANTIC_SHA256
        or semantic_sha256(marker) != V1_MARKER_SEMANTIC_SHA256
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "preserved v1 marker semantics differ"
        )
    return {
        "candidate_directory_inventory": ["attempt.v1.json"],
        "file_sha256": V1_MARKER_FILE_SHA256,
        "relative_path": V1_MARKER_RELATIVE_PATH,
        "semantic_sha256": V1_MARKER_SEMANTIC_SHA256,
        "size_bytes": 1_565,
        "status": "attempt-armed",
    }


def _validate_failure_evidence(project_root: Path) -> dict[str, Any]:
    reference = _verify_reference(
        project_root, "preserved source failure evidence", EXPECTED_REFERENCES["failure_evidence"]
    )
    value = _strict_json(
        project_root / V1_FAILURE_EVIDENCE_RELATIVE_PATH,
        "preserved source failure evidence",
    )
    if (
        value.get("status") != "source-attempt-failed"
        or value.get("marker", {}).get("file_sha256") != V1_MARKER_FILE_SHA256
        or value.get("code_path_conclusions")
        != {
            "failure_block": "hf_hub_download",
            "load_tasks_from_parquet_reached": False,
            "metadata_lookup_completed_before_failure": True,
            "root_cause_established": False,
            "warning_message_or_origin_recoverable": False,
        }
        or value.get("process_observation", {}).get("warning_category")
        != "builtins.DeprecationWarning"
        or value.get("boundaries", {}).get("official_test_row_values_read")
        is not False
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "preserved source failure meaning differs"
        )
    return reference


def _expected_input_anchors() -> dict[str, Any]:
    return {
        "failed_v1_source_campaign": {
            "failure_evidence": dict(EXPECTED_REFERENCES["failure_evidence"]),
            "failure_record_git": {
                "commit": FAILURE_RECORD_COMMIT,
                "tree": FAILURE_RECORD_TREE,
            },
            "incomplete_cache_observation": {
                "relative_path": V1_INCOMPLETE_CACHE_RELATIVE_PATH,
                "size_bytes": 0,
            },
            "marker": {
                "candidate_directory_inventory": ["attempt.v1.json"],
                "file_sha256": V1_MARKER_FILE_SHA256,
                "relative_path": V1_MARKER_RELATIVE_PATH,
                "semantic_sha256": V1_MARKER_SEMANTIC_SHA256,
                "size_bytes": 1_565,
                "status": "attempt-armed",
            },
            "source_runner_git": {
                "commit": SOURCE_RUNNER_COMMIT,
                "tree": SOURCE_RUNNER_TREE,
            },
        },
        "fixed_files": {
            key: dict(value) for key, value in EXPECTED_REFERENCES.items()
        },
        "source_identity": {
            "expected_repository_tree_file_count": (
                EXPECTED_REPOSITORY_TREE_FILE_COUNT
            ),
            "file": SOURCE_FILE,
            "repo_id": SOURCE_REPO_ID,
            "repo_type": SOURCE_REPO_TYPE,
            "revision": SOURCE_REVISION,
        },
        "successful_and_downstream_outputs": {
            relative_path: "absent"
            for relative_path in V1_SUCCESS_AND_DOWNSTREAM_RELATIVE_PATHS
        },
    }


def verify_source_diagnostic_inputs(
    *, project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Verify the preserved failure and all no-success boundaries locally."""

    if project_root.expanduser().absolute() != PROJECT_ROOT:
        raise OfficialTestSourceDiagnosticContractError(
            "source diagnostic authoring requires the fixed project root"
        )
    for name, expected in EXPECTED_REFERENCES.items():
        if name == "failure_evidence":
            continue
        _verify_reference(PROJECT_ROOT, name, expected)
    marker = _validate_v1_marker(PROJECT_ROOT)
    failure = _validate_failure_evidence(PROJECT_ROOT)
    if marker != _expected_input_anchors()["failed_v1_source_campaign"]["marker"]:
        raise OfficialTestSourceDiagnosticContractError(
            "preserved marker anchor derivation differs"
        )
    if failure != dict(EXPECTED_REFERENCES["failure_evidence"]):
        raise OfficialTestSourceDiagnosticContractError(
            "preserved failure anchor derivation differs"
        )
    incomplete = PROJECT_ROOT / V1_INCOMPLETE_CACHE_RELATIVE_PATH
    if _regular_file(incomplete, PROJECT_ROOT, "preserved incomplete cache").st_size != 0:
        raise OfficialTestSourceDiagnosticContractError(
            "preserved incomplete cache is not zero bytes"
        )
    for relative_path in V1_SUCCESS_AND_DOWNSTREAM_RELATIVE_PATHS:
        _assert_absent(
            PROJECT_ROOT, relative_path, f"v1 successful output {relative_path}"
        )
    for relative_path in DIAGNOSTIC_OUTPUT_RELATIVE_PATHS:
        _assert_absent(
            PROJECT_ROOT, relative_path, f"future diagnostic output {relative_path}"
        )
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _assert_absent(
            PROJECT_ROOT, relative_path, f"future diagnostic runner {relative_path}"
        )
    return _expected_input_anchors()


def capture_contract_implementation() -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        path = require_fixed_project_path(
            PROJECT_ROOT / relative_path,
            expected_relative_path=relative_path,
            label=f"contract implementation {relative_path}",
        )
        info = _regular_file(path, PROJECT_ROOT, f"contract implementation {relative_path}")
        files[relative_path] = {
            "file_sha256": sha256_file(path),
            "relative_path": relative_path,
            "size_bytes": info.st_size,
        }
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def _prior_observations() -> dict[str, Any]:
    return {
        "diagnostic_design_informed_by_prior_failure": True,
        "first_source_campaign": {
            "cache_incomplete_bytes": 0,
            "exact_warning_message_preserved": False,
            "exact_warning_origin_preserved": False,
            "failure_block": "hf_hub_download",
            "load_tasks_from_parquet_reached": False,
            "metadata_lookup_completed_before_failure": True,
            "normalized_error": (
                "pinned official-test shard acquisition failed: "
                "DeprecationWarning"
            ),
            "official_test_row_values_read": False,
            "root_cause_established": False,
            "warning_category": "builtins.DeprecationWarning",
        },
        "performance_blind": True,
        "source_metadata_informed": True,
        "source_row_values_or_performance_already_observed": False,
    }


def _diagnostic_execution_policy() -> dict[str, Any]:
    return {
        "cache": {
            "original_v1_cache_is_read_only_predecessor": True,
            "separate_fixed_cache": DIAGNOSTIC_CACHE_RELATIVE_PATH,
        },
        "fixed_operation_order": list(DIAGNOSTIC_OPERATION_ORDER),
        "metadata_lookup": {
            "api": "huggingface_hub.HfApi.dataset_info",
            "files_metadata": True,
            "fixed_file": SOURCE_FILE,
            "fixed_repo_id": SOURCE_REPO_ID,
            "fixed_repo_type": SOURCE_REPO_TYPE,
            "fixed_revision": SOURCE_REVISION,
            "maximum_call_count": 1,
        },
        "shard_download": {
            "api": "huggingface_hub.hf_hub_download",
            "cache_dir": DIAGNOSTIC_CACHE_RELATIVE_PATH,
            "fixed_filename": SOURCE_FILE,
            "fixed_repo_id": SOURCE_REPO_ID,
            "fixed_repo_type": SOURCE_REPO_TYPE,
            "fixed_revision": SOURCE_REVISION,
            "local_files_only": False,
            "maximum_call_count": 1,
        },
        "validation": {
            "downloaded_file_bytes_may_only_be_streamed_for_sha256": True,
            "expected_repository_tree_file_count": 6,
            "local_sha256_must_equal_remote_lfs_sha256": True,
            "local_size_must_equal_remote_size": True,
            "parquet_library_import_allowed": False,
            "row_parser_import_or_call_allowed": False,
            "row_values_or_schema_read_allowed": False,
        },
        "warning_capture": {
            "all_warning_subclasses_terminal": True,
            "capture_only_first_warning": True,
            "continue_current_or_later_operation_after_warning": False,
            "display_origin_from_showwarning_hook_required": True,
            "hook_and_filter_restored_after_operation": True,
            "raise_private_sentinel_immediately_from_showwarning": True,
            "post_warning_cache_or_download_file_inspection_allowed": False,
            "record_locals": False,
            "recorded_fields": [
                "category",
                "message_exact",
                "message_sha256",
                "operation",
                "sanitized_trace",
                "source_line",
                "source_path_normalized",
            ],
            "stacklevel_display_origin_regression_required": True,
            "warnings_filter": "always",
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
        "git_boundary": {
            "contract_and_authoring_files_committed_before_network": True,
            "contract_commit_must_be_clean_ancestor_of_runner_commit": True,
            "execution_commit_must_be_distinct_clean_descendant": True,
            "planned_runner_paths_absent_in_contract_commit": list(
                PLANNED_RUNNER_RELATIVE_PATHS
            ),
            "runner_files_hashed_before_marker_and_after_operation": True,
            "stored_contract_commit_tree_and_execution_commit_tree_required": True,
        },
        "marker": {
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "durable_before_metadata_lookup_or_any_network": True,
            "exact_fields": [
                "artifact_namespace",
                "attempt_number",
                "automatic_retry_after_marker",
                "contract",
                "execution",
                "marker_version",
                "scope",
                "semantic_sha256",
                "source_identity",
                "status",
            ],
            "file_and_parent_fsync_required": True,
            "marker_version": 1,
            "source_identity": {
                "file": SOURCE_FILE,
                "repo_id": SOURCE_REPO_ID,
                "repo_type": SOURCE_REPO_TYPE,
                "revision": SOURCE_REVISION,
            },
            "status": "download_diagnostic_boundary_armed",
        },
        "state_machine": {
            "absent": "write-marker-before-network-then-run-once",
            "candidate_or_partial": "terminal-no-retry-preserve-for-inspection",
            "final_report_and_evidence": "verify-only-no-network",
            "final_report_without_evidence": "evidence-only-no-network",
            "outcomes": list(DIAGNOSTIC_OUTCOMES),
            "tracked_evidence_written_last": True,
        },
        "storage": {
            "candidate_to_final_directory_rename_no_replace": True,
            "downloaded_shard_git_tracked": False,
            "final_directory_inventory": ["diagnostic.v1.json"],
            "marker_unlinked_only_after_report_fsync_and_strict_verify": True,
            "no_clobber_or_symlink_follow": True,
            "raw_free_tracked_evidence": True,
        },
    }


def _result_contract() -> dict[str, Any]:
    return {
        "allowed_outcomes": list(DIAGNOSTIC_OUTCOMES),
        "common_boundaries": dict(RESULT_BOUNDARIES),
        "failure_without_warning": {
            "exact_fields": [
                "category",
                "message_sha256",
                "operation",
                "sanitized_trace",
                "source_line",
                "source_path_normalized",
            ],
            "message_exact_persisted": False,
        },
        "local_report": {
            "exact_top_level_fields": [
                "artifact_namespace",
                "attempt_number",
                "boundaries",
                "contract",
                "diagnostic_version",
                "execution",
                "marker",
                "outcome",
                "scope",
                "semantic_sha256",
                "status",
            ],
            "fixed_scope": LOCAL_REPORT_SCOPE,
            "fixed_status": "complete",
        },
        "metadata_exact_fields": [
            "file",
            "git_blob_sha1",
            "lfs_sha256",
            "repo_id",
            "repo_type",
            "repository_tree_file_count",
            "revision",
            "size_bytes",
        ],
        "no_warning_download": {
            "checks": dict(NO_WARNING_CHECKS),
            "local_file_exact_fields": [
                "cache_role",
                "file_sha256",
                "size_bytes",
                "upstream_relative_path",
            ],
        },
        "outcome_exact_schemas": {
            "no-warning-download-complete": [
                "checks",
                "kind",
                "local_file",
                "remote_metadata",
            ],
            "operation-failed-without-warning": [
                "failure",
                "kind",
                "remote_metadata",
            ],
            "warning-captured": ["kind", "remote_metadata", "warning"],
        },
        "sanitized_trace": {
            "absolute_paths_allowed": False,
            "exact_frame_fields": ["function", "line", "path_normalized"],
            "locals_allowed": False,
            "maximum_frames": 24,
        },
        "tracked_evidence": {
            "exact_top_level_fields": [
                "artifact_namespace",
                "attempt_number",
                "boundaries",
                "contract",
                "evidence_version",
                "execution",
                "marker",
                "outcome",
                "scope",
                "semantic_sha256",
                "status",
                "terminal_report",
            ],
            "fixed_scope": TRACKED_EVIDENCE_SCOPE,
            "fixed_status": "recorded",
            "terminal_report_reference_required": True,
        },
        "warning": {
            "category_module_qualified": True,
            "exact_fields": [
                "category",
                "message_exact",
                "message_sha256",
                "operation",
                "sanitized_trace",
                "source_line",
                "source_path_normalized",
            ],
            "message_control_characters_allowed": False,
            "message_maximum_utf8_bytes": 2048,
        },
    }


def _fixed_sections() -> dict[str, Any]:
    return {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "huggingface_hub_imported": False,
            "network_accessed": False,
            "official_test_row_values_read": False,
            "parquet_or_dataset_loader_imported": False,
            "prediction_fit_or_metric_called": False,
            "subprocess_executed": False,
        },
        "diagnostic_execution": _diagnostic_execution_policy(),
        "persistence": _persistence_policy(),
        "preregistration_boundary": {
            "diagnostic_result_already_observed": False,
            "failure_informed": True,
            "fix_or_warning_suppression_selected": False,
            "official_test_performance_blind": True,
            "policy_change_after_result_requires_new_version": True,
            "root_cause_established": False,
        },
        "prohibitions": {
            "dependency_change_allowed": False,
            "download_retry_after_marker_allowed": False,
            "original_v1_marker_or_cache_mutation_allowed": False,
            "row_parser_or_source_index_allowed": False,
            "same_v1_source_campaign_retry_allowed": False,
            "warning_filter_relaxation_or_suppression_allowed": False,
        },
        "result_contract": _result_contract(),
    }


def _validate_implementation(value: Any) -> None:
    implementation = _require_mapping(value, "contract implementation")
    _require_exact_keys(
        implementation, {"files", "files_sha256"}, "contract implementation"
    )
    files = _require_mapping(implementation.get("files"), "implementation files")
    if tuple(files) != IMPLEMENTATION_RELATIVE_PATHS:
        raise OfficialTestSourceDiagnosticContractError(
            "contract implementation inventory differs"
        )
    for relative_path, reference_value in files.items():
        reference = _require_mapping(
            reference_value, f"implementation reference {relative_path}"
        )
        _require_exact_keys(
            reference,
            {"file_sha256", "relative_path", "size_bytes"},
            f"implementation reference {relative_path}",
        )
        if (
            reference.get("relative_path") != relative_path
            or type(reference.get("size_bytes")) is not int
            or reference.get("size_bytes") <= 0
        ):
            raise OfficialTestSourceDiagnosticContractError(
                f"implementation reference differs: {relative_path}"
            )
        _require_sha256(reference.get("file_sha256"), relative_path)
    if implementation.get("files_sha256") != sha256_bytes(
        canonical_json_bytes(files)
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "contract implementation aggregate differs"
        )
    if canonical_json_bytes(implementation) != canonical_json_bytes(
        capture_contract_implementation()
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "contract implementation does not match fixed current bytes"
        )


def build_source_diagnostic_contract(
    *, input_anchors: Mapping[str, Any], implementation: Mapping[str, Any]
) -> dict[str, Any]:
    _validate_implementation(implementation)
    if canonical_json_bytes(input_anchors) != canonical_json_bytes(
        _expected_input_anchors()
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic input anchors differ"
        )
    value = {
        "contract_version": CONTRACT_VERSION,
        "scope": CONTRACT_SCOPE,
        "implementation": json.loads(
            canonical_json_bytes(implementation).decode("utf-8")
        ),
        "input_anchors": json.loads(
            canonical_json_bytes(input_anchors).decode("utf-8")
        ),
        "prior_observations": _prior_observations(),
        **_fixed_sections(),
    }
    validate_source_diagnostic_contract(value)
    return value


def validate_source_diagnostic_contract(value: Any) -> None:
    contract = _require_mapping(value, "source diagnostic contract")
    fixed = _fixed_sections()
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
        "source diagnostic contract",
    )
    _assert_json_safe(contract)
    if (
        type(contract.get("contract_version")) is not int
        or contract.get("contract_version") != CONTRACT_VERSION
        or contract.get("scope") != CONTRACT_SCOPE
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "source diagnostic contract identity differs"
        )
    for name, expected in fixed.items():
        if canonical_json_bytes(contract.get(name)) != canonical_json_bytes(expected):
            raise OfficialTestSourceDiagnosticContractError(
                f"fixed {name} policy differs"
            )
    if canonical_json_bytes(contract.get("input_anchors")) != canonical_json_bytes(
        _expected_input_anchors()
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "fixed diagnostic input anchors differ"
        )
    if canonical_json_bytes(contract.get("prior_observations")) != canonical_json_bytes(
        _prior_observations()
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "fixed prior observations differ"
        )
    _validate_implementation(contract.get("implementation"))


def _validate_normalized_source_path(value: Any, label: str) -> None:
    if (
        type(value) is not str
        or not value
        or not value.isprintable()
        or "\\" in value
        or len(value.encode("utf-8")) > 512
    ):
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} path is invalid"
        )
    if _ANGLE_SOURCE.fullmatch(value) is not None:
        return
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or str(path) != value
        or value in {".", ".."}
    ):
        raise OfficialTestSourceDiagnosticContractError(
            f"{label} path must be normalized and relative"
        )


def _walk_result_raw_free(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower().replace("-", "_") in _FORBIDDEN_RESULT_KEYS:
        raise OfficialTestSourceDiagnosticContractError(
            f"diagnostic result contains forbidden field: {key}"
        )
    if type(value) is dict:
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise OfficialTestSourceDiagnosticContractError(
                    "diagnostic result keys must be text"
                )
            _walk_result_raw_free(child, key=child_key)
    elif type(value) is list:
        if len(value) > 128:
            raise OfficialTestSourceDiagnosticContractError(
                "diagnostic result array is too large"
            )
        for child in value:
            _walk_result_raw_free(child)
    else:
        _assert_json_safe(value)


def _validate_trace(value: Any) -> None:
    if type(value) is not list or not value or len(value) > 24:
        raise OfficialTestSourceDiagnosticContractError(
            "sanitized trace length differs"
        )
    for index, frame_value in enumerate(value):
        frame = _require_mapping(frame_value, f"trace frame {index}")
        _require_exact_keys(
            frame,
            {"function", "line", "path_normalized"},
            f"trace frame {index}",
        )
        if (
            type(frame.get("function")) is not str
            or not frame.get("function")
            or not frame.get("function").isprintable()
            or type(frame.get("line")) is not int
            or frame.get("line") <= 0
        ):
            raise OfficialTestSourceDiagnosticContractError(
                f"trace frame {index} differs"
            )
        _validate_normalized_source_path(
            frame.get("path_normalized"), f"trace frame {index}"
        )


def _validate_issue_metadata(value: Any, *, warning: bool) -> None:
    issue = _require_mapping(value, "diagnostic issue")
    expected = {
        "category",
        "message_sha256",
        "operation",
        "sanitized_trace",
        "source_line",
        "source_path_normalized",
    }
    if warning:
        expected.add("message_exact")
    _require_exact_keys(issue, expected, "diagnostic issue")
    category = issue.get("category")
    if (
        type(category) is not str
        or _QUALIFIED_CLASS.fullmatch(category) is None
        or len(category) > 256
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic issue category differs"
        )
    if issue.get("operation") not in DIAGNOSTIC_OPERATION_ORDER:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic issue operation differs"
        )
    _require_sha256(issue.get("message_sha256"), "diagnostic issue message hash")
    if warning:
        message = issue.get("message_exact")
        if (
            type(message) is not str
            or not message
            or not message.isprintable()
            or len(message.encode("utf-8")) > 2048
            or issue.get("message_sha256")
            != sha256_bytes(message.encode("utf-8"))
        ):
            raise OfficialTestSourceDiagnosticContractError(
                "exact warning message differs"
            )
    _validate_normalized_source_path(
        issue.get("source_path_normalized"), "diagnostic issue source"
    )
    if type(issue.get("source_line")) is not int or issue.get("source_line") <= 0:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic issue source line differs"
        )
    _validate_trace(issue.get("sanitized_trace"))


def _validate_remote_metadata(value: Any) -> None:
    metadata = _require_mapping(value, "remote source metadata")
    _require_exact_keys(
        metadata,
        {
            "file",
            "git_blob_sha1",
            "lfs_sha256",
            "repo_id",
            "repo_type",
            "repository_tree_file_count",
            "revision",
            "size_bytes",
        },
        "remote source metadata",
    )
    if (
        metadata.get("file") != SOURCE_FILE
        or metadata.get("repo_id") != SOURCE_REPO_ID
        or metadata.get("repo_type") != SOURCE_REPO_TYPE
        or metadata.get("revision") != SOURCE_REVISION
        or type(metadata.get("repository_tree_file_count")) is not int
        or metadata.get("repository_tree_file_count") != 6
        or type(metadata.get("size_bytes")) is not int
        or metadata.get("size_bytes") <= 0
        or type(metadata.get("git_blob_sha1")) is not str
        or _SHA1.fullmatch(metadata.get("git_blob_sha1")) is None
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "remote source metadata identity differs"
        )
    _require_sha256(metadata.get("lfs_sha256"), "remote LFS SHA-256")


def _validate_execution(value: Any) -> None:
    execution = _require_mapping(value, "diagnostic execution")
    _require_exact_keys(
        execution,
        {
            "contract_commit",
            "contract_tree",
            "execution_commit",
            "execution_files",
            "execution_files_sha256",
            "execution_tree",
            "tracked_worktree_clean_before_attempt",
        },
        "diagnostic execution",
    )
    for name in (
        "contract_commit",
        "contract_tree",
        "execution_commit",
        "execution_tree",
    ):
        if type(execution.get(name)) is not str or _SHA1.fullmatch(execution.get(name)) is None:
            raise OfficialTestSourceDiagnosticContractError(
                f"diagnostic {name} differs"
            )
    if execution.get("contract_commit") == execution.get("execution_commit"):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic runner must be committed after the contract"
        )
    if execution.get("tracked_worktree_clean_before_attempt") is not True:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic worktree was not clean before attempt"
        )
    files = _require_mapping(execution.get("execution_files"), "execution files")
    if tuple(files) != PLANNED_RUNNER_RELATIVE_PATHS:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic execution file inventory differs"
        )
    for relative_path, reference_value in files.items():
        reference = _require_mapping(reference_value, relative_path)
        _require_exact_keys(
            reference,
            {"file_sha256", "relative_path", "size_bytes"},
            relative_path,
        )
        if (
            reference.get("relative_path") != relative_path
            or type(reference.get("size_bytes")) is not int
            or reference.get("size_bytes") <= 0
        ):
            raise OfficialTestSourceDiagnosticContractError(
                f"diagnostic execution reference differs: {relative_path}"
            )
        _require_sha256(reference.get("file_sha256"), relative_path)
    if execution.get("execution_files_sha256") != sha256_bytes(
        canonical_json_bytes(files)
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic execution aggregate differs"
        )


def _validate_marker_reference(value: Any) -> None:
    marker = _require_mapping(value, "diagnostic marker reference")
    _require_exact_keys(
        marker,
        {"file_sha256", "relative_path", "semantic_sha256", "status"},
        "diagnostic marker reference",
    )
    if (
        marker.get("relative_path") != DIAGNOSTIC_MARKER_RELATIVE_PATH
        or marker.get("status") != "download_diagnostic_boundary_armed"
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic marker reference differs"
        )
    _require_sha256(marker.get("file_sha256"), "marker file hash")
    _require_sha256(marker.get("semantic_sha256"), "marker semantic hash")


def _validate_contract_reference(value: Any) -> None:
    reference = _require_mapping(value, "diagnostic contract reference")
    _require_exact_keys(
        reference,
        {"file_sha256", "relative_path"},
        "diagnostic contract reference",
    )
    if reference.get("relative_path") != CONTRACT_RELATIVE_PATH:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic contract reference path differs"
        )
    digest = _require_sha256(
        reference.get("file_sha256"), "diagnostic contract hash"
    )
    tracked = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if tracked.is_file() and not tracked.is_symlink() and sha256_file(tracked) != digest:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic result contract hash is stale"
        )


def _validate_outcome(value: Any) -> None:
    outcome = _require_mapping(value, "diagnostic outcome")
    kind = outcome.get("kind")
    if kind == "warning-captured":
        _require_exact_keys(
            outcome, {"kind", "remote_metadata", "warning"}, "warning outcome"
        )
        operation = _require_mapping(
            outcome.get("warning"), "warning metadata"
        ).get("operation")
        if operation == "metadata_lookup":
            if outcome.get("remote_metadata") is not None:
                raise OfficialTestSourceDiagnosticContractError(
                    "metadata-lookup warning cannot claim completed metadata"
                )
        elif outcome.get("remote_metadata") is None:
            raise OfficialTestSourceDiagnosticContractError(
                "post-lookup warning requires fixed remote metadata"
            )
        else:
            _validate_remote_metadata(outcome.get("remote_metadata"))
        _validate_issue_metadata(outcome.get("warning"), warning=True)
    elif kind == "no-warning-download-complete":
        _require_exact_keys(
            outcome,
            {"checks", "kind", "local_file", "remote_metadata"},
            "no-warning outcome",
        )
        if canonical_json_bytes(outcome.get("checks")) != canonical_json_bytes(
            NO_WARNING_CHECKS
        ):
            raise OfficialTestSourceDiagnosticContractError(
                "no-warning checks differ"
            )
        _validate_remote_metadata(outcome.get("remote_metadata"))
        local = _require_mapping(outcome.get("local_file"), "local file reference")
        _require_exact_keys(
            local,
            {"cache_role", "file_sha256", "size_bytes", "upstream_relative_path"},
            "local file reference",
        )
        if (
            local.get("cache_role") != "ignored-diagnostic-cache"
            or local.get("upstream_relative_path") != SOURCE_FILE
            or type(local.get("size_bytes")) is not int
            or local.get("size_bytes") <= 0
        ):
            raise OfficialTestSourceDiagnosticContractError(
                "local file reference differs"
            )
        _require_sha256(local.get("file_sha256"), "local file SHA-256")
        if (
            local.get("file_sha256")
            != outcome["remote_metadata"]["lfs_sha256"]
            or local.get("size_bytes") != outcome["remote_metadata"]["size_bytes"]
        ):
            raise OfficialTestSourceDiagnosticContractError(
                "local file and remote metadata differ"
            )
    elif kind == "operation-failed-without-warning":
        _require_exact_keys(
            outcome, {"failure", "kind", "remote_metadata"}, "failure outcome"
        )
        operation = _require_mapping(
            outcome.get("failure"), "failure metadata"
        ).get("operation")
        if operation == "metadata_lookup":
            if outcome.get("remote_metadata") is not None:
                raise OfficialTestSourceDiagnosticContractError(
                    "metadata-lookup failure cannot claim completed metadata"
                )
        elif outcome.get("remote_metadata") is None:
            raise OfficialTestSourceDiagnosticContractError(
                "post-lookup failure requires fixed remote metadata"
            )
        else:
            _validate_remote_metadata(outcome.get("remote_metadata"))
        _validate_issue_metadata(outcome.get("failure"), warning=False)
    else:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic outcome kind differs"
        )


def _validate_result_common(value: Mapping[str, Any]) -> None:
    if value.get("artifact_namespace") != ARTIFACT_NAMESPACE:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic result namespace differs"
        )
    if type(value.get("attempt_number")) is not int or value.get("attempt_number") != 1:
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic attempt number differs"
        )
    if canonical_json_bytes(value.get("boundaries")) != canonical_json_bytes(
        RESULT_BOUNDARIES
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic result boundaries differ"
        )
    _validate_contract_reference(value.get("contract"))
    _validate_execution(value.get("execution"))
    _validate_marker_reference(value.get("marker"))
    _validate_outcome(value.get("outcome"))
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic result semantic hash differs"
        )


def validate_source_diagnostic_local_report(value: Any) -> None:
    report = _require_mapping(value, "diagnostic local report")
    _require_exact_keys(
        report,
        {
            "artifact_namespace",
            "attempt_number",
            "boundaries",
            "contract",
            "diagnostic_version",
            "execution",
            "marker",
            "outcome",
            "scope",
            "semantic_sha256",
            "status",
        },
        "diagnostic local report",
    )
    _walk_result_raw_free(report)
    if (
        type(report.get("diagnostic_version")) is not int
        or report.get("diagnostic_version") != 1
        or report.get("scope") != LOCAL_REPORT_SCOPE
        or report.get("status") != "complete"
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic local report identity differs"
        )
    _validate_result_common(report)


def validate_source_diagnostic_tracked_evidence(value: Any) -> None:
    evidence = _require_mapping(value, "diagnostic tracked evidence")
    _require_exact_keys(
        evidence,
        {
            "artifact_namespace",
            "attempt_number",
            "boundaries",
            "contract",
            "evidence_version",
            "execution",
            "marker",
            "outcome",
            "scope",
            "semantic_sha256",
            "status",
            "terminal_report",
        },
        "diagnostic tracked evidence",
    )
    _walk_result_raw_free(evidence)
    if (
        type(evidence.get("evidence_version")) is not int
        or evidence.get("evidence_version") != 1
        or evidence.get("scope") != TRACKED_EVIDENCE_SCOPE
        or evidence.get("status") != "recorded"
    ):
        raise OfficialTestSourceDiagnosticContractError(
            "diagnostic tracked evidence identity differs"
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
        raise OfficialTestSourceDiagnosticContractError(
            "terminal report reference differs"
        )
    _require_sha256(report.get("file_sha256"), "terminal report file hash")
    _require_sha256(report.get("semantic_sha256"), "terminal report semantic hash")
    _validate_result_common(evidence)


def assert_source_diagnostic_contract_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    fixed = require_fixed_project_path(
        path,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="source diagnostic contract",
    )
    _regular_file(fixed, PROJECT_ROOT, "source diagnostic contract")
    expected = _strict_json(fixed, "source diagnostic contract")
    validate_source_diagnostic_contract(expected)
    if pretty_json_bytes(expected) != fixed.read_bytes():
        raise OfficialTestSourceDiagnosticContractError(
            "source diagnostic contract bytes are not canonical pretty JSON"
        )
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise OfficialTestSourceDiagnosticContractError(
            "tracked source diagnostic contract differs from fresh derivation"
        )


def _publish_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink_components(root, path, "no-clobber destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(root, path.parent, "no-clobber parent")
    if not path.parent.is_dir():
        raise OfficialTestSourceDiagnosticContractError(
            "no-clobber parent is not a directory"
        )
    orphan_pattern = f".{path.name}.*.candidate"
    if list(path.parent.glob(orphan_pattern)):
        raise OfficialTestSourceDiagnosticContractError(
            "source diagnostic contract orphan candidate exists"
        )
    if path.exists() or path.is_symlink():
        if path.is_symlink() or _regular_file(path, root, "existing destination") is None:
            raise OfficialTestSourceDiagnosticContractError(
                "existing destination is unsafe"
            )
        if path.read_bytes() != payload:
            raise OfficialTestSourceDiagnosticContractError(
                "refusing to overwrite distinct existing bytes"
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
        if candidate.read_bytes() != payload:
            raise OfficialTestSourceDiagnosticContractError(
                "contract candidate bytes differ"
            )
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != payload:
                raise OfficialTestSourceDiagnosticContractError(
                    "competing destination bytes differ"
                ) from None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def write_source_diagnostic_contract_atomic(
    path: Path, value: Mapping[str, Any]
) -> None:
    validate_source_diagnostic_contract(value)
    fixed = require_fixed_project_path(
        path,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="source diagnostic contract",
    )
    _publish_no_clobber(fixed, pretty_json_bytes(value), root=PROJECT_ROOT)
