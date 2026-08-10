"""Preregister the non-numeric recovery of the ToolFailBench pilot candidate."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/"
    "toolfailbench_routing_pilot_materialization_recovery.v2.json"
)
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot_materialization_"
    "attempt1_failure.v1.json"
)
RECOVERY_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_materialization_recovery_v2.candidate"
)
RECOVERY_FINAL_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_materialization_recovery_v2"
)
RECOVERY_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot_materialization_recovery.v2.json"
)
RECOVERY_MARKER_NAME = "attempt.v2.json"
RECOVERY_REPORT_NAME = "recovery.v2.json"

SCOPE = "phase8-toolfailbench-routing-pilot-materialization-recovery-v2"
PREDECESSOR_COMMIT = "9f2b65fdcb9b8ad536990df3313746e907696de9"
PREDECESSOR_TREE = "ba733786f2f658bb79cc5a49028761b3f8003f88"
FAILURE_EVIDENCE_SHA256 = (
    "10964fb6a8ae3a39dcade2f43a3d46b9c5fe804adc7f35f0f9f865eff82cb9a0"
)
FAILURE_EVIDENCE_SEMANTIC_SHA256 = (
    "ce54916f43d4d96c6887143225653624aee4dfbc5296fa99e700c4a1a32c9af8"
)
SOURCE_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_materialization_v1.candidate"
)
SOURCE_FILES = {
    "attempt.v1.json": {
        "file_sha256": "9350d2f2e52c6006dcb435c73c4cf5653f41d495ee526c1565363445a71af99d",
        "size_bytes": 2_532,
    },
    "features.v1.safetensors": {
        "file_sha256": "1728037136f55e152dc952442f85a98476233a7e14032c5fb784b88760479513",
        "size_bytes": 9_503_896,
    },
    "materialization.v1.json": {
        "file_sha256": "df2cd6ed8032eb8d59d49714abd1704d1a664866fe689e7edf8f8162de458bc4",
        "size_bytes": 71_461,
    },
}
AUTHORING_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_toolfailbench_routing_pilot_recovery.py",
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_routing_pilot_recovery_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/recover_toolfailbench_routing_pilot_materialization_v2.py",
    "src/agent_tool_reliability/agent/"
    "toolfailbench_routing_pilot_recovery_v2.py",
)
_FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "messages", "prediction", "predictions", "probabilities",
    "prompt", "prompts", "records", "row_ids", "selected_tool", "task_id",
    "task_ids", "token_ids", "tool_payload", "tools",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ToolFailBenchRecoveryContractError(RuntimeError):
    """The recovery contract or its fixed predecessor is inconsistent."""


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRecoveryContractError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, child in enumerate(value):
            _validate_json(child, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ToolFailBenchRecoveryContractError(
                    f"non-string JSON key at {path}"
                )
            _validate_json(child, f"{path}.{key}")
        return
    raise ToolFailBenchRecoveryContractError(f"unsupported JSON at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _validate_json(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    _validate_json(value)
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {key: child for key, child in value.items() if key != "semantic_sha256"}
        )
    )


def _assert_no_symlink(path: Path, *, allow_missing: bool) -> None:
    try:
        relative = path.relative_to(PROJECT_ROOT)
    except ValueError:
        raise ToolFailBenchRecoveryContractError("path escapes project root") from None
    current = PROJECT_ROOT
    if current.is_symlink():
        raise ToolFailBenchRecoveryContractError("project root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolFailBenchRecoveryContractError(
                f"symlink path component is forbidden: {current}"
            )
        if not current.exists():
            if allow_missing:
                return
            raise ToolFailBenchRecoveryContractError(f"required path is absent: {current}")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_no_symlink(path, allow_missing=False)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchRecoveryContractError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchRecoveryContractError(f"{label} must be an object")
    _validate_json(value)
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ToolFailBenchRecoveryContractError(
                    f"forbidden contract key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _implementation_references() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative in AUTHORING_IMPLEMENTATION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_no_symlink(path, allow_missing=False)
        if not path.is_file():
            raise ToolFailBenchRecoveryContractError(
                f"authoring implementation is absent: {relative}"
            )
        result[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return result


def _verify_predecessor() -> dict[str, Any]:
    path = PROJECT_ROOT / FAILURE_EVIDENCE_RELATIVE_PATH
    _assert_no_symlink(path, allow_missing=False)
    if sha256_file(path) != FAILURE_EVIDENCE_SHA256:
        raise ToolFailBenchRecoveryContractError("failure evidence bytes differ")
    evidence = _load_json(path, "failure evidence")
    if (
        evidence.get("semantic_sha256") != FAILURE_EVIDENCE_SEMANTIC_SHA256
        or semantic_sha256(evidence) != FAILURE_EVIDENCE_SEMANTIC_SHA256
        or evidence.get("status") != "terminal-failure-recorded"
        or evidence.get("next_boundary", {}).get("same_v1_attempt_retry_allowed")
        is not False
        or evidence.get("next_boundary", {}).get(
            "v1_candidate_deletion_or_mutation_allowed"
        )
        is not False
        or evidence.get("next_boundary", {}).get(
            "versioned_recovery_contract_required"
        )
        is not True
    ):
        raise ToolFailBenchRecoveryContractError("failure evidence semantics differ")
    candidate = PROJECT_ROOT / SOURCE_CANDIDATE_RELATIVE_PATH
    _assert_no_symlink(candidate, allow_missing=False)
    if not candidate.is_dir() or {item.name for item in candidate.iterdir()} != set(
        SOURCE_FILES
    ):
        raise ToolFailBenchRecoveryContractError("preserved candidate inventory differs")
    for name, reference in SOURCE_FILES.items():
        path = candidate / name
        _assert_no_symlink(path, allow_missing=False)
        if (
            not path.is_file()
            or path.stat().st_size != reference["size_bytes"]
            or sha256_file(path) != reference["file_sha256"]
        ):
            raise ToolFailBenchRecoveryContractError(
                f"preserved candidate file differs: {name}"
            )
    return evidence


def build_contract(*, require_future_runner_absent: bool = True) -> dict[str, Any]:
    _verify_predecessor()
    if require_future_runner_absent:
        for relative in PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchRecoveryContractError(
                    f"future recovery runner already exists: {relative}"
                )
    implementation = _implementation_references()
    value: dict[str, Any] = {
        "boundaries": {
            "evaluation_allowed_in_this_stage": False,
            "generation_allowed": False,
            "hidden_feature_forward_allowed": False,
            "metric_allowed": False,
            "probe_fit_or_refit_allowed": False,
            "source_candidate_mutation_allowed": False,
            "tool_execution_allowed": False,
        },
        "contract_version": 2,
        "execution_plan": {
            "candidate_marker_before_source_read": True,
            "corrected_full_report_tensor_verification": True,
            "evidence_last_no_clobber": True,
            "final_inventory": [RECOVERY_REPORT_NAME],
            "marker_name": RECOVERY_MARKER_NAME,
            "no_numerical_reexecution": True,
            "source_candidate_remains_in_place": True,
            "warning_crash_or_orphan_retry_allowed": False,
        },
        "implementation": {
            "authoring_files": implementation,
            "authoring_files_sha256": sha256_bytes(canonical_json_bytes(implementation)),
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
        },
        "inherited_scientific_policy": {
            "feature_representation_changed": False,
            "generation_policy_changed": False,
            "metric_policy_changed": False,
            "pilot_population_changed": False,
            "probe_candidate_or_threshold_changed": False,
            "router_prompt_or_parser_changed": False,
        },
        "outputs": {
            "candidate_directory": RECOVERY_CANDIDATE_RELATIVE_PATH,
            "final_directory": RECOVERY_FINAL_RELATIVE_PATH,
            "tracked_evidence": RECOVERY_EVIDENCE_RELATIVE_PATH,
        },
        "predecessor": {
            "commit": PREDECESSOR_COMMIT,
            "failure_evidence": {
                "file_sha256": FAILURE_EVIDENCE_SHA256,
                "relative_path": FAILURE_EVIDENCE_RELATIVE_PATH,
                "semantic_sha256": FAILURE_EVIDENCE_SEMANTIC_SHA256,
            },
            "source_candidate": {
                "directory": SOURCE_CANDIDATE_RELATIVE_PATH,
                "files": {name: dict(reference) for name, reference in SOURCE_FILES.items()},
            },
            "tree": PREDECESSOR_TREE,
        },
        "prior_observation": {
            "candidate_completed_before_validation_failure": True,
            "corrected_runtime_full_candidate_verification": "pass",
            "model_or_data_failure_established": False,
            "performance_metric_observed": False,
            "runtime_validator_failure": "model runtime value differs",
        },
        "runtime_schema_correction": {
            "allowed_change_count": 2,
            "loading_info_counts": {
                "correct": {
                    "error_msgs": 0,
                    "mismatched_keys": 0,
                    "missing_keys": 0,
                    "unexpected_keys": 0,
                },
                "incorrect_key_removed": "error_messages",
            },
            "parameter_devices": {
                "correct": ["mps"],
                "incorrect_value_removed": ["mps:0"],
            },
        },
        "scope": SCOPE,
        "status": "preregistered-before-recovery-publish",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_contract(
    value: Mapping[str, Any], *, require_future_runner_absent: bool = False
) -> None:
    expected = build_contract(
        require_future_runner_absent=require_future_runner_absent
    )
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(
        expected
    ):
        raise ToolFailBenchRecoveryContractError("recovery contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchRecoveryContractError("contract semantic hash differs")
    _scan_raw_free(value)


def _write_no_clobber(path: Path, payload: bytes) -> None:
    expected = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path != expected:
        raise ToolFailBenchRecoveryContractError("contract destination differs")
    _assert_no_symlink(path.parent, allow_missing=False)
    _assert_no_symlink(path, allow_missing=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRecoveryContractError("distinct contract already exists")
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".candidate",
            delete=False,
        ) as destination:
            temporary = Path(destination.name)
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(temporary, path, follow_symlinks=False)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except FileExistsError:
        if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
            raise ToolFailBenchRecoveryContractError(
                "competing contract bytes were preserved"
            ) from None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def author_contract() -> dict[str, Any]:
    value = build_contract()
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    _write_no_clobber(path, pretty_json_bytes(value))
    return verify_contract_file()


def verify_contract_file() -> dict[str, Any]:
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    value = _load_json(path, "recovery contract")
    validate_contract(value)
    return {
        "contract_file_sha256": sha256_file(path),
        "contract_semantic_sha256": value["semantic_sha256"],
        "contract_size_bytes": path.stat().st_size,
        "failure_evidence_file_sha256": FAILURE_EVIDENCE_SHA256,
    }
