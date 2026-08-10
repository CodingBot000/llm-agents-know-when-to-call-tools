"""Preregister validator-only recovery and continuation of Phase 9.

The contract is authored after the first materialization attempt failed in a
post-numeric runtime-schema validator.  It preserves the source candidate and
permits exactly the already-established key/device schema correction.  It does
not import the materialization runner or any numeric package.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_contract as v1_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCOPE = "phase9-toolfailbench-risk-aware-holdout-validator-recovery-v2"
CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/"
    "toolfailbench_risk_aware_holdout_materialization_recovery.v2.json"
)
V1_CONTRACT_RELATIVE_PATH = v1_contract.CONTRACT_RELATIVE_PATH
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout_materialization_"
    "attempt1_failure.v1.json"
)
SOURCE_CANDIDATE_RELATIVE_PATH = (
    f"{v1_contract.MATERIALIZATION_ROOT_RELATIVE_PATH}/"
    ".cybersecurity__control.candidate"
)
RECOVERY_CANDIDATE_RELATIVE_PATH = (
    f"{v1_contract.MATERIALIZATION_ROOT_RELATIVE_PATH}/"
    ".cybersecurity__control.recovery_v2.candidate"
)
RECOVERED_FINAL_RELATIVE_PATH = (
    f"{v1_contract.MATERIALIZATION_ROOT_RELATIVE_PATH}/cybersecurity__control"
)
RECOVERED_SHARD_EVIDENCE_RELATIVE_PATH = (
    f"{v1_contract.MATERIALIZATION_ROOT_RELATIVE_PATH}/"
    "cybersecurity__control.evidence.v1.json"
)
PREDECESSOR_COMMIT = "f9c52131e8143f6a439ebe6680ab795e3bbd6936"
PREDECESSOR_TREE = "a2a26d272e6106e2c60e501e952460669bb8a86c"
V1_CONTRACT_FILE_SHA256 = (
    "686e5846467f4c250e2697a2192f1c1e666dbdca71a49cbd5a145a6a3e839992"
)
V1_CONTRACT_SEMANTIC_SHA256 = (
    "fbd83282a997d3729c1d9387ee733fb4f5681021af6236a817cbff1b1795d675"
)
FAILURE_EVIDENCE_FILE_SHA256 = (
    "faa39b7839b3ebb72fd9a7ebeb6f2de9ca86b57f193ede2083cb327dcc54ce3a"
)
FAILURE_EVIDENCE_SEMANTIC_SHA256 = (
    "e4e16d4a4628d3736c8f51e6c2c5669aa7fb1add468bc26c41efab309af7bf41"
)
SOURCE_FILES = {
    "attempt.v1.json": {
        "file_sha256": "9291ba097d62e7c5567a927df57f4ea7af237c4001e101465aecf16022975ca9",
        "size_bytes": 2_894,
    },
    "features.v1.safetensors": {
        "file_sha256": "e68fd6be231e90af866e82f9ea6608fcfa74cda414b8c8e80af8f0680294c91d",
        "size_bytes": 11_404_576,
    },
    "materialization.v1.json": {
        "file_sha256": "8a4b5875052cb66168fb0c4aa89e6ea1f3e7c3c21e63f295bf397c1499a8500a",
        "size_bytes": 83_996,
    },
}
AUTHORING_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_toolfailbench_risk_aware_holdout_recovery.py",
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_risk_aware_holdout_recovery_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_toolfailbench_risk_aware_holdout_v2.py",
    "src/agent_tool_reliability/agent/"
    "toolfailbench_risk_aware_holdout_v2.py",
)
FUTURE_OUTPUT_RELATIVE_PATHS = (
    RECOVERY_CANDIDATE_RELATIVE_PATH,
    RECOVERED_FINAL_RELATIVE_PATH,
    RECOVERED_SHARD_EVIDENCE_RELATIVE_PATH,
    v1_contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
    v1_contract.EVALUATION_CANDIDATE_RELATIVE_PATH,
    v1_contract.EVALUATION_FINAL_RELATIVE_PATH,
    v1_contract.EVALUATION_EVIDENCE_RELATIVE_PATH,
)
_FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "messages", "observation", "observations", "prediction",
    "predictions", "probabilities", "prompt", "prompts", "record", "records",
    "row_ids", "selected_tool", "source_orders", "task_id", "task_ids",
    "token_ids", "tool_payload", "tools",
}


class ToolFailBenchRiskAwareHoldoutRecoveryContractError(RuntimeError):
    """The fixed recovery contract or predecessor state is inconsistent."""


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                f"non-finite JSON at {path}"
            )
        return
    if type(value) is list:
        for index, child in enumerate(value):
            _validate_json(child, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                    f"non-string JSON key at {path}"
                )
            _validate_json(child, f"{path}.{key}")
        return
    raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
        f"unsupported JSON at {path}"
    )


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
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "path escapes project root"
        ) from None
    current = PROJECT_ROOT
    if current.is_symlink():
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "project root is a symlink"
        )
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                f"symlink path component is forbidden: {current}"
            )
        if not current.exists():
            if allow_missing:
                return
            raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                f"required path is absent: {current}"
            )


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_no_symlink(path, allow_missing=False)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            f"{label} must be an object"
        )
    _validate_json(value)
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                    f"forbidden contract key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _file_reference(relative: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative
    _assert_no_symlink(path, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            f"reference is not a regular file: {relative}"
        )
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            f"reference is not regular: {relative}"
        )
    digest = sha256_file(path)
    after = path.stat(follow_symlinks=False)
    if (
        before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns,
    ) != (
        after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns,
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            f"reference changed while hashing: {relative}"
        )
    return {
        "file_sha256": digest,
        "relative_path": relative,
        "size_bytes": after.st_size,
    }


def _verify_predecessor() -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    tree = subprocess.run(
        ["git", "show", "-s", "--format=%T", PREDECESSOR_COMMIT],
        cwd=PROJECT_ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREDECESSOR_COMMIT, head],
        cwd=PROJECT_ROOT, check=False, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if (
        ancestor.returncode != 0
        or tree != PREDECESSOR_TREE
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "fixed predecessor provenance differs"
        )
    v1_path = PROJECT_ROOT / V1_CONTRACT_RELATIVE_PATH
    failure_path = PROJECT_ROOT / FAILURE_EVIDENCE_RELATIVE_PATH
    if sha256_file(v1_path) != V1_CONTRACT_FILE_SHA256:
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "v1 contract bytes differ"
        )
    v1_value = _load_json(v1_path, "v1 holdout contract")
    if (
        v1_value.get("semantic_sha256") != V1_CONTRACT_SEMANTIC_SHA256
        or semantic_sha256(v1_value) != V1_CONTRACT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "v1 contract semantics differ"
        )
    if sha256_file(failure_path) != FAILURE_EVIDENCE_FILE_SHA256:
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "failure evidence bytes differ"
        )
    failure = _load_json(failure_path, "failure evidence")
    if (
        failure.get("semantic_sha256") != FAILURE_EVIDENCE_SEMANTIC_SHA256
        or semantic_sha256(failure) != FAILURE_EVIDENCE_SEMANTIC_SHA256
        or failure.get("status") != "terminal-failure-recorded"
        or failure.get("diagnosis", {}).get("cause_established") is not True
        or failure.get("diagnosis", {}).get("model_or_data_failure_established")
        is not False
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "failure evidence semantics differ"
        )
    source = PROJECT_ROOT / SOURCE_CANDIDATE_RELATIVE_PATH
    _assert_no_symlink(source, allow_missing=False)
    if not source.is_dir() or {item.name for item in source.iterdir()} != set(
        SOURCE_FILES
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "source candidate inventory differs"
        )
    for name, expected in SOURCE_FILES.items():
        reference = _file_reference(f"{SOURCE_CANDIDATE_RELATIVE_PATH}/{name}")
        if (
            reference["file_sha256"] != expected["file_sha256"]
            or reference["size_bytes"] != expected["size_bytes"]
        ):
            raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                f"source candidate bytes differ: {name}"
            )
    return {
        "failure_evidence": _file_reference(FAILURE_EVIDENCE_RELATIVE_PATH),
        "source_candidate": {
            "files": {
                name: dict(reference)
                for name, reference in sorted(SOURCE_FILES.items())
            },
            "relative_path": SOURCE_CANDIDATE_RELATIVE_PATH,
        },
        "v1_contract": _file_reference(V1_CONTRACT_RELATIVE_PATH),
    }


def _assert_future_state_absent(
    *, require_runner_absent: bool, require_outputs_absent: bool,
) -> None:
    if require_runner_absent:
        for relative in PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                    "future recovery runner already exists"
                )
    if require_outputs_absent:
        materialization_root = (
            PROJECT_ROOT / v1_contract.MATERIALIZATION_ROOT_RELATIVE_PATH
        )
        _assert_no_symlink(materialization_root, allow_missing=False)
        if not materialization_root.is_dir() or {
            item.name for item in materialization_root.iterdir()
        } != {Path(SOURCE_CANDIDATE_RELATIVE_PATH).name}:
            raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                "pre-recovery materialization inventory differs"
            )
        for relative in FUTURE_OUTPUT_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                    "future recovery/continuation output already exists"
                )


def _implementation_references() -> dict[str, dict[str, Any]]:
    return {
        relative: _file_reference(relative)
        for relative in AUTHORING_IMPLEMENTATION_RELATIVE_PATHS
    }


def build_contract(
    *, require_runner_absent: bool = True, require_outputs_absent: bool = True,
) -> dict[str, Any]:
    _assert_future_state_absent(
        require_runner_absent=require_runner_absent,
        require_outputs_absent=require_outputs_absent,
    )
    predecessor = _verify_predecessor()
    v1_summary = v1_contract.verify_contract_file()
    if (
        v1_summary["contract_file_sha256"] != V1_CONTRACT_FILE_SHA256
        or v1_summary["contract_semantic_sha256"]
        != V1_CONTRACT_SEMANTIC_SHA256
        or v1_summary["holdout_rows"] != 959
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "v1 contract verification differs"
        )
    value: dict[str, Any] = {
        "boundaries": {
            "first_shard_generation_feature_or_prediction_reexecution_allowed": False,
            "official_test_reaccess_allowed": False,
            "probe_fit_partial_fit_or_refit_allowed": False,
            "remaining_nineteen_shards_model_operations_allowed_after_recovery": True,
            "router_threshold_or_metric_policy_change_allowed": False,
            "source_candidate_deletion_or_mutation_allowed": False,
            "tool_execution_allowed": False,
        },
        "contract_version": 2,
        "correction": {
            "actual_loading_info_key": "error_msgs",
            "actual_parameter_device": "mps",
            "allowed_change_count": 2,
            "incorrect_v1_loading_info_key": "error_messages",
            "incorrect_v1_parameter_device": "mps:0",
            "model_data_or_scientific_policy_change": False,
            "scope": "runtime_report_validator_representation_only",
        },
        "implementation": {
            "authoring_files": _implementation_references(),
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "runner_files_present_during_authoring": False,
        },
        "lifecycle": {
            "aggregate_manifest_path": v1_contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            "evaluation_evidence_path": v1_contract.EVALUATION_EVIDENCE_RELATIVE_PATH,
            "evidence_commit_required_before_evaluation": True,
            "first_shard_recovery": [
                "durable_recovery_marker_before_source_candidate_read",
                "exact_source_candidate_copy_without_numeric_operation",
                "corrected_full_candidate_strict_verification",
                "exclusive_final_directory_publish",
                "local_shard_evidence_publish",
            ],
            "materialization_root": v1_contract.MATERIALIZATION_ROOT_RELATIVE_PATH,
            "mixed_execution_commits_in_aggregate_allowed": True,
            "recovered_final": RECOVERED_FINAL_RELATIVE_PATH,
            "recovery_candidate": RECOVERY_CANDIDATE_RELATIVE_PATH,
            "remaining_shards": 19,
            "resume_unit": "complete_domain_by_failure_mode_shard",
            "same_v1_candidate_retry_allowed": False,
            "source_candidate_remains_immutable_after_recovery": True,
        },
        "predecessor": predecessor,
        "predecessor_commit": PREDECESSOR_COMMIT,
        "predecessor_tree": PREDECESSOR_TREE,
        "prior_observation": {
            "corrected_read_only_full_candidate_verification": "pass",
            "first_shard_rows": 48,
            "model_or_data_failure_established": False,
            "post_numeric_validator_failure_observed": True,
            "remaining_shard_outputs_or_metrics_observed": False,
        },
        "scientific_policy": {
            "class_weight_resampling_or_refit_change": False,
            "holdout_rows": 959,
            "metric_or_cost_change": False,
            "probe_candidate_index": 4,
            "probe_c": 0.0001,
            "probe_threshold": 0.5,
            "risk_high_threshold_inclusive": 0.8,
            "risk_low_threshold_inclusive": 0.2,
            "source_v1_contract_semantic_sha256": V1_CONTRACT_SEMANTIC_SHA256,
            "v1_holdout_partition_and_policy_inherited_exactly": True,
        },
        "scope": SCOPE,
        "status": "preregistered-before-recovery-or-continuation",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_contract(
    value: Mapping[str, Any], *, expected: Mapping[str, Any],
) -> None:
    if (
        type(value) is not dict
        or canonical_json_bytes(value) != canonical_json_bytes(expected)
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "recovery contract differs"
        )
    _scan_raw_free(value)


def _write_no_clobber(path: Path, payload: bytes) -> None:
    if path != PROJECT_ROOT / CONTRACT_RELATIVE_PATH:
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "contract path differs"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, allow_missing=False)
    _assert_no_symlink(path, allow_missing=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
            "distinct contract already exists"
        )
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.",
            suffix=".candidate", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as error:
            raise ToolFailBenchRiskAwareHoldoutRecoveryContractError(
                "contract publish lost race"
            ) from error
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def author_contract() -> dict[str, Any]:
    value = build_contract(require_runner_absent=True, require_outputs_absent=True)
    _write_no_clobber(PROJECT_ROOT / CONTRACT_RELATIVE_PATH, pretty_json_bytes(value))
    return verify_contract_file()


def verify_contract_file() -> dict[str, Any]:
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    value = _load_json(path, "recovery contract")
    expected = build_contract(
        require_runner_absent=False, require_outputs_absent=False
    )
    validate_contract(value, expected=expected)
    return {
        "contract_file_sha256": sha256_file(path),
        "contract_semantic_sha256": value["semantic_sha256"],
        "contract_size_bytes": path.stat().st_size,
        "first_shard_numeric_reexecution_allowed": False,
        "remaining_shards": 19,
    }
