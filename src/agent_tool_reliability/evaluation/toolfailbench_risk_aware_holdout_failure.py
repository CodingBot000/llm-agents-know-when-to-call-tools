"""Record the first Phase 9 holdout materialization failure.

This module is deliberately standard-library-only.  It verifies the exact
preserved first-shard candidate and writes a bounded, raw-free tracked failure
manifest.  It never imports the materialization runner or a numeric package.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCOPE = "phase9-toolfailbench-risk-aware-holdout-materialization-attempt1-failure-v1"
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout_materialization_"
    "attempt1_failure.v1.json"
)
MATERIALIZATION_ROOT_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    "toolfailbench_risk_aware_holdout_materialization_v1"
)
CANDIDATE_NAME = ".cybersecurity__control.candidate"
FINAL_NAME = "cybersecurity__control"
SHARD_EVIDENCE_NAME = "cybersecurity__control.evidence.v1.json"
SUCCESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout_materialization.v1.json"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    ".toolfailbench_risk_aware_holdout_evaluation_v1.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    "toolfailbench_risk_aware_holdout_evaluation_v1"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json"
)

EXPECTED_FILES = {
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
EXPECTED_MARKER_SEMANTIC_SHA256 = (
    "dc49ae933f53dac8bd23606ba5929f69315841405ea98091b861fb8158c82eb8"
)
EXPECTED_REPORT_SEMANTIC_SHA256 = (
    "88ace03fb30af1c9fb837acfffc870f4124c0f0b1351308d07d93c43e6a39fd1"
)
EXPECTED_RECORDS_SHA256 = (
    "6d6e0fafd5bd2f7daf4c1764c2a3c9d47fccf9ae916daf5f71ad6a7044e1aaf3"
)
EXPECTED_CONTRACT_SHA256 = (
    "686e5846467f4c250e2697a2192f1c1e666dbdca71a49cbd5a145a6a3e839992"
)
EXPECTED_FULL_DATASET_FINGERPRINT = (
    "3c705578fdc383cf2f49be264f6406ba21344e156352d5616a0e1b85a8f7fa4a"
)
EXPECTED_SHARD_DATASET_FINGERPRINT = (
    "255fcc366533fd382778c2a90fda4b70fe0afd1738e49709cd96e8d8dea6de5e"
)
EXPECTED_TOKENIZATION_FINGERPRINT = (
    "de17b9f5ad35a56818aff24439d4f197b10a73264dda9c70bb000233595a577d"
)
EXPECTED_EXECUTION_COMMIT = "ef70868bb2563b8d1fffa929be5d2d4ce5e1be39"
EXPECTED_EXECUTION_TREE = "062731f7f64031d55f05d898554841dfbb327c77"
EXPECTED_EXECUTION_FILES_SHA256 = (
    "46dbb4147ac33d17bbeb1fe5ab0da5804d806f1d93252b1308bffb4be4b39344"
)
EXPECTED_RUNNER_HASHES = {
    "scripts/run_toolfailbench_risk_aware_holdout.py": (
        "86e7922ff770b8d4d8aaff9f3e90fe4cf75440edc30830d72ba2a591d1a37fc1"
    ),
    "src/agent_tool_reliability/agent/toolfailbench_risk_aware_holdout.py": (
        "98d08b26982dad77245170c136a000d05d45350c63a276f2454f411a6011465e"
    ),
}
PROCESS_OBSERVATION = {
    "exit_code": 2,
    "maximum_resident_set_size_bytes": 7_305_347_072,
    "normalized_error": "model runtime value differs",
    "timing_seconds": {
        "real_elapsed": 1_163.67,
        "system_cpu": 120.10,
        "user_cpu": 566.23,
    },
}

_FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "messages", "observation", "observations", "prediction",
    "predictions", "probabilities", "prompt", "prompts", "record", "records",
    "row_ids", "selected_tool", "source_orders", "task_id", "task_ids",
    "token_ids", "tool_payload", "tools",
}


class ToolFailBenchRiskAwareHoldoutFailureError(RuntimeError):
    """The preserved failure state or failure evidence is inconsistent."""


@dataclass(frozen=True, slots=True)
class FailurePaths:
    root: Path
    materialization_root: Path
    candidate: Path
    final: Path
    shard_evidence: Path
    success_evidence: Path
    evaluation_candidate: Path
    evaluation_final: Path
    evaluation_evidence: Path
    failure_evidence: Path

    @classmethod
    def production(cls) -> "FailurePaths":
        materialization_root = PROJECT_ROOT / MATERIALIZATION_ROOT_RELATIVE_PATH
        return cls(
            root=PROJECT_ROOT,
            materialization_root=materialization_root,
            candidate=materialization_root / CANDIDATE_NAME,
            final=materialization_root / FINAL_NAME,
            shard_evidence=materialization_root / SHARD_EVIDENCE_NAME,
            success_evidence=PROJECT_ROOT / SUCCESS_EVIDENCE_RELATIVE_PATH,
            evaluation_candidate=PROJECT_ROOT / EVALUATION_CANDIDATE_RELATIVE_PATH,
            evaluation_final=PROJECT_ROOT / EVALUATION_FINAL_RELATIVE_PATH,
            evaluation_evidence=PROJECT_ROOT / EVALUATION_EVIDENCE_RELATIVE_PATH,
            failure_evidence=PROJECT_ROOT / FAILURE_EVIDENCE_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    inode: int
    mode: int
    modified_time_ns: int
    size_bytes: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class FailureSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    marker_file_sha256: str
    report_file_sha256: str
    tensor_file_sha256: str


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRiskAwareHoldoutFailureError(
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
                raise ToolFailBenchRiskAwareHoldoutFailureError(
                    f"non-string JSON key at {path}"
                )
            _validate_json(child, f"{path}.{key}")
        return
    raise ToolFailBenchRiskAwareHoldoutFailureError(f"unsupported JSON at {path}")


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


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        canonical_json_bytes(
            {key: child for key, child in value.items() if key != "semantic_sha256"}
        )
    )


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "path escapes project root"
        ) from None
    current = root
    if current.is_symlink():
        raise ToolFailBenchRiskAwareHoldoutFailureError("project root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                f"symlink path component is forbidden: {current}"
            )
        if not current.exists():
            if allow_missing:
                return
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                f"required path is absent: {current}"
            )


def _snapshot_file(path: Path, *, root: Path, label: str) -> FileSnapshot:
    _assert_no_symlink(path, root=root, allow_missing=False)
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            f"{label} is not a regular file"
        )
    digest = _sha256_file(path)
    after = path.stat(follow_symlinks=False)
    if (
        before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns,
    ) != (
        after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns,
    ):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            f"{label} changed while hashing"
        )
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        modified_time_ns=after.st_mtime_ns,
        size_bytes=after.st_size,
        file_sha256=digest,
    )


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchRiskAwareHoldoutFailureError(f"{label} must be an object")
    _validate_json(value)
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ToolFailBenchRiskAwareHoldoutFailureError(
                    f"forbidden failure-evidence key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _validate_runtime(runtime: Any) -> None:
    if type(runtime) is not dict:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "model runtime must be an object"
        )
    exact = {
        "attention_implementation": "eager",
        "base_model_class": None,
        "floating_parameter_dtypes": ["float16"],
        "input_output_embeddings_tied": True,
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "model_class": "Qwen3ForCausalLM",
        "parameter_devices": ["mps"],
        "runtime_parameter_count": 1_720_574_976,
        "silent_device_fallback": False,
    }
    for key, expected in exact.items():
        if canonical_json_bytes(runtime.get(key)) != canonical_json_bytes(expected):
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                f"observed model runtime differs at {key}"
            )
    for key in (
        "checkpoint_load_seconds", "device_transfer_seconds",
        "model_memory_footprint_bytes",
    ):
        value = runtime.get(key)
        if type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0:
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                f"observed model runtime timing/size differs at {key}"
            )


def _validate_preserved_failure(
    paths: FailurePaths,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, FileSnapshot]]:
    if paths != FailurePaths.production():
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "only fixed production paths are allowed"
        )
    _assert_no_symlink(
        paths.materialization_root, root=paths.root, allow_missing=False
    )
    if not paths.materialization_root.is_dir() or {
        item.name for item in paths.materialization_root.iterdir()
    } != {CANDIDATE_NAME}:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "materialization root inventory differs"
        )
    _assert_no_symlink(paths.candidate, root=paths.root, allow_missing=False)
    if not paths.candidate.is_dir() or {
        item.name for item in paths.candidate.iterdir()
    } != set(EXPECTED_FILES):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "candidate inventory differs"
        )
    snapshots: dict[str, FileSnapshot] = {}
    for name, expected in EXPECTED_FILES.items():
        snapshot = _snapshot_file(
            paths.candidate / name, root=paths.root, label=f"candidate {name}"
        )
        if (
            snapshot.file_sha256 != expected["file_sha256"]
            or snapshot.size_bytes != expected["size_bytes"]
        ):
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                f"candidate {name} bytes differ"
            )
        snapshots[name] = snapshot
    for path in (
        paths.final, paths.shard_evidence, paths.success_evidence,
        paths.evaluation_candidate, paths.evaluation_final,
        paths.evaluation_evidence,
    ):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
        if path.exists() or path.is_symlink():
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                f"unexpected success/evaluation output exists: {path}"
            )

    marker = _load_json(paths.candidate / "attempt.v1.json", "attempt marker")
    report = _load_json(
        paths.candidate / "materialization.v1.json", "candidate report"
    )
    if (
        marker.get("semantic_sha256") != EXPECTED_MARKER_SEMANTIC_SHA256
        or semantic_sha256(marker) != EXPECTED_MARKER_SEMANTIC_SHA256
        or marker.get("status") != "risk-aware-holdout-shard-boundary-armed"
        or marker.get("attempt_number") != 1
        or marker.get("row_count") != 48
        or marker.get("full_holdout_dataset_fingerprint")
        != EXPECTED_FULL_DATASET_FINGERPRINT
        or marker.get("shard_dataset_fingerprint")
        != EXPECTED_SHARD_DATASET_FINGERPRINT
        or marker.get("tokenization_fingerprint")
        != EXPECTED_TOKENIZATION_FINGERPRINT
        or marker.get("contract_file_sha256") != EXPECTED_CONTRACT_SHA256
        or marker.get("shard") != {
            "domain": "cybersecurity",
            "slug": "cybersecurity__control",
            "target_failure_mode": "control",
        }
    ):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "attempt marker semantics differ"
        )
    execution = marker.get("execution")
    if (
        type(execution) is not dict
        or execution.get("execution_commit") != EXPECTED_EXECUTION_COMMIT
        or execution.get("execution_tree") != EXPECTED_EXECUTION_TREE
        or execution.get("files_sha256") != EXPECTED_EXECUTION_FILES_SHA256
        or {
            key: value.get("file_sha256")
            for key, value in execution.get("files", {}).items()
        } != EXPECTED_RUNNER_HASHES
    ):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "attempt execution anchors differ"
        )
    if (
        report.get("semantic_sha256") != EXPECTED_REPORT_SEMANTIC_SHA256
        or semantic_sha256(report) != EXPECTED_REPORT_SEMANTIC_SHA256
        or report.get("records_sha256") != EXPECTED_RECORDS_SHA256
        or type(report.get("records")) is not list
        or len(report["records"]) != 48
        or report.get("row_count") != 48
        or report.get("status") != "complete"
        or report.get("materialization_version") != 1
        or report.get("execution") != execution
        or report.get("tensor") != {
            "file_sha256": EXPECTED_FILES["features.v1.safetensors"]["file_sha256"],
            "relative_path": (
                f"{MATERIALIZATION_ROOT_RELATIVE_PATH}/{FINAL_NAME}/"
                "features.v1.safetensors"
            ),
            "size_bytes": EXPECTED_FILES["features.v1.safetensors"]["size_bytes"],
        }
    ):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "candidate report semantics differ"
        )
    _validate_runtime(report.get("model_runtime"))
    expected_boundaries = {
        "evaluation_metric_computed": False,
        "feature_forward_performed": True,
        "generation_performed": True,
        "model_loaded": True,
        "probe_fit_or_refit_performed": False,
        "route_predictions_observed": True,
        "tool_execution_performed": False,
    }
    if canonical_json_bytes(report.get("boundaries")) != canonical_json_bytes(
        expected_boundaries
    ):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "candidate boundary facts differ"
        )
    return marker, report, snapshots


def _build_failure_evidence(
    marker: Mapping[str, Any], report: Mapping[str, Any]
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": "toolfailbench_risk_aware_holdout_materialization_v1",
        "attempt": {
            "attempt_number": 1,
            "automatic_retry_allowed": False,
            "candidate_inventory": {
                name: dict(reference)
                for name, reference in sorted(EXPECTED_FILES.items())
            },
            "candidate_preserved": True,
            "marker_status": marker["status"],
            "shard": "cybersecurity__control",
        },
        "boundary_facts": dict(report["boundaries"]),
        "candidate_aggregate": {
            "corrected_runtime_full_candidate_verification": "pass",
            "report_semantic_sha256": EXPECTED_REPORT_SEMANTIC_SHA256,
            "row_aggregate_sha256": EXPECTED_RECORDS_SHA256,
            "shard_rows": 48,
            "tensor_file_sha256": EXPECTED_FILES["features.v1.safetensors"][
                "file_sha256"
            ],
            "tensor_size_bytes": EXPECTED_FILES["features.v1.safetensors"][
                "size_bytes"
            ],
        },
        "diagnosis": {
            "actual_loading_info_key": "error_msgs",
            "actual_parameter_device": "mps",
            "cause_established": True,
            "failure_stage": "post-numeric first-shard strict report validation",
            "incorrect_validator_loading_info_key": "error_messages",
            "incorrect_validator_parameter_device": "mps:0",
            "model_or_data_failure_established": False,
            "normalized_cause": (
                "runner runtime validator disagreed with the shared Qwen runtime schema"
            ),
        },
        "execution": {
            "contract_file_sha256": EXPECTED_CONTRACT_SHA256,
            "execution_commit": EXPECTED_EXECUTION_COMMIT,
            "execution_files_sha256": EXPECTED_EXECUTION_FILES_SHA256,
            "execution_tree": EXPECTED_EXECUTION_TREE,
            "full_holdout_dataset_fingerprint": EXPECTED_FULL_DATASET_FINGERPRINT,
            "shard_dataset_fingerprint": EXPECTED_SHARD_DATASET_FINGERPRINT,
            "tokenization_fingerprint": EXPECTED_TOKENIZATION_FINGERPRINT,
        },
        "failure_version": 1,
        "next_boundary": {
            "same_v1_attempt_retry_allowed": False,
            "source_candidate_deletion_or_mutation_allowed": False,
            "versioned_validator_only_recovery_contract_required": True,
        },
        "process_observation": PROCESS_OBSERVATION,
        "raw_free": True,
        "scope": SCOPE,
        "status": "terminal-failure-recorded",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    if path != FailurePaths.production().failure_evidence:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "only the fixed failure evidence path is writable"
        )
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    _assert_no_symlink(path, root=root, allow_missing=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "distinct failure evidence already exists"
        )
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.",
            suffix=".candidate", delete=False,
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
            raise ToolFailBenchRiskAwareHoldoutFailureError(
                "competing failure evidence bytes were preserved"
            ) from None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _summary(paths: FailurePaths, value: Mapping[str, Any]) -> FailureSummary:
    return FailureSummary(
        file_sha256=_sha256_file(paths.failure_evidence),
        semantic_sha256=str(value["semantic_sha256"]),
        size_bytes=paths.failure_evidence.stat().st_size,
        marker_file_sha256=EXPECTED_FILES["attempt.v1.json"]["file_sha256"],
        report_file_sha256=EXPECTED_FILES["materialization.v1.json"]["file_sha256"],
        tensor_file_sha256=EXPECTED_FILES["features.v1.safetensors"]["file_sha256"],
    )


def author_failure_evidence() -> FailureSummary:
    paths = FailurePaths.production()
    marker, report, before = _validate_preserved_failure(paths)
    value = _build_failure_evidence(marker, report)
    _write_no_clobber(
        paths.failure_evidence, pretty_json_bytes(value), root=paths.root
    )
    verified = verify_failure_evidence()
    _, _, after = _validate_preserved_failure(paths)
    if before != after:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "preserved candidate changed"
        )
    return verified


def verify_failure_evidence() -> FailureSummary:
    paths = FailurePaths.production()
    marker, report, before = _validate_preserved_failure(paths)
    _assert_no_symlink(
        paths.failure_evidence, root=paths.root, allow_missing=False
    )
    evidence = _load_json(paths.failure_evidence, "failure evidence")
    expected = _build_failure_evidence(marker, report)
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "failure evidence differs"
        )
    if evidence.get("semantic_sha256") != semantic_sha256(evidence):
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "failure evidence semantic hash differs"
        )
    _scan_raw_free(evidence)
    _, _, after = _validate_preserved_failure(paths)
    if before != after:
        raise ToolFailBenchRiskAwareHoldoutFailureError(
            "preserved candidate changed"
        )
    return _summary(paths, evidence)
