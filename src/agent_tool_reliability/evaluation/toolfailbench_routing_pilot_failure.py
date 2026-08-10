"""Record the terminal ToolFailBench routing-pilot materialization failure.

This module is deliberately stdlib-only.  It verifies the preserved candidate
bytes and writes a bounded, raw-free failure manifest.  It never imports the
runner, Torch, Transformers, NumPy, or the probe implementation.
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
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SCOPE = "phase8-toolfailbench-routing-pilot-materialization-attempt1-failure-v1"
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot_materialization_"
    "attempt1_failure.v1.json"
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_materialization_v1.candidate"
)
FINAL_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_materialization_v1"
)
SUCCESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot_materialization.v1.json"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_evaluation_v1.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_evaluation_v1"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot.v1.json"
)

EXPECTED_FILES = {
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
EXPECTED_MARKER_SEMANTIC_SHA256 = (
    "30370b60a7b607abf1ecc65e70e24b47603876ead7f6faf6d8ccdaba8d952d05"
)
EXPECTED_REPORT_SEMANTIC_SHA256 = (
    "cd11fd02139306c3ccda67000dd5ff0f24a34ad0d20827fcff82db818a1f650f"
)
EXPECTED_RECORDS_SHA256 = (
    "f1a338500b3077662b171b89d44879350f4402ab81ef5fe45b679c7cef6753f9"
)
EXPECTED_CONTRACT_SHA256 = (
    "c789746baa8089d79f6ffb8341ac77cf8b06b84a810eb7e87507772c44de8d76"
)
EXPECTED_DATASET_FINGERPRINT = (
    "fd109ba82485fe296837626ae60210728d41a2feb4bd23494aded7682edfa1d4"
)
EXPECTED_TOKENIZATION_FINGERPRINT = (
    "004028f176d68b390eb5cacbb15d8d26c5e89a71d3db2001020fb494e90fc18a"
)
EXPECTED_EXECUTION_COMMIT = "aba0357a466b86592a33f819eadce17d6c607482"
EXPECTED_EXECUTION_TREE = "a1ec925c274121f4c60599bb78b1dba2a463fe55"
EXPECTED_EXECUTION_FILES_SHA256 = (
    "10eda03be95afe8c18b914fcbaa41179ff01af6bc21bce7b734d6323120d7827"
)
EXPECTED_RUNNER_HASHES = {
    "scripts/run_toolfailbench_routing_pilot.py": (
        "85e96790cde57182720cf9cc1f2bb4bfe6d9a318000186df0d0b150ec36607f3"
    ),
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot.py": (
        "c48197227d128c79f3826fb6e6482259df1abb379b06534dfc8452b32cbc51cc"
    ),
}

PROCESS_OBSERVATION = {
    "exit_code": 2,
    "maximum_resident_set_size_bytes": 8_243_838_976,
    "normalized_error": "model runtime value differs",
    "timing_seconds": {
        "real_elapsed": 811.74,
        "system_cpu": 74.58,
        "user_cpu": 350.85,
    },
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "messages", "prediction", "predictions", "probabilities",
    "prompt", "prompts", "record", "records", "row_ids", "selected_tool",
    "task_id", "task_ids", "token_ids", "tool_payload", "tools",
}


class ToolFailBenchRoutingPilotFailureError(RuntimeError):
    """The preserved failure or raw-free evidence is inconsistent."""


@dataclass(frozen=True, slots=True)
class FailurePaths:
    root: Path
    candidate: Path
    final: Path
    success_evidence: Path
    evaluation_candidate: Path
    evaluation_final: Path
    evaluation_evidence: Path
    failure_evidence: Path

    @classmethod
    def production(cls) -> "FailurePaths":
        return cls(
            root=PROJECT_ROOT,
            candidate=PROJECT_ROOT / CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / FINAL_RELATIVE_PATH,
            success_evidence=PROJECT_ROOT / SUCCESS_EVIDENCE_RELATIVE_PATH,
            evaluation_candidate=PROJECT_ROOT / EVALUATION_CANDIDATE_RELATIVE_PATH,
            evaluation_final=PROJECT_ROOT / EVALUATION_FINAL_RELATIVE_PATH,
            evaluation_evidence=PROJECT_ROOT / EVALUATION_EVIDENCE_RELATIVE_PATH,
            failure_evidence=PROJECT_ROOT / FAILURE_EVIDENCE_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class FailureSummary:
    file_sha256: str
    semantic_sha256: str
    size_bytes: int
    marker_file_sha256: str
    report_file_sha256: str
    tensor_file_sha256: str


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    inode: int
    mode: int
    modified_time_ns: int
    size_bytes: int
    file_sha256: str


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


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRoutingPilotFailureError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, child in enumerate(value):
            _validate_json(child, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ToolFailBenchRoutingPilotFailureError(
                    f"non-string JSON key at {path}"
                )
            _validate_json(child, f"{path}.{key}")
        return
    raise ToolFailBenchRoutingPilotFailureError(f"unsupported JSON at {path}")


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


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchRoutingPilotFailureError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchRoutingPilotFailureError(f"{label} must be an object")
    _validate_json(value)
    return value


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ToolFailBenchRoutingPilotFailureError("path escapes project root") from None
    current = root
    if current.is_symlink():
        raise ToolFailBenchRoutingPilotFailureError("project root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolFailBenchRoutingPilotFailureError(
                f"symlink path component is forbidden: {current}"
            )
        if not current.exists():
            if allow_missing:
                return
            raise ToolFailBenchRoutingPilotFailureError(f"required path is absent: {current}")


def _snapshot_file(path: Path, *, root: Path, label: str) -> FileSnapshot:
    _assert_no_symlink(path, root=root, allow_missing=False)
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ToolFailBenchRoutingPilotFailureError(f"{label} is not a regular file")
    digest = _sha256_file(path)
    after = path.stat(follow_symlinks=False)
    if (
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ToolFailBenchRoutingPilotFailureError(f"{label} changed while hashing")
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        modified_time_ns=after.st_mtime_ns,
        size_bytes=after.st_size,
        file_sha256=digest,
    )


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ToolFailBenchRoutingPilotFailureError(
                    f"forbidden failure-evidence key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _validate_runtime(runtime: Any, *, base_model_class: str | None) -> None:
    if type(runtime) is not dict:
        raise ToolFailBenchRoutingPilotFailureError("model runtime must be an object")
    if (
        runtime.get("model_class") != "Qwen3ForCausalLM"
        or runtime.get("base_model_class") != base_model_class
        or runtime.get("runtime_parameter_count") != 1_720_574_976
        or runtime.get("input_output_embeddings_tied") is not True
        or runtime.get("attention_implementation") != "eager"
        or runtime.get("silent_device_fallback") is not False
        or runtime.get("parameter_devices") != ["mps"]
        or runtime.get("floating_parameter_dtypes") != ["float16"]
        or runtime.get("loading_info_counts") != {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        }
    ):
        raise ToolFailBenchRoutingPilotFailureError("observed model runtime differs")


def _validate_preserved_failure(paths: FailurePaths) -> tuple[dict[str, Any], dict[str, Any], dict[str, FileSnapshot]]:
    if paths != FailurePaths.production():
        raise ToolFailBenchRoutingPilotFailureError("only fixed production paths are allowed")
    _assert_no_symlink(paths.candidate, root=paths.root, allow_missing=False)
    if not paths.candidate.is_dir():
        raise ToolFailBenchRoutingPilotFailureError("candidate directory is absent")
    inventory = {item.name for item in paths.candidate.iterdir()}
    if inventory != set(EXPECTED_FILES):
        raise ToolFailBenchRoutingPilotFailureError("candidate inventory differs")
    snapshots: dict[str, FileSnapshot] = {}
    for name, expected in EXPECTED_FILES.items():
        snapshot = _snapshot_file(
            paths.candidate / name, root=paths.root, label=f"candidate {name}"
        )
        if (
            snapshot.file_sha256 != expected["file_sha256"]
            or snapshot.size_bytes != expected["size_bytes"]
        ):
            raise ToolFailBenchRoutingPilotFailureError(f"candidate {name} bytes differ")
        snapshots[name] = snapshot
    for path in (
        paths.final,
        paths.success_evidence,
        paths.evaluation_candidate,
        paths.evaluation_final,
        paths.evaluation_evidence,
    ):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
        if path.exists() or path.is_symlink():
            raise ToolFailBenchRoutingPilotFailureError(
                f"unexpected success/evaluation output exists: {path}"
            )
    marker = _load_json(paths.candidate / "attempt.v1.json", "attempt marker")
    report = _load_json(paths.candidate / "materialization.v1.json", "candidate report")
    if (
        semantic_sha256(marker) != marker.get("semantic_sha256")
        or marker.get("semantic_sha256") != EXPECTED_MARKER_SEMANTIC_SHA256
        or marker.get("status") != "routing_pilot_materialization_boundary_armed"
        or marker.get("dataset_fingerprint") != EXPECTED_DATASET_FINGERPRINT
        or marker.get("tokenization_fingerprint") != EXPECTED_TOKENIZATION_FINGERPRINT
        or marker.get("contract_file_sha256") != EXPECTED_CONTRACT_SHA256
    ):
        raise ToolFailBenchRoutingPilotFailureError("attempt marker semantics differ")
    execution = marker.get("execution")
    if (
        type(execution) is not dict
        or execution.get("execution_commit") != EXPECTED_EXECUTION_COMMIT
        or execution.get("execution_tree") != EXPECTED_EXECUTION_TREE
        or execution.get("files_sha256") != EXPECTED_EXECUTION_FILES_SHA256
        or {
            key: value.get("file_sha256")
            for key, value in execution.get("files", {}).items()
        }
        != EXPECTED_RUNNER_HASHES
    ):
        raise ToolFailBenchRoutingPilotFailureError("attempt execution anchors differ")
    if (
        semantic_sha256(report) != report.get("semantic_sha256")
        or report.get("semantic_sha256") != EXPECTED_REPORT_SEMANTIC_SHA256
        or report.get("records_sha256") != EXPECTED_RECORDS_SHA256
        or type(report.get("records")) is not list
        or len(report["records"]) != 40
        or report.get("status") != "complete"
        or report.get("materialization_version") != 1
        or report.get("tensor") != {
            "file_sha256": EXPECTED_FILES["features.v1.safetensors"]["file_sha256"],
            "relative_path": (
                "experiments/local/phase8/qwen3_1_7b/"
                "toolfailbench_routing_pilot_materialization_v1/features.v1.safetensors"
            ),
            "size_bytes": EXPECTED_FILES["features.v1.safetensors"]["size_bytes"],
        }
    ):
        raise ToolFailBenchRoutingPilotFailureError("candidate report semantics differ")
    runtimes = report.get("model_runtime")
    if type(runtimes) is not dict or set(runtimes) != {"feature", "generation"}:
        raise ToolFailBenchRoutingPilotFailureError("model runtime inventory differs")
    _validate_runtime(runtimes["generation"], base_model_class=None)
    _validate_runtime(runtimes["feature"], base_model_class="Qwen3Model")
    if report.get("boundaries") != {
        "evaluation_metric_computed": False,
        "feature_forward_performed": True,
        "generation_performed": True,
        "model_loaded": True,
        "probe_fit_or_refit_performed": False,
        "route_predictions_observed": True,
        "tool_execution_performed": False,
    }:
        raise ToolFailBenchRoutingPilotFailureError("candidate boundary facts differ")
    return marker, report, snapshots


def _build_failure_evidence(
    marker: Mapping[str, Any], report: Mapping[str, Any]
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": "toolfailbench_routing_pilot_materialization_v1",
        "attempt": {
            "attempt_number": 1,
            "automatic_retry_allowed": False,
            "candidate_inventory": {
                name: dict(reference) for name, reference in sorted(EXPECTED_FILES.items())
            },
            "candidate_preserved": True,
            "marker_status": marker["status"],
        },
        "boundary_facts": dict(report["boundaries"]),
        "candidate_aggregate": {
            "corrected_runtime_full_candidate_verification": "pass",
            "pilot_rows": 40,
            "report_semantic_sha256": EXPECTED_REPORT_SEMANTIC_SHA256,
            "row_aggregate_sha256": EXPECTED_RECORDS_SHA256,
            "tensor_file_sha256": EXPECTED_FILES["features.v1.safetensors"]["file_sha256"],
            "tensor_size_bytes": EXPECTED_FILES["features.v1.safetensors"]["size_bytes"],
        },
        "diagnosis": {
            "actual_loading_info_key": "error_msgs",
            "actual_parameter_device": "mps",
            "cause_established": True,
            "failure_stage": "post-numeric candidate strict report validation",
            "incorrect_validator_loading_info_key": "error_messages",
            "incorrect_validator_parameter_device": "mps:0",
            "model_or_data_failure_established": False,
            "normalized_cause": "runner runtime validator disagreed with the shared Qwen runtime schema",
        },
        "execution": {
            "contract_file_sha256": EXPECTED_CONTRACT_SHA256,
            "dataset_fingerprint": EXPECTED_DATASET_FINGERPRINT,
            "execution_commit": EXPECTED_EXECUTION_COMMIT,
            "execution_files_sha256": EXPECTED_EXECUTION_FILES_SHA256,
            "execution_tree": EXPECTED_EXECUTION_TREE,
            "tokenization_fingerprint": EXPECTED_TOKENIZATION_FINGERPRINT,
        },
        "failure_version": 1,
        "next_boundary": {
            "same_v1_attempt_retry_allowed": False,
            "versioned_recovery_contract_required": True,
            "v1_candidate_deletion_or_mutation_allowed": False,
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
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    _assert_no_symlink(path, root=root, allow_missing=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRoutingPilotFailureError("distinct failure evidence already exists")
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
            raise ToolFailBenchRoutingPilotFailureError(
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
    _write_no_clobber(paths.failure_evidence, pretty_json_bytes(value), root=paths.root)
    verified = verify_failure_evidence()
    _, _, after = _validate_preserved_failure(paths)
    if before != after:
        raise ToolFailBenchRoutingPilotFailureError("preserved candidate changed")
    return verified


def verify_failure_evidence() -> FailureSummary:
    paths = FailurePaths.production()
    marker, report, before = _validate_preserved_failure(paths)
    _assert_no_symlink(paths.failure_evidence, root=paths.root, allow_missing=False)
    evidence = _load_json(paths.failure_evidence, "failure evidence")
    expected = _build_failure_evidence(marker, report)
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise ToolFailBenchRoutingPilotFailureError("failure evidence differs")
    if evidence.get("semantic_sha256") != semantic_sha256(evidence):
        raise ToolFailBenchRoutingPilotFailureError("failure evidence semantic hash differs")
    _scan_raw_free(evidence)
    _, _, after = _validate_preserved_failure(paths)
    if before != after:
        raise ToolFailBenchRoutingPilotFailureError("preserved candidate changed")
    return _summary(paths, evidence)
