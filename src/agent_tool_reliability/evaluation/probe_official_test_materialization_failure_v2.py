"""Record the terminal official-test materialization v2 preflight failure."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FAILED_RUNNER_COMMIT = "8af278c0f987249b77930a229963d28ac5b3424c"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_materialization.v2.json"
)
CONTRACT_SHA256 = "76472717f0908608af683bd011fae0618fb805bdb9b5a807fbc09141d4217a72"
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_materialization_v2.preflight.candidate"
)
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_materialization_"
    "preflight_attempt1_failure.v2.json"
)
EXPECTED_FILES = {
    "attempt": {
        "relative_path": f"{CANDIDATE_RELATIVE_PATH}/attempt.v2.json",
        "file_sha256": "86d71dd3110cb950c89a61e3154f8812c0ce33919782062dadb8b252bcbd2e62",
        "semantic_sha256": "e65d11aac9fbdca6a9bf52908aa4e2c3eeb9137a01690ce0e0783698bc7d1c6d",
        "size_bytes": 4_633,
    },
    "failure": {
        "relative_path": f"{CANDIDATE_RELATIVE_PATH}/failure.v2.json",
        "file_sha256": "592ef4c9ffad21c9ed1178441e58b0e3bda900b1118862abe4719f6fec7c80e8",
        "semantic_sha256": "d29ac2b1901ded6b1ff071f9ea900077a08f5a73b0b2f8ff09fd2b67f1cf565e",
        "size_bytes": 647,
    },
}
EXPECTED_RUNNER_FILES = {
    "scripts/materialize_probe_official_test_v2.py": (
        "ad3f6eda15dff33decb80a2b368b939a2cf41ac1c40cc790cb855dcc15f00fab"
    ),
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_materialization_v2.py"
    ): "a9c4546c9d000e83a8cd5291b347ef91c932f417498cee0231a64f9d20f8ab08",
}
EXPECTED_FAILURE_MESSAGE = (
    "task 11501 violates the materialization protocol: "
    "ProbeMaterializationProtocolError"
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_KEYS = frozenset(
    {
        "answer", "answers", "hidden_states", "hidden_values", "instruction",
        "instructions", "label", "labels", "logits", "observations",
        "parameters", "predictions", "probabilities", "prompt", "prompts",
        "records", "rows", "steps", "task_ids", "tools",
    }
)


class MaterializationFailureV2Error(RuntimeError):
    """The preserved v2 failure state or evidence differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise MaterializationFailureV2Error(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise MaterializationFailureV2Error("non-string JSON key")
            _json_safe(item, f"{path}.{key}")
        return
    raise MaterializationFailureV2Error(f"unsupported JSON type at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {key: item for key, item in value.items() if key != "semantic_sha256"}
        )
    )


def _load(path: Path, label: str) -> dict[str, Any]:
    observed = os.lstat(path)
    if not stat.S_ISREG(observed.st_mode):
        raise MaterializationFailureV2Error(f"{label} is not a regular file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if type(value) is not dict:
        raise MaterializationFailureV2Error(f"{label} is not an object")
    _json_safe(value)
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise MaterializationFailureV2Error(f"{label} semantic hash differs")
    return value


def _walk_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key in _FORBIDDEN_KEYS:
                raise MaterializationFailureV2Error(f"raw key at {path}.{key}")
            _walk_raw_free(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_raw_free(item, f"{path}[{index}]")


def _reference(root: Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    path = root / expected["relative_path"]
    value = _load(path, expected["relative_path"])
    observed = os.lstat(path)
    if sha256_file(path) != expected["file_sha256"] or observed.st_size != expected["size_bytes"] or value["semantic_sha256"] != expected["semantic_sha256"]:
        raise MaterializationFailureV2Error("preserved failure file differs")
    return dict(expected)


def capture_failure(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = root.absolute()
    candidate = root / CANDIDATE_RELATIVE_PATH
    if candidate.is_symlink() or not candidate.is_dir() or {
        item.name for item in candidate.iterdir()
    } != {"attempt.v2.json", "failure.v2.json"}:
        raise MaterializationFailureV2Error("failure candidate inventory differs")
    attempt_ref = _reference(root, EXPECTED_FILES["attempt"])
    failure_ref = _reference(root, EXPECTED_FILES["failure"])
    attempt = _load(root / attempt_ref["relative_path"], "attempt marker")
    failure = _load(root / failure_ref["relative_path"], "failure record")
    if attempt.get("attempt_number") != 1 or type(attempt.get("attempt_number")) is not int or attempt.get("stage") != "preflight" or attempt.get("status") != "official_test_materialization_v2_preflight_boundary_armed" or attempt.get("execution", {}).get("current_commit") != FAILED_RUNNER_COMMIT or attempt.get("execution", {}).get("runner_commit") != FAILED_RUNNER_COMMIT:
        raise MaterializationFailureV2Error("attempt marker binding differs")
    for relative, expected_hash in EXPECTED_RUNNER_FILES.items():
        entry = attempt.get("execution", {}).get("files", {}).get(relative)
        path = root / relative
        if entry != {"file_sha256": expected_hash, "size_bytes": path.stat().st_size} or sha256_file(path) != expected_hash:
            raise MaterializationFailureV2Error("failed runner source differs")
    expected_failure = {
        "category_module": "agent_tool_reliability.models.qwen3_probe_materialization",
        "category_qualname": "ProbeMaterializationInputError",
        "message": EXPECTED_FAILURE_MESSAGE,
        "message_sha256": sha256_bytes(EXPECTED_FAILURE_MESSAGE.encode("utf-8")),
        "operation": "label-operation",
    }
    if failure.get("detail") != expected_failure or failure.get("outcome") != "operation-failed-without-warning" or failure.get("status") != "terminal-candidate-preserved":
        raise MaterializationFailureV2Error("failure detail differs")
    absent = [
        "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v2",
        "experiments/manifests/phase1h_qwen3_1_7b_official_test_materialization_preflight.v2.json",
        "experiments/manifests/phase1h_qwen3_1_7b_official_test_materialization_labels.v2.json",
        "experiments/manifests/phase1h_qwen3_1_7b_official_test_materialization_features.v2.json",
        "experiments/manifests/phase1h_qwen3_1_7b_official_test_materialization_readiness.v2.json",
    ]
    for relative in absent:
        path = root / relative
        if path.exists() or path.is_symlink():
            raise MaterializationFailureV2Error(f"unexpected success output: {relative}")
    value = {
        "artifact_namespace": "project_independent_official_test_materialization_v2",
        "attempt_marker": attempt_ref,
        "boundaries": {
            "feature_materialization_performed": False,
            "label_generation_performed": False,
            "label_operation_entered": True,
            "model_weights_loaded": False,
            "network_accessed": False,
            "official_test_metric_or_performance_observed": False,
            "official_test_rows_selected": 15,
            "prediction_or_metric_computed": False,
            "probe_refit_performed": False,
            "tokenizer_loaded": True,
        },
        "contract": {
            "file_sha256": CONTRACT_SHA256,
            "relative_path": CONTRACT_RELATIVE_PATH,
        },
        "failure_record": failure_ref,
        "outcome": {
            "kind": "preflight-operation-failed-without-warning",
            "operation": "label-operation",
            "reason": "train-id-grammar-rejected-official-test-id-11501",
            "same_version_retry_allowed": False,
        },
        "scope": "phase1h-official-test-materialization-preflight-failure-v2",
        "status": "recorded",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _walk_raw_free(value)
    return value


def validate_evidence(value: Mapping[str, Any], root: Path = PROJECT_ROOT) -> None:
    expected = capture_failure(root)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise MaterializationFailureV2Error("failure evidence differs")


def write_evidence(root: Path = PROJECT_ROOT) -> str:
    root = root.absolute()
    value = capture_failure(root)
    payload = pretty_json_bytes(value)
    destination = root / EVIDENCE_RELATIVE_PATH
    candidate = destination.parent / f".{destination.name}.candidate"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if candidate.exists() or candidate.is_symlink():
        raise MaterializationFailureV2Error("orphan evidence candidate exists")
    if destination.exists() or destination.is_symlink():
        if destination.is_file() and not destination.is_symlink() and destination.read_bytes() == payload:
            return "unchanged"
        raise MaterializationFailureV2Error("refusing to overwrite failure evidence")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise MaterializationFailureV2Error("competing evidence exists") from error
    directory = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    candidate.unlink()
    validate_evidence(_load(destination, "failure evidence"), root)
    return "created"


def verify_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / EVIDENCE_RELATIVE_PATH
    candidate = path.parent / f".{path.name}.candidate"
    if candidate.exists() or candidate.is_symlink():
        raise MaterializationFailureV2Error("orphan evidence candidate exists")
    value = _load(path, "failure evidence")
    validate_evidence(value, root)
    return value
