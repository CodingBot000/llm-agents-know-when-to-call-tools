"""Record the first official-test source campaign failure without row access.

This module is deliberately standard-library-only.  It verifies the durable
source-attempt marker, the absence of every successful/downstream output, and
publishes one raw-free failure record.  It never imports the dataset loader,
NumPy, Torch, Transformers, scikit-learn, or the production source runner.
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
import subprocess
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ARTIFACT_NAMESPACE = "project_independent_official_test_v1"
SCOPE = "phase1h-official-test-source-attempt1-failure-v1"
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_attempt1_failure.v1.json"
)
MARKER_DIRECTORY_RELATIVE_PATH = (
    "data/processed/.when2tool_single_hop_official_test_source.v1.candidate"
)
MARKER_RELATIVE_PATH = f"{MARKER_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
SOURCE_INDEX_RELATIVE_PATH = (
    "data/processed/when2tool_single_hop_official_test_index.v1.json"
)
SOURCE_MANIFEST_RELATIVE_PATH = (
    "data/manifests/when2tool_single_hop_official_test_source.v1.json"
)
LOCAL_ROOT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/official_test_v1"
)
DOWNSTREAM_EVIDENCE_RELATIVE_PATHS = (
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_preflight.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_labels.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_features.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_readiness.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_evaluation.v1.json",
)
CACHE_INCOMPLETE_RELATIVE_PATH = (
    "data/cache/huggingface/hub/datasets--cesun--When2Tool/blobs/"
    "d8e4997be7bf697a1d8ffa9b273c7f81c30f47a70d92d2fad40b2ad7c20cfc55.incomplete"
)

RECORDER_RELATIVE_PATHS = (
    "scripts/record_official_test_source_failure.py",
    "src/agent_tool_reliability/evaluation/probe_official_test_source_failure.py",
)
RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_probe_official_test.py",
    "scripts/evaluate_probe_official_test.py",
    "src/agent_tool_reliability/evaluation/probe_official_test.py",
)

RUNNER_COMMIT = "f0082f957e7bd00f3ef08e2cfb928aecef200f90"
RUNNER_TREE = "ffd0bd9df71829aa122bd4968b5b806c8b52011a"
PREREGISTRATION_COMMIT = "fb8ffa61a9938a0a117b7ec6f55bcccefdf2446d"
PREREGISTRATION_TREE = "11bc11c5173bd803cdb4a2362061f8523b28a36d"
CONTRACT_SHA256 = (
    "074a5d6b3c2182fd734d7c4d04b4a770165d0d41d4540b72a2c9b65d0414354b"
)
EXPECTED_MARKER_FILE_SHA256 = (
    "4b9062de209210535de28ad5b3161028c01bc1bd316d9f613203795862f5ccfb"
)
EXPECTED_MARKER_SEMANTIC_SHA256 = (
    "0cbccdacb5dad8b8fa3dcd1383e437bb9ab29044390c067bbfd5aa4b5e616edc"
)
EXPECTED_MARKER_SIZE_BYTES = 1_565
EXPECTED_RUNNER_HASHES = {
    "scripts/evaluate_probe_official_test.py": (
        "d85259d01ff154eb242d020c4b211e39a6dcd6c7bfd4f5c299ff1109f5f71615"
    ),
    "scripts/materialize_probe_official_test.py": (
        "c7caf1386ed469d81de931364a6ea3c1325ac99eabb229f0170b4552b0c3ede6"
    ),
    "src/agent_tool_reliability/evaluation/probe_official_test.py": (
        "057741499b3864c25b07e53819c3729fd04355e2982756d3224a2059365afea2"
    ),
}
EXPECTED_RUNNER_SIZES = {
    "scripts/evaluate_probe_official_test.py": 5_848,
    "scripts/materialize_probe_official_test.py": 10_394,
    "src/agent_tool_reliability/evaluation/probe_official_test.py": 126_992,
}
EXPECTED_RUNNER_AGGREGATE_SHA256 = (
    "ac99fe87970401af67f2de77c0566b17fff46afbe6ee59330687c209ecc1da27"
)

PROCESS_OBSERVATION = {
    "attempt_number": 1,
    "capture_kind": "operator-captured-process-observation-not-marker-derived",
    "command": "index-source",
    "exit_code": 2,
    "maximum_resident_set_size_bytes": 60_506_112,
    "normalized_error": (
        "pinned official-test shard acquisition failed: DeprecationWarning"
    ),
    "original_warning_message_preserved": False,
    "original_warning_origin_preserved": False,
    "timing_seconds": {
        "real_elapsed": 4.50,
        "system_cpu": 0.26,
        "user_cpu": 0.31,
    },
    "warning_category": "builtins.DeprecationWarning",
}

CACHE_OBSERVATION = {
    "capture_kind": "post-failure-ignored-cache-stat-observation",
    "incomplete_download_bytes": 0,
    "relative_path": CACHE_INCOMPLETE_RELATIVE_PATH,
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "decoded_output",
    "feature_values",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "instructions",
    "label",
    "labels",
    "logits",
    "messages",
    "observations",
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
}


class OfficialTestSourceFailureError(RuntimeError):
    """The preserved source attempt or its failure record is inconsistent."""


@dataclass(frozen=True, slots=True)
class FailurePaths:
    project_root: Path
    marker_directory: Path
    marker: Path
    source_index: Path
    source_manifest: Path
    local_root: Path
    downstream_evidence: tuple[Path, ...]
    cache_incomplete: Path
    failure_evidence: Path

    @classmethod
    def fixed(cls, project_root: Path = PROJECT_ROOT) -> "FailurePaths":
        root = project_root.absolute()
        return cls(
            project_root=root,
            marker_directory=root / MARKER_DIRECTORY_RELATIVE_PATH,
            marker=root / MARKER_RELATIVE_PATH,
            source_index=root / SOURCE_INDEX_RELATIVE_PATH,
            source_manifest=root / SOURCE_MANIFEST_RELATIVE_PATH,
            local_root=root / LOCAL_ROOT_RELATIVE_PATH,
            downstream_evidence=tuple(
                root / relative for relative in DOWNSTREAM_EVIDENCE_RELATIVE_PATHS
            ),
            cache_incomplete=root / CACHE_INCOMPLETE_RELATIVE_PATH,
            failure_evidence=root / EVIDENCE_RELATIVE_PATH,
        )


@dataclass(frozen=True, slots=True)
class FailurePolicy:
    marker_file_sha256: str
    marker_semantic_sha256: str
    marker_size_bytes: int
    runner_hashes: Mapping[str, str]
    runner_sizes: Mapping[str, int]
    runner_aggregate_sha256: str
    verify_git: bool


PRODUCTION_POLICY = FailurePolicy(
    marker_file_sha256=EXPECTED_MARKER_FILE_SHA256,
    marker_semantic_sha256=EXPECTED_MARKER_SEMANTIC_SHA256,
    marker_size_bytes=EXPECTED_MARKER_SIZE_BYTES,
    runner_hashes=EXPECTED_RUNNER_HASHES,
    runner_sizes=EXPECTED_RUNNER_SIZES,
    runner_aggregate_sha256=EXPECTED_RUNNER_AGGREGATE_SHA256,
    verify_git=True,
)


@dataclass(frozen=True, slots=True)
class FailureSummary:
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    evidence_size_bytes: int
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
        raise OfficialTestSourceFailureError("value is not canonical JSON") from error


def pretty_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _assert_json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestSourceFailureError(f"non-finite float at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestSourceFailureError(
                    f"non-string JSON key at {path}"
                )
            _assert_json_safe(item, f"{path}.{key}")
        return
    raise OfficialTestSourceFailureError(
        f"unsupported JSON type at {path}: {type(value).__name__}"
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        canonical_json_bytes(
            {key: item for key, item in value.items() if key != "semantic_sha256"}
        )
    )


def _strict_json(path: Path, label: str) -> dict[str, Any]:
    _require_regular_file(path, label)

    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    try:
        value = json.loads(
            path.read_bytes(),
            object_pairs_hook=object_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite constant: {token}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise OfficialTestSourceFailureError(f"invalid JSON in {label}") from error
    if type(value) is not dict:
        raise OfficialTestSourceFailureError(f"{label} must be an object")
    _assert_json_safe(value)
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise OfficialTestSourceFailureError(f"{label} escapes project root") from error
    current = root
    if current.is_symlink():
        raise OfficialTestSourceFailureError("project root cannot be a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise OfficialTestSourceFailureError(f"symlink forbidden in {label}")


def _regular_file(path: Path, root: Path, label: str) -> os.stat_result:
    _assert_below(root, path, label)
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError as error:
        raise OfficialTestSourceFailureError(f"{label} is absent") from error
    if not stat.S_ISREG(info.st_mode):
        raise OfficialTestSourceFailureError(f"{label} must be a regular file")
    return info


# _strict_json calls this wrapper after its caller has checked path components.
def _require_regular_file(path: Path, label: str) -> None:
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError as error:
        raise OfficialTestSourceFailureError(f"{label} is absent") from error
    if not stat.S_ISREG(info.st_mode):
        raise OfficialTestSourceFailureError(f"{label} must be a regular file")


def _walk_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            normalized = key.lower().replace("-", "_")
            if normalized in _FORBIDDEN_KEYS:
                raise OfficialTestSourceFailureError(
                    f"raw/per-row key forbidden at {path}.{key}"
                )
            _walk_raw_free(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_raw_free(item, f"{path}[{index}]")


def _runner_references(root: Path, policy: FailurePolicy) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = root / relative
        info = _regular_file(path, root, f"runner {relative}")
        digest = _sha256_file(path)
        if digest != policy.runner_hashes[relative] or info.st_size != policy.runner_sizes[relative]:
            raise OfficialTestSourceFailureError(f"runner anchor differs: {relative}")
        result[relative] = {
            "file_sha256": digest,
            "relative_path": relative,
            "size_bytes": info.st_size,
        }
    if _sha256_bytes(canonical_json_bytes(result)) != policy.runner_aggregate_sha256:
        raise OfficialTestSourceFailureError("runner aggregate differs")
    return result


def _recorder_references(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for relative in RECORDER_RELATIVE_PATHS:
        path = root / relative
        info = _regular_file(path, root, f"recorder {relative}")
        result[relative] = {
            "file_sha256": _sha256_file(path),
            "relative_path": relative,
            "size_bytes": info.st_size,
        }
    return result


def _validate_marker(
    paths: FailurePaths, policy: FailurePolicy
) -> tuple[dict[str, Any], tuple[int, int, int, int, int, str]]:
    if not paths.marker_directory.is_dir() or paths.marker_directory.is_symlink():
        raise OfficialTestSourceFailureError("source attempt marker directory differs")
    inventory = sorted(item.name for item in paths.marker_directory.iterdir())
    if inventory != ["attempt.v1.json"]:
        raise OfficialTestSourceFailureError("source attempt inventory differs")
    info = _regular_file(paths.marker, paths.project_root, "source attempt marker")
    payload = paths.marker.read_bytes()
    digest = _sha256_bytes(payload)
    if digest != policy.marker_file_sha256 or info.st_size != policy.marker_size_bytes:
        raise OfficialTestSourceFailureError("source attempt marker bytes differ")
    marker = _strict_json(paths.marker, "source attempt marker")
    if set(marker) != {
        "attempt_version",
        "automatic_retry_after_marker",
        "context_sha256",
        "execution",
        "semantic_sha256",
        "stage",
        "status",
    }:
        raise OfficialTestSourceFailureError("source attempt marker schema differs")
    if (
        type(marker["attempt_version"]) is not int
        or marker["attempt_version"] != 1
        or marker["automatic_retry_after_marker"] is not False
        or marker["context_sha256"] != CONTRACT_SHA256
        or marker["stage"] != "index-source"
        or marker["status"] != "attempt-armed"
        or marker["semantic_sha256"] != policy.marker_semantic_sha256
        or _semantic_sha256(marker) != marker["semantic_sha256"]
    ):
        raise OfficialTestSourceFailureError("source attempt marker meaning differs")
    execution = marker["execution"]
    expected_execution = {
        "execution_commit": RUNNER_COMMIT,
        "execution_tree": RUNNER_TREE,
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "runner_files": _runner_references(paths.project_root, policy),
        "runner_files_sha256": policy.runner_aggregate_sha256,
        "tracked_worktree_clean_before_attempt": True,
    }
    if canonical_json_bytes(execution) != canonical_json_bytes(expected_execution):
        raise OfficialTestSourceFailureError("source attempt execution binding differs")
    if policy.verify_git:
        tree = subprocess.run(
            ["git", "rev-parse", f"{RUNNER_COMMIT}^{{tree}}"],
            cwd=paths.project_root,
            text=True,
            capture_output=True,
            check=False,
        )
        if tree.returncode != 0 or tree.stdout.strip() != RUNNER_TREE:
            raise OfficialTestSourceFailureError("runner Git tree differs")
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", RUNNER_COMMIT, "HEAD"],
            cwd=paths.project_root,
            capture_output=True,
            check=False,
        )
        if ancestor.returncode != 0:
            raise OfficialTestSourceFailureError("runner commit is not current ancestry")
    snapshot = (
        info.st_dev,
        info.st_ino,
        stat.S_IMODE(info.st_mode),
        info.st_size,
        info.st_mtime_ns,
        digest,
    )
    return marker, snapshot


def _assert_outputs_absent(paths: FailurePaths) -> None:
    for label, path in (
        ("successful source index", paths.source_index),
        ("successful source manifest", paths.source_manifest),
        ("official-test local root", paths.local_root),
        *(
            (f"downstream evidence {item.name}", item)
            for item in paths.downstream_evidence
        ),
    ):
        _assert_below(paths.project_root, path, label)
        if path.exists() or path.is_symlink():
            raise OfficialTestSourceFailureError(f"{label} must remain absent")


def _capture_cache_observation(paths: FailurePaths) -> dict[str, Any]:
    info = _regular_file(
        paths.cache_incomplete, paths.project_root, "incomplete download observation"
    )
    if info.st_size != 0:
        raise OfficialTestSourceFailureError("incomplete download is not zero bytes")
    return dict(CACHE_OBSERVATION)


def _evidence_value(
    paths: FailurePaths,
    policy: FailurePolicy,
    marker: Mapping[str, Any],
    *,
    require_current_cache_observation: bool = False,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "boundaries": {
            "automatic_retry_after_marker": False,
            "downstream_preflight_or_materialization_started": False,
            "fit_prediction_or_metric_performed": False,
            "official_test_performance_observed": False,
            "official_test_row_values_read": False,
            "same_version_manual_retry_allowed": False,
            "source_index_built": False,
        },
        "cache_observation": (
            _capture_cache_observation(paths)
            if require_current_cache_observation
            else dict(CACHE_OBSERVATION)
        ),
        "code_path_conclusions": {
            "failure_block": "hf_hub_download",
            "load_tasks_from_parquet_reached": False,
            "metadata_lookup_completed_before_failure": True,
            "root_cause_established": False,
            "warning_message_or_origin_recoverable": False,
        },
        "execution": dict(marker["execution"]),
        "marker": {
            "file_sha256": policy.marker_file_sha256,
            "relative_path": MARKER_RELATIVE_PATH,
            "semantic_sha256": policy.marker_semantic_sha256,
            "size_bytes": policy.marker_size_bytes,
            "status": "attempt-armed",
        },
        "process_observation": dict(PROCESS_OBSERVATION),
        "recorder_files": _recorder_references(paths.project_root),
        "scope": SCOPE,
        "state": {
            "candidate_inventory": ["attempt.v1.json"],
            "downstream_outputs_present": False,
            "source_index_present": False,
            "source_manifest_present": False,
        },
        "status": "source-attempt-failed",
    }
    value["semantic_sha256"] = _semantic_sha256(value)
    _walk_raw_free(value)
    return value


def _validate_evidence(
    value: Mapping[str, Any], paths: FailurePaths, policy: FailurePolicy
) -> None:
    expected_keys = {
        "artifact_namespace",
        "boundaries",
        "cache_observation",
        "code_path_conclusions",
        "execution",
        "marker",
        "process_observation",
        "recorder_files",
        "scope",
        "semantic_sha256",
        "state",
        "status",
    }
    if set(value) != expected_keys:
        raise OfficialTestSourceFailureError("failure evidence schema differs")
    marker, _ = _validate_marker(paths, policy)
    expected = _evidence_value(paths, policy, marker)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestSourceFailureError("failure evidence differs from fixed state")
    if value["semantic_sha256"] != _semantic_sha256(value):
        raise OfficialTestSourceFailureError("failure evidence semantic hash differs")


def _write_no_clobber(path: Path, payload: bytes, root: Path) -> None:
    _assert_below(root, path, "failure evidence destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_below(root, path.parent, "failure evidence parent")
    candidate = path.parent / f".{path.name}.candidate"
    _assert_below(root, candidate, "failure evidence candidate")
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestSourceFailureError("failure evidence candidate exists")
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_bytes() != payload:
            raise OfficialTestSourceFailureError(
                "refusing to overwrite distinct failure evidence"
            )
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(candidate, flags, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if candidate.read_bytes() != payload:
            raise OfficialTestSourceFailureError(
                "failure evidence candidate verification failed"
            )
        os.link(candidate, path, follow_symlinks=False)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        candidate.unlink()
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        raise


def _summary(paths: FailurePaths, policy: FailurePolicy) -> FailureSummary:
    _regular_file(
        paths.failure_evidence, paths.project_root, "source failure evidence"
    )
    value = _strict_json(paths.failure_evidence, "source failure evidence")
    _validate_evidence(value, paths, policy)
    payload = paths.failure_evidence.read_bytes()
    if payload != pretty_json_bytes(value):
        raise OfficialTestSourceFailureError(
            "source failure evidence is not canonical pretty JSON"
        )
    return FailureSummary(
        evidence_file_sha256=_sha256_bytes(payload),
        evidence_semantic_sha256=value["semantic_sha256"],
        evidence_size_bytes=len(payload),
        marker_file_sha256=policy.marker_file_sha256,
    )


def _author(paths: FailurePaths, policy: FailurePolicy) -> FailureSummary:
    marker, before = _validate_marker(paths, policy)
    _assert_outputs_absent(paths)
    value = _evidence_value(
        paths,
        policy,
        marker,
        require_current_cache_observation=True,
    )
    _write_no_clobber(
        paths.failure_evidence, pretty_json_bytes(value), paths.project_root
    )
    _, after = _validate_marker(paths, policy)
    if before != after:
        raise OfficialTestSourceFailureError("source attempt marker was modified")
    return _summary(paths, policy)


def _verify(paths: FailurePaths, policy: FailurePolicy) -> FailureSummary:
    _validate_marker(paths, policy)
    _assert_outputs_absent(paths)
    candidate = paths.failure_evidence.parent / f".{paths.failure_evidence.name}.candidate"
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestSourceFailureError("failure evidence orphan exists")
    return _summary(paths, policy)


def author_failure_evidence() -> FailureSummary:
    """Publish the fixed failure record at its sole production destination."""

    return _author(FailurePaths.fixed(), PRODUCTION_POLICY)


def verify_failure_evidence() -> FailureSummary:
    """Verify the fixed failure record without network, rows, or numerics."""

    return _verify(FailurePaths.fixed(), PRODUCTION_POLICY)
