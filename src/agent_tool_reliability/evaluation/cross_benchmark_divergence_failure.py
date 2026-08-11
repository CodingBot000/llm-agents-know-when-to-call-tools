"""Record the terminal first verification failure of the divergence result.

This module deliberately does not import the analysis runner.  It hashes the
two preserved result files, checks only their fixed envelope/provenance, and
authors a bounded raw-free failure manifest.  It never recomputes or
interprets the stored decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCOPE = "phase11-cross-benchmark-divergence-verification-failure-v1"
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase11_cross_benchmark_divergence_verification_failure.v1.json"
)
RESULT_JSON_RELATIVE_PATH = (
    "experiments/analysis/"
    "phase11_cross_benchmark_risk_aware_divergence.v1.json"
)
RESULT_MARKDOWN_RELATIVE_PATH = (
    "experiments/analysis/"
    "phase11_cross_benchmark_risk_aware_divergence.v1.md"
)

EXPECTED_RESULT_FILES = {
    RESULT_JSON_RELATIVE_PATH: {
        "file_sha256": (
            "8405053fecb338bb8e2b789d30f4b3952bb55a9f0d26832f19afc95d04eeeaa8"
        ),
        "size_bytes": 18_345,
    },
    RESULT_MARKDOWN_RELATIVE_PATH: {
        "file_sha256": (
            "20c71000355574e07d3404c60dfc26b8197a08fee5a260d285bdbc5d55a19f79"
        ),
        "size_bytes": 8_199,
    },
}
EXPECTED_RESULT_SEMANTIC_SHA256 = (
    "e29b0fb61d9fa648f17023574711299637792d6c5cec83f7cb778b598749c29b"
)
EXPECTED_CONTRACT_FILE_SHA256 = (
    "7c9fbd7c3404612e312ba381a0b0f038db66a61620d99b9341e671705b49c04a"
)
EXPECTED_CONTRACT_SEMANTIC_SHA256 = (
    "150952caf57ba5a380480b8e0cbcf27402d938a68c9bc6d029c1b416897900ab"
)
EXPECTED_PREREGISTRATION_COMMIT = "0ab15145258c52fa136c5867388b612818425731"
EXPECTED_EXECUTION_COMMIT = "aaf4fc2c2a577d17917e88166c13293cdd5007a6"
EXPECTED_EXECUTION_TREE = "4d01de1c2e5ffe0226a0f53a8b1d2c33ff1beadd"
EXPECTED_RUNNER_SOURCE_HASHES = {
    "scripts/build_cross_benchmark_divergence_analysis.py": (
        "def4996090566c5bbed30a52d2c2dc4e3c4fca5c10a3b4aaa87f70086cb9dd83"
    ),
    "src/agent_tool_reliability/evaluation/"
    "cross_benchmark_divergence_analysis.py": (
        "91a298a0534e4be4dd3c8f1e64d395224d7a68fa79fe62fa3beb9c676dd87d3d"
    ),
}
EXPECTED_STORED_SOURCE_ORDER = tuple(EXPECTED_RUNNER_SOURCE_HASHES)
EXPECTED_PREREGISTERED_SOURCE_ORDER = (
    "src/agent_tool_reliability/evaluation/"
    "cross_benchmark_divergence_analysis.py",
    "scripts/build_cross_benchmark_divergence_analysis.py",
)
EXPECTED_BOUNDARIES = {
    "causal_mechanism_or_root_cause_claim_allowed": False,
    "cross_population_ranking_allowed": False,
    "exploratory_result_informed_post_hoc": True,
    "fit_prediction_or_tool_operation_allowed": False,
    "new_policy_prompt_threshold_or_winner_selection_allowed": False,
    "pooled_effect_or_meta_analysis_allowed": False,
    "row_level_values_or_manual_case_inspection_allowed": False,
    "statistical_significance_or_confidence_interval_claim_allowed": False,
}
EXPECTED_TOP_LEVEL_KEYS = {
    "analysis",
    "boundaries",
    "contract",
    "scope",
    "semantic_sha256",
    "sources",
    "status",
}

_FORBIDDEN_EVIDENCE_KEYS = {
    "analysis",
    "answer",
    "answers",
    "feature_values",
    "hidden_states",
    "instruction",
    "instructions",
    "label",
    "labels",
    "logit",
    "logits",
    "metric_values",
    "prediction",
    "predictions",
    "probabilities",
    "prompt",
    "prompts",
    "record",
    "records",
    "row_ids",
    "sources",
    "task_id",
    "task_ids",
    "tool_payload",
}


class CrossBenchmarkDivergenceFailureError(RuntimeError):
    """The preserved output or its failure evidence is inconsistent."""


@dataclass(frozen=True, slots=True)
class FailurePaths:
    root: Path
    result_json: Path
    result_markdown: Path
    failure_evidence: Path

    @classmethod
    def production(cls) -> "FailurePaths":
        return cls(
            root=PROJECT_ROOT,
            result_json=PROJECT_ROOT / RESULT_JSON_RELATIVE_PATH,
            result_markdown=PROJECT_ROOT / RESULT_MARKDOWN_RELATIVE_PATH,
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
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    evidence_size_bytes: int
    result_json_file_sha256: str
    result_markdown_file_sha256: str
    result_semantic_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(common._canonical_json_bytes(payload)).hexdigest()


def _pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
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


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise CrossBenchmarkDivergenceFailureError(
                    f"non-text evidence key at {path}"
                )
            if key in _FORBIDDEN_EVIDENCE_KEYS:
                raise CrossBenchmarkDivergenceFailureError(
                    f"forbidden failure-evidence key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        if len(value) > 16:
            raise CrossBenchmarkDivergenceFailureError(
                f"failure-evidence array is too large at {path}"
            )
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")
    elif value is None or type(value) in {bool, int, str}:
        return
    else:
        raise CrossBenchmarkDivergenceFailureError(
            f"unsupported failure-evidence value at {path}"
        )


def _snapshot_file(path: Path, *, root: Path, label: str) -> FileSnapshot:
    try:
        common._assert_path(path, root, must_exist=True)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceFailureError(f"{label}: {error}") from error
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise CrossBenchmarkDivergenceFailureError(
            f"{label} is not a regular file"
        )
    digest = _sha256_file(path)
    after = path.stat(follow_symlinks=False)
    identity = lambda item: (
        item.st_ino,
        item.st_mode,
        item.st_mtime_ns,
        item.st_size,
    )
    if identity(before) != identity(after):
        raise CrossBenchmarkDivergenceFailureError(
            f"{label} changed while hashing"
        )
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        modified_time_ns=after.st_mtime_ns,
        size_bytes=after.st_size,
        file_sha256=digest,
    )


def _validate_result_envelope(value: Mapping[str, Any]) -> None:
    if type(value) is not dict or set(value) != EXPECTED_TOP_LEVEL_KEYS:
        raise CrossBenchmarkDivergenceFailureError("result envelope schema differs")
    expected_contract = {
        "execution": {
            "execution_commit": EXPECTED_EXECUTION_COMMIT,
            "execution_tree": EXPECTED_EXECUTION_TREE,
            "runner_source_files": EXPECTED_RUNNER_SOURCE_HASHES,
        },
        "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
        "preregistration_commit": EXPECTED_PREREGISTRATION_COMMIT,
        "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
    }
    if (
        value.get("scope")
        != "phase11-cross-benchmark-risk-aware-divergence-v1-result"
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != EXPECTED_RESULT_SEMANTIC_SHA256
        or value.get("contract") != expected_contract
        or value.get("boundaries") != EXPECTED_BOUNDARIES
    ):
        raise CrossBenchmarkDivergenceFailureError("result envelope differs")
    execution = value["contract"]["execution"]
    stored = execution["runner_source_files"]
    if tuple(stored) != EXPECTED_STORED_SOURCE_ORDER:
        raise CrossBenchmarkDivergenceFailureError(
            "stored runner source key order differs"
        )
    if set(stored) != set(EXPECTED_PREREGISTERED_SOURCE_ORDER):
        raise CrossBenchmarkDivergenceFailureError(
            "stored runner source key set differs"
        )
    if tuple(stored) == EXPECTED_PREREGISTERED_SOURCE_ORDER:
        raise CrossBenchmarkDivergenceFailureError(
            "stored and preregistered source order unexpectedly match"
        )


def _validate_preserved_results(
    paths: FailurePaths,
    *,
    expected_files: Mapping[str, Mapping[str, Any]] = EXPECTED_RESULT_FILES,
    require_production: bool = True,
) -> tuple[dict[str, Any], dict[str, FileSnapshot]]:
    if require_production and paths != FailurePaths.production():
        raise CrossBenchmarkDivergenceFailureError(
            "only fixed production paths are allowed"
        )
    snapshots: dict[str, FileSnapshot] = {}
    by_relative = {
        paths.result_json: RESULT_JSON_RELATIVE_PATH,
        paths.result_markdown: RESULT_MARKDOWN_RELATIVE_PATH,
    }
    for path, relative in by_relative.items():
        snapshot = _snapshot_file(path, root=paths.root, label=relative)
        expected = expected_files.get(relative)
        if (
            type(expected) is not dict
            or snapshot.file_sha256 != expected.get("file_sha256")
            or snapshot.size_bytes != expected.get("size_bytes")
        ):
            raise CrossBenchmarkDivergenceFailureError(
                f"preserved result bytes differ: {relative}"
            )
        snapshots[relative] = snapshot
    try:
        value = common._load_json(paths.result_json)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceFailureError(
            f"preserved result JSON is invalid: {error}"
        ) from error
    _validate_result_envelope(value)
    return value, snapshots


def _build_failure_evidence(result: Mapping[str, Any]) -> dict[str, Any]:
    stored_order = list(
        result["contract"]["execution"]["runner_source_files"].keys()
    )
    expected_order = list(EXPECTED_PREREGISTERED_SOURCE_ORDER)
    value: dict[str, Any] = {
        "attempt": {
            "analysis_build_count": 1,
            "automatic_analysis_rebuild_allowed": False,
            "independent_verify_attempt_count": 1,
            "result_claim_accepted": False,
            "result_files_preserved": True,
        },
        "boundaries": {
            "aggregate_decomposition_computed_once": True,
            "aggregate_decomposition_replayed": False,
            "causal_or_significance_claim_computed": False,
            "fit_prediction_or_tool_operation_performed": False,
            "new_policy_prompt_threshold_or_winner_selected": False,
            "output_bytes_modified_by_failure_recorder": False,
            "pooled_cross_population_effect_computed": False,
            "result_metrics_interpreted": False,
            "row_level_values_read": False,
        },
        "diagnosis": {
            "cause_established": True,
            "downstream_git_tree_or_blob_checks_reached": False,
            "downstream_result_recomputation_reached": False,
            "failure_kind": (
                "canonical_json_sorted_mapping_order_compared_to_"
                "preregistered_tuple_order"
            ),
            "preregistered_runner_source_order": expected_order,
            "result_arithmetic_or_rendering_mismatch_established": False,
            "same_key_set": set(stored_order) == set(expected_order),
            "same_tuple": tuple(stored_order) == tuple(expected_order),
            "stored_runner_source_key_order": stored_order,
        },
        "failure": {
            "error_class": "CrossBenchmarkDivergenceAnalysisError",
            "failure_stage": "stored_execution_validation",
            "normalized_message": "stored execution value differs",
        },
        "failure_version": 1,
        "fixed_references": {
            "contract": {
                "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
                "preregistration_commit": EXPECTED_PREREGISTRATION_COMMIT,
                "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
            },
            "execution": {
                "execution_commit": EXPECTED_EXECUTION_COMMIT,
                "execution_tree": EXPECTED_EXECUTION_TREE,
                "runner_source_files": EXPECTED_RUNNER_SOURCE_HASHES,
            },
            "result_files": {
                relative: dict(reference)
                for relative, reference in EXPECTED_RESULT_FILES.items()
            },
            "result_semantic_sha256": EXPECTED_RESULT_SEMANTIC_SHA256,
        },
        "next_boundary": {
            "existing_result_rebuild_or_overwrite_allowed": False,
            "original_runner_verify_retry_allowed_before_correction": False,
            "result_interpretation_allowed_before_corrected_verify": False,
            "versioned_verifier_only_correction_required": True,
        },
        "raw_free": True,
        "scope": SCOPE,
        "status": "terminal-verification-failure-recorded",
    }
    value["semantic_sha256"] = _semantic_sha256(value)
    _scan_raw_free(value)
    if value["diagnosis"]["same_key_set"] is not True:
        raise CrossBenchmarkDivergenceFailureError("diagnosed key set differs")
    if value["diagnosis"]["same_tuple"] is not False:
        raise CrossBenchmarkDivergenceFailureError("diagnosed tuple unexpectedly matches")
    return value


def _publish_failure_evidence(
    path: Path,
    payload: bytes,
    *,
    root: Path,
    expected_path: Path,
) -> None:
    if path != expected_path:
        raise CrossBenchmarkDivergenceFailureError(
            "only the fixed failure evidence path is writable"
        )
    try:
        common._publish_no_clobber(path, payload, root)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceFailureError(str(error)) from error


def _assert_no_failure_evidence_orphan(paths: FailurePaths) -> None:
    candidate = paths.failure_evidence.with_name(
        f".{paths.failure_evidence.name}.candidate"
    )
    try:
        common._assert_path(candidate, paths.root, must_exist=False)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceFailureError(str(error)) from error
    if candidate.exists() or candidate.is_symlink():
        raise CrossBenchmarkDivergenceFailureError(
            "orphan failure-evidence candidate requires inspection"
        )


def _verify_failure_evidence_at(
    paths: FailurePaths,
    *,
    expected_files: Mapping[str, Mapping[str, Any]] = EXPECTED_RESULT_FILES,
    require_production: bool = True,
) -> FailureSummary:
    _assert_no_failure_evidence_orphan(paths)
    result, before = _validate_preserved_results(
        paths,
        expected_files=expected_files,
        require_production=require_production,
    )
    try:
        common._assert_path(paths.failure_evidence, paths.root, must_exist=True)
        evidence = common._load_json(paths.failure_evidence)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceFailureError(
            f"failure evidence is invalid: {error}"
        ) from error
    expected = _build_failure_evidence(result)
    if common._canonical_json_bytes(evidence) != common._canonical_json_bytes(expected):
        raise CrossBenchmarkDivergenceFailureError("failure evidence differs")
    if paths.failure_evidence.read_bytes() != _pretty_json_bytes(expected):
        raise CrossBenchmarkDivergenceFailureError(
            "failure evidence formatting differs"
        )
    if evidence.get("semantic_sha256") != _semantic_sha256(evidence):
        raise CrossBenchmarkDivergenceFailureError(
            "failure evidence semantic hash differs"
        )
    _scan_raw_free(evidence)
    _, after = _validate_preserved_results(
        paths,
        expected_files=expected_files,
        require_production=require_production,
    )
    if before != after:
        raise CrossBenchmarkDivergenceFailureError(
            "preserved result files changed"
        )
    return FailureSummary(
        evidence_file_sha256=_sha256_file(paths.failure_evidence),
        evidence_semantic_sha256=str(evidence["semantic_sha256"]),
        evidence_size_bytes=paths.failure_evidence.stat().st_size,
        result_json_file_sha256=before[RESULT_JSON_RELATIVE_PATH].file_sha256,
        result_markdown_file_sha256=before[RESULT_MARKDOWN_RELATIVE_PATH].file_sha256,
        result_semantic_sha256=EXPECTED_RESULT_SEMANTIC_SHA256,
    )


def author_failure_evidence() -> FailureSummary:
    paths = FailurePaths.production()
    _assert_no_failure_evidence_orphan(paths)
    result, before = _validate_preserved_results(paths)
    value = _build_failure_evidence(result)
    _publish_failure_evidence(
        paths.failure_evidence,
        _pretty_json_bytes(value),
        root=paths.root,
        expected_path=FailurePaths.production().failure_evidence,
    )
    summary = _verify_failure_evidence_at(paths)
    _, after = _validate_preserved_results(paths)
    if before != after:
        raise CrossBenchmarkDivergenceFailureError(
            "preserved result files changed during authoring"
        )
    return summary


def verify_failure_evidence() -> FailureSummary:
    return _verify_failure_evidence_at(FailurePaths.production())
