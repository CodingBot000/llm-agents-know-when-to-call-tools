"""Preregister the verifier-only correction for the preserved divergence result.

The original result bytes already exist and remain unaccepted because the v1
verifier compared canonical JSON mapping order with a preregistered tuple.  This
module is intentionally non-analytical: it fixes the preserved files and the
single allowed validator change before any corrected replay is implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_failure as failure,
)
from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCOPE = "phase11-cross-benchmark-divergence-verifier-correction-v2"
CONTRACT_RELATIVE_PATH = (
    "configs/analysis/"
    "toolfailbench_bfcl_risk_aware_divergence_verifier_correction.v2.json"
)
PREDECESSOR_COMMIT = "99cc61beaa72aa0e7b137ffd46780af74f7cf8a9"
PREDECESSOR_TREE = "a6945b53c5a92c2eead0b757d444c12ceb3a3ec9"
ORIGINAL_CONTRACT_RELATIVE_PATH = (
    "configs/analysis/toolfailbench_bfcl_risk_aware_divergence.v1.json"
)
ORIGINAL_CONTRACT_FILE_SHA256 = failure.EXPECTED_CONTRACT_FILE_SHA256
ORIGINAL_CONTRACT_SEMANTIC_SHA256 = failure.EXPECTED_CONTRACT_SEMANTIC_SHA256
FAILURE_EVIDENCE_RELATIVE_PATH = failure.FAILURE_EVIDENCE_RELATIVE_PATH
FAILURE_EVIDENCE_FILE_SHA256 = (
    "a922fd194a8964569edda5fd901d9f874e4b04808173db4a5973c28fc8ac8ab2"
)
FAILURE_EVIDENCE_SEMANTIC_SHA256 = (
    "ffabbbd414a750059a5bb5cf6042fb7425b3f0b0fc3ded4ba370a495bbf0f0ea"
)
ORIGINAL_RUNNER_FILES = dict(failure.EXPECTED_RUNNER_SOURCE_HASHES)
RESULT_FILES = {
    relative: dict(reference)
    for relative, reference in failure.EXPECTED_RESULT_FILES.items()
}
RESULT_SEMANTIC_SHA256 = failure.EXPECTED_RESULT_SEMANTIC_SHA256

AUTHORING_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_cross_benchmark_divergence_verifier_v2.py",
    "src/agent_tool_reliability/evaluation/"
    "cross_benchmark_divergence_verifier_contract_v2.py",
)
AUTHORING_TEST_RELATIVE_PATHS = (
    "tests/integration/"
    "test_cross_benchmark_divergence_verifier_contract_v2_cli.py",
    "tests/unit/test_cross_benchmark_divergence_verifier_contract_v2.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/verify_cross_benchmark_divergence_v2.py",
    "src/agent_tool_reliability/evaluation/"
    "cross_benchmark_divergence_verifier_v2.py",
)
FUTURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase11_cross_benchmark_divergence_verifier_correction.v2.json"
)
VERIFICATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase11/"
    ".cross_benchmark_divergence_verifier_v2.candidate"
)
VERIFICATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase11/cross_benchmark_divergence_verifier_v2"
)
VERIFICATION_REPORT_LEAF = "verification.v2.json"

_FORBIDDEN_KEYS = {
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
    "task_id",
    "task_ids",
    "tool_payload",
}


class CrossBenchmarkDivergenceVerifierContractError(RuntimeError):
    """The correction contract or its preserved predecessor differs."""


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    inode: int
    mode: int
    modified_time_ns: int
    size_bytes: int
    file_sha256: str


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
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"contract is not strict JSON: {error}"
        ) from error


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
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
    except (TypeError, ValueError) as error:
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"contract is not strict JSON: {error}"
        ) from error


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise CrossBenchmarkDivergenceVerifierContractError(
                    f"contract key must be text at {path}"
                )
            if key in _FORBIDDEN_KEYS:
                raise CrossBenchmarkDivergenceVerifierContractError(
                    f"forbidden contract key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        if len(value) > 32:
            raise CrossBenchmarkDivergenceVerifierContractError(
                f"contract array is too large at {path}"
            )
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")
    elif value is None or type(value) in {bool, int, str}:
        return
    else:
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"unsupported contract value at {path}"
        )


def _snapshot_file(path: Path, *, label: str) -> FileSnapshot:
    try:
        common._assert_path(path, PROJECT_ROOT, must_exist=True)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"{label}: {error}"
        ) from error
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"{label} is not a regular file"
        )
    digest = _sha256_file(path)
    after = path.stat(follow_symlinks=False)
    before_identity = (
        before.st_ino,
        before.st_mode,
        before.st_mtime_ns,
        before.st_size,
    )
    after_identity = (
        after.st_ino,
        after.st_mode,
        after.st_mtime_ns,
        after.st_size,
    )
    if before_identity != after_identity:
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"{label} changed while hashing"
        )
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        modified_time_ns=after.st_mtime_ns,
        size_bytes=after.st_size,
        file_sha256=digest,
    )


def _file_reference(relative: str) -> dict[str, Any]:
    snapshot = _snapshot_file(PROJECT_ROOT / relative, label=relative)
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": relative,
        "size_bytes": snapshot.size_bytes,
    }


def _capture_preserved_state() -> dict[str, FileSnapshot]:
    paths = (
        failure.RESULT_JSON_RELATIVE_PATH,
        failure.RESULT_MARKDOWN_RELATIVE_PATH,
        FAILURE_EVIDENCE_RELATIVE_PATH,
    )
    return {
        relative: _snapshot_file(PROJECT_ROOT / relative, label=relative)
        for relative in paths
    }


def _git(*arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _verify_predecessor() -> dict[str, Any]:
    head = _git("rev-parse", "HEAD")
    tree = _git("show", "-s", "--format=%T", PREDECESSOR_COMMIT)
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREDECESSOR_COMMIT, head],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if ancestor.returncode != 0 or tree != PREDECESSOR_TREE:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "fixed predecessor provenance differs"
        )
    tracked_references = {
        ORIGINAL_CONTRACT_RELATIVE_PATH: ORIGINAL_CONTRACT_FILE_SHA256,
        FAILURE_EVIDENCE_RELATIVE_PATH: FAILURE_EVIDENCE_FILE_SHA256,
        **ORIGINAL_RUNNER_FILES,
    }
    for relative, expected_hash in tracked_references.items():
        working = _file_reference(relative)
        committed = subprocess.run(
            ["git", "show", f"{PREDECESSOR_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
        ).stdout
        if (
            working["file_sha256"] != expected_hash
            or hashlib.sha256(committed).hexdigest() != expected_hash
        ):
            raise CrossBenchmarkDivergenceVerifierContractError(
                f"predecessor tracked bytes differ: {relative}"
            )
    for relative in RESULT_FILES:
        tracked = subprocess.run(
            ["git", "cat-file", "-e", f"{PREDECESSOR_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        if tracked.returncode == 0:
            raise CrossBenchmarkDivergenceVerifierContractError(
                f"preserved result unexpectedly tracked: {relative}"
            )
    return {
        "commit": PREDECESSOR_COMMIT,
        "tree": PREDECESSOR_TREE,
    }


def _verify_preserved_inputs() -> dict[str, Any]:
    try:
        failure_summary = failure.verify_failure_evidence()
    except failure.CrossBenchmarkDivergenceFailureError as error:
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"preserved failure state differs: {error}"
        ) from error
    if (
        failure_summary.evidence_file_sha256 != FAILURE_EVIDENCE_FILE_SHA256
        or failure_summary.evidence_semantic_sha256
        != FAILURE_EVIDENCE_SEMANTIC_SHA256
        or failure_summary.result_semantic_sha256 != RESULT_SEMANTIC_SHA256
    ):
        raise CrossBenchmarkDivergenceVerifierContractError(
            "preserved failure summary differs"
        )
    if (
        failure_summary.result_json_file_sha256
        != RESULT_FILES[failure.RESULT_JSON_RELATIVE_PATH]["file_sha256"]
        or failure_summary.result_markdown_file_sha256
        != RESULT_FILES[failure.RESULT_MARKDOWN_RELATIVE_PATH]["file_sha256"]
    ):
        raise CrossBenchmarkDivergenceVerifierContractError(
            "preserved result hashes differ"
        )
    return {
        "failure_evidence": _file_reference(FAILURE_EVIDENCE_RELATIVE_PATH),
        "original_contract": _file_reference(ORIGINAL_CONTRACT_RELATIVE_PATH),
        "original_runner_files": {
            relative: _file_reference(relative)
            for relative in sorted(ORIGINAL_RUNNER_FILES)
        },
        "preserved_result_files": {
            relative: _file_reference(relative)
            for relative in sorted(RESULT_FILES)
        },
    }


def _assert_future_state(
    *,
    require_runner_absent: bool,
    require_outputs_absent: bool,
) -> None:
    if require_runner_absent:
        for relative in PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            try:
                common._assert_path(path, PROJECT_ROOT, must_exist=False)
            except common.UnifiedEvalHarnessError as error:
                raise CrossBenchmarkDivergenceVerifierContractError(str(error)) from error
            if path.exists() or path.is_symlink():
                raise CrossBenchmarkDivergenceVerifierContractError(
                    "future corrected verifier already exists"
                )
    if require_outputs_absent:
        for relative in (
            VERIFICATION_CANDIDATE_RELATIVE_PATH,
            VERIFICATION_FINAL_RELATIVE_PATH,
            FUTURE_EVIDENCE_RELATIVE_PATH,
        ):
            path = PROJECT_ROOT / relative
            try:
                common._assert_path(path, PROJECT_ROOT, must_exist=False)
            except common.UnifiedEvalHarnessError as error:
                raise CrossBenchmarkDivergenceVerifierContractError(str(error)) from error
            if path.exists() or path.is_symlink():
                raise CrossBenchmarkDivergenceVerifierContractError(
                    "future verification output already exists"
                )
        path = PROJECT_ROOT / FUTURE_EVIDENCE_RELATIVE_PATH
        try:
            common._assert_path(path, PROJECT_ROOT, must_exist=False)
        except common.UnifiedEvalHarnessError as error:
            raise CrossBenchmarkDivergenceVerifierContractError(str(error)) from error
        candidate = path.with_name(f".{path.name}.candidate")
        try:
            common._assert_path(candidate, PROJECT_ROOT, must_exist=False)
        except common.UnifiedEvalHarnessError as error:
            raise CrossBenchmarkDivergenceVerifierContractError(str(error)) from error
        if candidate.exists() or candidate.is_symlink():
            raise CrossBenchmarkDivergenceVerifierContractError(
                "future verification evidence orphan already exists"
            )


def _implementation_references() -> dict[str, dict[str, Any]]:
    return {
        relative: _file_reference(relative)
        for relative in AUTHORING_IMPLEMENTATION_RELATIVE_PATHS
    }


def _assert_authoring_worktree() -> None:
    if _git("rev-parse", "HEAD") != PREDECESSOR_COMMIT:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "contract must be authored directly on the fixed predecessor"
        )
    expected_untracked = {
        failure.RESULT_JSON_RELATIVE_PATH,
        failure.RESULT_MARKDOWN_RELATIVE_PATH,
        *AUTHORING_IMPLEMENTATION_RELATIVE_PATHS,
        *AUTHORING_TEST_RELATIVE_PATHS,
    }
    completed = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    actual_untracked: set[str] = set()
    for line in completed.stdout.splitlines():
        if not line.startswith("?? "):
            raise CrossBenchmarkDivergenceVerifierContractError(
                "tracked or staged authoring worktree change exists"
            )
        actual_untracked.add(line[3:])
    if actual_untracked != expected_untracked:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "authoring untracked inventory differs"
        )


def build_contract(
    *,
    require_runner_absent: bool = True,
    require_outputs_absent: bool = True,
) -> dict[str, Any]:
    _assert_future_state(
        require_runner_absent=require_runner_absent,
        require_outputs_absent=require_outputs_absent,
    )
    predecessor = _verify_predecessor()
    fixed_inputs = _verify_preserved_inputs()
    value: dict[str, Any] = {
        "boundaries": {
            "causal_or_significance_claim_allowed": False,
            "corrected_aggregate_replay_allowed": True,
            "fit_prediction_or_tool_operation_allowed": False,
            "new_policy_prompt_threshold_or_winner_selection_allowed": False,
            "pooled_cross_population_effect_allowed": False,
            "result_bytes_delete_move_modify_or_overwrite_allowed": False,
            "result_metric_interpretation_during_correction_allowed": False,
            "row_level_values_or_manual_case_inspection_allowed": False,
        },
        "contract_version": 2,
        "correction": {
            "allowed_change_count": 1,
            "exact_expected_key_set": list(
                failure.EXPECTED_PREREGISTERED_SOURCE_ORDER
            ),
            "exact_per_key_sha256_required": True,
            "mapping_entry_order_is_semantic": False,
            "new_validation": (
                "mapping type and exact key set, then exact per-key SHA-256"
            ),
            "old_validation": (
                "tuple(source_files) equals preregistered runner tuple"
            ),
            "scope": "stored_runner_source_mapping_order_only",
            "stored_commit_tree_blob_and_ancestry_checks_required": True,
        },
        "failure_on_corrected_verification": {
            "automatic_result_rebuild_allowed": False,
            "existing_result_or_failure_evidence_mutation_allowed": False,
            "result_claim_accepted": False,
            "versioned_failure_record_required_before_further_correction": True,
        },
        "future_evidence_schema": {
            "exact_top_level_fields": [
                "boundaries",
                "contract",
                "corrected_verification",
                "execution",
                "fixed_results",
                "raw_free",
                "scope",
                "semantic_sha256",
                "status",
            ],
            "metric_or_decomposition_values_persisted": False,
            "raw_free": True,
            "scope": (
                "phase11-cross-benchmark-divergence-verifier-correction-"
                "v2-evidence"
            ),
            "status": "verified",
        },
        "future_local_report_schema": {
            "exact_top_level_fields": [
                "boundaries",
                "contract",
                "corrected_verification",
                "execution",
                "fixed_results",
                "marker_reference",
                "raw_free",
                "scope",
                "semantic_sha256",
                "status",
            ],
            "metric_or_decomposition_values_persisted": False,
            "report_leaf": VERIFICATION_REPORT_LEAF,
            "scope": (
                "phase11-cross-benchmark-divergence-verifier-correction-"
                "v2-local-report"
            ),
            "status": "verified",
        },
        "fixed_inputs": fixed_inputs,
        "implementation": {
            "authoring_files": _implementation_references(),
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "runner_files_present_during_authoring": False,
        },
        "lifecycle": {
            "commands": [
                "verify-input",
                "verify-result",
                "verify",
                "strict-replay",
            ],
            "contract_commit_required_before_corrected_verification": True,
            "corrected_verification_confirmation_required": True,
            "durable_marker_before_source_aggregate_load_or_replay": True,
            "evidence_only_recovery_replays_aggregate": False,
            "final_directory": VERIFICATION_FINAL_RELATIVE_PATH,
            "final_inventory": [VERIFICATION_REPORT_LEAF],
            "future_evidence_path": FUTURE_EVIDENCE_RELATIVE_PATH,
            "marker_candidate_directory": VERIFICATION_CANDIDATE_RELATIVE_PATH,
            "marker_leaf": "attempt.v2.json",
            "marker_unlink_after_report_fsync_and_strict_verify": True,
            "no_clobber_directory_publish": True,
            "preserved_result_files_must_remain_untracked_until_verified": True,
            "result_acceptance_requires": [
                "corrected stored execution provenance validation",
                "fixed source aggregate revalidation",
                "deterministic expected JSON canonical equality",
                "deterministic Markdown byte equality",
                "raw-free scan",
                "exclusive verification evidence publication",
            ],
            "runner_commit_must_be_clean_descendant_of_contract_commit": True,
            "runner_files_must_be_absent_in_contract_commit": True,
            "state_machine": {
                "candidate_present": "terminal-fail-preserve-no-retry",
                "final_and_evidence_present": "skip-structural-verify",
                "final_present_evidence_absent": "evidence-only-finalize-no-replay",
                "nothing_present": "start",
                "tracked_evidence_present_final_absent": "terminal-fail-preserve",
            },
            "strict_replay_requires_verified_evidence": True,
            "strict_replay_writes_allowed": False,
            "verify_input_replay_allowed": False,
            "verify_result_evidence_no_clobber": True,
            "verification_evidence_published_last": True,
            "verify_structural_replay_allowed": False,
        },
        "predecessor": predecessor,
        "predecessor_result_files_tracked": False,
        "prior_observation": {
            "downstream_git_tree_or_blob_checks_reached": False,
            "downstream_result_recomputation_reached": False,
            "failure_evidence_semantic_sha256": (
                FAILURE_EVIDENCE_SEMANTIC_SHA256
            ),
            "first_verification_failure_kind": (
                "canonical_json_sorted_mapping_order_compared_to_"
                "preregistered_tuple_order"
            ),
            "preserved_result_semantic_sha256": RESULT_SEMANTIC_SHA256,
            "result_claim_accepted": False,
            "same_key_set": True,
            "same_tuple": False,
        },
        "preservation": {
            "decomposition_formula_or_reconciliation_change_allowed": False,
            "markdown_renderer_change_allowed": False,
            "original_analysis_contract_semantic_sha256": (
                ORIGINAL_CONTRACT_SEMANTIC_SHA256
            ),
            "original_result_scope_or_semantic_change_allowed": False,
            "original_runner_source_hash_change_allowed": False,
            "source_aggregate_or_population_change_allowed": False,
        },
        "scope": SCOPE,
        "status": "preregistered-before-corrected-verification",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_contract(
    value: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
) -> None:
    if (
        type(value) is not dict
        or canonical_json_bytes(value) != canonical_json_bytes(expected)
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise CrossBenchmarkDivergenceVerifierContractError(
            "verifier correction contract differs"
        )
    _scan_raw_free(value)


def _contract_candidate(path: Path) -> Path:
    return path.with_name(f".{path.name}.candidate")


def _assert_no_contract_orphan(path: Path) -> None:
    candidate = _contract_candidate(path)
    try:
        common._assert_path(candidate, PROJECT_ROOT, must_exist=False)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceVerifierContractError(str(error)) from error
    if candidate.exists() or candidate.is_symlink():
        raise CrossBenchmarkDivergenceVerifierContractError(
            "orphan contract candidate requires inspection"
        )


def _publish_contract(
    path: Path,
    payload: bytes,
    *,
    expected_path: Path,
) -> None:
    if path != expected_path:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "only the fixed correction contract path is writable"
        )
    _assert_no_contract_orphan(path)
    try:
        common._publish_no_clobber(path, payload, PROJECT_ROOT)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceVerifierContractError(str(error)) from error


def author_contract() -> dict[str, Any]:
    _assert_authoring_worktree()
    before = _capture_preserved_state()
    value = build_contract(
        require_runner_absent=True,
        require_outputs_absent=True,
    )
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    _publish_contract(path, pretty_json_bytes(value), expected_path=path)
    summary = verify_contract_file()
    after = _capture_preserved_state()
    if before != after:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "preserved result or failure evidence changed during authoring"
        )
    return summary


def verify_contract_file() -> dict[str, Any]:
    before = _capture_preserved_state()
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    _assert_no_contract_orphan(path)
    try:
        common._assert_path(path, PROJECT_ROOT, must_exist=True)
        value = common._load_json(path)
    except common.UnifiedEvalHarnessError as error:
        raise CrossBenchmarkDivergenceVerifierContractError(
            f"correction contract is invalid: {error}"
        ) from error
    expected = build_contract(
        require_runner_absent=False,
        require_outputs_absent=False,
    )
    validate_contract(value, expected=expected)
    expected_bytes = pretty_json_bytes(expected)
    if path.read_bytes() != expected_bytes:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "correction contract formatting differs"
        )
    after = _capture_preserved_state()
    if before != after:
        raise CrossBenchmarkDivergenceVerifierContractError(
            "preserved result or failure evidence changed during verification"
        )
    return {
        "contract_file_sha256": _sha256_file(path),
        "contract_semantic_sha256": value["semantic_sha256"],
        "contract_size_bytes": path.stat().st_size,
        "corrected_verification_performed": False,
        "planned_runner_file_count": len(PLANNED_RUNNER_RELATIVE_PATHS),
        "preserved_result_file_count": len(RESULT_FILES),
    }
