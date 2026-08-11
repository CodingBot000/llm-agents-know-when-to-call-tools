"""Preregister the verifier-only Phase 12 final-bundle recovery v2.

The only permitted correction distinguishes 40-hex Git SHA-1 object IDs from
64-hex SHA-256 content/semantic digests.  Contract authoring hashes the
preserved bundle and verifies the committed failure evidence, but it does not
traverse representation metric values, decode Safetensors, fit, score, or
publish result evidence.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping

from agent_tool_reliability.evaluation import layer_probe_ablation_failure as failure
from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = (
    "configs/ablations/"
    "qwen3_1_7b_layer_probe_ablation_recovery.v2.json"
)
SCOPE = "phase12-qwen3-layer-probe-ablation-verifier-recovery-v2-contract"
CONTRACT_VERSION = 2

FAILURE_COMMIT = "d0540f6748232118f2a1582e615b3411bc6aad4d"
FAILURE_TREE = "f4e0faff6b6dafc93096e638d535faf7754a8f37"
CONTRACT_COMMIT = "689ebb2f6b7a0d6b5d6816a957da109216684adf"
CONTRACT_TREE = "1c8ab9f659142811d809837f2edada659f65744c"
FAILURE_EVIDENCE_FILE_SHA256 = (
    "715816ed4350c54d336a6c14ed86e8dea0c540d9ec52eaa6618944cd168f56fb"
)
FAILURE_EVIDENCE_SEMANTIC_SHA256 = (
    "eeed30ccc516a0f2b9236e4850088a68e0f65f1a20bcddb9a5c6ddbc1087c079"
)
FAILURE_EVIDENCE_SIZE = 3_127

PREREGISTRATION_FILES = (
    "scripts/prepare_layer_probe_ablation_recovery_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "layer_probe_ablation_recovery_contract_v2.py"
    ),
)
PLANNED_RECOVERY_FILES = (
    "scripts/recover_layer_probe_ablation_v2.py",
    (
        "src/agent_tool_reliability/models/"
        "layer_probe_ablation_recovery_v2.py"
    ),
)

LOCAL_RECOVERY_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase12/qwen3_1_7b/"
    ".layer_probe_ablation_recovery_v2.candidate"
)
LOCAL_RECOVERY_FINAL_RELATIVE_PATH = (
    "experiments/local/phase12/qwen3_1_7b/"
    "layer_probe_ablation_recovery_v2"
)
TRACKED_RESULT_EVIDENCE_RELATIVE_PATH = failure.RESULT_EVIDENCE_RELATIVE_PATH


class LayerProbeAblationRecoveryContractError(RuntimeError):
    """A fixed failure input or verifier-only recovery rule differs."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _semantic(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_text(root: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LayerProbeAblationRecoveryContractError(
            "Git prerequisite lookup failed"
        ) from error
    if result.stderr:
        raise LayerProbeAblationRecoveryContractError(
            "Git prerequisite lookup wrote stderr"
        )
    return result.stdout.rstrip("\n")


def _git_bytes(root: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LayerProbeAblationRecoveryContractError(
            "Git prerequisite file lookup failed"
        ) from error
    if result.stderr:
        raise LayerProbeAblationRecoveryContractError(
            "Git prerequisite file lookup wrote stderr"
        )
    return result.stdout


def _verify_fixed_inputs(root: Path) -> Mapping[str, Any]:
    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationRecoveryContractError("project root differs")
    if _git_text(root, "rev-parse", f"{FAILURE_COMMIT}^{{tree}}") != FAILURE_TREE:
        raise LayerProbeAblationRecoveryContractError(
            "failure Git tree differs"
        )
    head = _git_text(root, "rev-parse", "HEAD")
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", FAILURE_COMMIT, head],
            cwd=root,
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LayerProbeAblationRecoveryContractError(
            "current HEAD does not descend from the failure commit"
        ) from error
    evidence_path = root / failure.FAILURE_EVIDENCE_RELATIVE_PATH
    if (
        evidence_path.is_symlink()
        or not evidence_path.is_file()
        or evidence_path.stat().st_size != FAILURE_EVIDENCE_SIZE
        or _sha256_file(evidence_path) != FAILURE_EVIDENCE_FILE_SHA256
    ):
        raise LayerProbeAblationRecoveryContractError(
            "failure evidence file differs"
        )
    committed_evidence = _git_bytes(
        root,
        "show",
        f"{FAILURE_COMMIT}:{failure.FAILURE_EVIDENCE_RELATIVE_PATH}",
    )
    if evidence_path.read_bytes() != committed_evidence:
        raise LayerProbeAblationRecoveryContractError(
            "failure evidence Git blob differs"
        )
    try:
        evidence = common._load_json(evidence_path)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryContractError(str(error)) from error
    if evidence.get("semantic_sha256") != FAILURE_EVIDENCE_SEMANTIC_SHA256:
        raise LayerProbeAblationRecoveryContractError(
            "failure evidence semantic differs"
        )
    try:
        common._scan_raw_free(evidence)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryContractError(str(error)) from error
    if (
        evidence.get("scope") != failure.SCOPE
        or evidence.get("status") != "terminal_failure_preserved"
        or evidence.get("semantic_sha256") != failure._semantic(evidence)
    ):
        raise LayerProbeAblationRecoveryContractError(
            "failure evidence envelope differs"
        )

    # Result-evidence absence is a historical fact bound by the immutable
    # failure-evidence Git blob.  It must not become a permanent post-recovery
    # precondition.  Current preserved marker/checkpoint/report bytes remain
    # mandatory, but a later recovered result-evidence file is allowed.
    candidate = root / failure.CANDIDATE_BUNDLE_RELATIVE_PATH
    final = root / failure.FINAL_BUNDLE_RELATIVE_PATH
    result_candidate = root / failure.RESULT_EVIDENCE_CANDIDATE_RELATIVE_PATH
    if candidate.exists() or candidate.is_symlink():
        raise LayerProbeAblationRecoveryContractError(
            "preserved candidate unexpectedly exists"
        )
    if result_candidate.exists() or result_candidate.is_symlink():
        raise LayerProbeAblationRecoveryContractError(
            "original result candidate unexpectedly exists"
        )
    if final.is_symlink() or not final.is_dir():
        raise LayerProbeAblationRecoveryContractError(
            "preserved final bundle is missing"
        )
    if {entry.name for entry in final.iterdir()} != {
        item["name"] for item in failure.PRESERVED_FILES
    }:
        raise LayerProbeAblationRecoveryContractError(
            "preserved final inventory differs"
        )
    for item in failure.PRESERVED_FILES:
        path = final / item["name"]
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != item["size_bytes"]
            or _sha256_file(path) != item["file_sha256"]
        ):
            raise LayerProbeAblationRecoveryContractError(
                f"preserved file bytes differ: {item['name']}"
            )
    return evidence


def _implementation_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    head = _git_text(root, "rev-parse", "HEAD")
    contract_commit_available = subprocess.run(
        ["git", "merge-base", "--is-ancestor", CONTRACT_COMMIT, head],
        cwd=root,
        check=False,
        capture_output=True,
        timeout=30,
    ).returncode == 0
    if contract_commit_available and _git_text(
        root, "rev-parse", f"{CONTRACT_COMMIT}^{{tree}}"
    ) != CONTRACT_TREE:
        raise LayerProbeAblationRecoveryContractError("contract Git tree differs")
    for relative in PREREGISTRATION_FILES:
        if contract_commit_available:
            payload = _git_bytes(root, "show", f"{CONTRACT_COMMIT}:{relative}")
            result[relative] = hashlib.sha256(payload).hexdigest()
        else:
            path = root / relative
            if path.is_symlink() or not path.is_file():
                raise LayerProbeAblationRecoveryContractError(
                    f"preregistration file is missing: {relative}"
                )
            result[relative] = _sha256_file(path)
    return result


def _preserved_bundle_reference() -> dict[str, Any]:
    return {
        "candidate_bundle_absent": True,
        "files": [deepcopy(dict(item)) for item in failure.PRESERVED_FILES],
        "final_bundle_relative_path": failure.FINAL_BUNDLE_RELATIVE_PATH,
        "original_result_evidence_absent": True,
        "runner_commit_sha1": failure.RUNNER_COMMIT,
        "runner_tree_sha1": failure.RUNNER_TREE,
    }


def author_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    failure_evidence = _verify_fixed_inputs(root)
    value = {
        "boundaries": {
            "all_layer_reference_changed": False,
            "candidate_or_final_bundle_modification_allowed": False,
            "causal_or_mechanistic_claim_allowed": False,
            "existing_production_command_retry_allowed": False,
            "fit_refit_or_rescore_allowed_during_recovery": False,
            "metric_values_read_before_this_contract": False,
            "model_generation_or_tool_operation_allowed": False,
            "official_test_access_allowed": False,
            "representation_c_threshold_or_metric_change_allowed": False,
            "representation_or_policy_winner_selection_allowed": False,
            "result_informed_verifier_only_recovery": True,
        },
        "contract_version": CONTRACT_VERSION,
        "failure_reference": {
            "file_sha256": FAILURE_EVIDENCE_FILE_SHA256,
            "relative_path": failure.FAILURE_EVIDENCE_RELATIVE_PATH,
            "semantic_sha256": failure_evidence["semantic_sha256"],
            "size_bytes": FAILURE_EVIDENCE_SIZE,
            "status": failure_evidence["status"],
        },
        "hash_algorithm_correction": {
            "content_and_semantic_fields": {
                "algorithm": "sha256",
                "lowercase_hex_length": 64,
                "validator_change_allowed": False,
            },
            "correction_is_exhaustive": True,
            "git_object_fields": {
                "algorithm": "sha1",
                "fields": [
                    "preregistration_commit_sha",
                    "preregistration_tree_sha",
                    "runner_commit_sha",
                    "runner_tree_sha",
                ],
                "lowercase_hex_length": 40,
            },
            "old_failure": {
                "git_commit_observed_hex_length": 40,
                "git_commit_was_passed_to_sha256_validator": True,
                "normalized_error": failure.EXPECTED_ERROR,
            },
        },
        "implementation": {
            "planned_recovery_files": list(PLANNED_RECOVERY_FILES),
            "planned_recovery_files_absent_at_preregistration": True,
            "preregistration_files": _implementation_hashes(root),
        },
        "preserved_bundle": _preserved_bundle_reference(),
        "recovery_protocol": {
            "commands": {
                "recover-evidence": {
                    "confirmation_flag": "--confirm-recovery",
                    "durable_marker_before_representation_metric_value_read": True,
                    "fit_or_score_recalculation": False,
                    "one_shot": True,
                    "source_tensor_load": False,
                },
                "strict-replay": {
                    "available_only_after_recovered_evidence": True,
                    "fit": False,
                    "read_only": True,
                    "source_tensor_load": True,
                },
                "verify": {
                    "metric_recalculation": False,
                    "source_tensor_load": False,
                    "structural_only": True,
                },
                "verify-input": {
                    "metric_value_read": False,
                    "source_tensor_load": False,
                    "structural_recovery_executed": False,
                },
            },
            "local_recovery_bundle": {
                "candidate_directory": LOCAL_RECOVERY_CANDIDATE_RELATIVE_PATH,
                "contents": ["attempt.v2.json", "report.v2.json"],
                "final_directory": LOCAL_RECOVERY_FINAL_RELATIVE_PATH,
            },
            "persistence": {
                "candidate_after_marker_blocks_same_version_retry": True,
                "exclusive_no_clobber_publish": True,
                "preserved_result_bundle_remains_read_only": True,
                "tracked_result_evidence_published_last": True,
            },
            "tracked_result_evidence": {
                "aggregate_metrics_copied_from_preserved_report_without_recalculation": True,
                "evidence_version": 2,
                "post_recovery_read_only_strict_replay_required": True,
                "relative_path": TRACKED_RESULT_EVIDENCE_RELATIVE_PATH,
                "required_sections": [
                    "boundaries",
                    "contract",
                    "execution_provenance",
                    "local_bundle",
                    "recovery_provenance",
                    "representation_metrics",
                    "runtime_identity",
                    "source_references",
                ],
                "status_before_post_recovery_strict_replay": (
                    "structurally_recovered"
                ),
            },
        },
        "scope": SCOPE,
        "scientific_role": "result_informed_verifier_only_recovery",
        "stage_order": [
            "commit_this_recovery_contract",
            "implement_and_synthetic_test_recovery_runner",
            "commit_clean_recovery_runner",
            "verify_input_without_metric_value_read",
            "recover_preserved_final_evidence_once_without_fit_or_rescore",
            "structural_verify_without_source_tensor_load",
            "read_only_saved_parameter_strict_replay_without_fit",
            "commit_verified_raw_free_result_evidence",
        ],
        "status": "preregistered_before_corrected_verification_or_metric_value_read",
    }
    value["semantic_sha256"] = _semantic(value)
    try:
        common._scan_raw_free(value)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryContractError(str(error)) from error
    return value


def validate_contract(value: Mapping[str, Any], root: Path = PROJECT_ROOT) -> None:
    if type(value) is not dict:
        raise LayerProbeAblationRecoveryContractError("contract must be an object")
    if value.get("semantic_sha256") != _semantic(value):
        raise LayerProbeAblationRecoveryContractError("contract semantic differs")
    try:
        common._scan_raw_free(value)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryContractError(str(error)) from error
    expected = author_contract(root)
    if _canonical(value) != _canonical(expected):
        raise LayerProbeAblationRecoveryContractError("contract content differs")


def write_contract(root: Path = PROJECT_ROOT) -> Path:
    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationRecoveryContractError("contract writer root differs")
    for relative in PLANNED_RECOVERY_FILES:
        path = root / relative
        if path.exists() or path.is_symlink():
            raise LayerProbeAblationRecoveryContractError(
                "planned recovery runner already exists"
            )
    for relative in (
        LOCAL_RECOVERY_CANDIDATE_RELATIVE_PATH,
        LOCAL_RECOVERY_FINAL_RELATIVE_PATH,
        TRACKED_RESULT_EVIDENCE_RELATIVE_PATH,
    ):
        path = root / relative
        if path.exists() or path.is_symlink():
            raise LayerProbeAblationRecoveryContractError(
                "recovery output already exists before preregistration"
            )
    output = root / CONTRACT_RELATIVE_PATH
    if output.exists() or output.is_symlink():
        raise LayerProbeAblationRecoveryContractError("recovery contract already exists")
    payload = _canonical(author_contract(root)) + b"\n"
    try:
        common._publish_no_clobber(output, payload, root)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryContractError(str(error)) from error
    return output


def verify_contract_file(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    output = root / CONTRACT_RELATIVE_PATH
    try:
        common._assert_path(output, root, must_exist=True)
        value = common._load_json(output)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryContractError(str(error)) from error
    validate_contract(value, root)
    if output.read_bytes() != _canonical(author_contract(root)) + b"\n":
        raise LayerProbeAblationRecoveryContractError(
            "recovery contract formatting differs"
        )
    return value


def contract_file_sha256(root: Path = PROJECT_ROOT) -> str:
    return _sha256_file(root / CONTRACT_RELATIVE_PATH)
