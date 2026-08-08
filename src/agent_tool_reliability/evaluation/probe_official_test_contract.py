"""Preregister the first official-test evaluation without reading test rows.

This module is deliberately standard-library-only.  It verifies the frozen
train-only linear-probe baseline and metadata that were already observed, then
authors an exact policy for future official-test materialization and evaluation.
It never imports numerical packages, loads the official test split, fits a
model, predicts, or computes a metric.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONTRACT_VERSION = 1
SCOPE = "phase1h-qwen3-official-test-evaluation-contract-v1"
ARTIFACT_NAMESPACE = "project_independent_official_test_v1"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_evaluation.v1.json"
)

BASELINE_RESULT_COMMIT = "763d225c4c63c82078616556973088e08d965090"
BASELINE_RESULT_TREE = "6393e7ad21e4a9a5bc186b7ca4626b9f429e2d42"

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_probe_official_test.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_contract.py"
    ),
)

FUTURE_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_probe_official_test.py",
    "scripts/evaluate_probe_official_test.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test.py"
    ),
)

FUTURE_OUTPUT_RELATIVE_PATHS = (
    "data/manifests/when2tool_single_hop_official_test_source.v1.json",
    "data/processed/when2tool_single_hop_official_test_index.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_preflight.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_labels.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_features.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_readiness.v1.json",
    "experiments/manifests/phase1h_qwen3_1_7b_official_test_evaluation.v1.json",
    "experiments/local/phase1h/qwen3_1_7b/official_test_v1",
)

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "baseline_checkpoint": {
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/"
            "checkpoint.v2.safetensors"
        ),
        "file_sha256": (
            "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b"
        ),
        "semantic_sha256": (
            "20188750ec435214ad26949bcdd020a8a7187271a4672d76dffd7e62c88c00a5"
        ),
        "size_bytes": 4_276_968,
    },
    "baseline_evidence": {
        "relative_path": (
            "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json"
        ),
        "file_sha256": (
            "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7"
        ),
        "semantic_sha256": (
            "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504"
        ),
        "size_bytes": 9_682,
    },
    "baseline_report": {
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/"
            "report.v2.json"
        ),
        "file_sha256": (
            "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2"
        ),
        "semantic_sha256": (
            "84c5f85179cb3ce23802b9eed43934d3c1594e6a60aa47a2f9d33467451c6771"
        ),
        "size_bytes": 164_151,
    },
    "materialization_contract": {
        "relative_path": "configs/materialization/qwen3_1_7b_single_hop900.v1.json",
        "file_sha256": (
            "83065735df90237d968cebb837b1e6ca93fc78ab6087a2bb10bba8834b4a2af4"
        ),
        "size_bytes": 29_996,
    },
    "probe_v2_contract": {
        "relative_path": (
            "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
        ),
        "file_sha256": (
            "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20"
        ),
        "size_bytes": 62_538,
    },
    "probe_v2_project": {
        "relative_path": "environments/probe_v2/pyproject.toml",
        "file_sha256": (
            "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c"
        ),
        "size_bytes": 531,
    },
    "probe_v2_python": {
        "relative_path": "environments/probe_v2/.python-version",
        "file_sha256": (
            "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
        ),
        "size_bytes": 8,
    },
    "probe_v2_uv_lock": {
        "relative_path": "environments/probe_v2/uv.lock",
        "file_sha256": (
            "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa"
        ),
        "size_bytes": 7_934,
    },
    "root_project": {
        "relative_path": "pyproject.toml",
        "file_sha256": (
            "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88"
        ),
        "size_bytes": 674,
    },
    "root_uv_lock": {
        "relative_path": "uv.lock",
        "file_sha256": (
            "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18"
        ),
        "size_bytes": 59_475,
    },
    "split_manifest": {
        "relative_path": "data/manifests/when2tool_single_hop_probe_split.v1.json",
        "file_sha256": (
            "64f5eddc8904b600f7b451a0c66e6427c9c2d5a04098cbdd8e76a33b481dd099"
        ),
        "size_bytes": 13_218,
    },
    "v2_artifact_source": {
        "relative_path": (
            "src/agent_tool_reliability/models/"
            "probe_training_artifacts_v2.py"
        ),
        "file_sha256": (
            "e6d0ffea90c09db7a329588e34f7ba0f66a988c6b3c54fbe499e98e77b689565"
        ),
        "size_bytes": 214_096,
    },
    "v2_core_source": {
        "relative_path": (
            "src/agent_tool_reliability/models/probe_training_v2.py"
        ),
        "file_sha256": (
            "55380a44d310578fc8230d454657e15a79110bdb7f3c17cb14c93219c24e4325"
        ),
        "size_bytes": 64_667,
    },
    "v2_runner_source": {
        "relative_path": "scripts/train_probe_v2.py",
        "file_sha256": (
            "eb4235077fcfd18308452df81e1c0be4a1b5897743d69ce84d557cc7c7106f99"
        ),
        "size_bytes": 12_971,
    },
}

_SHA256_LENGTH = 64


class ProbeOfficialTestContractError(RuntimeError):
    """The fixed official-test preregistration or its anchors are invalid."""


@dataclass(frozen=True, slots=True)
class ContractSummary:
    relative_path: str
    file_sha256: str
    semantic_sha256: str
    size_bytes: int


def canonical_json_bytes(value: Any) -> bytes:
    """Return deterministic UTF-8 JSON and reject non-finite numbers."""

    _assert_json_safe(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _assert_json_safe(value: Any, *, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ProbeOfficialTestContractError(f"non-finite float at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _assert_json_safe(item, path=f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ProbeOfficialTestContractError(
                    f"non-string object key at {path}"
                )
            _assert_json_safe(item, path=f"{path}.{key}")
        return
    raise ProbeOfficialTestContractError(
        f"unsupported JSON type at {path}: {type(value).__name__}"
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return _sha256_bytes(canonical_json_bytes(payload))


def _assert_sha256(value: Any, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ProbeOfficialTestContractError(f"{label} must be lowercase SHA-256")
    return value


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ProbeOfficialTestContractError(
            f"{label} escapes the fixed project root"
        ) from error
    current = root
    root_stat = os.lstat(root)
    if stat.S_ISLNK(root_stat.st_mode):
        raise ProbeOfficialTestContractError(f"{label} project root is a symlink")
    for part in relative.parts:
        current = current / part
        try:
            current_stat = os.lstat(current)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(current_stat.st_mode):
            raise ProbeOfficialTestContractError(
                f"{label} contains symlink component {current}"
            )


def _read_regular_file(project_root: Path, relative: str, label: str) -> bytes:
    path = project_root / relative
    _assert_no_symlink_components(project_root, path, label)
    try:
        file_stat = os.lstat(path)
    except FileNotFoundError as error:
        raise ProbeOfficialTestContractError(f"missing {label}: {relative}") from error
    if not stat.S_ISREG(file_stat.st_mode):
        raise ProbeOfficialTestContractError(f"{label} is not a regular file")
    return path.read_bytes()


def _load_json_bytes(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProbeOfficialTestContractError(f"invalid JSON in {label}") from error
    if type(value) is not dict:
        raise ProbeOfficialTestContractError(f"{label} must contain a JSON object")
    _assert_json_safe(value)
    return value


def _verify_reference(
    project_root: Path, name: str, expected: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    relative = expected["relative_path"]
    payload = _read_regular_file(project_root, relative, name)
    if len(payload) != expected["size_bytes"]:
        raise ProbeOfficialTestContractError(f"{name} size drift")
    file_sha256 = _sha256_bytes(payload)
    if file_sha256 != expected["file_sha256"]:
        raise ProbeOfficialTestContractError(f"{name} hash drift")
    reference = {
        "file_sha256": file_sha256,
        "relative_path": relative,
        "size_bytes": len(payload),
    }
    parsed: dict[str, Any] | None = None
    if relative.endswith(".json"):
        parsed = _load_json_bytes(payload, name)
        semantic = expected.get("semantic_sha256")
        if semantic is not None:
            if (
                parsed.get("semantic_sha256") != semantic
                or _semantic_sha256(parsed) != semantic
            ):
                raise ProbeOfficialTestContractError(f"{name} semantic hash drift")
            reference["semantic_sha256"] = semantic
    elif "semantic_sha256" in expected:
        reference["semantic_sha256"] = expected["semantic_sha256"]
    return reference, parsed


def _validate_observed_baseline(parsed: Mapping[str, dict[str, Any]]) -> None:
    evidence = parsed["baseline_evidence"]
    report = parsed["baseline_report"]
    split = parsed["split_manifest"]
    materialization = parsed["materialization_contract"]
    v2_contract = parsed["probe_v2_contract"]

    expected_selection = {
        "selected_c": 0.0001,
        "selected_candidate_index": 4,
    }
    if evidence.get("status") != "verified_complete":
        raise ProbeOfficialTestContractError("baseline evidence is not complete")
    if evidence.get("selection") != expected_selection:
        raise ProbeOfficialTestContractError("baseline evidence selection drift")
    if evidence.get("boundaries") != {
        "final_refit_performed": False,
        "official_test_rows_accessed": False,
        "per_row_values_persisted": False,
        "strict_replay_verified": True,
    }:
        raise ProbeOfficialTestContractError("baseline evidence boundary drift")
    if evidence.get("local_bundle") != {
        "checkpoint": dict(EXPECTED_REFERENCES["baseline_checkpoint"]),
        "report": dict(EXPECTED_REFERENCES["baseline_report"]),
    }:
        raise ProbeOfficialTestContractError("baseline local bundle reference drift")
    candidate_metrics = evidence.get("candidate_metrics_q12")
    if type(candidate_metrics) is not list or len(candidate_metrics) != 6:
        raise ProbeOfficialTestContractError("baseline candidate inventory drift")
    if candidate_metrics[4] != {
        "c": 0.0001,
        "candidate_index": 4,
        "validation_auroc_q12": "0.931069658992",
        "validation_log_loss_q12": "0.415378056377",
    }:
        raise ProbeOfficialTestContractError("selected validation observation drift")

    if report.get("status") != "complete" or report.get("selection") != {
        **expected_selection,
        "validation_auroc_q12": "0.931069658992",
        "validation_log_loss_q12": "0.415378056377",
    }:
        raise ProbeOfficialTestContractError("baseline report selection drift")
    if report.get("checkpoint") != dict(EXPECTED_REFERENCES["baseline_checkpoint"]):
        raise ProbeOfficialTestContractError("baseline checkpoint reference drift")
    report_boundaries = report.get("boundaries")
    if (
        type(report_boundaries) is not dict
        or report_boundaries.get("final_refit_performed") is not False
        or report_boundaries.get("official_test_rows_accessed") is not False
        or report_boundaries.get("probe_training_performed") is not True
    ):
        raise ProbeOfficialTestContractError("baseline report boundary drift")

    holdout = split.get("test_holdout_policy")
    if holdout != {
        "access_prerequisites_required": [
            "freeze-final-refit-policy",
            "freeze-layer-regularization-epoch-and-seed-policy",
            "freeze-null-and-coverage-policy",
            "freeze-temperature-and-threshold-from-validation-only",
            "author-single-controlled-test-access-protocol",
        ],
        "access_prerequisites_satisfied_in_this_stage": False,
        "applies_to_artifact_namespace": "project_independent_validation_v1",
        "card_reported_rows": 2250,
        "descriptive_test_threshold_curve_must_not_select_deployment_threshold": True,
        "local_row_bytes_verified_in_this_stage": False,
        "rows_used_by_this_stage": False,
        "source_split": "test",
        "use": (
            "final evaluation only after a separate source-preparation stage "
            "and a frozen probe/evaluation protocol"
        ),
    }:
        raise ProbeOfficialTestContractError("sealed test metadata drift")
    source = split.get("source")
    if type(source) is not dict or source.get("revision") != (
        "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
    ):
        raise ProbeOfficialTestContractError("dataset source revision drift")

    materialization_source = materialization.get("source")
    if (
        type(materialization_source) is not dict
        or materialization_source.get("official_test_rows_accessed") is not False
        or materialization_source.get("source_split") != "train"
        or materialization_source.get("row_count") != 900
    ):
        raise ProbeOfficialTestContractError("materialization predecessor drift")
    local_protocol = materialization.get("local_protocol")
    if (
        type(local_protocol) is not dict
        or local_protocol.get("tool_execution") is not False
        or local_protocol.get("version") != 1
    ):
        raise ProbeOfficialTestContractError("local label/feature protocol drift")

    if v2_contract.get("test_boundary") != {
        "final_refit_performed": False,
        "official_test_access_allowed": False,
        "official_test_card_reported_rows": 2250,
        "official_test_download_or_row_bytes_allowed": False,
        "official_test_metric_or_threshold_selection_allowed": False,
        "official_test_status": "sealed",
    }:
        raise ProbeOfficialTestContractError("v2 test boundary drift")


def verify_official_test_prerequisites(
    *, project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Verify only known predecessor files; never inspect official test rows."""

    if project_root.absolute() != PROJECT_ROOT.absolute():
        raise ProbeOfficialTestContractError("production prerequisites use fixed root")
    references: dict[str, Any] = {}
    parsed: dict[str, dict[str, Any]] = {}
    for name, expected in EXPECTED_REFERENCES.items():
        reference, parsed_value = _verify_reference(project_root, name, expected)
        references[name] = reference
        if parsed_value is not None:
            parsed[name] = parsed_value
    _validate_observed_baseline(parsed)
    return references


def _implementation_anchors(project_root: Path) -> dict[str, Any]:
    files = {
        relative: _sha256_bytes(
            _read_regular_file(project_root, relative, f"implementation {relative}")
        )
        for relative in IMPLEMENTATION_RELATIVE_PATHS
    }
    return {
        "files": files,
        "files_sha256": _sha256_bytes(canonical_json_bytes(files)),
    }


def _metric_policy() -> dict[str, Any]:
    return {
        "binary_population": "official-test rows with behavioral label exactly 0 or 1",
        "classification_rule": "class 1 iff p1 >= 0.5; equality maps to class 1",
        "confidence_intervals_or_hypothesis_tests": False,
        "descriptive_threshold_curve_allowed": False,
        "metric_replay_may_not_change_model_or_policy": True,
        "positive_class": 1,
        "primary_metric": {
            "input": "selected-candidate decision_function logits",
            "name": "overall_auroc",
            "objective": "report-only-no-selection",
        },
        "report_raw_float_and_round_half_even_q12": True,
        "secondary_metrics": [
            "overall_log_loss_from_p1",
            "accuracy_at_threshold_0.5",
            "balanced_accuracy_at_threshold_0.5",
            "precision_at_threshold_0.5",
            "recall_at_threshold_0.5",
            "specificity_at_threshold_0.5",
            "f1_at_threshold_0.5",
            "confusion_tn_fp_fn_tp",
            "prevalence",
            "majority_class_accuracy_baseline",
            "assigned_count",
            "binary_valid_count",
            "null_count",
            "binary_coverage",
        ],
        "subgroups": {
            "descriptive_only": True,
            "dimensions_in_order": ["category", "environment", "difficulty"],
            "group_values_order": "ascending-UTF-8-string",
            "no_group_exclusion_or_pooling_after_observation": True,
        },
        "undefined_metric_policy": {
            "one_class_auroc": {
                "reason": "undefined-one-class-subgroup",
                "value": None,
            },
            "zero_denominator": {
                "reason": "undefined-zero-denominator",
                "value": None,
            },
            "json_nan_or_infinity_allowed": False,
        },
    }


def build_official_test_contract(
    *, project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Build the exact performance-blind official-test contract."""

    references = verify_official_test_prerequisites(project_root=project_root)
    implementation = _implementation_anchors(project_root)
    materialization = _load_json_bytes(
        _read_regular_file(
            project_root,
            EXPECTED_REFERENCES["materialization_contract"]["relative_path"],
            "materialization contract",
        ),
        "materialization contract",
    )
    local_protocol = materialization["local_protocol"]

    contract: dict[str, Any] = {
        "access_policy": {
            "authorized_source_campaign_count": 1,
            "complete_shard_resume_is_not_a_new_campaign": True,
            "exploratory_or_manual_row_inspection_allowed": False,
            "official_metric_evaluation_attempt_limit": 1,
            "post_result_policy_change_allowed": False,
            "read_only_verification_after_terminal_result_allowed": True,
            "source_materialization_may_read_rows_only_for_preregistered_processing": True,
            "test_metric_may_be_observed_only_after_readiness_passes": True,
        },
        "anchors": {
            "baseline_result_git": {
                "commit": BASELINE_RESULT_COMMIT,
                "tree": BASELINE_RESULT_TREE,
            },
            "files": references,
            "implementation": implementation,
        },
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "baseline_train_and_validation_metrics_already_observed": True,
            "contract_author_imported_numeric_packages": False,
            "contract_author_loaded_official_test_rows": False,
            "contract_author_performed_fit_prediction_or_metric": False,
            "contract_author_used_network_or_subprocess": False,
            "official_test_local_row_count_known": False,
            "official_test_performance_observed": False,
            "official_test_row_bytes_verified": False,
            "performance_blind_to_official_test": True,
            "selected_candidate_known_before_this_contract": True,
        },
        "change_control": {
            "actual_source_count_mismatch_requires_stop": True,
            "any_contract_or_anchor_drift_requires_stop": True,
            "failure_does_not_authorize_retry_or_policy_edit": True,
            "new_scientific_choice_requires_new_version_before_test_metric_access": True,
            "no_result_matching_or_silent_override": True,
        },
        "claims": {
            "label_is_objective_tool_necessity_ground_truth": False,
            "paper_official_reproduction": False,
            "result_if_completed_is_unbiased_within_this_local_preregistered_protocol": True,
            "test_is_novel_environment_ood": False,
            "tool_execution_task_success_latency_or_cost_measured": False,
            "validation_was_used_for_model_selection": True,
        },
        "contract_version": CONTRACT_VERSION,
        "evaluation_model": {
            "candidate_C": 0.0001,
            "candidate_index": 4,
            "checkpoint": references["baseline_checkpoint"],
            "classification_threshold": 0.5,
            "coefficient_and_intercept_source": "saved candidate row 4",
            "fit_partition": "binary-valid train only",
            "fit_row_count": 602,
            "frozen_scaler_source": "saved train-602 StandardScaler state",
            "model_selection_validation_row_count": 167,
            "refit_on_train_plus_validation": False,
            "scaler_refit": False,
            "selected_checkpoint_used_without_modification": True,
            "temperature_or_probability_calibration": None,
            "threshold_search": False,
            "validation_rows_added_to_fit": False,
        },
        "future_execution": {
            "commands_to_freeze_in_runner_stage": [
                "index-source",
                "preflight",
                "materialize-labels",
                "materialize-features",
                "readiness",
                "evaluate",
                "verify",
                "strict-replay",
            ],
            "contract_commit_must_precede_any_official_row_access": True,
            "future_runner_commit_must_be_clean_descendant_of_contract_commit": True,
            "future_runner_paths_absent_in_preregistration_commit": list(
                FUTURE_RUNNER_RELATIVE_PATHS
            ),
            "implementation_must_be_synthetic-audited_before_row_access": True,
            "no_path_overrides_for_production_commands": True,
            "planned_runner_paths": list(FUTURE_RUNNER_RELATIVE_PATHS),
        },
        "materialization_policy": {
            "behavioral_label_protocol": {
                "answer_comparator": local_protocol["label"]["answer_comparator"],
                "generation_parameters": local_protocol["label"][
                    "generation_parameters"
                ],
                "label_null": local_protocol["label"]["label_null"],
                "label_one": local_protocol["label"]["label_one"],
                "label_zero": local_protocol["label"]["label_zero"],
                "mode": local_protocol["label"]["mode"],
                "protocol_reference": references["materialization_contract"],
                "terminal_null_actions": local_protocol["label"][
                    "terminal_null_actions"
                ],
                "tool_execution": False,
            },
            "feature_protocol": {
                **local_protocol["feature"],
                "protocol_reference": references["materialization_contract"],
            },
            "null_policy": {
                "binary_metrics_exclude_null": True,
                "minimum_binary_coverage_threshold": None,
                "null_backfill_imputation_or_reassignment": False,
                "null_count_and_coverage_reported_over_all_assigned_rows": True,
                "overall_one_class_or_zero_binary_rows_is_terminal_reportable_not_tunable": True,
            },
            "preflight": {
                "full_run_requires_infrastructure_pass": True,
                "label_may_be_zero_one_or_null": True,
                "one_row_per_environment": True,
                "selection": (
                    "for each ascending environment name choose the first row in "
                    "canonical source order; expect exactly 15 environments"
                ),
                "selected_rows_are_included_in_full_materialization": True,
            },
            "readiness": {
                "all_source_rows_require_label_observation_including_null": True,
                "all_source_rows_require_finite_nonzero_feature": True,
                "feature_shape_per_row": [29, 2048],
                "label_feature_source_ids_and_order_must_match": True,
                "manual_override": False,
            },
            "sharding": {
                "group_key_order": ["category", "environment", "difficulty"],
                "groups_order": "ascending-UTF-8-tuples",
                "last_partial_shard_allowed": True,
                "manual_row_exclusion_allowed": False,
                "rows_inside_group_order": "canonical-source-order",
                "rows_per_shard": 20,
                "resume_only_complete_strictly_verified_shards": True,
            },
        },
        "metric_policy": _metric_policy(),
        "official_test_source": {
            "card_reported_row_count": 2250,
            "config": "single_hop",
            "expected_actual_row_count": 2250,
            "local_row_bytes_verified_at_preregistration": False,
            "local_row_count_at_preregistration": None,
            "metadata_reference": references["split_manifest"],
            "repo_id": "cesun/When2Tool",
            "repo_type": "dataset",
            "revision": "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537",
            "split": "test",
        },
        "persistence": {
            "future_output_paths": list(FUTURE_OUTPUT_RELATIVE_PATHS),
            "local_only": [
                "source row bytes and canonical row index",
                "per-row behavioral observations including null",
                "per-row hidden feature tensors",
                "per-row logits probabilities and threshold predictions",
            ],
            "pickle_or_joblib_allowed": False,
            "tracked_raw_free_only": True,
            "tracked_values_forbidden": [
                "task-id arrays",
                "instructions prompts answers or generated text",
                "token arrays",
                "hidden values",
                "scaler state coefficients or intercepts",
                "per-row labels logits probabilities or predictions",
            ],
            "tracked_values_required": [
                "contract source model and runtime hashes",
                "assigned binary-valid null and class counts",
                "aggregate and subgroup metrics",
                "local artifact file hashes sizes and semantic hashes",
                "no-refit no-threshold-search no-official-retry boundaries",
            ],
        },
        "runtime_policy": {
            "evaluation_environment": {
                "project": references["probe_v2_project"],
                "python": references["probe_v2_python"],
                "uv_lock": references["probe_v2_uv_lock"],
            },
            "materialization_environment": {
                "project": references["root_project"],
                "uv_lock": references["root_uv_lock"],
            },
            "model_and_backend": {
                "attention_implementation": materialization["model"][
                    "attention_implementation"
                ],
                "device_dtype": materialization["model"][
                    "runtime_device_policy"
                ],
                "model_repository": materialization["model"]["repository"],
                "model_revision": materialization["model"]["revision"],
                "silent_mps_fallback": False,
            },
            "network_allowed_after_source_acquisition": False,
            "probe_runtime_must_equal_frozen_v2_report_runtime": True,
        },
        "scope": SCOPE,
        "terminal_evaluation": {
            "attempt_marker_before_prediction_or_metric": True,
            "candidate_selection_performed_on_test": False,
            "evaluation_requires_committed_complete_readiness_evidence": True,
            "failure_or_warning_after_marker_is_fail_closed": True,
            "fit_or_partial_fit_calls_allowed": False,
            "official_test_result_may_not_change_C_threshold_or_null_policy": True,
            "saved_parameter_strict_replay_allowed_after_terminal_publish": True,
            "test_result_is_terminal_for_contract_version": True,
        },
    }
    contract["semantic_sha256"] = _semantic_sha256(contract)
    return contract


def validate_official_test_contract(
    value: Any, *, project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Require exact equality with a fresh build from the frozen predecessors."""

    if type(value) is not dict:
        raise ProbeOfficialTestContractError("contract must be a JSON object")
    _assert_json_safe(value)
    semantic = value.get("semantic_sha256")
    _assert_sha256(semantic, "contract semantic hash")
    if _semantic_sha256(value) != semantic:
        raise ProbeOfficialTestContractError("contract semantic hash mismatch")
    expected = build_official_test_contract(project_root=project_root)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ProbeOfficialTestContractError(
            "contract differs from the fixed current preregistration"
        )
    return value


def assert_official_test_preregistration_state_clean(
    *, project_root: Path = PROJECT_ROOT
) -> None:
    """Require all future runner and output leaves to be absent before commit."""

    if project_root.absolute() != PROJECT_ROOT.absolute():
        raise ProbeOfficialTestContractError("production state uses fixed root")
    for relative in (*FUTURE_RUNNER_RELATIVE_PATHS, *FUTURE_OUTPUT_RELATIVE_PATHS):
        path = project_root / relative
        _assert_no_symlink_components(project_root, path, f"future path {relative}")
        if path.exists() or path.is_symlink():
            raise ProbeOfficialTestContractError(
                f"future official-test path must be absent at preregistration: {relative}"
            )


def _write_json_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    """Write through a fixed candidate and hard-link publish without overwrite."""

    _assert_no_symlink_components(root, path, "contract destination")
    candidate = path.parent / f".{path.name}.candidate"
    _assert_no_symlink_components(root, candidate, "contract candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ProbeOfficialTestContractError("stale contract candidate exists")
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ProbeOfficialTestContractError(
                "refusing to overwrite distinct official-test contract bytes"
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
            raise ProbeOfficialTestContractError("contract candidate verification failed")
        os.link(candidate, path, follow_symlinks=False)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        candidate.unlink()
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        # Preserve every candidate/orphan for explicit inspection.
        raise


def _summary(path: Path, value: Mapping[str, Any]) -> ContractSummary:
    payload = path.read_bytes()
    return ContractSummary(
        relative_path=CONTRACT_RELATIVE_PATH,
        file_sha256=_sha256_bytes(payload),
        semantic_sha256=value["semantic_sha256"],
        size_bytes=len(payload),
    )


def write_official_test_contract_atomic() -> ContractSummary:
    """Author the exact fixed contract at its sole allowlisted destination."""

    assert_official_test_preregistration_state_clean(project_root=PROJECT_ROOT)
    value = build_official_test_contract(project_root=PROJECT_ROOT)
    validate_official_test_contract(value, project_root=PROJECT_ROOT)
    destination = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    _write_json_no_clobber(
        destination,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n",
        root=PROJECT_ROOT,
    )
    return verify_official_test_contract()


def verify_official_test_contract() -> ContractSummary:
    """Verify the fixed tracked contract and all frozen predecessor bytes."""

    destination = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    payload = _read_regular_file(
        PROJECT_ROOT, CONTRACT_RELATIVE_PATH, "official-test contract"
    )
    value = _load_json_bytes(payload, "official-test contract")
    validate_official_test_contract(value, project_root=PROJECT_ROOT)
    pretty = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        + b"\n"
    )
    if payload != pretty:
        raise ProbeOfficialTestContractError(
            "official-test contract is not canonical pretty JSON"
        )
    return _summary(destination, value)
