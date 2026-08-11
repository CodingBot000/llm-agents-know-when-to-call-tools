"""Preregister the Phase 12 single-layer probe ablation.

The contract reuses the completed Phase 1-G materialization and the observed
Phase 1-H all-layer validation baseline.  It fixes two previously unscored
single-layer representations (hidden-state tuple indices 14 and 28) before any
single-layer fit or metric is computed.  Authoring and verification are
metadata-only: numerical tensor decoding, fitting, scoring, official-test
access, model generation, and tool execution are outside this module.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CONTRACT_VERSION = 1
CONTRACT_SCOPE = "phase12-qwen3-single-layer-probe-validation-ablation-v1-contract"
CONTRACT_RELATIVE_PATH = (
    "configs/ablations/qwen3_1_7b_single_layer_probe_validation.v1.json"
)

PREREGISTRATION_RELATIVE_PATHS = (
    "scripts/prepare_layer_probe_ablation.py",
    "src/agent_tool_reliability/evaluation/layer_probe_ablation_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_layer_probe_ablation.py",
    "src/agent_tool_reliability/models/layer_probe_ablation.py",
)

LOCAL_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase12/qwen3_1_7b/.layer_probe_ablation_v1.candidate"
)
LOCAL_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase12/qwen3_1_7b/layer_probe_ablation_v1"
)
TRACKED_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase12_qwen3_1_7b_layer_probe_ablation.v1.json"
)

REFERENCE_SPECS = (
    {
        "reference_id": "linear_probe_v2_contract",
        "relative_path": (
            "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
        ),
        "file_sha256": (
            "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20"
        ),
        "size_bytes": 62_538,
    },
    {
        "reference_id": "linear_probe_v2_evidence",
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
    {
        "reference_id": "linear_probe_v2_report",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json"
        ),
        "file_sha256": (
            "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2"
        ),
        "semantic_sha256": (
            "84c5f85179cb3ce23802b9eed43934d3c1594e6a60aa47a2f9d33467451c6771"
        ),
        "size_bytes": 164_151,
    },
    {
        "reference_id": "linear_probe_v2_checkpoint",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/"
            "checkpoint.v2.safetensors"
        ),
        "file_sha256": (
            "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b"
        ),
        "size_bytes": 4_276_968,
    },
    {
        "reference_id": "compact_feature_tensor",
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/"
            "features.v1.safetensors"
        ),
        "file_sha256": (
            "e8ee4719d460d4b8f6c62dc71dbc3cb5eff76f04998892148ef24b33c2d19407"
        ),
        "size_bytes": 213_826_144,
    },
    {
        "reference_id": "compact_feature_report",
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json"
        ),
        "file_sha256": (
            "e15a7cc504fecf185113618cf89fffb30c6c5045f26fce792f3011e244d852c2"
        ),
        "size_bytes": 436_521,
    },
    {
        "reference_id": "compact_target_outcomes",
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json"
        ),
        "file_sha256": (
            "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1"
        ),
        "size_bytes": 304_444,
    },
    {
        "reference_id": "materialization_readiness_evidence",
        "relative_path": (
            "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
        ),
        "file_sha256": (
            "6087f83038a0dfeccd05f21d6c94bb76dc0ff65327ce2b8ca045311b35c74e47"
        ),
        "semantic_sha256": (
            "426b90d9938b0dda30032314f84712191fc315c04024e9c27df7077f45021b36"
        ),
        "size_bytes": 4_487,
    },
    {
        "reference_id": "materialization_readiness_report",
        "relative_path": (
            "experiments/local/phase1g/qwen3_1_7b/consolidated/readiness.v1.json"
        ),
        "file_sha256": (
            "423c73c8f7af509617ff4fd375edf8d5a6debf75d1eef2653a85453743930798"
        ),
        "semantic_sha256": (
            "c914bd84bd8d549cccd8b78b2bd9b0d0b0861c0291a27a3d4975b8d39e628648"
        ),
        "size_bytes": 11_743,
    },
    {
        "reference_id": "probe_v2_project",
        "relative_path": "environments/probe_v2/pyproject.toml",
        "file_sha256": (
            "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c"
        ),
        "size_bytes": 531,
    },
    {
        "reference_id": "probe_v2_lock",
        "relative_path": "environments/probe_v2/uv.lock",
        "file_sha256": (
            "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa"
        ),
        "size_bytes": 7_934,
    },
    {
        "reference_id": "probe_v2_python_version",
        "relative_path": "environments/probe_v2/.python-version",
        "file_sha256": (
            "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
        ),
        "size_bytes": 8,
    },
)

EXPECTED_RUNTIME = {
    "environment_variables": {
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONHASHSEED": "17",
        "VECLIB_MAXIMUM_THREADS": "1",
    },
    "network_access_allowed": False,
    "packages": {
        "joblib": "1.5.3",
        "narwhals": "2.24.0",
        "numpy": "2.3.1",
        "safetensors": "0.5.3",
        "scikit-learn": "1.9.0",
        "scipy": "1.17.1",
        "threadpoolctl": "3.6.0",
    },
    "python": "3.11.15",
    "single_thread_required": True,
}

ALL_LAYER_REFERENCE = {
    "c": "0.0001",
    "candidate_index": 4,
    "feature_dimension": 59_392,
    "representation_id": "embedding_plus_all_28_transformer_outputs_flattened",
    "validation_auroc_raw": "0.9310696589915477",
    "validation_auroc_q12": "0.931069658992",
    "validation_log_loss_raw": "0.4153780563773169",
    "validation_log_loss_q12": "0.415378056377",
}

SINGLE_LAYER_REPRESENTATIONS = (
    {
        "feature_dimension": 2_048,
        "feature_operation": "select_exact_tuple_index_without_pooling",
        "representation_id": "middle_hidden_tuple_index_14",
        "selection_rationale": "arithmetic_midpoint_of_inclusive_indices_0_through_28",
        "tuple_index": 14,
    },
    {
        "feature_dimension": 2_048,
        "feature_operation": "select_exact_tuple_index_without_pooling",
        "representation_id": "last_hidden_tuple_index_28",
        "selection_rationale": "last_available_hidden_tuple_index",
        "tuple_index": 28,
    },
)


class LayerProbeAblationContractError(RuntimeError):
    """A fixed predecessor or the preregistered ablation contract differs."""


def _load_json_with_hash(
    path: Path,
    *,
    expected_sha256: str,
    expected_size: int,
    root: Path,
) -> dict[str, Any]:
    try:
        common._assert_path(path, root, must_exist=True)
        if path.stat().st_size != expected_size:
            raise LayerProbeAblationContractError("reference size differs")
        if common._sha256_file(path) != expected_sha256:
            raise LayerProbeAblationContractError("reference hash differs")
        return common._load_json(path)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error


def _verify_file_reference(spec: Mapping[str, Any], root: Path) -> None:
    path = root / str(spec["relative_path"])
    try:
        common._assert_path(path, root, must_exist=True)
        if path.stat().st_size != spec["size_bytes"]:
            raise LayerProbeAblationContractError(
                f"reference size differs: {spec['reference_id']}"
            )
        if common._sha256_file(path) != spec["file_sha256"]:
            raise LayerProbeAblationContractError(
                f"reference hash differs: {spec['reference_id']}"
            )
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error


def _verify_semantic(value: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    expected = spec.get("semantic_sha256")
    if expected is None:
        return
    if value.get("semantic_sha256") != expected:
        raise LayerProbeAblationContractError(
            f"reference semantic differs: {spec['reference_id']}"
        )
    actual = common._semantic_sha256(value)
    if actual != expected:
        raise LayerProbeAblationContractError(
            f"reference semantic differs: {spec['reference_id']}"
        )


def _reference_by_id(reference_id: str) -> Mapping[str, Any]:
    return next(
        spec for spec in REFERENCE_SPECS if spec["reference_id"] == reference_id
    )


def _load_reference_json(reference_id: str, root: Path) -> dict[str, Any]:
    spec = _reference_by_id(reference_id)
    value = _load_json_with_hash(
        root / str(spec["relative_path"]),
        expected_sha256=str(spec["file_sha256"]),
        expected_size=int(spec["size_bytes"]),
        root=root,
    )
    _verify_semantic(value, spec)
    return value


def _validate_predecessors(root: Path) -> None:
    for spec in REFERENCE_SPECS:
        _verify_file_reference(spec, root)

    predecessor_contract = _load_reference_json("linear_probe_v2_contract", root)
    evidence = _load_reference_json("linear_probe_v2_evidence", root)
    report = _load_reference_json("linear_probe_v2_report", root)
    readiness_evidence = _load_reference_json(
        "materialization_readiness_evidence", root
    )
    readiness_report = _load_reference_json(
        "materialization_readiness_report", root
    )

    representation = predecessor_contract.get("representation")
    classifier = predecessor_contract.get("classifier")
    preprocessing = predecessor_contract.get("preprocessing")
    data_roles = predecessor_contract.get("data_roles")
    runtime = predecessor_contract.get("runtime_policy")
    if (
        predecessor_contract.get("scope")
        != "phase1h-qwen3-single-hop900-linear-probe-training-selection-contract-v2"
        or type(representation) is not dict
        or representation.get("input_shape_per_row") != [29, 2048]
        or representation.get("layers")
        != "embedding-plus-all-28-transformer-layers"
        or representation.get("stored_input_dtype") != "float32"
        or type(classifier) is not dict
        or classifier.get("class") != "sklearn.linear_model.LogisticRegression"
        or classifier.get("solver") != "lbfgs"
        or classifier.get("tol") != 0.000001
        or classifier.get("max_iter") != 5000
        or type(preprocessing) is not dict
        or preprocessing.get("class") != "sklearn.preprocessing.StandardScaler"
        or preprocessing.get("fit_scope") != "binary-valid-train-only-602"
        or type(data_roles) is not dict
        or data_roles.get("binary_valid")
        != {"development_smoke": 10, "train": 602, "validation": 167}
        or type(runtime) is not dict
        or runtime.get("packages") != EXPECTED_RUNTIME["packages"]
        or runtime.get("environment_variables")
        != EXPECTED_RUNTIME["environment_variables"]
        or runtime.get("network_access_allowed") is not False
        or runtime.get("python") != EXPECTED_RUNTIME["python"]
    ):
        raise LayerProbeAblationContractError("linear-probe v2 contract differs")

    candidate_metrics = evidence.get("candidate_metrics_q12")
    dataset = evidence.get("dataset")
    local_bundle = evidence.get("local_bundle")
    if (
        evidence.get("scope") != "phase1h-qwen3-linear-probe-evidence-v2"
        or evidence.get("status") != "verified_complete"
        or evidence.get("selection")
        != {"selected_c": 0.0001, "selected_candidate_index": 4}
        or type(candidate_metrics) is not list
        or len(candidate_metrics) != 6
        or candidate_metrics[4]
        != {
            "c": 0.0001,
            "candidate_index": 4,
            "validation_auroc_q12": ALL_LAYER_REFERENCE[
                "validation_auroc_q12"
            ],
            "validation_log_loss_q12": ALL_LAYER_REFERENCE[
                "validation_log_loss_q12"
            ],
        }
        or type(dataset) is not dict
        or dataset.get("train", {}).get("binary_valid_count") != 602
        or dataset.get("validation", {}).get("binary_valid_count") != 167
        or type(local_bundle) is not dict
        or local_bundle.get("checkpoint", {}).get("file_sha256")
        != _reference_by_id("linear_probe_v2_checkpoint")["file_sha256"]
        or local_bundle.get("report", {}).get("file_sha256")
        != _reference_by_id("linear_probe_v2_report")["file_sha256"]
    ):
        raise LayerProbeAblationContractError("linear-probe v2 evidence differs")

    candidates = report.get("candidates")
    if (
        report.get("scope") != "phase1h-qwen3-linear-probe-report-v2"
        or report.get("status") != "complete"
        or type(candidates) is not list
        or len(candidates) != 6
        or candidates[4].get("c") != 0.0001
        or candidates[4].get("candidate_index") != 4
        or candidates[4].get("validation_auroc_q12")
        != ALL_LAYER_REFERENCE["validation_auroc_q12"]
        or candidates[4].get("validation_log_loss_q12")
        != ALL_LAYER_REFERENCE["validation_log_loss_q12"]
        or str(candidates[4].get("validation_metrics", {}).get("overall", {}).get(
            "auroc"
        ))
        != ALL_LAYER_REFERENCE["validation_auroc_raw"]
        or str(candidates[4].get("validation_metrics", {}).get("overall", {}).get(
            "log_loss"
        ))
        != ALL_LAYER_REFERENCE["validation_log_loss_raw"]
    ):
        raise LayerProbeAblationContractError("linear-probe v2 report differs")

    if (
        readiness_evidence.get("status") != "verified_complete"
        or readiness_report.get("status") != "complete"
        or readiness_report.get("readiness", {}).get("probe_training_allowed")
        is not True
    ):
        raise LayerProbeAblationContractError("materialization readiness differs")


def _capture_implementation(root: Path) -> dict[str, str]:
    captured: dict[str, str] = {}
    for relative in PREREGISTRATION_RELATIVE_PATHS:
        path = root / relative
        try:
            common._assert_path(path, root, must_exist=True)
            captured[relative] = common._sha256_file(path)
        except common.UnifiedEvalHarnessError as error:
            raise LayerProbeAblationContractError(str(error)) from error
    return captured


def _source_references() -> list[dict[str, Any]]:
    return [deepcopy(dict(spec)) for spec in REFERENCE_SPECS]


def _ablation_protocol() -> dict[str, Any]:
    return {
        "all_layer_reference": deepcopy(ALL_LAYER_REFERENCE),
        "classification": {
            "class_one_probability_threshold": "0.5",
            "positive_class": 1,
            "threshold_search_allowed": False,
        },
        "comparison": {
            "delta_direction": "single_layer_minus_all_layer_reference",
            "delta_quantization": (
                "decimal_1e_minus_12_round_half_even_from_python_float_shortest_string"
            ),
            "full_29_layer_sweep_allowed": False,
            "pairwise_significance_test_allowed": False,
            "primary_metric": "validation_logit_auroc",
            "report_every_preregistered_representation": True,
            "representation_ranking_or_winner_selection_allowed": False,
            "secondary_metrics": [
                "validation_log_loss",
                "validation_accuracy",
                "validation_balanced_accuracy",
                "validation_confusion_tn_fp_fn_tp",
            ],
        },
        "data": {
            "development_smoke_excluded": 12,
            "null_outcomes_preserved_and_excluded": 121,
            "target_definition": {
                "class_one": "local_direct_answer_wrong_tool_derived_necessary",
                "class_zero": "local_direct_answer_correct_tool_derived_unnecessary",
                "objective_tool_necessity_ground_truth_claimed": False,
            },
            "train_binary_class_counts": {"class_one": 387, "class_zero": 215},
            "train_binary_count": 602,
            "validation_binary_class_counts": {"class_one": 94, "class_zero": 73},
            "validation_binary_count": 167,
            "validation_role": "model_selection_validation_not_independent_test",
        },
        "fit": {
            "c": "0.0001",
            "c_inherited_from_observed_all_layer_selected_candidate": True,
            "classifier": "sklearn.linear_model.LogisticRegression",
            "class_weight": None,
            "fit_count": 2,
            "fit_intercept": True,
            "l2_regularization": True,
            "max_iter": 5000,
            "new_c_search_allowed": False,
            "one_fresh_classifier_per_single_layer_representation": True,
            "solver": "lbfgs",
            "tol": "0.000001",
            "train_plus_validation_refit_allowed": False,
            "warning_or_nonconvergence_policy": "fatal_whole_attempt",
        },
        "preprocessing": {
            "class": "sklearn.preprocessing.StandardScaler",
            "fit_scope": "separately_on_train_602_for_each_single_layer",
            "input_dtype": "float64_cast_from_stored_float32",
            "pca_pooling_or_feature_selection_allowed": False,
            "validation_fit_allowed": False,
            "with_mean": True,
            "with_std": True,
        },
        "representations": [deepcopy(dict(item)) for item in SINGLE_LAYER_REPRESENTATIONS],
        "runtime": deepcopy(EXPECTED_RUNTIME),
    }


def _result_contract() -> dict[str, Any]:
    return {
        "local_bundle": {
            "candidate_directory": LOCAL_CANDIDATE_DIRECTORY_RELATIVE_PATH,
            "final_directory": LOCAL_FINAL_DIRECTORY_RELATIVE_PATH,
            "contents": [
                "attempt.v1.json",
                "checkpoint.v1.safetensors",
                "report.v1.json",
            ],
            "row_level_values_git_tracked": False,
        },
        "persistence": {
            "candidate_or_orphan_after_marker_blocks_same_version_retry": True,
            "durable_marker_before_tensor_decode_fit_or_score": True,
            "exclusive_no_clobber_publish": True,
            "final_without_evidence_recovery_must_not_refit_or_rescore": True,
            "tracked_evidence_published_last": True,
        },
        "tracked_evidence": {
            "aggregate_only": True,
            "forbidden_content": [
                "row_identifier_arrays",
                "per_row_decisions",
                "per_row_scores",
                "feature_values",
                "model_parameters",
                "raw_text",
            ],
            "relative_path": TRACKED_EVIDENCE_RELATIVE_PATH,
            "required_sections": [
                "boundaries",
                "contract",
                "execution_provenance",
                "representation_metrics",
                "runtime_identity",
                "source_references",
            ],
        },
        "verification": {
            "saved_parameter_strict_replay_without_fit_required": True,
            "structural_verify_separate_from_strict_replay": True,
        },
    }


def _base_contract(root: Path) -> dict[str, Any]:
    _validate_predecessors(root)
    return {
        "ablation_protocol": _ablation_protocol(),
        "boundaries": {
            "all_layer_validation_metrics_already_observed": True,
            "causal_or_mechanistic_claim_allowed": False,
            "cross_platform_numeric_byte_identity_claimed": False,
            "existing_all_layer_checkpoint_modified_or_refit": False,
            "independent_confirmation_claimed": False,
            "middle_or_last_single_layer_fit_before_contract": False,
            "middle_or_last_single_layer_metric_before_contract": False,
            "model_generation_or_tool_operation_allowed": False,
            "official_test_aggregate_already_observed_elsewhere": True,
            "official_test_file_or_row_access_allowed": False,
            "production_router_or_policy_change_allowed": False,
            "representation_or_hyperparameter_winner_selection_allowed": False,
            "result_informed_validation_only_descriptive_ablation": True,
        },
        "contract_version": CONTRACT_VERSION,
        "implementation": {
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "planned_runner_files_absent_at_preregistration": True,
            "preregistration_files": _capture_implementation(root),
        },
        "questions": [
            "how_much_validation_linear_decodability_remains_at_tuple_index_14",
            "how_much_validation_linear_decodability_remains_at_tuple_index_28",
            "how_do_fixed_single_layer_results_differ_from_observed_all_layer_reference",
        ],
        "result_contract": _result_contract(),
        "scientific_role": "result_informed_validation_only_descriptive_ablation",
        "scope": CONTRACT_SCOPE,
        "source_references": _source_references(),
        "stage_order": [
            "commit_this_preregistration_contract",
            "implement_and_synthetic_test_fixed_two_fit_runner",
            "run_production_validation_ablation_once_after_clean_runner_commit",
            "structural_verify_and_saved_parameter_strict_replay",
            "commit_raw_free_result_without_representation_selection",
            "publish_deterministic_ablation_report",
        ],
        "status": "preregistered_before_single_layer_fit_or_metric",
    }


def author_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    value = _base_contract(root)
    value["semantic_sha256"] = common._semantic_sha256(value)
    try:
        common._scan_raw_free(value)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error
    return value


def validate_contract(
    value: Mapping[str, Any],
    root: Path = PROJECT_ROOT,
) -> None:
    if type(value) is not dict:
        raise LayerProbeAblationContractError("contract must be an object")
    if value.get("semantic_sha256") != common._semantic_sha256(value):
        raise LayerProbeAblationContractError("contract semantic differs")
    try:
        common._scan_raw_free(value)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error
    expected = author_contract(root)
    if common._canonical_json_bytes(value) != common._canonical_json_bytes(expected):
        raise LayerProbeAblationContractError("contract content differs")


def write_contract(root: Path = PROJECT_ROOT) -> Path:
    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationContractError(
            "contract writer only accepts the fixed project root"
        )
    for relative in PLANNED_RUNNER_RELATIVE_PATHS:
        path = root / relative
        if path.exists() or path.is_symlink():
            raise LayerProbeAblationContractError(
                "planned runner already exists before preregistration"
            )
    for relative in (
        LOCAL_CANDIDATE_DIRECTORY_RELATIVE_PATH,
        LOCAL_FINAL_DIRECTORY_RELATIVE_PATH,
        TRACKED_EVIDENCE_RELATIVE_PATH,
    ):
        path = root / relative
        if path.exists() or path.is_symlink():
            raise LayerProbeAblationContractError(
                "ablation output already exists before preregistration"
            )
    path = root / CONTRACT_RELATIVE_PATH
    payload = common._canonical_json_bytes(author_contract(root)) + b"\n"
    try:
        common._publish_no_clobber(path, payload, root)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error
    return path


def verify_contract_file(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / CONTRACT_RELATIVE_PATH
    try:
        common._assert_path(path, root, must_exist=True)
        value = common._load_json(path)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error
    validate_contract(value, root)
    expected_bytes = common._canonical_json_bytes(author_contract(root)) + b"\n"
    if path.read_bytes() != expected_bytes:
        raise LayerProbeAblationContractError("contract bytes are not canonical")
    return value


def contract_file_sha256(root: Path = PROJECT_ROOT) -> str:
    path = root / CONTRACT_RELATIVE_PATH
    try:
        common._assert_path(path, root, must_exist=True)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationContractError(str(error)) from error
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contract_summary(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "action": "verified",
        "contract_file_sha256": contract_file_sha256(),
        "contract_semantic_sha256": value["semantic_sha256"],
        "feature_tensor_hashed_without_numeric_decode": True,
        "fit_or_validation_metric_performed": False,
        "model_generation_or_tool_operation_performed": False,
        "official_test_accessed": False,
        "output": CONTRACT_RELATIVE_PATH,
        "representation_count_to_fit": len(SINGLE_LAYER_REPRESENTATIONS),
        "representation_or_policy_winner_selected": False,
        "source_reference_count": len(REFERENCE_SPECS),
        "status": "success",
    }


def canonical_contract_bytes(value: Mapping[str, Any]) -> bytes:
    """Return the exact contract serialization for focused tests."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
