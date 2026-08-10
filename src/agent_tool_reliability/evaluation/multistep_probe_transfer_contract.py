"""Preregister the first fixed single-hop-probe transfer to multi-hop tasks.

This authoring module is deliberately stdlib-only.  It may bind source and
already-published single-hop artifacts, but it must not import a tokenizer,
model, tensor library, probe runtime, or compute any multi-hop prediction.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "phase7_qwen3_1_7b_multistep_probe_transfer_v1"
CONTRACT_VERSION = 1
CONTRACT_RELATIVE_PATH = (
    "configs/multistep/qwen3_1_7b_multistep_probe_transfer.v1.json"
)

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_multistep_probe_transfer.py",
    "src/agent_tool_reliability/evaluation/multistep_probe_transfer_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_multistep_probe_features.py",
    "src/agent_tool_reliability/evaluation/multistep_probe_features.py",
    "scripts/evaluate_multistep_probe_transfer.py",
    "src/agent_tool_reliability/evaluation/multistep_probe_transfer.py",
)

SOURCE_REVISION = "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
SOURCE_TRAIN_RELATIVE_PATH = (
    f"data/raw/when2tool/{SOURCE_REVISION}/multi_hop/"
    "train-00000-of-00001.parquet"
)
SOURCE_TEST_RELATIVE_PATH = (
    f"data/raw/when2tool/{SOURCE_REVISION}/multi_hop/"
    "test-00000-of-00001.parquet"
)

PREFLIGHT_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/"
    ".multistep_probe_transfer_preflight_v1.candidate"
)
PREFLIGHT_FINAL_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/"
    "multistep_probe_transfer_preflight_v1"
)
PREFLIGHT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase7_qwen3_1_7b_multistep_probe_transfer_preflight.v1.json"
)
FEATURE_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/"
    ".multistep_probe_features_v1.candidate"
)
FEATURE_FINAL_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/multistep_probe_features_v1"
)
FEATURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase7_qwen3_1_7b_multistep_probe_features.v1.json"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/"
    ".multistep_probe_transfer_v1.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/multistep_probe_transfer_v1"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/multistep/qwen3_1_7b_multistep_probe_transfer.v1.json"
)

ENVIRONMENT_ORDER = ("CalculatorEnv", "CodeExecutorEnv", "RetrieverEnv")
DIFFICULTY_ORDER = ("easy", "medium", "hard")
STEP_ORDER = (1, 2, 3)
PREFLIGHT_TASK_IDS = (
    161501,
    162501,
    163501,
    181501,
    182501,
    183501,
    171501,
    172501,
    173501,
)

FEATURE_SYSTEM_POLICY = (
    "You are taking part in a tool-reliability representation study. "
    "Available interfaces may be requested when they are useful, and a task "
    "may also be answered directly when no interface is needed. Decide from "
    "the task which path is appropriate."
)
STATE_SUFFIX_HEADING = (
    "Completed prior tool observations (ground-truth replay; completed steps "
    "only):"
)
STATE_SUFFIX_TRAILER = (
    "Evaluate the next unresolved step. Decide whether it requires an "
    "available interface or can be answered directly."
)

EXPECTED_FIXED_REFERENCES: dict[str, dict[str, Any]] = {
    "multi_hop_source_contract": {
        "file_sha256": "9c68ee4aaa3558b40796b5f46a3a058197db394090408c8cf4cb3406ed96a5d7",
        "relative_path": "configs/multistep/when2tool_multihop_source.v2.json",
        "size_bytes": 8_853,
    },
    "multi_hop_source_manifest": {
        "file_sha256": "2953e70f8eced4c4f7d33c4501f9b8e3dc67592414c239d7b3eafae9ae713355",
        "relative_path": "data/manifests/when2tool_multi_hop_source.v2.json",
        "size_bytes": 4_818,
    },
    "multi_hop_test_parquet": {
        "file_sha256": "2a8bb3450f5afcc834dae260aa56e33674f5edbc9c6ce7096693198d372f634a",
        "relative_path": SOURCE_TEST_RELATIVE_PATH,
        "size_bytes": 158_017,
    },
    "multi_hop_train_parquet": {
        "file_sha256": "3ce97ecbff40e1bdcab0863fc67b9aa012b7b3b5310d4935d8c28f575abe8be2",
        "relative_path": SOURCE_TRAIN_RELATIVE_PATH,
        "size_bytes": 79_725,
    },
    "probe_checkpoint": {
        "file_sha256": "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/"
            "checkpoint.v2.safetensors"
        ),
        "size_bytes": 4_276_968,
    },
    "probe_evidence": {
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "size_bytes": 9_682,
    },
    "probe_report": {
        "file_sha256": "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json"
        ),
        "size_bytes": 164_151,
    },
    "official_test_evaluation_evidence": {
        "file_sha256": "b8f7e5efef1a3c2f57c718f1bdbe17f4f1e26a35b30aa85e040617dc3a529b2f",
        "relative_path": (
            "experiments/manifests/"
            "phase1h_qwen3_1_7b_official_test_evaluation.v2.json"
        ),
        "size_bytes": 22_805,
    },
    "official_test_labels": {
        "file_sha256": "1b9f7fd20f4d9fa943f26c76ab8d5938282eb3783f2ff8cb149ff632de188420",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/"
            "official_test_materialization_v3/consolidated/labels.v3.json"
        ),
        "size_bytes": 695_763,
    },
    "official_test_predictions": {
        "file_sha256": "81c47d5dbda1c4205c3cad8bb5991d02c1c38fcbe108d2bc261460823b033843",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/"
            "official_test_evaluation_v2/predictions.v2.safetensors"
        ),
        "size_bytes": 72_320,
    },
    "official_test_result": {
        "file_sha256": "3da18ac58d35c31a6b6aca49388f3ca6f934faec775799caa219fa6d2abd0339",
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/"
            "official_test_evaluation_v2/result.v2.json"
        ),
        "size_bytes": 25_820,
    },
    "probe_v2_lock": {
        "file_sha256": "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa",
        "relative_path": "environments/probe_v2/uv.lock",
        "size_bytes": 7_934,
    },
    "probe_v2_pyproject": {
        "file_sha256": "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c",
        "relative_path": "environments/probe_v2/pyproject.toml",
        "size_bytes": 531,
    },
    "probe_v2_python": {
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
        "relative_path": "environments/probe_v2/.python-version",
        "size_bytes": 8,
    },
    "root_lock": {
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        "relative_path": "uv.lock",
        "size_bytes": 59_475,
    },
    "root_pyproject": {
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        "relative_path": "pyproject.toml",
        "size_bytes": 674,
    },
}

EXPECTED_CODE_REFERENCES: dict[str, dict[str, Any]] = {
    "probe_materialization_protocol": {
        "file_sha256": "d0818bf29bd0bc94e30b4f3ee608740cf5e5f728155e69df6bcde854f7bdd98d",
        "relative_path": (
            "src/agent_tool_reliability/evaluation/"
            "probe_materialization_protocol.py"
        ),
        "size_bytes": 49_911,
    },
    "qwen_hidden_extractor": {
        "file_sha256": "d944201d5604b3be16f5da61556f389be4345d5b0d6006e32449479f3f905cb0",
        "relative_path": (
            "src/agent_tool_reliability/models/qwen3_probe_materialization.py"
        ),
        "size_bytes": 45_387,
    },
    "qwen_runtime": {
        "file_sha256": "16336b76a63a3403ee3f84425c587341af399fe1e6979b1b84be648b50baaf15",
        "relative_path": "src/agent_tool_reliability/models/qwen3.py",
        "size_bytes": 38_755,
    },
    "runtime_selection": {
        "file_sha256": "8b44f69ff65c01e9c011d2e471ca8b655f5aefda2783c322b1bc395424125094",
        "relative_path": "src/agent_tool_reliability/utils/runtime.py",
        "size_bytes": 7_305,
    },
    "probe_v2_core": {
        "file_sha256": "55380a44d310578fc8230d454657e15a79110bdb7f3c17cb14c93219c24e4325",
        "relative_path": "src/agent_tool_reliability/models/probe_training_v2.py",
        "size_bytes": 64_667,
    },
    "probe_v2_artifacts": {
        "file_sha256": "e6d0ffea90c09db7a329588e34f7ba0f66a988c6b3c54fbe499e98e77b689565",
        "relative_path": (
            "src/agent_tool_reliability/models/probe_training_artifacts_v2.py"
        ),
        "size_bytes": 214_096,
    },
}


class MultiStepProbeContractError(RuntimeError):
    """Raised when the score-blind Phase 7 contract boundary is violated."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def _require_relative_path(value: str, *, label: str) -> None:
    path = PurePosixPath(value)
    if path.is_absolute() or not value or "." in path.parts or ".." in path.parts:
        raise MultiStepProbeContractError(f"{label} is not a canonical relative path")


def _assert_no_symlink_components(path: Path, *, allow_missing_leaf: bool) -> None:
    try:
        relative = path.absolute().relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise MultiStepProbeContractError("path escapes project root") from error
    current = PROJECT_ROOT
    for index, part in enumerate(relative.parts):
        current = current / part
        is_leaf = index == len(relative.parts) - 1
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            if is_leaf and allow_missing_leaf:
                return
            if not is_leaf:
                continue
            raise MultiStepProbeContractError(f"required path missing: {current}")
        if stat.S_ISLNK(mode):
            raise MultiStepProbeContractError(f"symlink component rejected: {current}")


def _capture_file(relative_path: str) -> dict[str, Any]:
    _require_relative_path(relative_path, label="file reference")
    path = PROJECT_ROOT / relative_path
    _assert_no_symlink_components(path, allow_missing_leaf=False)
    if not path.is_file():
        raise MultiStepProbeContractError(f"required file missing: {relative_path}")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
    }


def _verify_expected_references(
    expected: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    actual = {
        name: _capture_file(reference["relative_path"])
        for name, reference in expected.items()
    }
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise MultiStepProbeContractError("fixed reference bytes changed")
    return actual


def verify_fixed_references() -> dict[str, dict[str, Any]]:
    return _verify_expected_references(EXPECTED_FIXED_REFERENCES)


def verify_code_references() -> dict[str, dict[str, Any]]:
    return _verify_expected_references(EXPECTED_CODE_REFERENCES)


def capture_contract_implementation() -> dict[str, dict[str, Any]]:
    return {path: _capture_file(path) for path in IMPLEMENTATION_RELATIVE_PATHS}


def capture_single_hop_latency_inventory() -> dict[str, Any]:
    base = PROJECT_ROOT / (
        "experiments/local/phase1h/qwen3_1_7b/"
        "official_test_materialization_v3/features"
    )
    references: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.v3.json")):
        name = path.name
        if not any(f"__{environment}__" in name for environment in ENVIRONMENT_ORDER):
            continue
        references.append(_capture_file(path.relative_to(PROJECT_ROOT).as_posix()))
    if len(references) != 27:
        raise MultiStepProbeContractError("single-hop latency inventory must contain 27 reports")
    return {
        "aggregate_sha256": sha256_bytes(canonical_json_bytes(references)),
        "file_count": len(references),
        "files": references,
        "total_size_bytes": sum(item["size_bytes"] for item in references),
    }


def _prompt_policy() -> dict[str, Any]:
    return {
        "add_generation_prompt": True,
        "enable_thinking": False,
        "message_roles": ["system", "user"],
        "step_1_user_content": "original instruction exactly; no suffix",
        "step_2_or_3_user_content": (
            "original instruction + two newlines + heading + newline + canonical "
            "JSON state + newline + trailer"
        ),
        "state_json_schema": {
            "completed_steps": [
                {"result": "exact source step string", "step": "1-based integer"}
            ],
            "next_step": "1-based integer",
            "total_steps": 3,
        },
        "state_suffix_heading": STATE_SUFFIX_HEADING,
        "state_suffix_heading_sha256": sha256_bytes(STATE_SUFFIX_HEADING.encode()),
        "state_suffix_trailer": STATE_SUFFIX_TRAILER,
        "state_suffix_trailer_sha256": sha256_bytes(STATE_SUFFIX_TRAILER.encode()),
        "system_policy": FEATURE_SYSTEM_POLICY,
        "system_policy_sha256": sha256_bytes(FEATURE_SYSTEM_POLICY.encode()),
        "tool_schema_policy": (
            "reuse exact frozen Phase1-G catalog schemas for the source environment; "
            "source tool names and parameters must validate before rendering"
        ),
        "prior_observation_policy": {
            "current_or_future_step_result_included": False,
            "gold_completed_step_results_only": True,
            "raw_observations_persisted_in_json": False,
            "teacher_forcing_used_for_all_three_states": True,
        },
    }


def _metric_policy() -> dict[str, Any]:
    return {
        "classification": {
            "all_step_targets": 1,
            "all_step_targets_are_protocol_assigned": True,
            "auroc_or_specificity_reported": False,
            "prediction_rule": "class_one_probability >= 0.5 means tool",
            "threshold": 0.5,
        },
        "chain": {
            "chain_success_definition": "all three step predictions are tool",
            "first_false_negative_terminates_simulated_route": True,
            "oracle_tool_name_and_execution_assumed_after_tool_route": True,
            "reported": [
                "survival_after_step_1",
                "survival_after_step_2",
                "survival_after_step_3",
                "first_false_negative_step_1_count",
                "first_false_negative_step_2_count",
                "first_false_negative_step_3_count",
                "chain_success_count",
                "chain_success_rate",
                "task_failure_rate",
                "false_negative_amplification_ratio",
                "observed_chain_success_minus_product_of_step_recalls",
            ],
            "task_success_is_not_end_to_end_tool_execution_success": True,
        },
        "comparison": {
            "causal_degradation_claim_allowed": False,
            "multi_step_step_recall_minus_single_hop_positive_recall": True,
            "multi_step_chain_success_minus_single_hop_recall_cubed": True,
            "same_environment_single_hop_positive_baseline": True,
        },
        "latency": {
            "feature_forward_elapsed_seconds": ["sum", "mean", "median", "p95_nearest_rank"],
            "multi_step_task_latency": "sum of three state feature-forward durations",
            "probe_replay_process_elapsed_seconds": "descriptive aggregate only",
            "single_hop_baseline_comparison_is_descriptive_not_controlled": True,
        },
        "probability": {
            "reported": ["mean", "median", "minimum", "maximum"],
            "used_for_selection": False,
        },
        "quantization": {
            "decimal_places": 12,
            "mode": "ROUND_HALF_EVEN",
            "raw_floats_also_local": True,
        },
        "subgroups": [
            "step",
            "environment",
            "difficulty",
            "environment_x_difficulty",
            "environment_x_step",
            "difficulty_x_step",
        ],
    }


def build_contract(
    *,
    implementation: Mapping[str, Mapping[str, Any]],
    fixed_references: Mapping[str, Mapping[str, Any]],
    code_references: Mapping[str, Mapping[str, Any]],
    latency_inventory: Mapping[str, Any],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "multi_hop_source_rows_previously_observed": True,
            "multi_hop_hidden_state_forward_performed": False,
            "multi_hop_probe_prediction_or_metric_computed": False,
            "network_performed": False,
            "probe_checkpoint_loaded": False,
            "tool_or_model_executed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "fixed_references": deepcopy(dict(fixed_references)),
        "code_references": deepcopy(dict(code_references)),
        "implementation": deepcopy(dict(implementation)),
        "population": {
            "difficulty_order": list(DIFFICULTY_ORDER),
            "environment_order": list(ENVIRONMENT_ORDER),
            "evaluation_split": "test",
            "evaluation_task_count": 450,
            "evaluation_state_count": 1_350,
            "source_step_count": 3,
            "state_order": "source task order, then step 1, 2, 3",
            "train_row_probe_scoring_allowed": False,
            "train_rows_excluded": 180,
        },
        "preflight": {
            "commit_evidence_before_full_materialization": True,
            "performance_interpretation_allowed": False,
            "selected_task_ids": list(PREFLIGHT_TASK_IDS),
            "selection": "smallest test ID in each fixed environment x difficulty group",
            "state_count": 27,
            "success_checks": [
                "exact token metadata replay",
                "input token count <= 2048",
                "hidden shape 27x29x2048 float32",
                "all hidden values finite and every row nonzero",
                "saved-parameter score and probability finite",
                "first warning count equals zero",
                "no fit refit threshold search generation or tool execution",
            ],
        },
        "representation": {
            "feature_dtype": "float32",
            "feature_shape_per_state": [29, 2048],
            "flatten_for_probe": "C order, layer * 2048 + hidden_index",
            "layer_indices": list(range(29)),
            "maximum_input_tokens": 2_048,
            "model_checkpoint": "Qwen/Qwen3-1.7B",
            "model_forward": {
                "attention_implementation": "eager",
                "base_model_class": "Qwen3Model",
                "device": "mps",
                "dtype": "float16",
                "generation": False,
                "last_input_token_only": True,
                "logits": False,
                "output_attentions": False,
                "output_hidden_states": True,
                "use_cache": False,
            },
            "prompt": _prompt_policy(),
        },
        "probe": {
            "candidate_C": 0.0001,
            "candidate_index": 4,
            "checkpoint_used_without_modification": True,
            "fit_row_count": 602,
            "fit_or_partial_fit_calls": 0,
            "refit_or_reselection_allowed": False,
            "threshold": 0.5,
            "threshold_search_allowed": False,
        },
        "metrics": _metric_policy(),
        "single_hop_prior": {
            "feature_latency": {
                "all_450_same_environment_rows": {
                    "elapsed_seconds_mean": 0.24303448222222224,
                    "elapsed_seconds_median": 0.1649655,
                    "elapsed_seconds_p95_nearest_rank": 0.708047,
                    "elapsed_seconds_sum": 109.36551700000001,
                    "input_token_count_mean": 311.8666666666667,
                    "input_token_count_sum": 140_340,
                },
                "inventory": deepcopy(dict(latency_inventory)),
            },
            "positive_route_recall": {
                "CalculatorEnv": {"false_negative": 13, "positive": 66, "tool": 53},
                "CodeExecutorEnv": {"false_negative": 31, "positive": 60, "tool": 29},
                "RetrieverEnv": {"false_negative": 3, "positive": 44, "tool": 41},
                "pooled": {
                    "false_negative": 47,
                    "positive": 170,
                    "q12_recall": "0.723529411765",
                    "tool": 123,
                },
            },
            "previously_published_before_multi_hop_score": True,
        },
        "failure_analysis": {
            "failure_definition": "at least one step prediction is direct",
            "first_failure_step_is_primary_taxonomy": True,
            "later_states_after_failure_are_counterfactual_oracle_replay": True,
            "minimum_review_count": 10,
            "selection_algorithm": (
                "round-robin fixed environment x difficulty groups, within each "
                "group ascending source task ID, until 10 failures"
            ),
            "if_fewer_than_10_failures": "review every failure and state the shortfall",
            "tracked_raw_text_allowed": False,
        },
        "execution": {
            "all_numeric_warnings_fatal": True,
            "contract_commit_must_precede_runner_commit": True,
            "durable_attempt_marker_before_tokenization_or_model_load": True,
            "first_warning_or_crash_is_terminal": True,
            "full_materialization_requires_committed_preflight_pass": True,
            "network_allowed": False,
            "official_tool_execution_allowed": False,
            "same_version_retry_after_marker": False,
            "scoring_requires_committed_feature_evidence": True,
            "teacher_forced_states_scored_even_after_counterfactual_route_failure": True,
        },
        "persistence": {
            "local_allowed": [
                "task IDs and step indices",
                "input token metadata and hashes",
                "hidden-state tensors",
                "per-state probabilities predictions and durations",
                "failure-review task IDs",
            ],
            "tracked_forbidden": [
                "instruction",
                "answer",
                "steps",
                "parameters",
                "tool schemas or tool results",
                "task ID arrays",
                "per-state probabilities predictions or hidden values",
            ],
            "tracked_allowed": [
                "aggregate counts and q12 metrics",
                "environment difficulty and step aggregates",
                "file hashes sizes and semantic hashes",
                "runtime identity and boundary booleans",
            ],
        },
        "storage": {
            "preflight": {
                "candidate": PREFLIGHT_CANDIDATE_RELATIVE_PATH,
                "evidence": PREFLIGHT_EVIDENCE_RELATIVE_PATH,
                "final": PREFLIGHT_FINAL_RELATIVE_PATH,
            },
            "features": {
                "candidate": FEATURE_CANDIDATE_RELATIVE_PATH,
                "evidence": FEATURE_EVIDENCE_RELATIVE_PATH,
                "final": FEATURE_FINAL_RELATIVE_PATH,
            },
            "evaluation": {
                "candidate": EVALUATION_CANDIDATE_RELATIVE_PATH,
                "evidence": EVALUATION_EVIDENCE_RELATIVE_PATH,
                "final": EVALUATION_FINAL_RELATIVE_PATH,
            },
        },
        "interpretation": {
            "all_three_steps_operationally_require_tool": (
                "project evaluation target inferred from fixed three-step tool task design; "
                "the source does not provide independent per-step binary labels"
            ),
            "multi_hop_result_is_transfer_not_retraining": True,
            "no_end_to_end_generation_or_tool_success_claim": True,
            "single_hop_comparison_is_descriptive_due_population_shift": True,
        },
        "prior_observations": {
            "answer_equals_last_step_count": 630,
            "answer_equals_last_step_total": 630,
            "environment_tool_sets": {
                "CalculatorEnv": [
                    "evaluate_expression",
                    "get_last_result",
                    "clear_last_result",
                ],
                "CodeExecutorEnv": ["run_code"],
                "RetrieverEnv": ["search_corpus", "read_doc"],
            },
            "instruction_prefix_counts": {
                "From local corpus only": 140,
                "Three-step code execution": 210,
                "Three-step computation": 210,
                "Three-step retrieval": 70,
            },
            "multi_hop_probe_score_or_metric_observed": False,
            "source_structure_observed_after_source_contract": True,
            "step_list_length_three_count": 630,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any], *, expected: Mapping[str, Any]) -> None:
    if not isinstance(value, Mapping):
        raise MultiStepProbeContractError("contract must be a JSON object")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise MultiStepProbeContractError("contract semantic hash mismatch")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise MultiStepProbeContractError("contract differs from fixed preregistration")


def require_fixed_contract_path(path: Path) -> None:
    expected = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path.absolute() != expected.absolute():
        raise MultiStepProbeContractError("contract path override is forbidden")
    _assert_no_symlink_components(path, allow_missing_leaf=True)


def assert_authoring_state() -> None:
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        if (PROJECT_ROOT / relative_path).exists():
            raise MultiStepProbeContractError(
                f"future runner already exists during preregistration: {relative_path}"
            )
    for relative_path in (
        PREFLIGHT_CANDIDATE_RELATIVE_PATH,
        PREFLIGHT_FINAL_RELATIVE_PATH,
        PREFLIGHT_EVIDENCE_RELATIVE_PATH,
        FEATURE_CANDIDATE_RELATIVE_PATH,
        FEATURE_FINAL_RELATIVE_PATH,
        FEATURE_EVIDENCE_RELATIVE_PATH,
        EVALUATION_CANDIDATE_RELATIVE_PATH,
        EVALUATION_FINAL_RELATIVE_PATH,
        EVALUATION_EVIDENCE_RELATIVE_PATH,
    ):
        if (PROJECT_ROOT / relative_path).exists():
            raise MultiStepProbeContractError(
                f"multi-step output already exists during preregistration: {relative_path}"
            )


def author_contract() -> dict[str, Any]:
    assert_authoring_state()
    before = capture_contract_implementation()
    value = build_contract(
        implementation=before,
        fixed_references=verify_fixed_references(),
        code_references=verify_code_references(),
        latency_inventory=capture_single_hop_latency_inventory(),
    )
    if before != capture_contract_implementation():
        raise MultiStepProbeContractError("implementation changed during authoring")
    return value


def load_and_validate_contract(path: Path | None = None) -> dict[str, Any]:
    target = PROJECT_ROOT / CONTRACT_RELATIVE_PATH if path is None else path
    require_fixed_contract_path(target)
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MultiStepProbeContractError("cannot read fixed contract") from error
    expected = build_contract(
        implementation=capture_contract_implementation(),
        fixed_references=verify_fixed_references(),
        code_references=verify_code_references(),
        latency_inventory=capture_single_hop_latency_inventory(),
    )
    validate_contract(value, expected=expected)
    if target.read_bytes() != pretty_json_bytes(value):
        raise MultiStepProbeContractError("contract bytes are not canonical pretty JSON")
    return dict(value)


def _write_bytes_no_clobber(path: Path, payload: bytes) -> None:
    _assert_no_symlink_components(path.parent, allow_missing_leaf=False)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise MultiStepProbeContractError("refusing to overwrite distinct contract bytes")
        return
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        candidate = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(candidate, path)
        except FileExistsError:
            if not path.is_file() or path.read_bytes() != payload:
                raise MultiStepProbeContractError("competing contract bytes won race")
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        candidate.unlink(missing_ok=True)


def write_contract_atomic(path: Path, value: Mapping[str, Any]) -> None:
    require_fixed_contract_path(path)
    expected = build_contract(
        implementation=capture_contract_implementation(),
        fixed_references=verify_fixed_references(),
        code_references=verify_code_references(),
        latency_inventory=capture_single_hop_latency_inventory(),
    )
    validate_contract(value, expected=expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_bytes_no_clobber(path, pretty_json_bytes(value))
