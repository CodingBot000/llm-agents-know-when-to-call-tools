"""Performance-aware preregistration for the bounded CountingEnv threshold sweep."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = "configs/thresholds/qwen3_1_7b_counting_threshold_sweep.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase5-qwen3-counting-threshold-sweep-contract-v1"
THRESHOLDS = tuple(f"{index / 10:.1f}" for index in range(11))
EXPECTED_INPUTS = {
    "probe_v2_contract": {
        "relative_path": "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json",
        "file_sha256": "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20",
    },
    "probe_v2_environment": {
        "relative_path": "environments/probe_v2/pyproject.toml",
        "file_sha256": "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c",
    },
    "probe_v2_lock": {
        "relative_path": "environments/probe_v2/uv.lock",
        "file_sha256": "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa",
    },
    "probe_v2_python": {
        "relative_path": "environments/probe_v2/.python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
    },
    "probe_v2_evidence": {
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "semantic_sha256": "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504",
    },
    "probe_v2_report": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json",
        "file_sha256": "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
        "semantic_sha256": "84c5f85179cb3ce23802b9eed43934d3c1594e6a60aa47a2f9d33467451c6771",
    },
    "probe_v2_checkpoint": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors",
        "file_sha256": "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
    },
    "validation_features": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.safetensors",
        "file_sha256": "e8ee4719d460d4b8f6c62dc71dbc3cb5eff76f04998892148ef24b33c2d19407",
    },
    "validation_labels": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json",
        "file_sha256": "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1",
        "semantic_sha256": "d7d56fb1f1dc7e3a1a68d134d4c7076cf3183059e036d0fbc2a40ac79d406dda",
    },
    "counting_pilot_report": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/counting_routing_pilot_v1/result.v1.json",
        "file_sha256": "5bfd35d536ee06f9fc2503561e65985885765529810c3729121825467ef02125",
        "semantic_sha256": "0e7cd945dac1a8335d6ff96dbbde93ba655ca6e195f244e79674f27bd4549c50",
    },
    "counting_pilot_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_counting_routing_pilot.v1.json",
        "file_sha256": "c5173bda6b7548a7e40dffffff74ccc4d7b30b605a5843f90975d5f45eb4f072",
        "semantic_sha256": "424e47104d7c44fb20f89ab020dcfbc7d0ab32f08c748c4e7a52073dba828cdb",
    },
}
_RAW_KEYS = frozenset(
    {"answer", "answers", "instruction", "instructions", "output", "outputs",
     "prompt", "prompts", "raw_output", "record", "records", "task_id",
     "task_ids", "prediction", "predictions", "probability", "probabilities"}
)


class CountingThresholdSweepContractError(RuntimeError):
    """The fixed threshold-sweep preregistration differs."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    body = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_file(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingThresholdSweepContractError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingThresholdSweepContractError(f"{label} contains a symlink")
    if not path.is_file():
        raise CountingThresholdSweepContractError(f"{label} is not a regular file")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingThresholdSweepContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingThresholdSweepContractError(f"{label} must be an object")
    return value


def _capture_inputs(root: Path) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    for name, expected in EXPECTED_INPUTS.items():
        path = root / expected["relative_path"]
        _assert_file(path, root, name)
        digest = sha256_file(path)
        if digest != expected["file_sha256"]:
            raise CountingThresholdSweepContractError(f"{name} file hash differs")
        entry = {
            "file_sha256": digest,
            "relative_path": expected["relative_path"],
            "size_bytes": path.stat().st_size,
        }
        semantic = expected.get("semantic_sha256")
        if semantic is not None:
            value = _load_json(path, name)
            if value.get("semantic_sha256") != semantic or semantic_sha256(value) != semantic:
                raise CountingThresholdSweepContractError(f"{name} semantic hash differs")
            entry["semantic_sha256"] = semantic
        captured[name] = entry
    return captured


def _walk_raw(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_KEYS:
                raise CountingThresholdSweepContractError(f"raw key at {path}.{key}")
            _walk_raw(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise CountingThresholdSweepContractError(f"large array at {path}")
        for index, item in enumerate(value):
            _walk_raw(item, f"{path}[{index}]")


def build_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": "phase5-counting-threshold-sweep-v1",
        "authoring_boundary": {
            "additional_model_generation_performed": False,
            "official_test_rows_accessed": False,
            "saved_parameter_prediction_replay_performed": False,
            "threshold_metrics_computed": False,
            "tool_execution_performed": False,
        },
        "fixed_inputs": _capture_inputs(root),
        "implementation_plan": {
            "planned_execution_files": [
                "scripts/run_counting_threshold_sweep.py",
                "src/agent_tool_reliability/evaluation/counting_threshold_sweep.py",
            ],
            "runner_must_be_committed_after_this_contract": True,
            "synthetic_tests_before_production": True,
        },
        "metric_policy": {
            "all_thresholds_reported_without_winner_selection": True,
            "assigned_denominator": 55,
            "decision_metrics": [
                "accuracy", "balanced_accuracy", "precision", "recall",
                "specificity", "false_positive_count", "false_negative_count",
                "confusion_tn_fp_fn_tp",
            ],
            "difficulty_subgroups": ["easy", "medium", "hard"],
            "routing_metrics": [
                "assigned_task_success_rate", "success_count", "failure_count",
                "tool_call_count", "direct_count",
            ],
            "undefined_metric_policy": "json-null-with-fixed-reason-never-zero-or-nan",
        },
        "output_policy": {
            "local_report": "experiments/local/phase5/qwen3_1_7b/counting_threshold_sweep_v1/result.v1.json",
            "raw_free_tracked_result": "experiments/threshold/counting_env_threshold_sweep.v1.json",
            "subsequent_deterministic_plot_inputs": [
                "threshold", "assigned_task_success_rate", "tool_call_count",
                "false_negative_count", "selected_action_input_tokens",
                "selected_action_generated_tokens", "selected_action_generation_seconds_sum",
            ],
            "tracked_forbidden": "row-ids-labels-probabilities-decisions-action-hashes-raw-text",
        },
        "persistence_policy": {
            "candidate_marker_before_checkpoint_or_feature_numeric_read": True,
            "crash_or_warning_after_marker_blocks_same-version_retry": True,
            "exclusive_no_clobber_publish": True,
            "final_without_tracked_result_allows_zero-prediction-replay-recovery": True,
            "strict_replay_uses_saved_parameters_without_fit": True,
        },
        "population": {
            "binary_valid_count": 55,
            "environment": "CountingEnv",
            "excluded_unresolved_count": 5,
            "label_one_count": 15,
            "label_zero_count": 40,
            "split": "model-selection-validation",
        },
        "prior_observations": {
            "design_informed_by_prior_observations": True,
            "known_at_authoring": [
                "selected candidate index 4 and C=0.0001",
                "threshold 0.5 CountingEnv assigned success is 48/55",
                "shared CountingEnv action is correct for 55/55 rows",
                "native/prompt/probe decision and success aggregates are already observed",
            ],
            "not_yet_observed": (
                "saved-probability threshold metrics and token-time proxies for the full fixed grid"
            ),
            "performance_blind_claim": False,
            "result_matching_or_grid_adjustment_after_execution_forbidden": True,
        },
        "probe_replay": {
            "checkpoint_tensors": "saved-v2-scaler-and-six-candidates-metadata-empty-safetensors",
            "decision_rule": "TOOL iff class-1 probability >= threshold; equality routes TOOL",
            "fit_partial_fit_refit_or_reselection": False,
            "positive_class": 1,
            "class_one_score_transform": "stable-sigmoid-of-selected-candidate-4-logit",
            "selected_c": "0.0001",
            "selected_candidate_index": 4,
            "threshold_0_5_must_reproduce_frozen_probe_decisions": True,
            "validation_scaler": "saved-train-only-standard-scaler",
        },
        "proxy_cost_policy": {
            "dollar_cost_estimate": None,
            "direct_incremental_action_cost": "zero-by-counterfactual-definition",
            "latency_interpretation": "sum-of-observed-shared-action-generation-seconds-not-policy-wall-clock",
            "tool_rows_sum_observed_fields": [
                "input_token_count", "generated_token_count", "generation_seconds"
            ],
        },
        "routing_outcome_policy": {
            "DIRECT": "success-iff-behavioral-label-is-0",
            "TOOL": "success-iff-frozen-shared-action-tool_correct-is-true",
            "additional_generation_or_tool_execution": False,
            "no_second_llm_call": True,
        },
        "scope": SCOPE,
        "status": "preregistered-before-threshold-replay",
        "threshold_grid": list(THRESHOLDS),
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _walk_raw(value)
    return value


def validate_contract(value: Mapping[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    expected = build_contract(root)
    if type(value) is not dict or value != expected:
        raise CountingThresholdSweepContractError("threshold contract differs")
    if list(value.get("threshold_grid", ())) != list(THRESHOLDS):
        raise CountingThresholdSweepContractError("threshold grid differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise CountingThresholdSweepContractError("threshold contract semantic hash differs")
    return dict(value)


def _assert_contract_path(path: Path, root: Path) -> None:
    if path.absolute() != (root / CONTRACT_RELATIVE_PATH).absolute():
        raise CountingThresholdSweepContractError("contract path is not fixed")


def write_contract_atomic(
    value: Mapping[str, Any], path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> None:
    _assert_contract_path(path, root)
    payload = pretty_json_bytes(validate_contract(value, root))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise CountingThresholdSweepContractError("refusing to overwrite contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise CountingThresholdSweepContractError("orphan contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingThresholdSweepContractError("contract publish lost no-clobber race") from error
    finally:
        if candidate.exists():
            candidate.unlink()


def author() -> dict[str, Any]:
    value = build_contract()
    write_contract_atomic(value)
    return value


def verify() -> dict[str, Any]:
    _assert_contract_path(CONTRACT_PATH, PROJECT_ROOT)
    _assert_file(CONTRACT_PATH, PROJECT_ROOT, "threshold contract")
    return validate_contract(_load_json(CONTRACT_PATH, "threshold contract"))
