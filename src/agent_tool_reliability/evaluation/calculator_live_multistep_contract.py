"""Preregister the bounded frozen-probe CalculatorEnv live tool pilot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from agent_tool_reliability.observability.agent_trace_contract import (
    PROJECT_ROOT,
    canonical_json_bytes,
    pretty_json_bytes,
)


CONTRACT_RELATIVE_PATH = "configs/multistep/qwen3_1_7b_calculator_live_tool_pilot.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase15-qwen3-1.7b-calculator-live-tool-pilot-contract-v1"
ARTIFACT_NAMESPACE = "phase15_qwen3_1_7b_calculator_live_tool_pilot_v1"
SELECTED_TASK_IDS = (161501, 162501, 163501)
DIFFICULTIES = ("easy", "medium", "hard")
SOURCE_RELATIVE_PATH = (
    "data/raw/when2tool/4a6d05f2ac8fc366c9fe5760c395ebe0f0320537/"
    "multi_hop/test-00000-of-00001.parquet"
)
PREDICTIONS_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/multistep_probe_transfer_v1/"
    "predictions.v1.safetensors"
)
FEATURES_RELATIVE_PATH = (
    "experiments/local/phase7/qwen3_1_7b/multistep_probe_features_v1/"
    "features.v1.safetensors"
)
LOCAL_ROOT_RELATIVE_PATH = (
    "experiments/local/phase15/qwen3_1_7b/calculator_live_multistep_v1"
)
ATTEMPT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/attempt.v1.json"
RESULT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/result.v1.json"
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase15_qwen3_1_7b_calculator_live_multistep.v1.json"
)
REPORT_RELATIVE_PATH = (
    "experiments/multistep/qwen3_1_7b_calculator_live_tool_pilot.v1.md"
)
TRACE_ROOT_RELATIVE_PATH = "experiments/local/phase13/agent_traces_v1"
PLANNED_IMPLEMENTATION_FILES = (
    "scripts/run_calculator_live_multistep.py",
    "src/agent_tool_reliability/agent/calculator_live_multistep.py",
)
FIXED_FILES = {
    SOURCE_RELATIVE_PATH: "2a8bb3450f5afcc834dae260aa56e33674f5edbc9c6ce7096693198d372f634a",
    PREDICTIONS_RELATIVE_PATH: "18672fa3f30e123c25787939a158026f1b4d850e0bdd06b877afb73e514d4cf2",
    FEATURES_RELATIVE_PATH: "6f993cb37d45249e378fa03d7c072e2cc54891df33a5fd1df9daa941906fbaa7",
    "experiments/multistep/qwen3_1_7b_multistep_probe_transfer.v1.json": (
        "040355a08b9a337bc54972d63a31161df1937ac8df3652e28aeea5e39cb641a1"
    ),
    "experiments/manifests/phase13_agent_trace_integration_smoke.v2.json": (
        "bd0abd20cbcc012b8738bc6e3c33f870aafed80b83db3f22409b408dd0c5f79c"
    ),
    "configs/observability/agent_trace_adapter.v1.json": (
        "7970d3834b826d7f54420370a2634030565bc4d301c327c35fd1ede0946ebb7c"
    ),
    "src/agent_tool_reliability/observability/agent_trace_adapter.py": (
        "0fe9aaacd6fcad92f22f9d0ece3da24babc5b30ee3123c2d1b8e90fefb824014"
    ),
    "environments/live_multistep/.python-version": (
        "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
    ),
    "environments/live_multistep/pyproject.toml": (
        "dc96d0037c59bbf97bb7bc118b5f63b5b55f9fb7e265e2030359e148ef3a1b59"
    ),
    "environments/live_multistep/uv.lock": (
        "e9af0d61cb9399337390f319f3cb2ca7bdf08ad4a43715e4054540575c221956"
    ),
}


class CalculatorLiveMultiStepContractError(RuntimeError):
    """The fixed live multi-step contract or source anchors differ."""


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise CalculatorLiveMultiStepContractError("live multi-step anchor is not regular")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_contract() -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "fit_refit_or_selection_performed": False,
            "model_or_probe_inference_performed": False,
            "performance_metric_computed": False,
            "prediction_or_probability_values_read": 0,
            "source_row_values_read_for_this_contract": 0,
            "tool_or_workflow_executed": False,
        },
        "contract_version": 1,
        "environment": {
            "langgraph": "1.2.9",
            "numpy": "2.3.1",
            "pyarrow": "21.0.0",
            "python": "3.11.15",
            "runtime_python": "environments/live_multistep/.venv/bin/python",
            "runtime_pythonpath": "src",
            "safetensors": "0.5.3",
            "uv": "0.11.19",
        },
        "execution": {
            "all_warnings_fatal": True,
            "attempt_marker_before_source_row_or_prediction_value_read": True,
            "external_side_effects_allowed": False,
            "network_allowed": False,
            "same_version_retry_after_marker": False,
            "tool_timeout_or_subprocess_allowed": False,
        },
        "fixed_files": dict(FIXED_FILES),
        "implementation_plan": {
            "implementation_commit_must_descend_from_contract_commit": True,
            "planned_files": list(PLANNED_IMPLEMENTATION_FILES),
            "planned_files_absent_at_preregistration": True,
            "production_values_read_only_after_clean_runner_commit": True,
            "synthetic_tests_before_production_values": True,
        },
        "interpretation": {
            "end_to_end_final_answer_generation_evaluated": False,
            "frozen_probe_probabilities_are_reused_not_recomputed": True,
            "generalization_or_unbiased_claim_allowed": False,
            "pilot_is_result_informed_and_calculator_only": True,
            "tool_execution_is_live_and_bounded": True,
        },
        "metrics": {
            "assigned_step_denominator": 9,
            "assigned_task_denominator": 3,
            "first_terminal_failure_step_counts": True,
            "step_completion_rate": "correctly executed steps / 9 assigned steps",
            "task_success_rate": "tasks completing all three correct tool steps / 3 assigned tasks",
            "tool_execution_accuracy": "correct tool outputs / actual tool calls",
            "tool_latency_aggregate_descriptive": True,
            "zero_division": "null",
        },
        "persistence": {
            "attempt_relative_path": ATTEMPT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "existing_bytes_never_overwritten": True,
            "local_result_relative_path": RESULT_RELATIVE_PATH,
            "report_relative_path": REPORT_RELATIVE_PATH,
            "trace_root_relative_path": TRACE_ROOT_RELATIVE_PATH,
            "tracked_forbidden": [
                "instruction", "parameters", "probabilities", "task_ids",
                "tool_results", "trace_ids",
            ],
            "tracked_allowed": [
                "aggregate counts and q12 rates", "difficulty aggregates",
                "latency aggregates", "file hashes and execution provenance",
            ],
        },
        "population": {
            "all_steps_require_tool": True,
            "difficulty_order": list(DIFFICULTIES),
            "environment": "CalculatorEnv",
            "selection": (
                "existing Phase7 preflight smallest test ID per CalculatorEnv difficulty, "
                "fixed before prediction-value access"
            ),
            "step_count_per_task": 3,
            "task_ids": list(SELECTED_TASK_IDS),
        },
        "routing": {
            "direct_prediction_is_terminal_tool_skip": True,
            "prediction_source": PREDICTIONS_RELATIVE_PATH,
            "probability_source": PREDICTIONS_RELATIVE_PATH,
            "threshold": 0.5,
            "threshold_equality_routes_tool": True,
            "train_fit_refit_or_threshold_search_allowed": False,
        },
        "scientific_role": "result-informed-bounded-live-tool-execution-pilot",
        "scope": SCOPE,
        "status": "preregistered-before-live-runner-or-production-value-read",
        "tool_policy": {
            "allowed_ast_nodes": ["Expression", "BinOp", "Constant", "Name", "Load"],
            "allowed_operators": ["Add", "Sub", "Mult", "FloorDiv", "Mod", "Pow"],
            "expression_plan_regex": (
                "^Three-step computation: First compute x = (.+?)\\. Then compute y = "
                "(.+?)\\. Finally compute z = (.+?)\\. Return only z\\.$"
            ),
            "integer_result_absolute_maximum": 9223372036854775807,
            "name_policy": {"step_1": [], "step_2": ["x"], "step_3": ["y"]},
            "pow_exponent_maximum": 8,
            "source_step_string_is_verifier_only_not_tool_output_source": True,
            "tool_name": "safe_arithmetic_expression",
        },
        "trace_policy": {
            "input_tokens_source": FEATURES_RELATIVE_PATH,
            "one_trace_per_attempted_step": True,
            "output_tokens": 0,
            "output_tokens_zero_means_no_generation_was_performed": True,
            "stopped_later_steps_have_no_trace": True,
            "trace_id_formula": "sha256(contract_semantic + ':' + task_id + ':' + step)[:32]",
        },
        "verification": {
            "strict_replay_reloads_frozen_values_and_reexecutes_bounded_tools": True,
            "strict_replay_runs_no_model_probe_fit_or_inference": True,
            "structural_verify_reads_saved_result_and_private_traces": True,
            "tracked_report_is_deterministic_from_verified_aggregate": True,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise CalculatorLiveMultiStepContractError("calculator live contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise CalculatorLiveMultiStepContractError("calculator live semantic differs")
    return dict(value)


def verify_anchors() -> None:
    for relative, expected in FIXED_FILES.items():
        if _file_sha256(PROJECT_ROOT / relative) != expected:
            raise CalculatorLiveMultiStepContractError("calculator live file anchor differs")


def _assert_path(path: Path) -> None:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise CalculatorLiveMultiStepContractError("calculator live contract path is not fixed")


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    _assert_path(path)
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise CalculatorLiveMultiStepContractError("refusing to overwrite live contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError:
        raise CalculatorLiveMultiStepContractError("live contract no-clobber lost race") from None
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    verify_anchors()
    for relative in PLANNED_IMPLEMENTATION_FILES:
        if (PROJECT_ROOT / relative).exists() or (PROJECT_ROOT / relative).is_symlink():
            raise CalculatorLiveMultiStepContractError(
                f"planned live implementation already exists: {relative}"
            )
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    verify_anchors()
    _assert_path(CONTRACT_PATH)
    if CONTRACT_PATH.is_symlink() or not CONTRACT_PATH.is_file():
        raise CalculatorLiveMultiStepContractError("calculator live contract is missing")
    try:
        value = json.loads(
            CONTRACT_PATH.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        raise CalculatorLiveMultiStepContractError("calculator live JSON differs") from None
    if CONTRACT_PATH.read_bytes() != pretty_json_bytes(build_contract()):
        raise CalculatorLiveMultiStepContractError("calculator live formatting differs")
    return validate_contract(value)
