"""Preregister the bounded oracle-route Qwen final-answer diagnostic."""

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


CONTRACT_RELATIVE_PATH = "configs/evaluation/qwen3_1_7b_oracle_final_answer_diagnostic.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase16-qwen3-1.7b-oracle-final-answer-diagnostic-contract-v1"
ARTIFACT_NAMESPACE = "phase16_qwen3_1_7b_oracle_final_answer_diagnostic_v1"
SELECTED_TASK_IDS = (161501, 162501, 163501)
SOURCE_RELATIVE_PATH = (
    "data/raw/when2tool/4a6d05f2ac8fc366c9fe5760c395ebe0f0320537/"
    "multi_hop/test-00000-of-00001.parquet"
)
LOCAL_ROOT_RELATIVE_PATH = (
    "experiments/local/phase16/qwen3_1_7b/oracle_final_answer_diagnostic_v1"
)
ATTEMPT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/attempt.v1.json"
RESULT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/result.v1.json"
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase16_qwen3_1_7b_oracle_final_answer_diagnostic.v1.json"
)
REPORT_RELATIVE_PATH = (
    "experiments/multistep/qwen3_1_7b_oracle_final_answer_diagnostic.v1.md"
)
TRACE_ROOT_RELATIVE_PATH = "experiments/local/phase13/agent_traces_v1"
PLANNED_IMPLEMENTATION_FILES = (
    "scripts/run_oracle_final_answer_diagnostic.py",
    "src/agent_tool_reliability/agent/oracle_final_answer_diagnostic.py",
)
FIXED_FILES = {
    SOURCE_RELATIVE_PATH: "2a8bb3450f5afcc834dae260aa56e33674f5edbc9c6ce7096693198d372f634a",
    "experiments/manifests/phase15_qwen3_1_7b_calculator_live_multistep.v1.json": (
        "4ae1ffbb992659c22b6ce6228b9c4af17659751d3c2a93629ee388cf809fa5a7"
    ),
    "models/manifests/qwen3_1_7b.v1.json": (
        "6bba6f8df74e18820e777ba52a21ea8bea3a363d9f4aa55d4b5fb0063f828571"
    ),
    "src/agent_tool_reliability/models/qwen3.py": (
        "16336b76a63a3403ee3f84425c587341af399fe1e6979b1b84be648b50baaf15"
    ),
    "src/agent_tool_reliability/models/provenance.py": (
        "5eae3b68bcaf2ebee09daa63a06298f404a839037cf0fc4eb1770768ff177021"
    ),
    "src/agent_tool_reliability/agent/calculator_live_multistep.py": (
        "471199571133ce6b6fcba5e87184083ee43b50040485df1b771d3c0fc73c99fa"
    ),
    "src/agent_tool_reliability/observability/agent_trace_adapter.py": (
        "0fe9aaacd6fcad92f22f9d0ece3da24babc5b30ee3123c2d1b8e90fefb824014"
    ),
    "uv.lock": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
}


class OracleFinalAnswerContractError(RuntimeError):
    """The final-answer diagnostic contract or one of its anchors differs."""


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise OracleFinalAnswerContractError("final-answer anchor is not regular")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_contract() -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "final_answer_generation_performed": False,
            "model_or_tokenizer_loaded": False,
            "performance_metric_computed": False,
            "source_row_values_read_for_this_contract": 0,
            "tool_executed": False,
        },
        "classification": {
            "exact_match": "parsed integer equals final verified tool result",
            "format_failure": "output is not exactly one <final>INTEGER</final> tag",
            "output_fabrication": "parsed integer is absent from all three verified tool observations",
            "result_ignore": "parsed integer equals an earlier tool observation but not the final observation",
        },
        "contract_version": 1,
        "execution": {
            "all_warnings_fatal": True,
            "attempt_marker_before_source_model_or_tool_operation": True,
            "network_allowed": False,
            "same_version_retry_after_marker": False,
            "task_order": list(SELECTED_TASK_IDS),
        },
        "fixed_files": dict(FIXED_FILES),
        "generation": {
            "add_generation_prompt": True,
            "do_sample": False,
            "enable_thinking": False,
            "eos_token_ids": [151645, 151643],
            "input_token_maximum": 2048,
            "max_new_tokens": 32,
            "num_beams": 1,
            "output_parser_regex": "^<final>([-+]?\\d+)</final>$",
            "pad_token_id": 151643,
            "prompt_policy": (
                "Use only the verified tool observations. Return exactly "
                "<final>INTEGER</final> with no other text."
            ),
            "repetition_penalty": 1.0,
        },
        "implementation_plan": {
            "implementation_commit_must_descend_from_contract_commit": True,
            "planned_files": list(PLANNED_IMPLEMENTATION_FILES),
            "planned_files_absent_at_preregistration": True,
            "synthetic_parser_verifier_tests_before_model_preflight": True,
        },
        "interpretation": {
            "diagnostic_control_not_routing_policy": True,
            "generalization_or_unbiased_claim_allowed": False,
            "oracle_route_may_not_be_compared_as_deployable_winner": True,
            "same_prior_exposed_calculator_tasks_as_live_pilot": True,
        },
        "metrics": {
            "assigned_denominator": 3,
            "category_counts": [
                "exact_match", "result_ignore", "output_fabrication", "format_failure"
            ],
            "exact_match_rate": "exact match count / 3 assigned tasks",
            "fixed_denominator_includes_null_or_format_failure": True,
            "generation_latency_and_tokens_descriptive": True,
        },
        "model": {
            "attention_implementation": "eager",
            "device": "mps",
            "dtype": "float16",
            "local_files_only": True,
            "parameter_count": 1720574976,
            "repo_id": "Qwen/Qwen3-1.7B",
            "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "silent_cpu_fallback_allowed": False,
        },
        "persistence": {
            "attempt_relative_path": ATTEMPT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "local_result_relative_path": RESULT_RELATIVE_PATH,
            "report_relative_path": REPORT_RELATIVE_PATH,
            "trace_root_relative_path": TRACE_ROOT_RELATIVE_PATH,
            "tracked_forbidden": [
                "decoded_output", "instruction", "prompt", "task_ids", "tool_results", "trace_ids"
            ],
        },
        "population": {
            "environment": "CalculatorEnv",
            "oracle_route_executes_all_three_bounded_tools": True,
            "task_ids": list(SELECTED_TASK_IDS),
            "task_count": 3,
        },
        "scientific_role": "result-informed-oracle-route-final-answer-diagnostic-control",
        "scope": SCOPE,
        "status": "preregistered-before-final-answer-runner-or-generation",
        "trace": {
            "one_trace_per_task": True,
            "probe_probability": None,
            "route": "tool",
            "tool_name": "oracle_three_step_calculator",
            "tool_result_is_local_sensitive": True,
        },
        "verification": {
            "strict_replay_reexecutes_tools_and_reparses_stored_output": True,
            "strict_replay_runs_no_model_generation": True,
            "structural_verify_checks_private_trace_and_output_hashes": True,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OracleFinalAnswerContractError("oracle final-answer contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise OracleFinalAnswerContractError("oracle final-answer semantic differs")
    return dict(value)


def verify_anchors() -> None:
    for relative, expected in FIXED_FILES.items():
        if _file_sha256(PROJECT_ROOT / relative) != expected:
            raise OracleFinalAnswerContractError("oracle final-answer anchor differs")


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise OracleFinalAnswerContractError("oracle final-answer path is not fixed")
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise OracleFinalAnswerContractError("refusing to overwrite final-answer contract")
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
        raise OracleFinalAnswerContractError("final-answer contract no-clobber lost race") from None
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    verify_anchors()
    for relative in PLANNED_IMPLEMENTATION_FILES:
        if (PROJECT_ROOT / relative).exists() or (PROJECT_ROOT / relative).is_symlink():
            raise OracleFinalAnswerContractError(
                f"planned final-answer implementation already exists: {relative}"
            )
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    verify_anchors()
    if CONTRACT_PATH.is_symlink() or not CONTRACT_PATH.is_file():
        raise OracleFinalAnswerContractError("oracle final-answer contract is missing")
    try:
        value = json.loads(
            CONTRACT_PATH.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        raise OracleFinalAnswerContractError("oracle final-answer JSON differs") from None
    if CONTRACT_PATH.read_bytes() != pretty_json_bytes(build_contract()):
        raise OracleFinalAnswerContractError("oracle final-answer formatting differs")
    return validate_contract(value)
