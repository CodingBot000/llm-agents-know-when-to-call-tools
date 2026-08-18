"""Warning-only correction for the oracle final-answer diagnostic v1."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from agent_tool_reliability.observability.agent_trace_contract import (
    PROJECT_ROOT,
    canonical_json_bytes,
    pretty_json_bytes,
)
from . import oracle_final_answer_contract as v1


CONTRACT_RELATIVE_PATH = "configs/evaluation/qwen3_1_7b_oracle_final_answer_diagnostic.v2.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase16-qwen3-1.7b-oracle-final-answer-diagnostic-contract-v2"
V1_COMMIT = "02475d8df6c7eef7d4e97b53904e4acc33de3813"
V1_SEMANTIC = "05995013933714bdf5d6c0958d515c3f90c99c376dd91674c856eeeb5a106eb7"
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase16_qwen3_1_7b_oracle_final_answer_attempt1_failure.v1.json"
)
FAILURE_EVIDENCE_SHA256 = "0ee3cd15b70c4d2156dd92e64519496005e06cbe440fdd1cfd42f9090ca260e3"
SELECTED_TASK_IDS = v1.SELECTED_TASK_IDS
SOURCE_RELATIVE_PATH = v1.SOURCE_RELATIVE_PATH
LOCAL_ROOT_RELATIVE_PATH = (
    "experiments/local/phase16/qwen3_1_7b/oracle_final_answer_diagnostic_v2"
)
ATTEMPT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/attempt.v2.json"
RESULT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/result.v2.json"
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase16_qwen3_1_7b_oracle_final_answer_diagnostic.v2.json"
)
REPORT_RELATIVE_PATH = (
    "experiments/multistep/qwen3_1_7b_oracle_final_answer_diagnostic.v2.md"
)
TRACE_ROOT_RELATIVE_PATH = v1.TRACE_ROOT_RELATIVE_PATH
PLANNED_IMPLEMENTATION_FILES = (
    "scripts/run_oracle_final_answer_diagnostic_v2.py",
    "src/agent_tool_reliability/agent/oracle_final_answer_diagnostic_v2.py",
)


class OracleFinalAnswerContractV2Error(RuntimeError):
    """The warning-only v2 contract differs."""


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def build_contract() -> dict[str, Any]:
    value = deepcopy(v1.build_contract())
    value.pop("semantic_sha256")
    value["artifact_namespace"] = "phase16_qwen3_1_7b_oracle_final_answer_diagnostic_v2"
    value["contract_version"] = 2
    value["scope"] = SCOPE
    value["status"] = "preregistered-v2-after-tokenizers-warning-failure"
    value["predecessor"] = {
        "commit": V1_COMMIT,
        "semantic_sha256": V1_SEMANTIC,
    }
    value["failure_evidence"] = {
        "file_sha256": FAILURE_EVIDENCE_SHA256,
        "relative_path": FAILURE_EVIDENCE_RELATIVE_PATH,
    }
    value["correction"] = {
        "behavior_policy_changed": False,
        "generation_prompt_parser_metric_changed": False,
        "sole_change": "set-TOKENIZERS_PARALLELISM-false-before-tokenizer-use",
        "stderr_warning_count_required": 0,
    }
    value["execution"]["tokenizers_parallelism_environment"] = "false"
    value["implementation_plan"]["planned_files"] = list(PLANNED_IMPLEMENTATION_FILES)
    value["persistence"].update(
        {
            "attempt_relative_path": ATTEMPT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "local_result_relative_path": RESULT_RELATIVE_PATH,
            "report_relative_path": REPORT_RELATIVE_PATH,
        }
    )
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OracleFinalAnswerContractV2Error("oracle final-answer v2 contract differs")
    return dict(value)


def verify_anchors() -> None:
    if v1.verify()["semantic_sha256"] != V1_SEMANTIC:
        raise OracleFinalAnswerContractV2Error("v1 contract differs")
    path = PROJECT_ROOT / FAILURE_EVIDENCE_RELATIVE_PATH
    if hashlib.sha256(path.read_bytes()).hexdigest() != FAILURE_EVIDENCE_SHA256:
        raise OracleFinalAnswerContractV2Error("failure evidence differs")


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise OracleFinalAnswerContractV2Error("oracle final-answer v2 path is not fixed")
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise OracleFinalAnswerContractV2Error("refusing to overwrite v2 contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    verify_anchors()
    for relative in PLANNED_IMPLEMENTATION_FILES:
        if (PROJECT_ROOT / relative).exists():
            raise OracleFinalAnswerContractV2Error("planned v2 runner already exists")
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    verify_anchors()
    if not CONTRACT_PATH.is_file() or CONTRACT_PATH.is_symlink():
        raise OracleFinalAnswerContractV2Error("v2 contract is missing")
    value = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if CONTRACT_PATH.read_bytes() != pretty_json_bytes(build_contract()):
        raise OracleFinalAnswerContractV2Error("v2 formatting differs")
    return validate_contract(value)
