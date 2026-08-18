"""Environment-only correction for the integration-smoke contract v1."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from .agent_trace_contract import PROJECT_ROOT, canonical_json_bytes, pretty_json_bytes
from . import agent_trace_integration_smoke_contract as v1


CONTRACT_RELATIVE_PATH = "configs/observability/agent_trace_integration_smoke.v2.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase13-agent-trace-integration-smoke-contract-v2"
ARTIFACT_NAMESPACE = "phase13-agent-trace-integration-smoke-v2"
V1_COMMIT = "a344af0b60840f17103a463df08127a24ae9c79c"
V1_TREE = "7af6cf08dbf65d6c793cab060657b1c621a17de6"
V1_FILE_SHA256 = "c5bf2235812e1ab88669a2cca1ae4e18dd0ccf479efd7b29a99f26dd97f4bee0"
V1_SEMANTIC_SHA256 = "8985fc9a95266ed13dfe2f51e2a5a4851a073f08115982d08d618572de33fc5b"
WORKFLOW_FILES = {
    "environments/workflow/.python-version": (
        "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
    ),
    "environments/workflow/pyproject.toml": (
        "940e6efb9a72613b422e0eee48b05d9f236d60e95d4ccc730e6094b87e93301a"
    ),
    "environments/workflow/uv.lock": (
        "028fcafc1b73972ba931dff0ab8eab51166fe3dc819ef645186eafe288eb1e35"
    ),
}
PLANNED_IMPLEMENTATION_FILES = v1.PLANNED_IMPLEMENTATION_FILES
CASE_ROLES = v1.CASE_ROLES
LOCAL_ROOT_RELATIVE_PATH = "experiments/local/phase13/agent_trace_integration_smoke_v2"
ATTEMPT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/attempt.v2.json"
RESULT_RELATIVE_PATH = f"{LOCAL_ROOT_RELATIVE_PATH}/result.v2.json"
TRACE_ROOT_RELATIVE_PATH = v1.TRACE_ROOT_RELATIVE_PATH
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase13_agent_trace_integration_smoke.v2.json"
)


class AgentTraceIntegrationSmokeContractV2Error(RuntimeError):
    """The fixed v2 correction contract or one of its anchors differs."""


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise AgentTraceIntegrationSmokeContractV2Error("v2 anchor is not regular")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_contract() -> dict[str, Any]:
    value = deepcopy(v1.build_contract())
    value.pop("semantic_sha256")
    value["artifact_namespace"] = ARTIFACT_NAMESPACE
    value["contract_version"] = 2
    value["scope"] = SCOPE
    value["status"] = "preregistered-v2-before-runner-after-workflow-environment-correction"
    value["predecessor"] = {
        "commit": V1_COMMIT,
        "file_sha256": V1_FILE_SHA256,
        "relative_path": v1.CONTRACT_RELATIVE_PATH,
        "semantic_sha256": V1_SEMANTIC_SHA256,
        "tree": V1_TREE,
    }
    value["correction"] = {
        "behavior_policy_changed": False,
        "failure": "root-runtime-missing-langgraph-before-workflow-import-or-operation",
        "production_marker_trace_or_result_created": False,
        "sole_change": "anchor-isolated-workflow-environment-and-test-command",
        "v1_runner_prototype_committed": False,
    }
    value["dependency_policy"] = {
        "environment_files": dict(WORKFLOW_FILES),
        "langgraph_version": "1.2.9",
        "python_version": "3.11.15",
        "root_environment_langgraph_required": False,
        "runtime_python": "environments/workflow/.venv/bin/python",
        "runtime_pythonpath": "src",
        "runtime_test_module": "tests/workflow/test_agent_trace_integration_smoke.py",
    }
    value["persistence"].update(
        {
            "attempt_relative_path": ATTEMPT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "result_relative_path": RESULT_RELATIVE_PATH,
        }
    )
    value["implementation_plan"].update(
        {
            "root_portable_suite_includes_contract_tests_only": True,
            "runtime_tests_execute_only_in_isolated_workflow_environment": True,
        }
    )
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_contract()
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise AgentTraceIntegrationSmokeContractV2Error("integration-smoke v2 contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise AgentTraceIntegrationSmokeContractV2Error("integration-smoke v2 semantic differs")
    return dict(value)


def verify_anchors() -> None:
    predecessor = v1.verify()
    if predecessor["semantic_sha256"] != V1_SEMANTIC_SHA256:
        raise AgentTraceIntegrationSmokeContractV2Error("v1 semantic differs")
    if _file_sha256(PROJECT_ROOT / v1.CONTRACT_RELATIVE_PATH) != V1_FILE_SHA256:
        raise AgentTraceIntegrationSmokeContractV2Error("v1 file differs")
    for relative, expected in WORKFLOW_FILES.items():
        if _file_sha256(PROJECT_ROOT / relative) != expected:
            raise AgentTraceIntegrationSmokeContractV2Error("workflow environment differs")


def _assert_path(path: Path) -> None:
    if path.absolute() != CONTRACT_PATH.absolute():
        raise AgentTraceIntegrationSmokeContractV2Error("integration-smoke v2 path is not fixed")


def _load() -> dict[str, Any]:
    _assert_path(CONTRACT_PATH)
    if CONTRACT_PATH.is_symlink() or not CONTRACT_PATH.is_file():
        raise AgentTraceIntegrationSmokeContractV2Error("integration-smoke v2 contract is missing")
    try:
        value = json.loads(
            CONTRACT_PATH.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        raise AgentTraceIntegrationSmokeContractV2Error("integration-smoke v2 JSON differs") from None
    return value


def write_contract(value: Mapping[str, Any], path: Path = CONTRACT_PATH) -> Path:
    _assert_path(path)
    payload = pretty_json_bytes(validate_contract(value))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return path
        raise AgentTraceIntegrationSmokeContractV2Error("refusing to overwrite v2 contract")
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
        raise AgentTraceIntegrationSmokeContractV2Error("v2 no-clobber publish lost race") from None
    finally:
        if candidate.exists():
            candidate.unlink()
    return path


def author() -> dict[str, Any]:
    verify_anchors()
    for relative in PLANNED_IMPLEMENTATION_FILES:
        if (PROJECT_ROOT / relative).exists() or (PROJECT_ROOT / relative).is_symlink():
            raise AgentTraceIntegrationSmokeContractV2Error(
                f"planned v2 implementation already exists: {relative}"
            )
    value = build_contract()
    write_contract(value)
    return value


def verify() -> dict[str, Any]:
    verify_anchors()
    value = _load()
    if CONTRACT_PATH.read_bytes() != pretty_json_bytes(build_contract()):
        raise AgentTraceIntegrationSmokeContractV2Error("integration-smoke v2 formatting differs")
    return validate_contract(value)
