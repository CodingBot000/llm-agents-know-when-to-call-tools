"""Result-informed, read-only verifier adapter for the completed workflow v1.

The v1 execution and artifacts are immutable.  Its generic read-only entry
created a fresh provenance object with ``tracked_worktree_clean_before_attempt
= false`` and then passed it to a validator for persisted attempts, which
correctly requires ``true``.  This adapter instead reconstructs the context
from the execution provenance already stored in the immutable report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from agent_tool_reliability.evaluation import counting_langgraph_workflow_artifacts as legacy


PROJECT_ROOT = legacy.PROJECT_ROOT
LEGACY_ARTIFACTS_RELATIVE_PATH = (
    "src/agent_tool_reliability/evaluation/counting_langgraph_workflow_artifacts.py"
)
LEGACY_ARTIFACTS_SHA256 = "a841e941ad10e2290d2809a72d1d678e4c58455e52d0a7b047acd389a41a201e"
EXPECTED_REPORT_FILE_SHA256 = "32e5f9abb5eb6c9ea188066007a2134b1851c98e30fafdb444997cd29522163f"
EXPECTED_REPORT_SEMANTIC_SHA256 = "b1c866e5d1f526900b4db5293135428d8b741479c0666db24d3c281142689b4d"
EXPECTED_EVIDENCE_FILE_SHA256 = "f45e3d771f9b4038ed8359e5cfe069be7f21c6a0b94478ee9503454ac963a4b1"
EXPECTED_EVIDENCE_SEMANTIC_SHA256 = "a43703098c1a3a761e7b45fc75ba74385a385713d2173087df1c3e6f182e3a9f"


class CountingLangGraphWorkflowResultVerifierV2Error(RuntimeError):
    """The preserved v1 result or its fixed verifier source differs."""


def build_context_from_report(
    report: Mapping[str, Any],
    rows: Sequence[Any],
    contract_reference: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
) -> legacy.WorkflowExecutionContext:
    if type(report) is not dict or type(report.get("execution")) is not dict:
        raise CountingLangGraphWorkflowResultVerifierV2Error("stored report execution is missing")
    dataset = legacy.build_dataset_anchor(rows)
    if legacy.canonical_json_bytes(report.get("dataset")) != legacy.canonical_json_bytes(dataset):
        raise CountingLangGraphWorkflowResultVerifierV2Error("stored report dataset differs")
    if legacy.canonical_json_bytes(report.get("contract")) != legacy.canonical_json_bytes(contract_reference):
        raise CountingLangGraphWorkflowResultVerifierV2Error("stored report contract differs")
    if legacy.canonical_json_bytes(report.get("runtime")) != legacy.canonical_json_bytes(runtime_identity):
        raise CountingLangGraphWorkflowResultVerifierV2Error("stored report runtime differs")
    execution = dict(report["execution"])
    authorization = legacy._ProductionAuthorization(
        dataset_fingerprint=dataset["fingerprint_sha256"],
        execution_files_sha256=execution["files_sha256"],
    )
    return legacy.WorkflowExecutionContext(
        rows=tuple(rows),
        contract_reference=dict(contract_reference),
        execution_provenance=execution,
        runtime_identity=dict(runtime_identity),
        dataset_anchor=dataset,
        _authorization=authorization,
    )


def load_preserved_context() -> tuple[legacy.WorkflowPaths, legacy.WorkflowExecutionContext]:
    legacy_source = PROJECT_ROOT / LEGACY_ARTIFACTS_RELATIVE_PATH
    if legacy.sha256_file(legacy_source) != LEGACY_ARTIFACTS_SHA256:
        raise CountingLangGraphWorkflowResultVerifierV2Error("legacy verifier source differs")
    paths = legacy.WorkflowPaths.production()
    if (
        legacy.sha256_file(paths.final_report) != EXPECTED_REPORT_FILE_SHA256
        or legacy.sha256_file(paths.evidence) != EXPECTED_EVIDENCE_FILE_SHA256
    ):
        raise CountingLangGraphWorkflowResultVerifierV2Error("preserved workflow result bytes differ")
    report = legacy._load_json(paths.final_report, PROJECT_ROOT, "preserved workflow report")
    evidence = legacy._load_json(paths.evidence, PROJECT_ROOT, "preserved workflow evidence")
    if (
        report.get("semantic_sha256") != EXPECTED_REPORT_SEMANTIC_SHA256
        or legacy.semantic_sha256(report) != EXPECTED_REPORT_SEMANTIC_SHA256
        or evidence.get("semantic_sha256") != EXPECTED_EVIDENCE_SEMANTIC_SHA256
        or legacy.semantic_sha256(evidence) != EXPECTED_EVIDENCE_SEMANTIC_SHA256
    ):
        raise CountingLangGraphWorkflowResultVerifierV2Error("preserved workflow semantic hash differs")
    context = build_context_from_report(
        report,
        legacy._load_production_rows(),
        legacy._contract_reference(),
        legacy._runtime_identity(),
    )
    legacy._validate_stored_execution(context.execution_provenance)
    return paths, context


def verify_preserved_result() -> legacy.WorkflowSummary:
    paths, context = load_preserved_context()
    decision = legacy.inspect_state(paths, context)
    if decision.action != "skip":
        raise CountingLangGraphWorkflowResultVerifierV2Error("preserved workflow state is incomplete")
    return legacy._summary("verify-v2", paths, context, graph=False, metric=False)


def strict_replay_preserved_result() -> legacy.WorkflowSummary:
    paths, context = load_preserved_context()
    return legacy.strict_replay(paths, context, production=True)
