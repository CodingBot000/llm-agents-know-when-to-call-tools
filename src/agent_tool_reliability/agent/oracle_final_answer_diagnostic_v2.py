"""Warning-corrected V2 transaction for the oracle final-answer diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import subprocess
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import oracle_final_answer_contract_v2 as contract
from agent_tool_reliability.observability.agent_trace import AgentTraceError, LOCAL_TRACE_ROOT, verify_stored_trace, trace_file_sha256
from . import oracle_final_answer_diagnostic as v1


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "b2143d0cdb48bfaaf4b91e76085a99d5546fe587"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_oracle_final_answer_diagnostic_v2.py",
    "src/agent_tool_reliability/agent/oracle_final_answer_diagnostic_v2.py",
)
ATTEMPT_SCOPE = "phase16-oracle-final-answer-attempt-v2"
RESULT_SCOPE = "phase16-oracle-final-answer-result-v2"
EVIDENCE_SCOPE = "phase16-oracle-final-answer-evidence-v2"


class OracleFinalAnswerV2Error(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    commit: str
    tree: str
    files: Mapping[str, str]

    def value(self) -> dict[str, Any]:
        return {"commit": self.commit, "tree": self.tree, "files": dict(self.files), "preregistration_commit": PREREGISTRATION_COMMIT}


@dataclass(frozen=True, slots=True)
class DiagnosticPaths:
    project_root: Path
    attempt: Path
    result: Path
    evidence: Path
    report: Path
    trace_root: Path
    production: bool

    @classmethod
    def production_paths(cls) -> "DiagnosticPaths":
        return cls(
            PROJECT_ROOT,
            PROJECT_ROOT / contract.ATTEMPT_RELATIVE_PATH,
            PROJECT_ROOT / contract.RESULT_RELATIVE_PATH,
            PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATH,
            PROJECT_ROOT / contract.REPORT_RELATIVE_PATH,
            LOCAL_TRACE_ROOT,
            True,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "DiagnosticPaths":
        root = root.resolve()
        return cls(root, root/"local/attempt.v2.json", root/"local/result.v2.json", root/"tracked/evidence.v2.json", root/"tracked/report.v2.md", root/"traces", False)


def capture_execution_context() -> ExecutionContext:
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=PROJECT_ROOT, capture_output=True)
    if status.returncode or status.stdout:
        raise OracleFinalAnswerV2Error("V2 execution requires clean Git tree")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=PROJECT_ROOT, text=True).strip()
    return ExecutionContext(commit, tree, {p: v1.sha256_file(PROJECT_ROOT/p) for p in EXECUTION_RELATIVE_PATHS})


def verify_execution(value: Mapping[str, Any], production: bool) -> None:
    if value.get("preregistration_commit") != PREREGISTRATION_COMMIT or set(value.get("files", {})) != set(EXECUTION_RELATIVE_PATHS):
        raise OracleFinalAnswerV2Error("V2 execution context differs")
    if not production:
        return
    commit = value["commit"]
    tree = subprocess.check_output(["git", "rev-parse", f"{commit}^{{tree}}"], cwd=PROJECT_ROOT, text=True).strip()
    if tree != value["tree"]:
        raise OracleFinalAnswerV2Error("V2 execution tree differs")
    for path in EXECUTION_RELATIVE_PATHS:
        blob = subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{path}"], cwd=PROJECT_ROOT)
        if v1.sha256_bytes(blob) != value["files"][path]:
            raise OracleFinalAnswerV2Error("V2 execution blob differs")


def production_generate_v2(tasks, observations):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return v1.production_generate(tasks, observations)


def inspect_state(paths: DiagnosticPaths) -> str:
    flags = tuple(p.exists() or p.is_symlink() for p in (paths.attempt, paths.result, paths.report, paths.evidence))
    return "start" if flags == (False, False, False, False) else "complete" if flags == (True, True, True, True) else "terminal-incomplete"


def verify_input() -> dict[str, Any]:
    value = contract.verify()
    return {"contract_semantic_sha256": value["semantic_sha256"], "production_state": inspect_state(DiagnosticPaths.production_paths()), "runtime_operation_performed": False, "task_count": 3}


def result_value(records, context: ExecutionContext) -> dict[str, Any]:
    return v1.with_semantic({"aggregate": v1._aggregate(records), "contract_semantic_sha256": contract.verify()["semantic_sha256"], "execution": context.value(), "records": [dict(x) for x in records], "scope": RESULT_SCOPE, "status": "complete"})


def evidence_value(result, result_sha, report_sha):
    return v1.with_semantic({
        "aggregate": dict(result["aggregate"]),
        "boundaries": {"generalization_or_unbiased_claim": False, "oracle_is_deployable_policy": False, "raw_or_per_row_values_tracked": False, "strict_replay_regenerates_model_output": False, "tokenizers_parallelism": "false", "stderr_warning_count": 0},
        "contract_semantic_sha256": result["contract_semantic_sha256"],
        "execution": dict(result["execution"]),
        "local_result_sha256": result_sha,
        "report_sha256": report_sha,
        "scope": EVIDENCE_SCOPE,
        "status": "verified",
    })


def run_once(paths: DiagnosticPaths, *, context: ExecutionContext, task_loader=v1.load_production_tasks, generator=production_generate_v2):
    contract_value = contract.verify()
    if inspect_state(paths) != "start":
        raise OracleFinalAnswerV2Error("V2 cannot be retried")
    marker = {"scope": ATTEMPT_SCOPE, "contract_semantic_sha256": contract_value["semantic_sha256"], "execution": context.value(), "same_version_retry_allowed": False, "tokenizers_parallelism": "false"}
    v1._write_exclusive(paths.attempt, v1.pretty_json_bytes(marker), 0o600, private_parent=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tasks = tuple(task_loader())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = v1.execute_diagnostic(paths, tasks, generator, contract_value["semantic_sha256"])
    if caught:
        raise OracleFinalAnswerV2Error("V2 Python warning observed")
    result = result_value(records, context)
    result_payload = v1.pretty_json_bytes(result)
    v1._write_exclusive(paths.result, result_payload, 0o600, private_parent=True)
    report = v1.render_report(result)
    v1._write_exclusive(paths.report, report, 0o644, private_parent=False)
    evidence = evidence_value(result, v1.sha256_bytes(result_payload), v1.sha256_bytes(report))
    v1._write_exclusive(paths.evidence, v1.pretty_json_bytes(evidence), 0o644, private_parent=False)
    verify_result(paths, strict_replay=False)
    return result


def verify_result(paths: DiagnosticPaths, *, strict_replay: bool, task_loader=v1.load_production_tasks):
    contract_value = contract.verify()
    if inspect_state(paths) != "complete":
        raise OracleFinalAnswerV2Error("V2 durable state incomplete")
    result, evidence = v1._load_strict(paths.result), v1._load_strict(paths.evidence)
    marker = json.loads(paths.attempt.read_text())
    if marker.get("scope") != ATTEMPT_SCOPE or marker.get("execution") != result.get("execution") or result.get("contract_semantic_sha256") != contract_value["semantic_sha256"]:
        raise OracleFinalAnswerV2Error("V2 binding differs")
    verify_execution(result["execution"], paths.production)
    try:
        v1._verify_traces(paths, result)
    except (AgentTraceError, v1.OracleFinalAnswerError):
        raise OracleFinalAnswerV2Error("V2 trace differs") from None
    if result["aggregate"] != v1._aggregate(result["records"]):
        raise OracleFinalAnswerV2Error("V2 aggregate differs")
    report = v1.render_report(result)
    if paths.report.read_bytes() != report:
        raise OracleFinalAnswerV2Error("V2 report differs")
    expected = evidence_value(result, v1.sha256_file(paths.result), v1.sha256_bytes(report))
    if v1.canonical_json_bytes(evidence) != v1.canonical_json_bytes(expected):
        raise OracleFinalAnswerV2Error("V2 evidence differs")
    if strict_replay:
        v1._strict_replay(tuple(task_loader()), result)
    return result
