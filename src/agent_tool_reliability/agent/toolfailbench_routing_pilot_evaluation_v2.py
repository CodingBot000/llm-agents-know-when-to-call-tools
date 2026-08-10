"""Evaluate the recovered ToolFailBench materialization under frozen v1 policy."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    toolfailbench_routing_pilot_evaluation_v2_contract as contract_v2,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_FILE_SHA256 = (
    "524e65cfeac1304d8335183992dbb06c10a2b9ab1e285053509e1b6e98ef9059"
)
CONTRACT_SEMANTIC_SHA256 = (
    "1ec25c22b1e99899622e8317dc1466c1792b19d93bd9d183b4b577bab38deca1"
)
PREREGISTRATION_COMMIT = "f06432dd9979fb2f91dc83b3186761e45fe0b833"
PREREGISTRATION_TREE = "90578e2f0f158a38d3754e6b7cb0a34290e17c95"
RUNNER_RELATIVE_PATHS = contract_v2.PLANNED_RUNNER_RELATIVE_PATHS
MARKER_NAME = "attempt.v2.json"
REPORT_NAME = "evaluation.v2.json"
MARKER_STATUS = "toolfailbench-routing-pilot-evaluation-v2-boundary-armed"
EVALUATION_SCOPE = contract_v2.SCOPE
EVIDENCE_SCOPE = f"{contract_v2.SCOPE}-evidence"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ToolFailBenchEvaluationV2Error(RuntimeError):
    """The recovered evaluation context or transaction is inconsistent."""


@dataclass(frozen=True, slots=True)
class AdapterContext:
    execution: Mapping[str, Any]


def _original():
    from agent_tool_reliability.agent import toolfailbench_routing_pilot

    return toolfailbench_routing_pilot


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        _canonical_json_bytes(
            {key: child for key, child in value.items() if key != "semantic_sha256"}
        )
    )


def _run_git(*arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise ToolFailBenchEvaluationV2Error(f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _runner_files() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise ToolFailBenchEvaluationV2Error(f"runner file differs: {relative}")
        payload = path.read_bytes()
        result[relative] = {
            "file_sha256": _sha256_bytes(payload),
            "size_bytes": len(payload),
        }
    return result


def _capture_execution(*, require_clean: bool) -> dict[str, Any]:
    commit = _run_git("rev-parse", "HEAD")
    tree = _run_git("rev-parse", "HEAD^{tree}")
    if not _is_ancestor(PREREGISTRATION_COMMIT, commit):
        raise ToolFailBenchEvaluationV2Error("execution is not a prereg descendant")
    if _run_git("show", "-s", "--format=%T", PREREGISTRATION_COMMIT) != PREREGISTRATION_TREE:
        raise ToolFailBenchEvaluationV2Error("preregistration tree differs")
    if require_clean and _run_git("status", "--porcelain", "--untracked-files=all"):
        raise ToolFailBenchEvaluationV2Error("worktree is not clean")
    files = _runner_files()
    for relative in files:
        if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise ToolFailBenchEvaluationV2Error(f"runner is not tracked: {relative}")
        committed = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT,
            capture_output=True, check=False,
        )
        if committed.returncode != 0 or committed.stdout != (PROJECT_ROOT / relative).read_bytes():
            raise ToolFailBenchEvaluationV2Error(f"runner bytes differ from HEAD: {relative}")
    return {
        "execution_commit": commit,
        "execution_tree": tree,
        "files": files,
        "files_sha256": _sha256_bytes(_canonical_json_bytes(files)),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }


def _validate_stored_execution(value: Any) -> dict[str, Any]:
    expected_keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchEvaluationV2Error("stored execution schema differs")
    commit = value["execution_commit"]
    current_commit = _run_git("rev-parse", "HEAD")
    if (
        type(commit) is not str
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or type(value["execution_tree"]) is not str
        or re.fullmatch(r"[0-9a-f]{40}", value["execution_tree"]) is None
        or type(value["files_sha256"]) is not str
        or _SHA256.fullmatch(value["files_sha256"]) is None
        or value["preregistration_commit"] != PREREGISTRATION_COMMIT
        or value["preregistration_tree"] != PREREGISTRATION_TREE
        or value["tracked_worktree_clean_before_attempt"] is not True
        or not _is_ancestor(PREREGISTRATION_COMMIT, commit)
        or not _is_ancestor(commit, current_commit)
        or _run_git("show", "-s", "--format=%T", commit) != value["execution_tree"]
    ):
        raise ToolFailBenchEvaluationV2Error("stored execution provenance differs")
    files = value["files"]
    if type(files) is not dict or set(files) != set(RUNNER_RELATIVE_PATHS):
        raise ToolFailBenchEvaluationV2Error("stored runner inventory differs")
    for relative, reference in files.items():
        committed = subprocess.run(
            ["git", "show", f"{commit}:{relative}"], cwd=PROJECT_ROOT,
            capture_output=True, check=False,
        )
        if (
            committed.returncode != 0
            or type(reference) is not dict
            or set(reference) != {"file_sha256", "size_bytes"}
            or type(reference["file_sha256"]) is not str
            or _SHA256.fullmatch(reference["file_sha256"]) is None
            or type(reference["size_bytes"]) is not int
            or reference["size_bytes"] <= 0
            or reference["file_sha256"] != _sha256_bytes(committed.stdout)
            or reference["size_bytes"] != len(committed.stdout)
            or (PROJECT_ROOT / relative).read_bytes() != committed.stdout
        ):
            raise ToolFailBenchEvaluationV2Error(f"stored runner differs: {relative}")
    if value["files_sha256"] != _sha256_bytes(_canonical_json_bytes(files)):
        raise ToolFailBenchEvaluationV2Error("stored runner aggregate differs")
    return dict(value)


def _contract_header_only() -> None:
    path = PROJECT_ROOT / contract_v2.CONTRACT_RELATIVE_PATH
    if (
        path.is_symlink()
        or not path.is_file()
        or _sha256_file(path) != CONTRACT_FILE_SHA256
    ):
        raise ToolFailBenchEvaluationV2Error("evaluation-v2 contract bytes differ")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("semantic_sha256") != CONTRACT_SEMANTIC_SHA256:
        raise ToolFailBenchEvaluationV2Error("evaluation-v2 contract semantic differs")


def _require_tracked_current(path: Path) -> None:
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
        raise ToolFailBenchEvaluationV2Error(f"handoff is not tracked: {relative}")
    committed = subprocess.run(
        ["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT,
        capture_output=True, check=False,
    )
    if committed.returncode != 0 or committed.stdout != path.read_bytes():
        raise ToolFailBenchEvaluationV2Error(f"handoff is not current at HEAD: {relative}")


def _materialization_paths() -> Any:
    original = _original()
    return original.MaterializationPaths(
        root=PROJECT_ROOT,
        candidate=PROJECT_ROOT / contract_v2.RECOVERY_CANDIDATE_RELATIVE_PATH
        if hasattr(contract_v2, "RECOVERY_CANDIDATE_RELATIVE_PATH")
        else PROJECT_ROOT / "experiments/local/phase8/qwen3_1_7b/.unused-recovery",
        final=PROJECT_ROOT / contract_v2.SOURCE_CANDIDATE_RELATIVE_PATH,
        evidence=PROJECT_ROOT / contract_v2.RECOVERY_EVIDENCE_RELATIVE_PATH,
    )


def _evaluation_paths() -> Any:
    original = _original()
    return original.EvaluationPaths(
        root=PROJECT_ROOT,
        candidate=PROJECT_ROOT / contract_v2.EVALUATION_CANDIDATE_RELATIVE_PATH,
        final=PROJECT_ROOT / contract_v2.EVALUATION_FINAL_RELATIVE_PATH,
        evidence=PROJECT_ROOT / contract_v2.EVALUATION_EVIDENCE_RELATIVE_PATH,
    )


def _validate_materialization_for_evaluation(rows: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    original = _original()
    contract_v2.verify_contract_file()
    evidence_path = PROJECT_ROOT / contract_v2.RECOVERY_EVIDENCE_RELATIVE_PATH
    _require_tracked_current(evidence_path)
    evidence = original._load_json(evidence_path, "recovery evidence")
    report_path = PROJECT_ROOT / contract_v2.SOURCE_CANDIDATE_RELATIVE_PATH / "materialization.v1.json"
    tensor_path = PROJECT_ROOT / contract_v2.SOURCE_CANDIDATE_RELATIVE_PATH / "features.v1.safetensors"
    report = original._load_json(report_path, "recovered materialization report")
    if (
        _sha256_file(report_path)
        != contract_v2.SOURCE_FILES["materialization.v1.json"]["file_sha256"]
        or _sha256_file(tensor_path)
        != contract_v2.SOURCE_FILES["features.v1.safetensors"]["file_sha256"]
        or report.get("semantic_sha256") != original.semantic_sha256(report)
        or type(report.get("records")) is not list
        or len(report["records"]) != len(rows)
        or report.get("records_sha256")
        != original._sha256_bytes(original.canonical_json_bytes(report["records"]))
    ):
        raise ToolFailBenchEvaluationV2Error("recovered materialization differs")
    for row, record in zip(rows, report["records"], strict=True):
        if type(record) is not dict or not original._exact_json_equal(
            {key: record.get(key) for key in row.anchor_value()}, row.anchor_value()
        ):
            raise ToolFailBenchEvaluationV2Error("recovered row/source join differs")
        for name in ("default_agent", "prompt_router"):
            observation = record.get(name)
            prediction = observation.get("prediction") if type(observation) is dict else object()
            if prediction is not None and (
                type(prediction) is not int or prediction not in (0, 1)
            ):
                raise ToolFailBenchEvaluationV2Error("recovered route prediction differs")
    if (
        evidence.get("semantic_sha256")
        != contract_v2.RECOVERY_EVIDENCE_SEMANTIC_SHA256
        or evidence.get("recovered_source", {}).get("source_files")
        != contract_v2.SOURCE_FILES
    ):
        raise ToolFailBenchEvaluationV2Error("recovery evidence linkage differs")
    return report, evidence


def _activate_adapter() -> Any:
    original = _original()
    materialization = _materialization_paths()
    evaluation = _evaluation_paths()
    original.MaterializationPaths.production = classmethod(lambda cls: materialization)
    original.EvaluationPaths.production = classmethod(lambda cls: evaluation)
    original.CONTRACT_FILE_SHA256 = CONTRACT_FILE_SHA256
    original.EVALUATION_MARKER = MARKER_NAME
    original.EVALUATION_REPORT = REPORT_NAME
    original.EVALUATION_SCOPE = EVALUATION_SCOPE
    original.EVALUATION_EVIDENCE_SCOPE = EVIDENCE_SCOPE
    original.EVALUATION_MARKER_STATUS = MARKER_STATUS
    original._verify_contract_and_references = contract_v2.verify_contract_file
    original._validate_materialization_for_evaluation = _validate_materialization_for_evaluation
    original._execution_files = _runner_files
    original._validate_stored_provenance = _validate_stored_execution
    return original


def verify_evaluation_context(*, require_clean: bool = True, execution: Mapping[str, Any] | None = None) -> Any:
    original = _activate_adapter()
    contract_v2.verify_contract_file()
    active_execution = dict(execution) if execution is not None else _capture_execution(
        require_clean=require_clean
    )
    _validate_stored_execution(active_execution)
    runtime = original._evaluation_runtime_identity()
    rows = original._load_selected_rows()
    report, _ = _validate_materialization_for_evaluation(rows)
    if (
        original.sha256_file(original.PROBE_CHECKPOINT)
        != original.contract.EXPECTED_REFERENCES["probe_checkpoint"]["file_sha256"]
        or original.sha256_file(original.PROBE_REPORT)
        != original.contract.EXPECTED_REFERENCES["probe_report"]["file_sha256"]
        or original.sha256_file(original.PROBE_EVIDENCE)
        != original.contract.EXPECTED_REFERENCES["probe_evidence"]["file_sha256"]
    ):
        raise ToolFailBenchEvaluationV2Error("frozen probe artifacts differ")
    probe_report = original._load_json(original.PROBE_REPORT, "probe report")
    if (
        probe_report.get("selection", {}).get("selected_candidate_index") != 4
        or probe_report.get("selection", {}).get("selected_c") != 0.0001
        or probe_report.get("boundaries", {}).get("final_refit_performed") is not False
    ):
        raise ToolFailBenchEvaluationV2Error("frozen probe selection differs")
    dataset_fp = original._dataset_fingerprint(rows)
    materialization = _materialization_paths()
    report_sha = original.sha256_file(materialization.final_report)
    tensor_sha = original.sha256_file(materialization.final_tensor)
    checkpoint_sha = original.sha256_file(original.PROBE_CHECKPOINT)
    authorization = original._EvaluationAuthorization(
        rows_object_id=id(rows),
        materialization_report_object_id=id(report),
        dataset_fingerprint=dataset_fp,
        materialization_report_sha256=report_sha,
        materialization_tensor_sha256=tensor_sha,
        checkpoint_sha256=checkpoint_sha,
        execution_files_sha256=active_execution["files_sha256"],
    )
    return original.EvaluationContext(
        rows=rows,
        materialization_report=report,
        runtime=runtime,
        git_provenance=active_execution,
        dataset_fingerprint=dataset_fp,
        materialization_report_sha256=report_sha,
        materialization_tensor_sha256=tensor_sha,
        checkpoint_sha256=checkpoint_sha,
        _authorization=authorization,
    )


def _marker_value(execution: Mapping[str, Any]) -> dict[str, Any]:
    value: dict[str, Any] = {
        "attempt_number": 1,
        "boundaries": {
            "checkpoint_or_feature_tensor_numeric_read_started": False,
            "metric_computed": False,
            "prediction_replay_performed": False,
            "probe_fit_or_refit_performed": False,
            "tool_execution_performed": False,
        },
        "contract_file_sha256": CONTRACT_FILE_SHA256,
        "execution": dict(execution),
        "handoff": {
            "recovery_evidence_file_sha256": contract_v2.RECOVERY_EVIDENCE_FILE_SHA256,
            "source_files": {
                name: dict(reference)
                for name, reference in contract_v2.SOURCE_FILES.items()
            },
        },
        "marker_version": 2,
        "scope": EVALUATION_SCOPE,
        "status": MARKER_STATUS,
    }
    value["semantic_sha256"] = _semantic_sha256(value)
    return value


def _begin_attempt(execution: Mapping[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    original = _activate_adapter()
    paths = _evaluation_paths()
    if original.inspect_evaluation_state(paths) != "start":
        raise ToolFailBenchEvaluationV2Error("evaluation does not start from absent state")
    original._mkdir_exclusive(paths.candidate, root=paths.root)
    marker = _marker_value(execution)
    original._write_exclusive(
        paths.marker, original.pretty_json_bytes(marker), root=paths.root
    )
    return paths, marker, original._file_reference(paths.marker, root=paths.root)


def _start_evaluation() -> Any:
    original = _activate_adapter()
    _contract_header_only()
    execution = _capture_execution(require_clean=True)
    paths, marker, marker_reference = _begin_attempt(execution)
    context = verify_evaluation_context(require_clean=False, execution=execution)
    outcome = original._fatal_warning(
        "recovered routing pilot evaluation",
        lambda: original.run_evaluation_numeric(context),
    )
    original._assert_evaluation_context_unchanged(context)
    report = original._build_evaluation_report(
        context=context, outcome=outcome, marker_reference=marker_reference
    )
    original._write_exclusive(
        paths.candidate_report, original.pretty_json_bytes(report), root=paths.root
    )
    if original.canonical_json_bytes(
        original._load_json(paths.marker, "evaluation-v2 marker")
    ) != original.canonical_json_bytes(marker):
        raise ToolFailBenchEvaluationV2Error("evaluation-v2 marker changed")
    original.validate_evaluation_report(
        report, context=context, expected_marker_reference=marker_reference
    )
    report_reference = original._final_file_reference(
        paths.candidate_report, paths.final_report, root=paths.root
    )
    evidence = original._build_evaluation_evidence(
        report=report, report_reference=report_reference
    )
    paths.marker.unlink()
    original._fsync_directory(paths.candidate)
    original._rename_directory_no_replace(paths.candidate, paths.final)
    original._write_no_clobber(
        paths.evidence, original.pretty_json_bytes(evidence), root=paths.root
    )
    original._verify_evaluation_final(paths, require_evidence=True)
    return original._evaluation_summary(
        action="run", replay=True, metric=True, evidence_path=paths.evidence
    )


def run_production_evaluation() -> Any:
    original = _activate_adapter()
    paths = _evaluation_paths()
    action = original.inspect_evaluation_state(paths)
    if action == "start":
        return _start_evaluation()
    if action == "finalize_evidence":
        return original._finalize_evaluation_evidence(paths)
    return original.verify_production_evaluation()


def verify_production_evaluation() -> Any:
    original = _activate_adapter()
    return original.verify_production_evaluation()


def strict_replay_production_evaluation() -> Any:
    original = _activate_adapter()
    return original.strict_replay_production_evaluation()


def inspect_evaluation_state() -> str:
    original = _activate_adapter()
    return original.inspect_evaluation_state(_evaluation_paths())


def public_error_types() -> tuple[type[BaseException], ...]:
    """Return every expected fail-closed error type exposed by the adapter."""

    return (
        ToolFailBenchEvaluationV2Error,
        contract_v2.ToolFailBenchEvaluationV2ContractError,
        _original().ToolFailBenchRoutingPilotError,
    )
