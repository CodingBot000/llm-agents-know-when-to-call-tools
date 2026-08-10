"""Evaluate the frozen train-only probe on the verified v3 test handoff.

Imports are structurally light.  NumPy and Safetensors are imported only from
explicit input-validation, evaluation, or strict-replay functions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import probe_official_test as legacy
from agent_tool_reliability.evaluation import (
    probe_official_test_evaluation_contract_v2 as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "63e0ea9f35f353aa2866729a87b8c9ccc698f358"
PREREGISTRATION_TREE = "71d0ccd2d0f1917bb93a8e2ac506b3618c58522e"
EXPECTED_CONTRACT_SHA256 = (
    "667a844046addcd4ffa14ad71414368307ad82bf93f7f2aeb9adefbeb2b53f7a"
)
RUNNER_RELATIVE_PATHS = tuple(contract.PLANNED_RUNNER_RELATIVE_PATHS)
EXPECTED_ROW_COUNT = 2_250
FEATURE_SHAPE = (29, 2_048)
SELECTED_CANDIDATE_INDEX = 4
SELECTED_C = 0.0001
THRESHOLD = 0.5
ATTEMPT_NAME = "attempt.v2.json"
REPORT_NAME = "result.v2.json"
PREDICTIONS_NAME = "predictions.v2.safetensors"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_RAW_TRACKED_KEYS = frozenset(
    {
        "answer", "answers", "coefficient", "coefficients", "decoded_output",
        "feature_values", "hidden_states", "hidden_values", "input_ids",
        "instruction", "instructions", "intercept", "intercepts", "label",
        "labels", "logits", "messages", "observations", "predictions",
        "probabilities", "prompt", "prompts", "records", "scaler_mean",
        "scaler_scale", "scaler_var", "task_id", "task_ids", "token_ids",
    }
)


class OfficialTestEvaluationV2Error(RuntimeError):
    """The v2 evaluation input, transaction, or evidence is invalid."""


@dataclass(frozen=True, slots=True)
class EvaluationPaths:
    project_root: Path
    final: Path
    candidate: Path
    evidence: Path

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "EvaluationPaths":
        root = project_root.absolute()
        return cls(
            project_root=root,
            final=root / contract.LOCAL_RESULT_RELATIVE_PATH,
            candidate=root / contract.CANDIDATE_RELATIVE_PATH,
            evidence=root / contract.EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, project_root: Path) -> "EvaluationPaths":
        root = project_root.absolute()
        return cls(
            project_root=root,
            final=root / "local/evaluation-v2",
            candidate=root / "local/.evaluation-v2.candidate",
            evidence=root / "tracked/evaluation-v2.json",
        )


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    commit: str
    tree: str
    runner_files: Mapping[str, Mapping[str, Any]]
    runner_files_sha256: str

    def value(self) -> dict[str, Any]:
        return {
            "contract_commit": PREREGISTRATION_COMMIT,
            "contract_tree": PREREGISTRATION_TREE,
            "execution_commit": self.commit,
            "execution_tree": self.tree,
            "runner_files": dict(self.runner_files),
            "runner_files_sha256": self.runner_files_sha256,
            "tracked_worktree_clean_before_attempt": True,
        }


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    action: str
    report: Mapping[str, Any]
    metric_evaluation_performed: bool
    prediction_performed: bool
    prediction_replay_performed: bool


def canonical_json_bytes(value: Any) -> bytes:
    return legacy.canonical_json_bytes(value)


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return legacy.semantic_sha256(value)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        return legacy._load_json(path, label)
    except Exception as error:
        raise OfficialTestEvaluationV2Error(str(error)) from error


def _file_reference(
    path: Path,
    root: Path,
    *,
    semantic: str | None = None,
    destination: Path | None = None,
) -> dict[str, Any]:
    source = path.absolute()
    shown = source if destination is None else destination.absolute()
    try:
        relative = shown.relative_to(root.absolute()).as_posix()
    except ValueError as error:
        raise OfficialTestEvaluationV2Error("artifact reference escapes project root") from error
    if source.is_symlink() or not source.is_file():
        raise OfficialTestEvaluationV2Error(f"artifact is not a regular file: {source}")
    value: dict[str, Any] = {
        "file_sha256": legacy.sha256_file(source),
        "relative_path": relative,
        "size_bytes": source.stat().st_size,
    }
    if semantic is not None:
        value["semantic_sha256"] = semantic
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    try:
        legacy._assert_below(root, path, label)
    except Exception as error:
        raise OfficialTestEvaluationV2Error(str(error)) from error


def validate_paths(paths: EvaluationPaths, *, production: bool) -> None:
    if production:
        expected = EvaluationPaths.production()
        if canonical_json_bytes(
            {name: str(getattr(paths, name)) for name in ("project_root", "final", "candidate", "evidence")}
        ) != canonical_json_bytes(
            {name: str(getattr(expected, name)) for name in ("project_root", "final", "candidate", "evidence")}
        ):
            raise OfficialTestEvaluationV2Error("production evaluation paths differ")
    else:
        root = paths.project_root.absolute()
        repository = PROJECT_ROOT.absolute()
        if root == repository or root in repository.parents or repository in root.parents:
            raise OfficialTestEvaluationV2Error("synthetic evaluation root overlaps repository")
    for path in (paths.final, paths.candidate, paths.evidence):
        _assert_below(paths.project_root, path, "evaluation path")


def _git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False, timeout=30
    )
    if check and completed.returncode != 0:
        raise OfficialTestEvaluationV2Error(f"git {' '.join(args)} failed")
    return completed.stdout.strip()


def _git_is_ancestor(ancestor: str, descendant: str) -> bool:
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        timeout=30,
    ).returncode == 0


def _runner_file_references() -> dict[str, Mapping[str, Any]]:
    result = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_below(PROJECT_ROOT, path, f"runner {relative}")
        if path.is_symlink() or not path.is_file():
            raise OfficialTestEvaluationV2Error(f"runner file absent: {relative}")
        result[relative] = _file_reference(path, PROJECT_ROOT)
    return result


def capture_execution_context(*, require_clean: bool) -> ExecutionContext:
    value = contract.verify_contract()
    contract_path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
    if legacy.sha256_file(contract_path) != EXPECTED_CONTRACT_SHA256 or value["semantic_sha256"] != "97d1e9b9f9c54829bd0c2f0477fe00346b93eebf0536a4bf16bb7eb7753231ef":
        raise OfficialTestEvaluationV2Error("evaluation handoff contract differs")
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    if _git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise OfficialTestEvaluationV2Error("preregistration tree differs")
    if head == PREREGISTRATION_COMMIT or not _git_is_ancestor(PREREGISTRATION_COMMIT, head):
        raise OfficialTestEvaluationV2Error("runner commit is not a preregistration descendant")
    if require_clean and _git("status", "--porcelain=v1", "--untracked-files=all"):
        raise OfficialTestEvaluationV2Error("production evaluation requires a clean worktree")
    for relative in RUNNER_RELATIVE_PATHS:
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        ).returncode == 0:
            raise OfficialTestEvaluationV2Error("runner path existed in preregistration commit")
        if subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        ).returncode != 0:
            raise OfficialTestEvaluationV2Error(f"runner file is not tracked: {relative}")
    files = _runner_file_references()
    return ExecutionContext(
        commit=head,
        tree=tree,
        runner_files=files,
        runner_files_sha256=hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    )


def assert_execution_context_current(context: ExecutionContext, *, require_clean: bool) -> None:
    current = capture_execution_context(require_clean=require_clean)
    if canonical_json_bytes(current.value()) != canonical_json_bytes(context.value()):
        raise OfficialTestEvaluationV2Error("execution context changed")


def _validate_execution_value(value: Any) -> None:
    if type(value) is not dict:
        raise OfficialTestEvaluationV2Error("execution record must be an object")
    expected_keys = {
        "contract_commit", "contract_tree", "execution_commit", "execution_tree",
        "runner_files", "runner_files_sha256", "tracked_worktree_clean_before_attempt",
    }
    if set(value) != expected_keys or value["contract_commit"] != PREREGISTRATION_COMMIT or value["contract_tree"] != PREREGISTRATION_TREE or value["tracked_worktree_clean_before_attempt"] is not True:
        raise OfficialTestEvaluationV2Error("execution record schema differs")
    commit = value["execution_commit"]
    tree = value["execution_tree"]
    if type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None or type(tree) is not str or re.fullmatch(r"[0-9a-f]{40}", tree) is None:
        raise OfficialTestEvaluationV2Error("execution Git identity differs")
    if _git("rev-parse", f"{commit}^{{tree}}") != tree or not _git_is_ancestor(commit, _git("rev-parse", "HEAD")):
        raise OfficialTestEvaluationV2Error("stored execution is not current ancestry")
    files = _runner_file_references()
    if canonical_json_bytes(value["runner_files"]) != canonical_json_bytes(files) or value["runner_files_sha256"] != hashlib.sha256(canonical_json_bytes(files)).hexdigest():
        raise OfficialTestEvaluationV2Error("stored runner files differ")


def _require_committed(path: Path, commit: str) -> None:
    relative = path.absolute().relative_to(PROJECT_ROOT.absolute()).as_posix()
    completed = subprocess.run(
        ["git", "show", f"{commit}:{relative}"], cwd=PROJECT_ROOT, capture_output=True, check=False, timeout=30
    )
    if completed.returncode != 0 or completed.stdout != path.read_bytes():
        raise OfficialTestEvaluationV2Error(f"required committed bytes differ: {relative}")


def verify_production_inputs(*, execution: ExecutionContext | None = None) -> dict[str, Any]:
    contract.verify_contract()
    for name, reference in contract.EXPECTED_REFERENCES.items():
        contract._verify_reference(PROJECT_ROOT, name, reference)
    from agent_tool_reliability.evaluation import probe_official_test_materialization_v3 as materialization

    paths = materialization.MaterializationPaths.production()
    _, plan = materialization.load_source_and_plan(paths)
    readiness = materialization.verify_readiness(paths=paths, plan=plan, production=True)
    if readiness["semantic_sha256"] != contract.EXPECTED_REFERENCES["materialization_v3_readiness_evidence"]["semantic_sha256"]:
        raise OfficialTestEvaluationV2Error("v3 readiness evidence semantic differs")
    if execution is not None:
        _require_committed(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH, execution.commit)
        _require_committed(paths.evidence["readiness"], execution.commit)
    return {
        "assigned_count": 2250,
        "binary_valid_count": 1959,
        "label_one_count": 1217,
        "label_zero_count": 742,
        "null_count": 291,
        "plan_sha256": plan.plan_sha256,
        "readiness_evidence_semantic_sha256": readiness["semantic_sha256"],
        "row_count": len(plan.rows),
    }


def verify_runtime_identity() -> Mapping[str, Any]:
    try:
        return legacy.verify_evaluation_runtime()
    except Exception as error:
        raise OfficialTestEvaluationV2Error(str(error)) from error


def _input_paths() -> dict[str, Path]:
    return {
        name: PROJECT_ROOT / contract.EXPECTED_REFERENCES[name]["relative_path"]
        for name in (
            "compact_labels_v3", "compact_features_report_v3",
            "compact_features_tensor_v3", "compact_readiness_v3",
            "materialization_v3_readiness_evidence",
        )
    }


def _input_references() -> dict[str, Any]:
    names = _input_paths()
    return {
        "compact_feature_report": _file_reference(names["compact_features_report_v3"], PROJECT_ROOT, semantic=contract.EXPECTED_REFERENCES["compact_features_report_v3"]["semantic_sha256"]),
        "compact_feature_tensor": _file_reference(names["compact_features_tensor_v3"], PROJECT_ROOT),
        "compact_label_report": _file_reference(names["compact_labels_v3"], PROJECT_ROOT, semantic=contract.EXPECTED_REFERENCES["compact_labels_v3"]["semantic_sha256"]),
        "materialization_readiness_evidence": _file_reference(names["materialization_v3_readiness_evidence"], PROJECT_ROOT, semantic=contract.EXPECTED_REFERENCES["materialization_v3_readiness_evidence"]["semantic_sha256"]),
        "materialization_readiness_report": _file_reference(names["compact_readiness_v3"], PROJECT_ROOT, semantic=contract.EXPECTED_REFERENCES["compact_readiness_v3"]["semantic_sha256"]),
    }


def _load_evaluation_inputs() -> tuple[Any, Any, list[dict[str, Any]]]:
    import numpy as np
    from safetensors.numpy import safe_open

    paths = _input_paths()
    labels = _load_json(paths["compact_labels_v3"], "compact v3 labels")
    records = labels.get("records")
    if type(records) is not list or len(records) != EXPECTED_ROW_COUNT:
        raise OfficialTestEvaluationV2Error("compact label records differ")
    with safe_open(str(paths["compact_features_tensor_v3"]), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != {"hidden_states", "input_token_counts", "layer_indices", "task_ids"}:
            raise OfficialTestEvaluationV2Error("compact feature tensor keys differ")
        hidden = source.get_tensor("hidden_states")
        task_ids = source.get_tensor("task_ids")
        counts = source.get_tensor("input_token_counts")
        layers = source.get_tensor("layer_indices")
    expected_ids = np.asarray([item["task_id"] for item in records], dtype=np.int64)
    if hidden.dtype != np.float32 or hidden.shape != (EXPECTED_ROW_COUNT, *FEATURE_SHAPE) or task_ids.dtype != np.int64 or task_ids.shape != (EXPECTED_ROW_COUNT,) or counts.dtype != np.int64 or counts.shape != (EXPECTED_ROW_COUNT,) or layers.dtype != np.int64 or not np.array_equal(layers, np.arange(FEATURE_SHAPE[0], dtype=np.int64)) or not np.array_equal(task_ids, expected_ids):
        raise OfficialTestEvaluationV2Error("compact evaluation tensor schema differs")
    if not bool(np.isfinite(hidden).all()) or bool(np.any(np.all(hidden == 0.0, axis=(1, 2)))):
        raise OfficialTestEvaluationV2Error("compact evaluation tensor values differ")
    return hidden, task_ids, records


def _load_checkpoint() -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import safe_open

    path = PROJECT_ROOT / contract.EXPECTED_REFERENCES["baseline_checkpoint"]["relative_path"]
    with safe_open(str(path), framework="np") as source:
        expected = {"candidate_coefficients", "candidate_intercepts", "candidate_n_iter", "classes", "scaler_mean", "scaler_n_samples_seen", "scaler_scale", "scaler_var"}
        if source.metadata() is not None or set(source.keys()) != expected:
            raise OfficialTestEvaluationV2Error("baseline checkpoint schema differs")
        arrays = {name: source.get_tensor(name) for name in source.keys()}
    if not np.array_equal(arrays["classes"], np.asarray([0, 1], dtype=np.int64)) or int(arrays["scaler_n_samples_seen"]) != 602:
        raise OfficialTestEvaluationV2Error("baseline fitted state differs")
    return arrays


def _summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return legacy._summary_counts(records)


def _contract_reference() -> dict[str, Any]:
    return {
        "file_sha256": EXPECTED_CONTRACT_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
        "semantic_sha256": "97d1e9b9f9c54829bd0c2f0477fe00346b93eebf0536a4bf16bb7eb7753231ef",
        "size_bytes": (PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH).stat().st_size,
    }


def _prediction_inventory(arrays: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {
            "dtype": str(array.dtype),
            "payload_sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
            "shape": list(array.shape),
        }
        for name, array in sorted(arrays.items())
    }


def _build_evaluation_result(
    *, paths: EvaluationPaths, directory: Path, execution: ExecutionContext,
    runtime_identity: Mapping[str, Any],
) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import save

    hidden, task_ids, records = _load_evaluation_inputs()
    checkpoint = _load_checkpoint()
    evaluated = legacy.evaluate_frozen_linear_probe(
        hidden_states=hidden,
        label_records=records,
        scaler_mean=checkpoint["scaler_mean"],
        scaler_scale=checkpoint["scaler_scale"],
        coefficient=checkpoint["candidate_coefficients"][SELECTED_CANDIDATE_INDEX],
        intercept=float(checkpoint["candidate_intercepts"][SELECTED_CANDIDATE_INDEX]),
    )
    arrays = {
        "class_one_probabilities": np.ascontiguousarray(evaluated["probabilities"], dtype=np.float64),
        "decision_logits": np.ascontiguousarray(evaluated["decision_logits"], dtype=np.float64),
        "predictions": np.ascontiguousarray(evaluated["predictions"], dtype=np.int64),
        "task_ids": np.ascontiguousarray(task_ids, dtype=np.int64),
    }
    payload = save(arrays, metadata=None)
    prediction_path = directory / PREDICTIONS_NAME
    legacy._write_exclusive(prediction_path, payload)
    prediction_semantic = hashlib.sha256(canonical_json_bytes(_prediction_inventory(arrays))).hexdigest()
    report = legacy.with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "candidate_selection_performed_on_test": False,
                "fit_or_partial_fit_calls": 0,
                "null_imputation_or_backfill": False,
                "official_metric_attempt_number": 1,
                "refit_performed": False,
                "threshold_search_performed": False,
            },
            "checkpoint": _file_reference(PROJECT_ROOT / contract.EXPECTED_REFERENCES["baseline_checkpoint"]["relative_path"], PROJECT_ROOT, semantic=contract.EXPECTED_REFERENCES["baseline_checkpoint"]["semantic_sha256"]),
            "contract": _contract_reference(),
            "execution": execution.value(),
            "inputs": _input_references(),
            "model": {"candidate_C": SELECTED_C, "candidate_index": SELECTED_CANDIDATE_INDEX, "classification_threshold": THRESHOLD, "fit_row_count": 602},
            "predictions_artifact": _file_reference(prediction_path, paths.project_root, semantic=prediction_semantic, destination=paths.final / PREDICTIONS_NAME),
            "result": evaluated["result"],
            "runtime_identity": dict(runtime_identity),
            "scope": "phase1h-official-test-evaluation-result-v2",
            "status": "complete",
            "summary": _summary(records),
        }
    )
    legacy._write_exclusive(directory / REPORT_NAME, legacy.pretty_json_bytes(report))
    return report


def _walk_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_TRACKED_KEYS:
                raise OfficialTestEvaluationV2Error(f"forbidden tracked key at {path}.{key}")
            _walk_raw_free(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_raw_free(item, f"{path}[{index}]")


def _load_label_records_for_validation() -> list[dict[str, Any]]:
    records = _load_json(_input_paths()["compact_labels_v3"], "compact labels").get("records")
    if type(records) is not list or len(records) != EXPECTED_ROW_COUNT:
        raise OfficialTestEvaluationV2Error("compact label records differ")
    return records


def _validate_report(paths: EvaluationPaths, report: Mapping[str, Any], directory: Path) -> None:
    expected_keys = {
        "artifact_namespace", "boundaries", "checkpoint", "contract", "execution",
        "inputs", "model", "predictions_artifact", "result", "runtime_identity",
        "scope", "semantic_sha256", "status", "summary",
    }
    if type(report) is not dict or set(report) != expected_keys or report["artifact_namespace"] != contract.ARTIFACT_NAMESPACE or report["scope"] != "phase1h-official-test-evaluation-result-v2" or report["status"] != "complete" or report["semantic_sha256"] != semantic_sha256(report):
        raise OfficialTestEvaluationV2Error("evaluation report envelope differs")
    legacy._require_exact_json(report["boundaries"], {
        "candidate_selection_performed_on_test": False,
        "fit_or_partial_fit_calls": 0,
        "null_imputation_or_backfill": False,
        "official_metric_attempt_number": 1,
        "refit_performed": False,
        "threshold_search_performed": False,
    }, "evaluation boundaries")
    legacy._require_exact_json(report["model"], {"candidate_C": SELECTED_C, "candidate_index": SELECTED_CANDIDATE_INDEX, "classification_threshold": THRESHOLD, "fit_row_count": 602}, "evaluation model")
    if report["contract"] != _contract_reference() or report["inputs"] != _input_references():
        raise OfficialTestEvaluationV2Error("evaluation input or contract reference differs")
    checkpoint = PROJECT_ROOT / contract.EXPECTED_REFERENCES["baseline_checkpoint"]["relative_path"]
    if report["checkpoint"] != _file_reference(checkpoint, PROJECT_ROOT, semantic=contract.EXPECTED_REFERENCES["baseline_checkpoint"]["semantic_sha256"]):
        raise OfficialTestEvaluationV2Error("evaluation checkpoint reference differs")
    _validate_execution_value(report["execution"])
    current_runtime = verify_runtime_identity()
    if canonical_json_bytes(report["runtime_identity"]) != canonical_json_bytes(current_runtime):
        raise OfficialTestEvaluationV2Error("evaluation runtime identity differs")
    records = _load_label_records_for_validation()
    if report["summary"] != _summary(records):
        raise OfficialTestEvaluationV2Error("evaluation summary differs")
    result = report["result"]
    if type(result) is not dict or set(result) != {"overall", "subgroups"}:
        raise OfficialTestEvaluationV2Error("evaluation result schema differs")
    from collections import Counter
    counts = Counter(item["derived_tool_necessary"] for item in records)
    legacy._validate_metric_value(result["overall"], assigned_count=EXPECTED_ROW_COUNT, label_zero_count=counts[0], label_one_count=counts[1])
    groups = legacy._assigned_groups(records)
    if type(result["subgroups"]) is not list or len(result["subgroups"]) != len(groups):
        raise OfficialTestEvaluationV2Error("subgroup inventory differs")
    for expected_group, subgroup in zip(groups, result["subgroups"], strict=True):
        if type(subgroup) is not dict or set(subgroup) != {"dimension", "metrics", "value"} or subgroup["dimension"] != expected_group["dimension"] or subgroup["value"] != expected_group["value"]:
            raise OfficialTestEvaluationV2Error("subgroup identity differs")
        members = [item for item in records if item[expected_group["dimension"]] == expected_group["value"]]
        member_counts = Counter(item["derived_tool_necessary"] for item in members)
        legacy._validate_metric_value(subgroup["metrics"], assigned_count=len(members), label_zero_count=member_counts[0], label_one_count=member_counts[1])
    prediction_path = directory / PREDICTIONS_NAME
    reference = report["predictions_artifact"]
    actual = _file_reference(prediction_path, paths.project_root, semantic=reference.get("semantic_sha256"), destination=paths.final / PREDICTIONS_NAME)
    if reference != actual or type(reference.get("semantic_sha256")) is not str or _SHA256.fullmatch(reference["semantic_sha256"]) is None:
        raise OfficialTestEvaluationV2Error("prediction artifact reference differs")
    import numpy as np
    from safetensors.numpy import safe_open
    with safe_open(str(prediction_path), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != {"class_one_probabilities", "decision_logits", "predictions", "task_ids"}:
            raise OfficialTestEvaluationV2Error("prediction tensor inventory differs")
        arrays = {name: source.get_tensor(name) for name in source.keys()}
    if arrays["class_one_probabilities"].dtype != np.float64 or arrays["class_one_probabilities"].shape != (EXPECTED_ROW_COUNT,) or arrays["decision_logits"].dtype != np.float64 or arrays["decision_logits"].shape != (EXPECTED_ROW_COUNT,) or arrays["predictions"].dtype != np.int64 or arrays["predictions"].shape != (EXPECTED_ROW_COUNT,) or arrays["task_ids"].dtype != np.int64 or arrays["task_ids"].shape != (EXPECTED_ROW_COUNT,):
        raise OfficialTestEvaluationV2Error("prediction tensor schema differs")
    if not bool(np.isfinite(arrays["class_one_probabilities"]).all()) or not bool(np.isfinite(arrays["decision_logits"]).all()) or bool(np.any((arrays["class_one_probabilities"] < 0.0) | (arrays["class_one_probabilities"] > 1.0))) or not np.array_equal(arrays["task_ids"], np.asarray([item["task_id"] for item in records], dtype=np.int64)):
        raise OfficialTestEvaluationV2Error("prediction tensor values differ")
    if reference["semantic_sha256"] != hashlib.sha256(canonical_json_bytes(_prediction_inventory(arrays))).hexdigest():
        raise OfficialTestEvaluationV2Error("prediction tensor semantic differs")


def _verify_local(paths: EvaluationPaths) -> dict[str, Any]:
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise OfficialTestEvaluationV2Error("evaluation candidate requires inspection")
    if not paths.final.is_dir() or paths.final.is_symlink() or {item.name for item in paths.final.iterdir()} != {REPORT_NAME, PREDICTIONS_NAME}:
        raise OfficialTestEvaluationV2Error("evaluation final inventory differs")
    report = _load_json(paths.final / REPORT_NAME, "evaluation result")
    _validate_report(paths, report, paths.final)
    return report


def _evidence_value(paths: EvaluationPaths, report: Mapping[str, Any]) -> dict[str, Any]:
    value = legacy.with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": dict(report["boundaries"]),
            "contract": dict(report["contract"]),
            "execution": dict(report["execution"]),
            "inputs_sha256": hashlib.sha256(canonical_json_bytes(report["inputs"])).hexdigest(),
            "metrics": report["result"],
            "model": report["model"],
            "result": _file_reference(paths.final / REPORT_NAME, paths.project_root, semantic=report["semantic_sha256"]),
            "scope": "phase1h-official-test-evaluation-evidence-v2",
            "status": "complete",
            "summary": report["summary"],
        }
    )
    _walk_raw_free(value)
    return value


def _evidence_orphans(path: Path) -> list[Path]:
    if not path.parent.is_dir():
        return []
    return sorted(item for item in path.parent.iterdir() if item.name.startswith(f".{path.name}.") and item.name.endswith(".candidate"))


def verify_evidence(paths: EvaluationPaths) -> dict[str, Any]:
    validate_paths(paths, production=paths.project_root.absolute() == PROJECT_ROOT.absolute())
    if _evidence_orphans(paths.evidence):
        raise OfficialTestEvaluationV2Error("evaluation evidence orphan requires inspection")
    report = _verify_local(paths)
    evidence = _load_json(paths.evidence, "evaluation evidence")
    expected = _evidence_value(paths, report)
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise OfficialTestEvaluationV2Error("evaluation evidence differs")
    return report


def _write_evidence(paths: EvaluationPaths, report: Mapping[str, Any]) -> None:
    value = _evidence_value(paths, report)
    candidate = paths.evidence.with_name(f".{paths.evidence.name}.{os.getpid()}.candidate")
    if _evidence_orphans(paths.evidence):
        raise OfficialTestEvaluationV2Error("evaluation evidence orphan requires inspection")
    try:
        legacy._write_exclusive(candidate, legacy.pretty_json_bytes(value))
        legacy._publish_file_no_clobber(candidate, paths.evidence)
        candidate.unlink()
        legacy._fsync_directory(candidate.parent)
    except Exception as error:
        raise OfficialTestEvaluationV2Error(str(error)) from error


def _attempt_value(execution: ExecutionContext) -> dict[str, Any]:
    value = legacy.with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "contract": _contract_reference(),
            "execution": execution.value(),
            "inputs_sha256": hashlib.sha256(canonical_json_bytes(_input_references())).hexdigest(),
            "scope": "phase1h-official-test-evaluation-attempt-v2",
            "status": "official_test_metric_boundary_armed",
        }
    )
    return value


def _begin_attempt(paths: EvaluationPaths, execution: ExecutionContext) -> dict[str, Any]:
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise OfficialTestEvaluationV2Error("evaluation candidate requires inspection")
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    legacy._fsync_directory(paths.candidate.parent)
    marker = _attempt_value(execution)
    legacy._write_exclusive(paths.candidate / ATTEMPT_NAME, legacy.pretty_json_bytes(marker))
    return marker


def _strict_replay_report(paths: EvaluationPaths, report: Mapping[str, Any], directory: Path) -> None:
    import numpy as np
    from safetensors.numpy import safe_open

    hidden, task_ids, records = _load_evaluation_inputs()
    checkpoint = _load_checkpoint()
    replay = legacy.evaluate_frozen_linear_probe(
        hidden_states=hidden,
        label_records=records,
        scaler_mean=checkpoint["scaler_mean"],
        scaler_scale=checkpoint["scaler_scale"],
        coefficient=checkpoint["candidate_coefficients"][SELECTED_CANDIDATE_INDEX],
        intercept=float(checkpoint["candidate_intercepts"][SELECTED_CANDIDATE_INDEX]),
    )
    if canonical_json_bytes(replay["result"]) != canonical_json_bytes(report["result"]):
        raise OfficialTestEvaluationV2Error("strict metric replay differs")
    with safe_open(str(directory / PREDICTIONS_NAME), framework="np") as source:
        if source.metadata() is not None or set(source.keys()) != {"class_one_probabilities", "decision_logits", "predictions", "task_ids"}:
            raise OfficialTestEvaluationV2Error("prediction checkpoint schema differs")
        actual = {name: source.get_tensor(name) for name in source.keys()}
    expected = {
        "class_one_probabilities": replay["probabilities"],
        "decision_logits": replay["decision_logits"],
        "predictions": replay["predictions"],
        "task_ids": task_ids,
    }
    for name in expected:
        if not np.array_equal(actual[name], expected[name]):
            raise OfficialTestEvaluationV2Error(f"strict prediction replay differs: {name}")
    semantic = hashlib.sha256(canonical_json_bytes(_prediction_inventory(actual))).hexdigest()
    if report["predictions_artifact"]["semantic_sha256"] != semantic:
        raise OfficialTestEvaluationV2Error("prediction semantic replay differs")


def strict_replay(paths: EvaluationPaths) -> dict[str, Any]:
    report = verify_evidence(paths)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _strict_replay_report(paths, report, paths.final)
    return report


def _run_evaluation_transaction(
    *, paths: EvaluationPaths, execution: ExecutionContext,
    runtime_identity: Mapping[str, Any], production: bool,
    before_prediction: Callable[[], None] | None = None,
) -> EvaluationSummary:
    validate_paths(paths, production=production)
    if production:
        assert_execution_context_current(execution, require_clean=True)
        verify_production_inputs(execution=execution)
        current_runtime = verify_runtime_identity()
        if canonical_json_bytes(current_runtime) != canonical_json_bytes(runtime_identity):
            raise OfficialTestEvaluationV2Error("evaluation runtime capability differs")
    if _evidence_orphans(paths.evidence):
        raise OfficialTestEvaluationV2Error("evaluation evidence orphan requires inspection")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise OfficialTestEvaluationV2Error("evaluation candidate requires inspection")
    if paths.evidence.exists() and not paths.final.exists():
        raise OfficialTestEvaluationV2Error("evaluation evidence exists without final")
    if paths.final.exists() and paths.evidence.exists():
        return EvaluationSummary("skip", verify_evidence(paths), False, False, False)
    if paths.final.exists():
        report = _verify_local(paths)
        _write_evidence(paths, report)
        return EvaluationSummary("finalize-evidence", verify_evidence(paths), False, False, False)
    marker = _begin_attempt(paths, execution)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            if before_prediction is not None:
                before_prediction()
            report = _build_evaluation_result(
                paths=paths,
                directory=paths.candidate,
                execution=execution,
                runtime_identity=runtime_identity,
            )
            if {item.name for item in paths.candidate.iterdir()} != {ATTEMPT_NAME, REPORT_NAME, PREDICTIONS_NAME}:
                raise OfficialTestEvaluationV2Error("evaluation candidate inventory differs")
            stored_marker = _load_json(paths.candidate / ATTEMPT_NAME, "evaluation marker")
            if canonical_json_bytes(stored_marker) != canonical_json_bytes(marker):
                raise OfficialTestEvaluationV2Error("evaluation marker differs")
            _validate_report(paths, report, paths.candidate)
            _strict_replay_report(paths, report, paths.candidate)
        if production:
            assert_execution_context_current(execution, require_clean=True)
        (paths.candidate / ATTEMPT_NAME).unlink()
        legacy._fsync_directory(paths.candidate)
        legacy._rename_directory_no_replace(paths.candidate, paths.final)
        _write_evidence(paths, report)
        verified = verify_evidence(paths)
        return EvaluationSummary("run", verified, True, True, True)
    except BaseException:
        raise


def run_production_evaluation_transaction(
    *, execution: ExecutionContext, runtime_identity: Mapping[str, Any]
) -> EvaluationSummary:
    """Run or safely resume only the fixed production evaluation namespace."""

    return _run_evaluation_transaction(
        paths=EvaluationPaths.production(),
        execution=execution,
        runtime_identity=runtime_identity,
        production=True,
    )


def inspect_state(paths: EvaluationPaths) -> dict[str, Any]:
    return {
        "candidate": paths.candidate.exists() or paths.candidate.is_symlink(),
        "evidence": paths.evidence.exists() or paths.evidence.is_symlink(),
        "evidence_orphans": [str(item) for item in _evidence_orphans(paths.evidence)],
        "final": paths.final.exists() or paths.final.is_symlink(),
    }
