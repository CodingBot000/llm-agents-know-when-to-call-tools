"""Failure-informed v2 saved-parameter threshold sweep for CountingEnv."""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Any, Mapping, Sequence
import warnings

import numpy as np

from agent_tool_reliability.evaluation import counting_threshold_sweep as v1
from agent_tool_reliability.evaluation import counting_threshold_sweep_contract_v2 as contract


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "3137ea93fcdea58f075437744f38ddee4abda783"
PREREGISTRATION_TREE = "606eef54f2f8b9c6d745086c0a06ce47bd989260"
NEW_EXECUTION_RELATIVE_PATHS = (
    "scripts/run_counting_threshold_sweep_v2.py",
    "src/agent_tool_reliability/evaluation/counting_threshold_sweep_v2.py",
)
INHERITED_EXECUTION_RELATIVE_PATHS = (
    "src/agent_tool_reliability/evaluation/counting_threshold_sweep.py",
    "src/agent_tool_reliability/evaluation/counting_threshold_sweep_contract.py",
    "src/agent_tool_reliability/evaluation/counting_threshold_sweep_contract_v2.py",
)
EXECUTION_RELATIVE_PATHS = NEW_EXECUTION_RELATIVE_PATHS + INHERITED_EXECUTION_RELATIVE_PATHS
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase5/qwen3_1_7b/.counting_threshold_sweep_v2.candidate"
)
FINAL_RELATIVE_PATH = "experiments/local/phase5/qwen3_1_7b/counting_threshold_sweep_v2"
TRACKED_RESULT_RELATIVE_PATH = "experiments/threshold/counting_env_threshold_sweep.v2.json"
REPORT_NAME = "result.v2.json"
ATTEMPT_NAME = "attempt.v2.json"
FAILURE_NAME = "failure.v2.json"
REPORT_SCOPE = "phase5-qwen3-counting-threshold-sweep-local-result-v2"
TRACKED_SCOPE = "phase5-qwen3-counting-threshold-sweep-result-v2"
ATTEMPT_SCOPE = "phase5-qwen3-counting-threshold-sweep-attempt-v2"
THRESHOLDS = contract.THRESHOLDS
_PRODUCTION_AUTHORIZATION = object()
_REPLAY_AUTHORIZATION = object()


CountingThresholdSweepV2Error = v1.CountingThresholdSweepError
SweepInputRow = v1.SweepInputRow
SweepRow = v1.SweepRow
SweepMetadata = v1.SweepMetadata
SweepSummary = v1.SweepSummary
canonical_json_bytes = v1.canonical_json_bytes
pretty_json_bytes = v1.pretty_json_bytes
sha256_file = v1.sha256_file
semantic_sha256 = v1.semantic_sha256
compute_sweep = v1.compute_sweep
_dataset_anchor = v1._dataset_anchor
_row_from_json = v1._row_from_json
_validate_metrics_schema = v1._validate_metrics_schema
_write_exclusive = v1._write_exclusive
_fsync_dir = v1._fsync_dir
_rename_no_replace = v1._rename_no_replace
_publish_file = v1._publish_file
_walk_tracked = v1._walk_tracked
_with_semantic = v1._with_semantic
_load_json = v1._load_json


@dataclass(frozen=True, slots=True)
class SweepPaths:
    root: Path
    candidate: Path
    final: Path
    tracked_result: Path

    @classmethod
    def production(cls) -> "SweepPaths":
        return cls(
            PROJECT_ROOT,
            PROJECT_ROOT / CANDIDATE_RELATIVE_PATH,
            PROJECT_ROOT / FINAL_RELATIVE_PATH,
            PROJECT_ROOT / TRACKED_RESULT_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "SweepPaths":
        root = root.absolute()
        return cls(root, root / ".candidate", root / "final", root / "result.json")


def _git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if check and completed.returncode != 0:
        raise CountingThresholdSweepV2Error(
            f"git {' '.join(args)} failed: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _execution_files() -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        if not path.is_file() or _git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise CountingThresholdSweepV2Error("v2 execution source is not tracked")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    marker = _load_json(
        PROJECT_ROOT
        / contract.EXPECTED_PREDECESSORS["v1_attempt_marker"]["relative_path"],
        "preserved v1 attempt marker",
    )
    inherited = marker.get("execution", {}).get("files", {}).get(
        "src/agent_tool_reliability/evaluation/counting_threshold_sweep.py"
    )
    if files[INHERITED_EXECUTION_RELATIVE_PATHS[0]] != inherited:
        raise CountingThresholdSweepV2Error("inherited v1 threshold core differs")
    return files


def capture_execution(*, require_clean: bool) -> dict[str, Any]:
    contract.verify()
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    if require_clean and _git("status", "--porcelain", "--untracked-files=all"):
        raise CountingThresholdSweepV2Error("threshold sweep v2 requires a clean worktree")
    if (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode != 0
        or _git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE
    ):
        raise CountingThresholdSweepV2Error("execution is not a v2 preregistration descendant")
    for relative in NEW_EXECUTION_RELATIVE_PATHS:
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0:
            raise CountingThresholdSweepV2Error("v2 runner source existed before preregistration")
    files = _execution_files()
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }


def _validate_execution(value: Any) -> None:
    if type(value) is not dict or set(value) != {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }:
        raise CountingThresholdSweepV2Error("stored v2 execution schema differs")
    commit = value.get("execution_commit")
    if (
        type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or value.get("preregistration_commit") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree") != PREREGISTRATION_TREE
        or value.get("tracked_worktree_clean_before_attempt") is not True
    ):
        raise CountingThresholdSweepV2Error("stored v2 execution identity differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, _git("rev-parse", "HEAD")],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        raise CountingThresholdSweepV2Error("stored v2 execution commit is not current ancestor")
    if _git("rev-parse", f"{commit}^{{tree}}") != value.get("execution_tree"):
        raise CountingThresholdSweepV2Error("stored v2 execution tree differs")
    files = _execution_files()
    if value.get("files") != files or value.get("files_sha256") != hashlib.sha256(
        canonical_json_bytes(files)
    ).hexdigest():
        raise CountingThresholdSweepV2Error("stored v2 execution source differs")


def _input_digest(contract_value: Mapping[str, Any]) -> str:
    inputs = contract_value.get("fixed_inputs")
    if type(inputs) is not dict:
        raise CountingThresholdSweepV2Error("v2 contract inputs differ")
    return hashlib.sha256(canonical_json_bytes(inputs)).hexdigest()


def verify_input_metadata(*, require_clean: bool) -> SweepMetadata:
    from agent_tool_reliability.models import probe_training_v2 as probe_core

    contract_value = contract.verify()
    execution = capture_execution(require_clean=require_clean)
    _, runtime = probe_core.verify_probe_v2_metadata_context()
    return SweepMetadata(
        contract_value=contract_value,
        execution=execution,
        runtime=runtime,
        inputs_sha256=_input_digest(contract_value),
    )


def _attempt_marker(metadata: SweepMetadata) -> dict[str, Any]:
    return _with_semantic({
        "attempt_number": 1,
        "automatic_retry_after_marker": False,
        "contract_file_sha256": sha256_file(contract.CONTRACT_PATH),
        "contract_semantic_sha256": metadata.contract_value["semantic_sha256"],
        "execution": dict(metadata.execution),
        "fixed_inputs_sha256": metadata.inputs_sha256,
        "runtime_identity": dict(metadata.runtime),
        "scope": ATTEMPT_SCOPE,
        "status": "v2-checkpoint-feature-read-and-threshold-replay-boundary-armed",
        "v1_retry_performed": False,
    })


def load_counting_inputs() -> tuple[SweepInputRow, ...]:
    rows = v1.load_counting_inputs()
    contract.verify()
    return rows


def _verify_probe_handoff(context: Any, probe_artifacts: Any) -> Any:
    verification = probe_artifacts.build_probe_v2_training_verification_context()
    probe_artifacts.verify_probe_training_evidence_structural(
        paths=probe_artifacts.ProbeTrainingArtifactPaths.production(),
        dataset=context.dataset,
        anchors=verification.execution_anchors,
        policy=probe_artifacts.PRODUCTION_ARTIFACT_POLICY,
    )
    return verification


def _evaluate_rows(
    metadata: SweepMetadata,
    input_rows: Sequence[SweepInputRow],
    authorization: object,
) -> tuple[tuple[SweepRow, ...], Mapping[str, Any]]:
    paths = SweepPaths.production()
    if authorization is _PRODUCTION_AUTHORIZATION:
        marker = paths.candidate / ATTEMPT_NAME
        if (
            not marker.is_file() or marker.is_symlink()
            or _load_json(marker, "threshold v2 attempt marker") != _attempt_marker(metadata)
        ):
            raise CountingThresholdSweepV2Error("durable threshold v2 marker is not armed")
    elif authorization is _REPLAY_AUTHORIZATION:
        if _inspect_state(paths) != "skip":
            raise CountingThresholdSweepV2Error("completed v2 outputs are required for replay")
    else:
        raise CountingThresholdSweepV2Error("production threshold v2 authorization differs")

    from agent_tool_reliability.models import probe_training_artifacts_v2 as probe_artifacts
    from agent_tool_reliability.models import probe_training_v2 as probe_core

    context = probe_core.verify_production_probe_context()
    _verify_probe_handoff(context, probe_artifacts)
    validation = context.dataset.validation
    indices = [
        index for index, environment in enumerate(validation.environments)
        if environment == "CountingEnv"
    ]
    if len(indices) != 55:
        raise CountingThresholdSweepV2Error("validation CountingEnv population differs")
    if [validation.task_ids[index] for index in indices] != [row.task_id for row in input_rows]:
        raise CountingThresholdSweepV2Error("CountingEnv ID order differs")
    for index, row in zip(indices, input_rows, strict=True):
        if int(validation.labels[index]) != row.label or validation.difficulties[index] != row.difficulty:
            raise CountingThresholdSweepV2Error("CountingEnv label metadata differs")
    arrays = v1._load_checkpoint_arrays()
    hidden = np.ascontiguousarray(validation.hidden_states[indices], dtype=np.float32)
    flattened = probe_core.flatten_hidden_states(hidden)
    scaled = (flattened - arrays["scaler_mean"]) / arrays["scaler_scale"]
    logits = scaled @ arrays["candidate_coefficients"][4] + float(
        arrays["candidate_intercepts"][4]
    )
    probabilities = v1._stable_sigmoid(logits)
    if not all(bool(np.isfinite(value).all()) for value in (scaled, logits, probabilities)):
        raise CountingThresholdSweepV2Error("replayed threshold v2 values are non-finite")
    rows = tuple(
        SweepRow(
            task_id=row.task_id,
            label=row.label,
            difficulty=row.difficulty,
            frozen_probe_prediction=row.probe_prediction,
            tool_correct=row.tool_correct,
            input_token_count=row.input_token_count,
            generated_token_count=row.generated_token_count,
            generation_seconds=row.generation_seconds,
            class_one_probability=float(probability),
        )
        for row, probability in zip(input_rows, probabilities, strict=True)
    )
    return rows, context.runtime


def _fatal_numeric_evaluate(
    metadata: SweepMetadata,
    input_rows: Sequence[SweepInputRow],
    authorization: object,
) -> tuple[tuple[SweepRow, ...], Mapping[str, Any]]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                return _evaluate_rows(metadata, input_rows, authorization)
    except Warning as warning:
        raise CountingThresholdSweepV2Error(
            f"threshold v2 numeric path emitted fatal {type(warning).__name__}"
        ) from None
    except FloatingPointError as error:
        raise CountingThresholdSweepV2Error(
            "threshold v2 numeric path raised floating-point error"
        ) from error


def _contract_reference(metadata: SweepMetadata) -> dict[str, Any]:
    return {
        "file_sha256": sha256_file(contract.CONTRACT_PATH),
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
        "semantic_sha256": metadata.contract_value["semantic_sha256"],
    }


def build_report(
    rows: Sequence[SweepRow], metadata: SweepMetadata, runtime: Mapping[str, Any]
) -> dict[str, Any]:
    input_rows = tuple(
        SweepInputRow(
            task_id=row.task_id,
            label=row.label,
            difficulty=row.difficulty,
            probe_prediction=row.frozen_probe_prediction,
            tool_correct=row.tool_correct,
            input_token_count=row.input_token_count,
            generated_token_count=row.generated_token_count,
            generation_seconds=row.generation_seconds,
        )
        for row in rows
    )
    return _with_semantic({
        "artifact_namespace": "phase5-counting-threshold-sweep-v2",
        "boundaries": {
            **v1._REPORT_BOUNDARIES,
            "v1_retry_performed": False,
        },
        "contract": _contract_reference(metadata),
        "dataset": _dataset_anchor(input_rows),
        "execution": dict(metadata.execution),
        "fixed_inputs_sha256": metadata.inputs_sha256,
        "metrics": compute_sweep(rows),
        "records": [row.to_dict() for row in rows],
        "runtime_identity": dict(runtime),
        "scope": REPORT_SCOPE,
        "status": "complete",
    })


def _fatal_build_report(
    rows: Sequence[SweepRow], metadata: SweepMetadata, runtime: Mapping[str, Any]
) -> dict[str, Any]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return build_report(rows, metadata, runtime)
    except Warning as warning:
        raise CountingThresholdSweepV2Error(
            f"threshold v2 metric path emitted fatal {type(warning).__name__}"
        ) from None


_REPORT_BOUNDARIES = {**v1._REPORT_BOUNDARIES, "v1_retry_performed": False}


def _validate_report_structural(
    value: Any, *, validate_execution: bool = True
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "artifact_namespace", "boundaries", "contract", "dataset", "execution",
        "fixed_inputs_sha256", "metrics", "records", "runtime_identity", "scope",
        "semantic_sha256", "status",
    }:
        raise CountingThresholdSweepV2Error("threshold v2 report schema differs")
    if (
        value.get("artifact_namespace") != "phase5-counting-threshold-sweep-v2"
        or value.get("scope") != REPORT_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != semantic_sha256(value)
        or value.get("boundaries") != _REPORT_BOUNDARIES
    ):
        raise CountingThresholdSweepV2Error("threshold v2 report identity differs")
    records = value.get("records")
    metrics = value.get("metrics")
    if type(records) is not list or len(records) != 55 or type(metrics) is not dict:
        raise CountingThresholdSweepV2Error("threshold v2 report payload differs")
    rows = tuple(_row_from_json(item) for item in records)
    if len({row.task_id for row in rows}) != 55:
        raise CountingThresholdSweepV2Error("threshold v2 row identity differs")
    input_rows = tuple(
        SweepInputRow(
            task_id=row.task_id,
            label=row.label,
            difficulty=row.difficulty,
            probe_prediction=row.frozen_probe_prediction,
            tool_correct=row.tool_correct,
            input_token_count=row.input_token_count,
            generated_token_count=row.generated_token_count,
            generation_seconds=row.generation_seconds,
        )
        for row in rows
    )
    if value.get("dataset") != _dataset_anchor(input_rows):
        raise CountingThresholdSweepV2Error("threshold v2 report dataset differs")
    _validate_metrics_schema(metrics, assigned=55)
    expected_metrics = compute_sweep(rows)
    if metrics != expected_metrics:
        raise CountingThresholdSweepV2Error("threshold v2 report metric algebra differs")
    if validate_execution:
        from agent_tool_reliability.models import probe_training_v2 as probe_core

        current_contract = contract.verify()
        if value.get("contract") != {
            "file_sha256": sha256_file(contract.CONTRACT_PATH),
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
            "semantic_sha256": current_contract["semantic_sha256"],
        } or value.get("fixed_inputs_sha256") != _input_digest(current_contract):
            raise CountingThresholdSweepV2Error("threshold v2 report contract input differs")
        _, current_runtime = probe_core.verify_probe_v2_metadata_context()
        if value.get("runtime_identity") != current_runtime:
            raise CountingThresholdSweepV2Error("threshold v2 report runtime differs")
        _validate_execution(value.get("execution"))
    return dict(value)


def build_tracked_result(
    report: Mapping[str, Any], report_path: Path, root: Path
) -> dict[str, Any]:
    value = _with_semantic({
        "artifact_namespace": report["artifact_namespace"],
        "boundaries": report["boundaries"],
        "contract": report["contract"],
        "dataset": report["dataset"],
        "execution": report["execution"],
        "fixed_inputs_sha256": report["fixed_inputs_sha256"],
        "metrics": report["metrics"],
        "result": {
            "file_sha256": sha256_file(report_path),
            "relative_path": report_path.relative_to(root).as_posix(),
            "semantic_sha256": report["semantic_sha256"],
            "size_bytes": report_path.stat().st_size,
        },
        "runtime_identity": report["runtime_identity"],
        "scope": TRACKED_SCOPE,
        "status": "complete",
    })
    _walk_tracked(value)
    return value


def validate_tracked_result(
    value: Any, report: Mapping[str, Any], report_path: Path, root: Path
) -> dict[str, Any]:
    expected = build_tracked_result(report, report_path, root)
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise CountingThresholdSweepV2Error("tracked threshold v2 result differs")
    _walk_tracked(value)
    return dict(value)


def _inspect_state(paths: SweepPaths) -> str:
    evidence_candidate = paths.tracked_result.with_name(f".{paths.tracked_result.name}.candidate")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise CountingThresholdSweepV2Error("threshold v2 candidate/orphan blocks retry")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise CountingThresholdSweepV2Error("tracked threshold v2 candidate blocks recovery")
    final = paths.final.exists() or paths.final.is_symlink()
    tracked = paths.tracked_result.exists() or paths.tracked_result.is_symlink()
    if not final and not tracked:
        return "start"
    if final and not tracked:
        return "finalize-result"
    if not final and tracked:
        raise CountingThresholdSweepV2Error("tracked threshold v2 result exists without final")
    return "skip"


def _load_final(paths: SweepPaths) -> dict[str, Any]:
    if (
        not paths.final.is_dir() or paths.final.is_symlink()
        or {item.name for item in paths.final.iterdir()} != {REPORT_NAME}
    ):
        raise CountingThresholdSweepV2Error("threshold v2 final inventory differs")
    return _validate_report_structural(
        _load_json(paths.final / REPORT_NAME, "threshold v2 report"),
        validate_execution=paths.root.absolute() == PROJECT_ROOT.absolute(),
    )


def _write_tracked(paths: SweepPaths, value: Mapping[str, Any]) -> None:
    paths.tracked_result.parent.mkdir(parents=True, exist_ok=True)
    candidate = paths.tracked_result.with_name(f".{paths.tracked_result.name}.candidate")
    _write_exclusive(candidate, pretty_json_bytes(value))
    _publish_file(candidate, paths.tracked_result)
    candidate.unlink()
    _fsync_dir(paths.tracked_result.parent)


def _summary(
    action: str,
    report: Mapping[str, Any],
    tracked: Mapping[str, Any],
    paths: SweepPaths,
    *,
    prediction: bool,
    metric: bool,
) -> SweepSummary:
    return SweepSummary(
        action=action,
        assigned_count=report["dataset"]["assigned_count"],
        report_file_sha256=sha256_file(paths.final / REPORT_NAME),
        report_semantic_sha256=report["semantic_sha256"],
        tracked_file_sha256=sha256_file(paths.tracked_result),
        tracked_semantic_sha256=tracked["semantic_sha256"],
        prediction_replay_performed=prediction,
        metric_evaluation_performed=metric,
    )


def verify_outputs(*, action: str = "verified") -> SweepSummary:
    paths = SweepPaths.production()
    if _inspect_state(paths) != "skip":
        raise CountingThresholdSweepV2Error("completed threshold v2 outputs are missing")
    report = _load_final(paths)
    tracked = validate_tracked_result(
        _load_json(paths.tracked_result, "tracked threshold v2 result"),
        report,
        paths.final / REPORT_NAME,
        paths.root,
    )
    return _summary(action, report, tracked, paths, prediction=False, metric=False)


def strict_replay() -> SweepSummary:
    paths = SweepPaths.production()
    if _inspect_state(paths) != "skip":
        raise CountingThresholdSweepV2Error("completed threshold v2 outputs are missing")
    stored = _load_final(paths)
    current = verify_input_metadata(require_clean=False)
    metadata = SweepMetadata(
        contract_value=current.contract_value,
        execution=stored["execution"],
        runtime=current.runtime,
        inputs_sha256=current.inputs_sha256,
    )
    input_rows = load_counting_inputs()
    rows, runtime = _fatal_numeric_evaluate(metadata, input_rows, _REPLAY_AUTHORIZATION)
    expected = _fatal_build_report(rows, metadata, runtime)
    if canonical_json_bytes(expected) != canonical_json_bytes(stored):
        raise CountingThresholdSweepV2Error("strict threshold v2 replay differs")
    tracked = validate_tracked_result(
        _load_json(paths.tracked_result, "tracked threshold v2 result"),
        stored,
        paths.final / REPORT_NAME,
        paths.root,
    )
    return _summary("strict-replayed", stored, tracked, paths, prediction=True, metric=True)


def _write_failure(paths: SweepPaths, error: BaseException) -> None:
    if not paths.candidate.is_dir() or paths.candidate.is_symlink():
        return
    path = paths.candidate / FAILURE_NAME
    if path.exists() or path.is_symlink():
        return
    value = _with_semantic({
        "error_type": type(error).__name__,
        "raw_error_message_persisted": False,
        "scope": "phase5-qwen3-counting-threshold-sweep-failure-v2",
        "status": "terminal-after-marker",
        "v1_retry_performed": False,
    })
    try:
        _write_exclusive(path, pretty_json_bytes(value))
        _fsync_dir(paths.candidate)
    except Exception:
        pass


def run_production_transaction() -> SweepSummary:
    paths = SweepPaths.production()
    state = _inspect_state(paths)
    if state == "skip":
        return verify_outputs(action="skip")
    if state == "finalize-result":
        report = _load_final(paths)
        tracked = build_tracked_result(report, paths.final / REPORT_NAME, paths.root)
        _write_tracked(paths, tracked)
        return _summary("finalize-result", report, tracked, paths, prediction=False, metric=False)
    metadata = verify_input_metadata(require_clean=True)
    input_rows = load_counting_inputs()
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_dir(paths.candidate.parent)
    marker = _attempt_marker(metadata)
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    _fsync_dir(paths.candidate)
    try:
        rows, runtime = _fatal_numeric_evaluate(
            metadata, input_rows, _PRODUCTION_AUTHORIZATION
        )
        report = _fatal_build_report(rows, metadata, runtime)
        report_path = paths.candidate / REPORT_NAME
        _write_exclusive(report_path, pretty_json_bytes(report))
        _validate_report_structural(_load_json(report_path, "candidate threshold v2 report"))
        if _load_json(paths.candidate / ATTEMPT_NAME, "threshold v2 marker") != marker:
            raise CountingThresholdSweepV2Error("threshold v2 attempt marker changed")
        current = capture_execution(require_clean=True)
        if current != metadata.execution:
            raise CountingThresholdSweepV2Error("execution changed during threshold v2 sweep")
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_dir(paths.candidate)
        _rename_no_replace(paths.candidate, paths.final)
        _fsync_dir(paths.final.parent)
        final = _load_final(paths)
        tracked = build_tracked_result(final, paths.final / REPORT_NAME, paths.root)
        _write_tracked(paths, tracked)
        return _summary("sweep", final, tracked, paths, prediction=True, metric=True)
    except BaseException as error:
        _write_failure(paths, error)
        raise


def _validate_fixture_paths(paths: SweepPaths) -> None:
    project = PROJECT_ROOT.resolve()
    root = paths.root.resolve()
    if root == project or root in project.parents or project in root.parents:
        raise CountingThresholdSweepV2Error("fixture namespace overlaps project")


def run_fixture_transaction(
    paths: SweepPaths,
    rows: Sequence[SweepRow],
    *,
    crash_after_marker: bool = False,
) -> SweepSummary:
    _validate_fixture_paths(paths)
    state = _inspect_state(paths)
    if state == "skip":
        report = _load_final(paths)
        tracked = validate_tracked_result(
            _load_json(paths.tracked_result, "fixture tracked v2 result"),
            report,
            paths.final / REPORT_NAME,
            paths.root,
        )
        return _summary("skip", report, tracked, paths, prediction=False, metric=False)
    if state == "finalize-result":
        report = _load_final(paths)
        tracked = build_tracked_result(report, paths.final / REPORT_NAME, paths.root)
        _write_tracked(paths, tracked)
        return _summary("finalize-result", report, tracked, paths, prediction=False, metric=False)
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_dir(paths.candidate.parent)
    marker = _with_semantic({"scope": ATTEMPT_SCOPE, "status": "fixture-v2-boundary-armed"})
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    _fsync_dir(paths.candidate)
    if crash_after_marker:
        raise CountingThresholdSweepV2Error("injected v2 fixture crash")
    execution = {
        "execution_commit": "0" * 40,
        "execution_tree": "0" * 40,
        "files": {},
        "files_sha256": hashlib.sha256(canonical_json_bytes({})).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }
    metadata = SweepMetadata(
        contract_value={"semantic_sha256": "0" * 64},
        execution=execution,
        runtime={"fixture": True},
        inputs_sha256="0" * 64,
    )
    report = build_report(rows, metadata, {"fixture": True})
    _write_exclusive(paths.candidate / REPORT_NAME, pretty_json_bytes(report))
    _validate_report_structural(report, validate_execution=False)
    (paths.candidate / ATTEMPT_NAME).unlink()
    _fsync_dir(paths.candidate)
    _rename_no_replace(paths.candidate, paths.final)
    _fsync_dir(paths.final.parent)
    tracked = build_tracked_result(report, paths.final / REPORT_NAME, paths.root)
    _write_tracked(paths, tracked)
    return _summary("sweep", report, tracked, paths, prediction=True, metric=True)
