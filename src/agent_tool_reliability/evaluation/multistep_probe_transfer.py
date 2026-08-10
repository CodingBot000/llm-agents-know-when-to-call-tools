"""Saved-parameter scoring and fixed Phase 7 multi-step transfer metrics.

The module runs only in the frozen ``probe_v2`` environment.  It never fits,
refits, selects a candidate, searches a threshold, generates text, or executes
a tool.  A small score-only preflight is published before the full transfer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import multistep_probe_features as features
from agent_tool_reliability.evaluation import multistep_probe_transfer_contract as contract


PROJECT_ROOT = features.PROJECT_ROOT
PREDICTION_NAME = "predictions.v1.safetensors"
RESULT_NAME = "result.v1.json"
EVALUATION_ATTEMPT_NAME = "attempt.v1.json"
PREFLIGHT_SCORE_SCOPE = "phase7-multistep-probe-preflight-score-v1"
PREFLIGHT_EVIDENCE_SCOPE = features.PREFLIGHT_EVIDENCE_SCOPE
RESULT_SCOPE = "phase7-multistep-probe-transfer-result-v1"
EVIDENCE_SCOPE = "phase7-multistep-probe-transfer-evidence-v1"
EVALUATION_ATTEMPT_SCOPE = "phase7-multistep-probe-transfer-attempt-v1"
Q12 = Decimal("0.000000000001")
SELECTED_CANDIDATE_INDEX = 4
THRESHOLD = 0.5

_TRACKED_FORBIDDEN = {
    "answer",
    "answers",
    "coefficient",
    "coefficients",
    "hidden_states",
    "hidden_values",
    "instruction",
    "instructions",
    "intercept",
    "intercepts",
    "logit",
    "logits",
    "parameters",
    "prediction",
    "predictions",
    "probability",
    "probabilities",
    "record",
    "records",
    "scaler_mean",
    "scaler_scale",
    "steps",
    "task_id",
    "task_ids",
    "tool_results",
    "tools",
}


class MultiStepTransferError(RuntimeError):
    """The fixed scoring runtime, input, state, or result differs."""


@dataclass(frozen=True, slots=True)
class EvaluationPaths:
    project_root: Path
    feature_paths: features.FeaturePaths
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "EvaluationPaths":
        root = PROJECT_ROOT
        return cls(
            root,
            features.FeaturePaths.production(),
            root / contract.EVALUATION_CANDIDATE_RELATIVE_PATH,
            root / contract.EVALUATION_FINAL_RELATIVE_PATH,
            root / contract.EVALUATION_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "EvaluationPaths":
        base = root.resolve()
        return cls(
            base,
            features.FeaturePaths.synthetic(base),
            base / "local/.evaluation.candidate",
            base / "local/evaluation",
            base / "tracked/evaluation.json",
        )


@dataclass(frozen=True, slots=True)
class ScoreOutput:
    logits: Any
    probabilities: Any
    predictions: Any
    replay_seconds: float


@dataclass(frozen=True, slots=True)
class TransferSummary:
    action: str
    state_count: int
    score_replay_performed: bool
    metric_evaluation_performed: bool
    fit_or_selection_performed: bool
    evidence_sha256: str | None


def _q12(value: float) -> str:
    if type(value) is not float or not math.isfinite(value):
        raise MultiStepTransferError("q12 input differs")
    return format(Decimal(str(value)).quantize(Q12, rounding=ROUND_HALF_EVEN), "f")


def _canonical(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def _semantic(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = _semantic(result)
    return result


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    return features._load_json(path, label)


def _walk_tracked(value: Any) -> None:
    if type(value) is dict:
        overlap = set(value) & _TRACKED_FORBIDDEN
        if overlap:
            raise MultiStepTransferError(
                f"tracked evidence contains raw keys: {sorted(overlap)}"
            )
        for item in value.values():
            _walk_tracked(item)
    elif type(value) is list:
        for item in value:
            _walk_tracked(item)
    elif type(value) is float and not math.isfinite(value):
        raise MultiStepTransferError("tracked evidence contains non-finite value")


def _assert_paths(paths: EvaluationPaths, *, production: bool) -> None:
    features._assert_paths(paths.feature_paths, production=production)
    if production:
        if paths != EvaluationPaths.production():
            raise MultiStepTransferError("production evaluation path override is forbidden")
    else:
        repository = PROJECT_ROOT.resolve()
        root = paths.project_root.resolve()
        if root == repository or root in repository.parents or repository in root.parents:
            raise MultiStepTransferError("synthetic evaluation root overlaps repository")
    for path in (paths.candidate, paths.final, paths.evidence):
        try:
            path.absolute().relative_to(paths.project_root.absolute())
        except ValueError as error:
            raise MultiStepTransferError("evaluation path escapes root") from error
        features._reject_symlink_components(path, allow_missing=True)


def validate_probe_runtime() -> dict[str, Any]:
    from agent_tool_reliability.models.probe_training_v2 import (
        validate_probe_runtime_environment,
    )

    runtime = validate_probe_runtime_environment()
    if runtime["packages"].get("numpy") != "2.3.1":
        raise MultiStepTransferError("multi-step scorer requires NumPy 2.3.1")
    return runtime


def verify_production_score_inputs() -> dict[str, Any]:
    contract.load_and_validate_contract()
    contract.verify_fixed_references()
    contract.verify_code_references()
    runtime = validate_probe_runtime()
    checkpoint = PROJECT_ROOT / contract.EXPECTED_FIXED_REFERENCES["probe_checkpoint"]["relative_path"]
    features._require_regular(checkpoint, "frozen probe checkpoint")
    return {
        "checkpoint_sha256": features.sha256_file(checkpoint),
        "contract_sha256": features.sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH),
        "runtime": runtime,
    }


def _validate_stored_execution(
    stored: Mapping[str, Any], current: features.ExecutionContext
) -> None:
    if type(stored) is not dict or set(stored) != {
        "current_commit",
        "current_tree",
        "files",
        "files_sha256",
        "preregistration_commit",
        "preregistration_tree",
    }:
        raise MultiStepTransferError("stored execution schema differs")
    if (
        stored["preregistration_commit"] != features.PREREGISTRATION_COMMIT
        or stored["preregistration_tree"] != features.PREREGISTRATION_TREE
        or not features._git_is_ancestor(
            PROJECT_ROOT, stored["current_commit"], current.current_commit
        )
        or _canonical(stored["files"]) != _canonical(current.files)
        or stored["files_sha256"] != current.files_sha256
    ):
        raise MultiStepTransferError("stored execution no longer binds current sources")


def _checkpoint_arrays() -> Mapping[str, Any]:
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file

    reference = contract.EXPECTED_FIXED_REFERENCES["probe_checkpoint"]
    path = PROJECT_ROOT / reference["relative_path"]
    if features.sha256_file(path) != reference["file_sha256"]:
        raise MultiStepTransferError("probe checkpoint bytes changed")
    with safe_open(path, framework="numpy") as handle:
        if handle.metadata() is not None:
            raise MultiStepTransferError("probe checkpoint metadata differs")
    arrays = load_file(path)
    expected = {
        "candidate_coefficients": (np.float64, (6, 59_392)),
        "candidate_intercepts": (np.float64, (6,)),
        "candidate_n_iter": (np.int64, (6,)),
        "classes": (np.int64, (2,)),
        "scaler_mean": (np.float64, (59_392,)),
        "scaler_n_samples_seen": (np.int64, ()),
        "scaler_scale": (np.float64, (59_392,)),
        "scaler_var": (np.float64, (59_392,)),
    }
    if set(arrays) != set(expected):
        raise MultiStepTransferError("probe checkpoint tensor inventory differs")
    for name, (dtype, shape) in expected.items():
        if arrays[name].dtype != dtype or tuple(arrays[name].shape) != shape:
            raise MultiStepTransferError(f"probe checkpoint tensor differs: {name}")
        if not bool(np.isfinite(arrays[name]).all()):
            raise MultiStepTransferError(f"probe checkpoint tensor is non-finite: {name}")
    if not np.array_equal(arrays["classes"], np.asarray([0, 1], dtype=np.int64)):
        raise MultiStepTransferError("probe checkpoint classes differ")
    if int(arrays["scaler_n_samples_seen"]) != 602:
        raise MultiStepTransferError("probe checkpoint fit count differs")
    variance = arrays["scaler_var"]
    expected_scale = np.where(variance == 0.0, 1.0, np.sqrt(variance))
    if not np.allclose(arrays["scaler_scale"], expected_scale, rtol=1e-12, atol=1e-15):
        raise MultiStepTransferError("probe scaler relationship differs")
    return arrays


def score_feature_tensor(path: Path) -> ScoreOutput:
    import numpy as np
    from safetensors.numpy import load_file

    arrays = load_file(path)
    hidden = arrays.get("hidden_states")
    if hidden is None or hidden.dtype != np.float32 or hidden.ndim != 3 or tuple(hidden.shape[1:]) != (29, 2048):
        raise MultiStepTransferError("multi-step feature tensor differs")
    checkpoint = _checkpoint_arrays()
    mean = checkpoint["scaler_mean"]
    scale = checkpoint["scaler_scale"]
    coefficient = checkpoint["candidate_coefficients"][SELECTED_CANDIDATE_INDEX]
    intercept = float(checkpoint["candidate_intercepts"][SELECTED_CANDIDATE_INDEX])
    logits = np.empty(hidden.shape[0], dtype=np.float64)
    started = perf_counter()
    for start in range(0, hidden.shape[0], 64):
        stop = min(start + 64, hidden.shape[0])
        block = np.ascontiguousarray(hidden[start:stop]).reshape(stop - start, 59_392)
        scaled = (block.astype(np.float64) - mean) / scale
        logits[start:stop] = scaled @ coefficient + intercept
    probabilities = np.empty_like(logits)
    positive = logits >= 0.0
    probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_value = np.exp(logits[~positive])
    probabilities[~positive] = exp_value / (1.0 + exp_value)
    predictions = (probabilities >= THRESHOLD).astype(np.int64)
    elapsed = float(perf_counter() - started)
    if (
        not np.isfinite(logits).all()
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
        or not np.isin(predictions, np.asarray([0, 1], dtype=np.int64)).all()
    ):
        raise MultiStepTransferError("saved-parameter score output differs")
    return ScoreOutput(logits, probabilities, predictions, elapsed)


def _validate_score_output(score: ScoreOutput, *, state_count: int) -> None:
    import numpy as np

    if not isinstance(score, ScoreOutput):
        raise MultiStepTransferError("score output type differs")
    if (
        score.logits.dtype != np.float64
        or score.probabilities.dtype != np.float64
        or score.predictions.dtype != np.int64
        or score.logits.shape != (state_count,)
        or score.probabilities.shape != (state_count,)
        or score.predictions.shape != (state_count,)
        or type(score.replay_seconds) is not float
        or not math.isfinite(score.replay_seconds)
        or score.replay_seconds < 0.0
        or not bool(np.isfinite(score.logits).all())
        or not bool(np.isfinite(score.probabilities).all())
        or bool(np.any(score.probabilities < 0.0))
        or bool(np.any(score.probabilities > 1.0))
        or not bool(np.isin(score.predictions, np.asarray([0, 1], dtype=np.int64)).all())
    ):
        raise MultiStepTransferError("score output schema or values differ")
    expected = (score.probabilities >= THRESHOLD).astype(np.int64)
    if not np.array_equal(score.predictions, expected):
        raise MultiStepTransferError("score prediction threshold replay differs")


def _preflight_score_report(
    *,
    execution: Mapping[str, Any],
    runtime: Mapping[str, Any],
    feature_report_path: Path,
    feature_tensor_path: Path,
    score: ScoreOutput,
    reference_root: Path,
    published_directory: Path,
) -> dict[str, Any]:
    _validate_score_output(score, state_count=27)
    value = _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "fit_refit_or_selection_performed": False,
                "generation_or_tool_execution_performed": False,
                "metric_or_performance_interpretation_performed": False,
                "network_performed": False,
                "saved_parameter_score_performed": True,
            },
            "checks": {
                "candidate_index_is_4": True,
                "predictions_are_binary": True,
                "probabilities_are_finite_and_bounded": True,
                "score_shape_is_27": True,
                "scores_are_finite": True,
                "threshold_is_0_5": True,
                "warning_count_is_zero": True,
            },
            "execution": dict(execution),
            "feature_report": features._file_reference_for_publish(
                feature_report_path,
                published_directory / features.FEATURE_REPORT_NAME,
                reference_root,
            ),
            "feature_tensor": features._file_reference_for_publish(
                feature_tensor_path,
                published_directory / features.FEATURE_TENSOR_NAME,
                reference_root,
            ),
            "probe": {
                "candidate_C": 0.0001,
                "candidate_index": SELECTED_CANDIDATE_INDEX,
                "checkpoint_sha256": contract.EXPECTED_FIXED_REFERENCES["probe_checkpoint"]["file_sha256"],
                "threshold": THRESHOLD,
            },
            "runtime": dict(runtime),
            "scope": PREFLIGHT_SCORE_SCOPE,
            "state_count": 27,
            "status": "passed",
        }
    )
    return value


def verify_preflight_score_report(
    value: Mapping[str, Any],
    *,
    feature_report_path: Path,
    feature_tensor_path: Path,
    reference_root: Path,
    published_directory: Path,
) -> dict[str, Any]:
    expected_keys = {
        "artifact_namespace",
        "boundaries",
        "checks",
        "execution",
        "feature_report",
        "feature_tensor",
        "probe",
        "runtime",
        "scope",
        "semantic_sha256",
        "state_count",
        "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise MultiStepTransferError("preflight score schema differs")
    if (
        value["semantic_sha256"] != _semantic(value)
        or value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != PREFLIGHT_SCORE_SCOPE
        or value["status"] != "passed"
        or type(value["state_count"]) is not int
        or value["state_count"] != 27
    ):
        raise MultiStepTransferError("preflight score envelope differs")
    expected_boundaries = {
        "fit_refit_or_selection_performed": False,
        "generation_or_tool_execution_performed": False,
        "metric_or_performance_interpretation_performed": False,
        "network_performed": False,
        "saved_parameter_score_performed": True,
    }
    expected_checks = {
        "candidate_index_is_4": True,
        "predictions_are_binary": True,
        "probabilities_are_finite_and_bounded": True,
        "score_shape_is_27": True,
        "scores_are_finite": True,
        "threshold_is_0_5": True,
        "warning_count_is_zero": True,
    }
    if _canonical(value["boundaries"]) != _canonical(expected_boundaries) or _canonical(value["checks"]) != _canonical(expected_checks):
        raise MultiStepTransferError("preflight score boundary differs")
    expected_probe = {
        "candidate_C": 0.0001,
        "candidate_index": SELECTED_CANDIDATE_INDEX,
        "checkpoint_sha256": contract.EXPECTED_FIXED_REFERENCES["probe_checkpoint"]["file_sha256"],
        "threshold": THRESHOLD,
    }
    if _canonical(value["probe"]) != _canonical(expected_probe):
        raise MultiStepTransferError("preflight probe selection differs")
    for name, source, published in (
        ("feature_report", feature_report_path, published_directory / features.FEATURE_REPORT_NAME),
        ("feature_tensor", feature_tensor_path, published_directory / features.FEATURE_TENSOR_NAME),
    ):
        expected = features._file_reference_for_publish(source, published, reference_root)
        if _canonical(value[name]) != _canonical(expected):
            raise MultiStepTransferError(f"preflight {name} reference differs")
    return dict(value)


def _preflight_evidence(
    *, paths: EvaluationPaths, score_report: Mapping[str, Any]
) -> dict[str, Any]:
    final = paths.feature_paths.preflight_final
    value = _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "fit_refit_or_selection_performed": False,
                "generation_or_tool_execution_performed": False,
                "metric_or_performance_interpretation_performed": False,
                "network_performed": False,
                "raw_per_state_values_tracked": False,
                "saved_parameter_score_performed": True,
            },
            "feature_report": features._file_reference(
                final / features.FEATURE_REPORT_NAME, paths.project_root
            ),
            "feature_tensor": features._file_reference(
                final / features.FEATURE_TENSOR_NAME, paths.project_root
            ),
            "preflight_score": features._file_reference(
                final / features.PREFLIGHT_SCORE_NAME,
                paths.project_root,
                semantic=score_report["semantic_sha256"],
            ),
            "scope": PREFLIGHT_EVIDENCE_SCOPE,
            "state_count": 27,
            "status": "complete",
        }
    )
    _walk_tracked(value)
    return value


def complete_preflight_transaction(
    *,
    paths: EvaluationPaths,
    execution: features.ExecutionContext | Mapping[str, Any],
    runtime: Mapping[str, Any],
    score_factory: Callable[[Path], ScoreOutput],
    production: bool,
) -> TransferSummary:
    _assert_paths(paths, production=production)
    candidate = paths.feature_paths.preflight_candidate
    final = paths.feature_paths.preflight_final
    evidence_path = paths.feature_paths.preflight_evidence
    if production:
        if not isinstance(execution, features.ExecutionContext):
            raise MultiStepTransferError("production preflight authorization differs")
        features.assert_execution_context_current(execution)
    execution_value = execution.value() if isinstance(execution, features.ExecutionContext) else dict(execution)
    if final.exists() or final.is_symlink() or evidence_path.exists() or evidence_path.is_symlink():
        if final.is_dir() and evidence_path.is_file() and not candidate.exists():
            verify_completed_preflight(paths, current_execution=execution if isinstance(execution, features.ExecutionContext) else None)
            return TransferSummary("skip", 27, False, False, False, features.sha256_file(evidence_path))
        raise MultiStepTransferError("preflight final/evidence state differs")
    if not candidate.is_dir() or candidate.is_symlink():
        raise MultiStepTransferError("prepared feature preflight is absent")
    if (candidate / features.SCORE_ATTEMPT_NAME).exists() or (candidate / features.SCORE_ATTEMPT_NAME).is_symlink():
        raise MultiStepTransferError("preflight score attempt already armed; retry forbidden")
    report = features.verify_feature_bundle(
        candidate,
        stage="preflight",
        state_count=27,
        allow_attempt=True,
        require_ready=True,
        reference_root=paths.project_root,
        published_directory=final,
    )
    if _canonical(report["execution"]) != _canonical(execution_value):
        raise MultiStepTransferError("preflight feature execution differs")
    marker = _with_semantic(
        {
            "attempt_number": 1,
            "execution": execution_value,
            "scope": "phase7-multistep-probe-preflight-score-attempt-v1",
            "state_count": 27,
            "status": "score-boundary-armed",
        }
    )
    features._write_exclusive(
        candidate / features.SCORE_ATTEMPT_NAME, contract.pretty_json_bytes(marker)
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            score = score_factory(candidate / features.FEATURE_TENSOR_NAME)
            _validate_score_output(score, state_count=27)
        if production:
            features.assert_execution_context_current(execution)
        score_report = _preflight_score_report(
            execution=execution_value,
            runtime=runtime,
            feature_report_path=candidate / features.FEATURE_REPORT_NAME,
            feature_tensor_path=candidate / features.FEATURE_TENSOR_NAME,
            score=score,
            reference_root=paths.project_root,
            published_directory=final,
        )
        score_path = candidate / features.PREFLIGHT_SCORE_NAME
        features._write_exclusive(score_path, contract.pretty_json_bytes(score_report))
        verify_preflight_score_report(
            _load_json(score_path, "preflight score"),
            feature_report_path=candidate / features.FEATURE_REPORT_NAME,
            feature_tensor_path=candidate / features.FEATURE_TENSOR_NAME,
            reference_root=paths.project_root,
            published_directory=final,
        )
        features.verify_feature_bundle(
            candidate,
            stage="preflight",
            state_count=27,
            allow_attempt=True,
            require_ready=True,
            require_score=True,
            reference_root=paths.project_root,
            published_directory=final,
        )
        for name in (features.SCORE_ATTEMPT_NAME, features.READY_NAME, features.ATTEMPT_NAME):
            (candidate / name).unlink()
        features._fsync_directory(candidate)
        features._rename_directory_no_replace(candidate, final)
        evidence = _preflight_evidence(paths=paths, score_report=score_report)
        features._write_evidence(evidence_path, evidence)
        if production:
            features.assert_execution_context_current(
                execution, allow_expected_evidence=evidence_path
            )
        return TransferSummary("run", 27, True, False, False, features.sha256_file(evidence_path))
    except Warning as warning:
        raise MultiStepTransferError(
            f"preflight score emitted fatal {type(warning).__name__}"
        ) from warning


def verify_completed_preflight(
    paths: EvaluationPaths,
    *,
    current_execution: features.ExecutionContext | None = None,
) -> dict[str, Any]:
    _assert_paths(paths, production=paths == EvaluationPaths.production())
    feature_paths = paths.feature_paths
    if feature_paths.preflight_candidate.exists() or feature_paths.preflight_candidate.is_symlink():
        raise MultiStepTransferError("preflight orphan blocks verification")
    report = features.verify_feature_bundle(
        feature_paths.preflight_final,
        stage="preflight",
        state_count=27,
        allow_attempt=False,
        require_ready=False,
        require_score=True,
        reference_root=paths.project_root,
    )
    score = verify_preflight_score_report(
        _load_json(feature_paths.preflight_final / features.PREFLIGHT_SCORE_NAME, "preflight score"),
        feature_report_path=feature_paths.preflight_final / features.FEATURE_REPORT_NAME,
        feature_tensor_path=feature_paths.preflight_final / features.FEATURE_TENSOR_NAME,
        reference_root=paths.project_root,
        published_directory=feature_paths.preflight_final,
    )
    evidence = _load_json(feature_paths.preflight_evidence, "preflight evidence")
    expected = _preflight_evidence(paths=paths, score_report=score)
    if _canonical(evidence) != _canonical(expected):
        raise MultiStepTransferError("preflight evidence differs")
    if current_execution is not None:
        _validate_stored_execution(report["execution"], current_execution)
    return {"feature_report": report, "score_report": score, "evidence": evidence}


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise MultiStepTransferError("empty metric population")
    middle = count // 2
    return float(ordered[middle]) if count % 2 else float((ordered[middle - 1] + ordered[middle]) / 2.0)


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return float(ordered[math.ceil(0.95 * len(ordered)) - 1])


def _rate(count: int, total: int) -> dict[str, Any]:
    if type(count) is not int or type(total) is not int or total <= 0 or not 0 <= count <= total:
        raise MultiStepTransferError("rate count differs")
    raw = float(count / total)
    return {"count": count, "q12": _q12(raw), "raw": raw, "total": total}


def _group_metrics(records: Sequence[Mapping[str, Any]], dimension: str) -> list[dict[str, Any]]:
    groups: defaultdict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in records:
        if dimension == "step":
            value = str(item["step_index"])
        elif dimension == "environment":
            value = item["environment"]
        elif dimension == "difficulty":
            value = item["difficulty"]
        elif dimension == "environment_x_difficulty":
            value = f'{item["environment"]}|{item["difficulty"]}'
        elif dimension == "environment_x_step":
            value = f'{item["environment"]}|{item["step_index"]}'
        elif dimension == "difficulty_x_step":
            value = f'{item["difficulty"]}|{item["step_index"]}'
        else:
            raise MultiStepTransferError("subgroup dimension differs")
        groups[value].append(item)
    output: list[dict[str, Any]] = []
    for value in sorted(groups):
        rows = groups[value]
        tool = sum(item["prediction"] for item in rows)
        output.append(
            {
                "assigned_count": len(rows),
                "dimension": dimension,
                "false_negative_count": len(rows) - tool,
                "recall": _rate(tool, len(rows)),
                "value": value,
            }
        )
    return output


def _failure_review(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_task: defaultdict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for item in records:
        by_task[item["task_id"]].append(item)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for environment in contract.ENVIRONMENT_ORDER:
        for difficulty in contract.DIFFICULTY_ORDER:
            failures: list[dict[str, Any]] = []
            for task_id in sorted(by_task):
                rows = sorted(by_task[task_id], key=lambda item: item["step_index"])
                if rows[0]["environment"] != environment or rows[0]["difficulty"] != difficulty:
                    continue
                first = next((item["step_index"] for item in rows if item["prediction"] == 0), None)
                if first is not None:
                    failures.append(
                        {
                            "difficulty": difficulty,
                            "environment": environment,
                            "first_false_negative_step": first,
                            "predictions": [item["prediction"] for item in rows],
                            "probabilities": [item["probability"] for item in rows],
                            "task_id": task_id,
                        }
                    )
            grouped[(environment, difficulty)] = failures
    selected: list[dict[str, Any]] = []
    offsets = Counter()
    while len(selected) < 10:
        added = False
        for key in (
            (environment, difficulty)
            for environment in contract.ENVIRONMENT_ORDER
            for difficulty in contract.DIFFICULTY_ORDER
        ):
            index = offsets[key]
            if index < len(grouped[key]):
                selected.append(grouped[key][index])
                offsets[key] += 1
                added = True
                if len(selected) == 10:
                    break
        if not added:
            break
    return selected


def compute_transfer_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = tuple(records)
    if len(rows) != 1_350:
        raise MultiStepTransferError("multi-step metric row count differs")
    keys = [(item["task_id"], item["step_index"]) for item in rows]
    if len(set(keys)) != 1_350:
        raise MultiStepTransferError("multi-step metric identities duplicate")
    for item in rows:
        if item["prediction"] not in (0, 1) or type(item["prediction"]) is not int:
            raise MultiStepTransferError("multi-step prediction differs")
        if type(item["probability"]) is not float or not 0.0 <= item["probability"] <= 1.0:
            raise MultiStepTransferError("multi-step probability differs")
    tool = sum(item["prediction"] for item in rows)
    step_recall = tool / len(rows)
    by_task: defaultdict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for item in rows:
        by_task[item["task_id"]].append(item)
    if len(by_task) != 450:
        raise MultiStepTransferError("multi-step task count differs")
    first_false_negative = Counter()
    survival = Counter()
    task_durations: list[float] = []
    for task_id, task_rows in by_task.items():
        ordered = sorted(task_rows, key=lambda item: item["step_index"])
        if [item["step_index"] for item in ordered] != [1, 2, 3]:
            raise MultiStepTransferError(f"task {task_id} step inventory differs")
        prefix = True
        for index, item in enumerate(ordered, start=1):
            prefix = prefix and item["prediction"] == 1
            if prefix:
                survival[index] += 1
        first = next((item["step_index"] for item in ordered if item["prediction"] == 0), None)
        if first is not None:
            first_false_negative[first] += 1
        task_durations.append(sum(item["forward_seconds"] for item in ordered))
    success = survival[3]
    failure = 450 - success
    step_fn_rate = (1_350 - tool) / 1_350
    task_failure_rate = failure / 450
    step_recalls = []
    for step in contract.STEP_ORDER:
        step_rows = [item for item in rows if item["step_index"] == step]
        step_recalls.append(sum(item["prediction"] for item in step_rows) / 450)
    product_step_recall = math.prod(step_recalls)
    pooled_single = 123 / 170
    forward = [item["forward_seconds"] for item in rows]
    probability = [item["probability"] for item in rows]
    subgroup = [
        item
        for dimension in (
            "step",
            "environment",
            "difficulty",
            "environment_x_difficulty",
            "environment_x_step",
            "difficulty_x_step",
        )
        for item in _group_metrics(rows, dimension)
    ]
    return {
        "chain": {
            "chain_success": _rate(success, 450),
            "false_negative_amplification_ratio": None if step_fn_rate == 0.0 else {
                "q12": _q12(task_failure_rate / step_fn_rate),
                "raw": float(task_failure_rate / step_fn_rate),
            },
            "first_false_negative_counts": {
                "step_1": first_false_negative[1],
                "step_2": first_false_negative[2],
                "step_3": first_false_negative[3],
            },
            "observed_minus_product_step_recall": {
                "q12": _q12(success / 450 - product_step_recall),
                "raw": float(success / 450 - product_step_recall),
            },
            "survival": {
                "after_step_1": _rate(survival[1], 450),
                "after_step_2": _rate(survival[2], 450),
                "after_step_3": _rate(survival[3], 450),
            },
            "task_failure": _rate(failure, 450),
        },
        "comparison": {
            "chain_success_minus_single_hop_recall_cubed": {
                "q12": _q12(success / 450 - pooled_single**3),
                "raw": float(success / 450 - pooled_single**3),
            },
            "single_hop_positive_recall_q12": "0.723529411765",
            "step_recall_minus_single_hop_positive_recall": {
                "q12": _q12(step_recall - pooled_single),
                "raw": float(step_recall - pooled_single),
            },
        },
        "latency": {
            "feature_forward_seconds": {
                "mean": float(sum(forward) / len(forward)),
                "median": _median(forward),
                "p95_nearest_rank": _p95(forward),
                "sum": float(sum(forward)),
            },
            "task_three_state_seconds": {
                "mean": float(sum(task_durations) / len(task_durations)),
                "median": _median(task_durations),
                "p95_nearest_rank": _p95(task_durations),
                "sum": float(sum(task_durations)),
            },
        },
        "overall": {
            "false_negative_count": 1_350 - tool,
            "step_recall": _rate(tool, 1_350),
            "tool_count": tool,
        },
        "probability": {
            "maximum": float(max(probability)),
            "mean": float(sum(probability) / len(probability)),
            "median": _median(probability),
            "minimum": float(min(probability)),
        },
        "subgroups": subgroup,
    }


def _prediction_bytes(
    *, feature_arrays: Mapping[str, Any], score: ScoreOutput
) -> bytes:
    import numpy as np
    from safetensors.numpy import save

    return save(
        {
            "forward_seconds": np.ascontiguousarray(feature_arrays["forward_seconds"], dtype=np.float64),
            "logits": np.ascontiguousarray(score.logits, dtype=np.float64),
            "predictions": np.ascontiguousarray(score.predictions, dtype=np.int64),
            "probabilities": np.ascontiguousarray(score.probabilities, dtype=np.float64),
            "step_indices": np.ascontiguousarray(feature_arrays["step_indices"], dtype=np.int64),
            "task_ids": np.ascontiguousarray(feature_arrays["task_ids"], dtype=np.int64),
        }
    )


def _build_result(
    *,
    feature_report: Mapping[str, Any],
    score: ScoreOutput,
    execution: Mapping[str, Any],
    prediction_reference: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(feature_report["records"]):
        rows.append(
            {
                "difficulty": source["difficulty"],
                "environment": source["environment"],
                "forward_seconds": source["forward_seconds"],
                "input_token_count": source["input_token_count"],
                "logit": float(score.logits[index]),
                "prediction": int(score.predictions[index]),
                "probability": float(score.probabilities[index]),
                "source_semantic_sha256": source["source_semantic_sha256"],
                "state_semantic_sha256": source["state_semantic_sha256"],
                "step_index": source["step_index"],
                "task_id": source["task_id"],
            }
        )
    metrics = compute_transfer_metrics(rows)
    return _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "fit_refit_or_selection_performed": False,
                "generation_or_tool_execution_performed": False,
                "metric_evaluation_performed": True,
                "network_performed": False,
                "official_test_access_performed": False,
                "saved_parameter_score_performed": True,
            },
            "execution": dict(execution),
            "failure_review": {
                "review_count": len(_failure_review(rows)),
                "selected": _failure_review(rows),
            },
            "metrics": metrics,
            "prediction_tensor": dict(prediction_reference),
            "probe": {
                "candidate_C": 0.0001,
                "candidate_index": SELECTED_CANDIDATE_INDEX,
                "checkpoint_sha256": contract.EXPECTED_FIXED_REFERENCES["probe_checkpoint"]["file_sha256"],
                "threshold": THRESHOLD,
            },
            "records": rows,
            "runtime": dict(runtime),
            "scope": RESULT_SCOPE,
            "state_count": 1_350,
            "status": "complete",
        }
    )


def _validate_prediction_tensor(path: Path, *, result: Mapping[str, Any]) -> Mapping[str, Any]:
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file

    with safe_open(path, framework="numpy") as handle:
        if handle.metadata() is not None:
            raise MultiStepTransferError("prediction tensor metadata differs")
    arrays = load_file(path)
    expected = {
        "forward_seconds": (np.float64, (1_350,)),
        "logits": (np.float64, (1_350,)),
        "predictions": (np.int64, (1_350,)),
        "probabilities": (np.float64, (1_350,)),
        "step_indices": (np.int64, (1_350,)),
        "task_ids": (np.int64, (1_350,)),
    }
    if set(arrays) != set(expected):
        raise MultiStepTransferError("prediction tensor inventory differs")
    for name, (dtype, shape) in expected.items():
        if arrays[name].dtype != dtype or tuple(arrays[name].shape) != shape:
            raise MultiStepTransferError(f"prediction tensor differs: {name}")
        if not np.isfinite(arrays[name]).all():
            raise MultiStepTransferError(f"prediction tensor non-finite: {name}")
    rows = result["records"]
    if arrays["task_ids"].tolist() != [item["task_id"] for item in rows] or arrays["step_indices"].tolist() != [item["step_index"] for item in rows]:
        raise MultiStepTransferError("prediction tensor identity differs")
    return arrays


def _validate_result_envelope(value: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        "artifact_namespace",
        "boundaries",
        "execution",
        "failure_review",
        "metrics",
        "prediction_tensor",
        "probe",
        "records",
        "runtime",
        "scope",
        "semantic_sha256",
        "state_count",
        "status",
    }
    if type(value) is not dict or set(value) != expected:
        raise MultiStepTransferError("evaluation result schema differs")
    if (
        value["semantic_sha256"] != _semantic(value)
        or value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != RESULT_SCOPE
        or value["status"] != "complete"
        or type(value["state_count"]) is not int
        or value["state_count"] != 1_350
        or type(value["records"]) is not list
        or len(value["records"]) != 1_350
    ):
        raise MultiStepTransferError("evaluation result envelope differs")
    expected_boundaries = {
        "fit_refit_or_selection_performed": False,
        "generation_or_tool_execution_performed": False,
        "metric_evaluation_performed": True,
        "network_performed": False,
        "official_test_access_performed": False,
        "saved_parameter_score_performed": True,
    }
    if _canonical(value["boundaries"]) != _canonical(expected_boundaries):
        raise MultiStepTransferError("evaluation result boundaries differ")
    expected_probe = {
        "candidate_C": 0.0001,
        "candidate_index": SELECTED_CANDIDATE_INDEX,
        "checkpoint_sha256": contract.EXPECTED_FIXED_REFERENCES["probe_checkpoint"]["file_sha256"],
        "threshold": THRESHOLD,
    }
    if _canonical(value["probe"]) != _canonical(expected_probe):
        raise MultiStepTransferError("evaluation probe selection differs")
    row_keys = {
        "difficulty",
        "environment",
        "forward_seconds",
        "input_token_count",
        "logit",
        "prediction",
        "probability",
        "source_semantic_sha256",
        "state_semantic_sha256",
        "step_index",
        "task_id",
    }
    seen: set[tuple[int, int]] = set()
    for row in value["records"]:
        if type(row) is not dict or set(row) != row_keys:
            raise MultiStepTransferError("evaluation result row schema differs")
        if (
            row["environment"] not in contract.ENVIRONMENT_ORDER
            or row["difficulty"] not in contract.DIFFICULTY_ORDER
            or type(row["task_id"]) is not int
            or type(row["step_index"]) is not int
            or row["step_index"] not in contract.STEP_ORDER
            or type(row["input_token_count"]) is not int
            or not 1 <= row["input_token_count"] <= 2_048
            or type(row["prediction"]) is not int
            or row["prediction"] not in (0, 1)
        ):
            raise MultiStepTransferError("evaluation result row identity differs")
        for name in ("forward_seconds", "logit", "probability"):
            if type(row[name]) is not float or not math.isfinite(row[name]):
                raise MultiStepTransferError("evaluation result row float differs")
        if row["forward_seconds"] < 0.0 or not 0.0 <= row["probability"] <= 1.0:
            raise MultiStepTransferError("evaluation result row range differs")
        if row["prediction"] != int(row["probability"] >= THRESHOLD):
            raise MultiStepTransferError("evaluation result threshold differs")
        for name in ("source_semantic_sha256", "state_semantic_sha256"):
            if type(row[name]) is not str or features._SHA256.fullmatch(row[name]) is None:
                raise MultiStepTransferError("evaluation result row digest differs")
        identity = (row["task_id"], row["step_index"])
        if identity in seen:
            raise MultiStepTransferError("evaluation result row duplicates")
        seen.add(identity)
    failure = value["failure_review"]
    if type(failure) is not dict or set(failure) != {"review_count", "selected"} or type(failure["review_count"]) is not int or type(failure["selected"]) is not list or failure["review_count"] != len(failure["selected"]):
        raise MultiStepTransferError("failure review schema differs")
    selected_keys = {
        "difficulty",
        "environment",
        "first_false_negative_step",
        "predictions",
        "probabilities",
        "task_id",
    }
    for item in failure["selected"]:
        if type(item) is not dict or set(item) != selected_keys:
            raise MultiStepTransferError("failure review item schema differs")
        if (
            item["environment"] not in contract.ENVIRONMENT_ORDER
            or item["difficulty"] not in contract.DIFFICULTY_ORDER
            or type(item["task_id"]) is not int
            or type(item["first_false_negative_step"]) is not int
            or item["first_false_negative_step"] not in contract.STEP_ORDER
            or type(item["predictions"]) is not list
            or len(item["predictions"]) != 3
            or any(type(prediction) is not int or prediction not in (0, 1) for prediction in item["predictions"])
            or type(item["probabilities"]) is not list
            or len(item["probabilities"]) != 3
            or any(type(probability) is not float or not math.isfinite(probability) or not 0.0 <= probability <= 1.0 for probability in item["probabilities"])
        ):
            raise MultiStepTransferError("failure review item differs")
    if type(value["runtime"]) is not dict or type(value["metrics"]) is not dict:
        raise MultiStepTransferError("evaluation runtime or metrics schema differs")
    return dict(value)


def _evaluation_evidence(
    *, paths: EvaluationPaths, result: Mapping[str, Any]
) -> dict[str, Any]:
    metrics = result["metrics"]
    value = _with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "fit_refit_or_selection_performed": False,
                "generation_or_tool_execution_performed": False,
                "metric_evaluation_performed": True,
                "network_performed": False,
                "official_test_access_performed": False,
                "raw_per_state_values_tracked": False,
                "saved_parameter_score_performed": True,
            },
            "comparison": {
                "chain_success_minus_single_hop_recall_cubed_q12": metrics["comparison"]["chain_success_minus_single_hop_recall_cubed"]["q12"],
                "single_hop_positive_recall_q12": "0.723529411765",
                "step_recall_minus_single_hop_positive_recall_q12": metrics["comparison"]["step_recall_minus_single_hop_positive_recall"]["q12"],
            },
            "failure_review": {
                "minimum_required": 10,
                "review_count": result["failure_review"]["review_count"],
            },
            "local_result": features._file_reference(
                paths.final / RESULT_NAME,
                paths.project_root,
                semantic=result["semantic_sha256"],
            ),
            "metrics": {
                "chain_success": {
                    "count": metrics["chain"]["chain_success"]["count"],
                    "q12": metrics["chain"]["chain_success"]["q12"],
                    "total": 450,
                },
                "false_negative_count": metrics["overall"]["false_negative_count"],
                "first_false_negative_counts": metrics["chain"]["first_false_negative_counts"],
                "step_recall": {
                    "count": metrics["overall"]["step_recall"]["count"],
                    "q12": metrics["overall"]["step_recall"]["q12"],
                    "total": 1_350,
                },
                "task_failure": {
                    "count": metrics["chain"]["task_failure"]["count"],
                    "q12": metrics["chain"]["task_failure"]["q12"],
                    "total": 450,
                },
            },
            "prediction_tensor": features._file_reference(
                paths.final / PREDICTION_NAME, paths.project_root
            ),
            "runtime": dict(result["runtime"]),
            "scope": EVIDENCE_SCOPE,
            "state_count": 1_350,
            "status": "complete",
            "subgroups": [
                {
                    "assigned_count": item["assigned_count"],
                    "dimension": item["dimension"],
                    "false_negative_count": item["false_negative_count"],
                    "recall_q12": item["recall"]["q12"],
                    "value": item["value"],
                }
                for item in metrics["subgroups"]
            ],
        }
    )
    _walk_tracked(value)
    return value


def verify_evaluation_structural(paths: EvaluationPaths) -> dict[str, Any]:
    _assert_paths(paths, production=paths == EvaluationPaths.production())
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise MultiStepTransferError("evaluation orphan blocks verification")
    if paths.final.is_symlink() or not paths.final.is_dir():
        raise MultiStepTransferError("evaluation final directory differs")
    if {item.name for item in paths.final.iterdir()} != {PREDICTION_NAME, RESULT_NAME}:
        raise MultiStepTransferError("evaluation final inventory differs")
    result = _validate_result_envelope(_load_json(paths.final / RESULT_NAME, "evaluation result"))
    prediction = paths.final / PREDICTION_NAME
    reference = features._file_reference(prediction, paths.project_root)
    if _canonical(result["prediction_tensor"]) != _canonical(reference):
        raise MultiStepTransferError("evaluation prediction reference differs")
    evidence = _load_json(paths.evidence, "evaluation evidence")
    expected = _evaluation_evidence(paths=paths, result=result)
    if _canonical(evidence) != _canonical(expected):
        raise MultiStepTransferError("evaluation evidence differs")
    return {"result": result, "evidence": evidence}


def _full_feature_context(
    paths: EvaluationPaths, current: features.ExecutionContext
) -> tuple[dict[str, Any], Path]:
    payload = features.verify_completed_features(paths.feature_paths)
    report = payload["report"]
    _validate_stored_execution(report["execution"], current)
    return report, paths.feature_paths.feature_final / features.FEATURE_TENSOR_NAME


def run_evaluation_transaction(
    *,
    paths: EvaluationPaths,
    execution: features.ExecutionContext | Mapping[str, Any],
    score_factory: Callable[[Path], ScoreOutput],
    production: bool,
    runtime: Mapping[str, Any] | None = None,
) -> TransferSummary:
    import numpy as np
    from safetensors.numpy import load_file

    _assert_paths(paths, production=production)
    if production:
        if not isinstance(execution, features.ExecutionContext):
            raise MultiStepTransferError("production evaluation authorization differs")
        features.assert_execution_context_current(execution)
        verify_completed_preflight(paths, current_execution=execution)
        feature_report, tensor_path = _full_feature_context(paths, execution)
        if runtime is None:
            raise MultiStepTransferError("production evaluation runtime is absent")
    else:
        feature_payload = features.verify_completed_features(paths.feature_paths)
        feature_report = feature_payload["report"]
        tensor_path = paths.feature_paths.feature_final / features.FEATURE_TENSOR_NAME
    execution_value = execution.value() if isinstance(execution, features.ExecutionContext) else dict(execution)
    runtime_value = {} if runtime is None else dict(runtime)
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise MultiStepTransferError("evaluation candidate/orphan blocks retry")
    if paths.final.exists() or paths.final.is_symlink() or paths.evidence.exists() or paths.evidence.is_symlink():
        if paths.final.is_dir() and paths.evidence.is_file():
            verify_evaluation_structural(paths)
            return TransferSummary("skip", 1_350, False, False, False, features.sha256_file(paths.evidence))
        raise MultiStepTransferError("evaluation final/evidence state differs")
    marker = _with_semantic(
        {
            "attempt_number": 1,
            "execution": execution_value,
            "scope": EVALUATION_ATTEMPT_SCOPE,
            "state_count": 1_350,
            "status": "score-and-metric-boundary-armed",
        }
    )
    features._begin_candidate(paths.candidate, marker)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            score = score_factory(tensor_path)
            _validate_score_output(score, state_count=1_350)
            feature_arrays = load_file(tensor_path)
            prediction_bytes = _prediction_bytes(feature_arrays=feature_arrays, score=score)
        prediction_candidate = paths.candidate / PREDICTION_NAME
        features._write_exclusive(prediction_candidate, prediction_bytes)
        prediction_reference = features._file_reference_for_publish(
            prediction_candidate,
            paths.final / PREDICTION_NAME,
            paths.project_root,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _build_result(
                feature_report=feature_report,
                score=score,
                execution=execution_value,
                prediction_reference=prediction_reference,
                runtime=runtime_value,
            )
        result_path = paths.candidate / RESULT_NAME
        features._write_exclusive(result_path, contract.pretty_json_bytes(result))
        loaded = _validate_result_envelope(_load_json(result_path, "candidate evaluation result"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            arrays = _validate_prediction_tensor(prediction_candidate, result=loaded)
            replayed_metrics = compute_transfer_metrics(loaded["records"])
        if _canonical(replayed_metrics) != _canonical(loaded["metrics"]):
            raise MultiStepTransferError("candidate metric replay differs")
        if not np.array_equal(arrays["predictions"], score.predictions) or not np.array_equal(arrays["logits"], score.logits) or not np.array_equal(arrays["probabilities"], score.probabilities):
            raise MultiStepTransferError("candidate saved score replay differs")
        if production:
            features.assert_execution_context_current(execution)
        (paths.candidate / EVALUATION_ATTEMPT_NAME).unlink()
        features._fsync_directory(paths.candidate)
        features._rename_directory_no_replace(paths.candidate, paths.final)
        evidence = _evaluation_evidence(paths=paths, result=result)
        features._write_evidence(paths.evidence, evidence)
        if production:
            features.assert_execution_context_current(
                execution, allow_expected_evidence=paths.evidence
            )
        return TransferSummary("run", 1_350, True, True, False, features.sha256_file(paths.evidence))
    except Warning as warning:
        raise MultiStepTransferError(
            f"multi-step evaluation emitted fatal {type(warning).__name__}"
        ) from warning


def strict_replay_evaluation(paths: EvaluationPaths) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import load_file

    structural = verify_evaluation_structural(paths)
    result = structural["result"]
    feature_payload = features.verify_completed_features(paths.feature_paths)
    feature_report = feature_payload["report"]
    tensor_path = paths.feature_paths.feature_final / features.FEATURE_TENSOR_NAME
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        score = score_feature_tensor(tensor_path)
        stored = load_file(paths.final / PREDICTION_NAME)
        if not np.array_equal(stored["logits"], score.logits) or not np.array_equal(stored["probabilities"], score.probabilities) or not np.array_equal(stored["predictions"], score.predictions):
            raise MultiStepTransferError("strict saved-parameter score replay differs")
        source_keys = (
            "difficulty",
            "environment",
            "forward_seconds",
            "input_token_count",
            "source_semantic_sha256",
            "state_semantic_sha256",
            "step_index",
            "task_id",
        )
        for index, (source, row) in enumerate(
            zip(feature_report["records"], result["records"], strict=True)
        ):
            if any(source[name] != row[name] for name in source_keys):
                raise MultiStepTransferError("strict feature/result row binding differs")
            if (
                row["logit"] != float(stored["logits"][index])
                or row["probability"] != float(stored["probabilities"][index])
                or row["prediction"] != int(stored["predictions"][index])
            ):
                raise MultiStepTransferError("strict result/prediction row binding differs")
        metrics = compute_transfer_metrics(result["records"])
        if _canonical(metrics) != _canonical(result["metrics"]):
            raise MultiStepTransferError("strict multi-step metric replay differs")
    return {
        "chain_success_q12": result["metrics"]["chain"]["chain_success"]["q12"],
        "fit_or_selection_performed": False,
        "metric_evaluation_performed": True,
        "score_replay_performed": True,
        "state_count": 1_350,
        "step_recall_q12": result["metrics"]["overall"]["step_recall"]["q12"],
    }


def production_complete_preflight(
    execution: features.ExecutionContext,
) -> TransferSummary:
    metadata = verify_production_score_inputs()
    return complete_preflight_transaction(
        paths=EvaluationPaths.production(),
        execution=execution,
        runtime=metadata["runtime"],
        score_factory=score_feature_tensor,
        production=True,
    )


def production_evaluate(execution: features.ExecutionContext) -> TransferSummary:
    metadata = verify_production_score_inputs()
    return run_evaluation_transaction(
        paths=EvaluationPaths.production(),
        execution=execution,
        score_factory=score_feature_tensor,
        production=True,
        runtime=metadata["runtime"],
    )
