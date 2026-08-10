"""Fixed paired validation comparison for the selected probe and native router."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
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
from typing import Any, Callable, Mapping, Sequence
import warnings

import numpy as np

from agent_tool_reliability.evaluation.probe_vs_native_comparison_contract import (
    ARTIFACT_NAMESPACE,
    CANDIDATE_RELATIVE_PATH,
    CONTRACT_PATH,
    EVIDENCE_RELATIVE_PATH,
    EXPECTED_REFERENCES,
    LOCAL_RESULT_RELATIVE_PATH,
    PROJECT_ROOT,
    canonical_json_bytes,
    semantic_sha256,
    sha256_file,
    verify_contract,
)
from agent_tool_reliability.models.probe_training_artifacts_v2 import (
    PRODUCTION_ARTIFACT_POLICY,
    _load_checkpoint,
)
from agent_tool_reliability.models.probe_training_v2 import (
    ProbeProductionContext,
    flatten_hidden_states,
    verify_production_probe_context,
)


PREREGISTRATION_COMMIT = "2d901ef31907d5b9b5ce1d56a14f9c3f6fce799e"
PREREGISTRATION_TREE = "7e702afddf396e2f6750799246591f740bae8a75"
EXECUTION_RELATIVE_PATHS = (
    "scripts/compare_probe_vs_native_validation.py",
    "src/agent_tool_reliability/evaluation/probe_vs_native_comparison.py",
)
REPORT_NAME = "comparison.v1.json"
ATTEMPT_NAME = "attempt.v1.json"
FAILURE_NAME = "failure.v1.json"
REPORT_SCOPE = "phase2-probe-vs-native-validation-result-v1"
EVIDENCE_SCOPE = "phase2-probe-vs-native-validation-evidence-v1"
ATTEMPT_SCOPE = "phase2-probe-vs-native-validation-attempt-v1"
NATIVE_REPORT = PROJECT_ROOT / EXPECTED_REFERENCES["native_report"]["relative_path"]
CHECKPOINT = PROJECT_ROOT / EXPECTED_REFERENCES["probe_checkpoint"]["relative_path"]
COMPACT_LABELS = PROJECT_ROOT / EXPECTED_REFERENCES["compact_labels"]["relative_path"]
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIXED_ENV = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_EVIDENCE_FORBIDDEN = frozenset(
    {
        "answer", "answers", "coefficients", "features", "hidden_states",
        "instruction", "instructions", "intercepts", "labels", "logits",
        "predictions", "probabilities", "prompts", "record", "records",
        "scaler_mean", "scaler_scale", "task_id", "task_ids",
    }
)


class ProbeVsNativeComparisonError(RuntimeError):
    """A fixed input, numerical boundary, or persisted result differs."""


@dataclass(frozen=True, slots=True)
class ComparisonPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls, root: Path = PROJECT_ROOT) -> "ComparisonPaths":
        base = root.absolute()
        return cls(
            root=base,
            candidate=base / CANDIDATE_RELATIVE_PATH,
            final=base / LOCAL_RESULT_RELATIVE_PATH,
            evidence=base / EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "ComparisonPaths":
        base = root.absolute()
        return cls(base, base / "local/.candidate", base / "local/final", base / "tracked/evidence.json")


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    task_id: int
    category: str
    environment: str
    difficulty: str
    label: int
    probe_prediction: int
    native_prediction: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProductionInputs:
    probe_context: ProbeProductionContext
    native_predictions: Mapping[int, int | None]
    execution: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ComparisonSummary:
    action: str
    numerical_prediction_performed: bool
    metric_evaluation_performed: bool
    fit_or_refit_performed: bool
    native_regeneration_performed: bool
    tool_execution_performed: bool
    report_file_sha256: str
    report_semantic_sha256: str
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    binary_label_count: int
    common_count: int


def pretty_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ProbeVsNativeComparisonError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise ProbeVsNativeComparisonError(f"{label} must be an object")
    return value


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _assert_below(root: Path, path: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ProbeVsNativeComparisonError(f"{label} escapes root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise ProbeVsNativeComparisonError(f"{label} contains a symlink")


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise ProbeVsNativeComparisonError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_dir(path.parent)


def _publish_file(candidate: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise ProbeVsNativeComparisonError("competing evidence exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise ProbeVsNativeComparisonError("competing evidence exists") from error
    _fsync_dir(destination.parent)


def _rename_no_replace(source: Path, destination: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or destination.exists():
                raise ProbeVsNativeComparisonError("competing final exists")
            raise ProbeVsNativeComparisonError(f"exclusive rename failed: errno={number}")
    else:
        if destination.exists() or destination.is_symlink():
            raise ProbeVsNativeComparisonError("competing final exists")
        os.rename(source, destination)


def _git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if check and completed.returncode != 0:
        raise ProbeVsNativeComparisonError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def capture_execution(*, require_clean: bool) -> dict[str, Any]:
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    if require_clean and _git("status", "--porcelain", "--untracked-files=all"):
        raise ProbeVsNativeComparisonError("comparison requires a clean worktree")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if ancestor.returncode != 0 or _git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise ProbeVsNativeComparisonError("execution is not a preregistration descendant")
    files: dict[str, Any] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        if not path.is_file() or _git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise ProbeVsNativeComparisonError("execution source is not tracked")
        existed = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        if existed.returncode == 0:
            raise ProbeVsNativeComparisonError("execution source existed before preregistration")
        files[relative] = {"file_sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": require_clean,
    }


def _validate_execution(value: Any) -> None:
    if type(value) is not dict or set(value) != {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    } or value.get("preregistration_commit") != PREREGISTRATION_COMMIT or value.get("preregistration_tree") != PREREGISTRATION_TREE or value.get("tracked_worktree_clean_before_attempt") is not True:
        raise ProbeVsNativeComparisonError("stored execution provenance differs")
    commit = value.get("execution_commit")
    if type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ProbeVsNativeComparisonError("stored execution commit differs")
    current = _git("rev-parse", "HEAD")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, current], cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    ).returncode != 0:
        raise ProbeVsNativeComparisonError("stored execution commit is not current ancestor")
    if _git("rev-parse", f"{commit}^{{tree}}") != value.get("execution_tree"):
        raise ProbeVsNativeComparisonError("stored execution tree differs")
    expected_files = {
        relative: {"file_sha256": sha256_file(PROJECT_ROOT / relative), "size_bytes": (PROJECT_ROOT / relative).stat().st_size}
        for relative in EXECUTION_RELATIVE_PATHS
    }
    if value.get("files") != expected_files or value.get("files_sha256") != hashlib.sha256(canonical_json_bytes(expected_files)).hexdigest():
        raise ProbeVsNativeComparisonError("stored execution source differs")


def _expected_report_inputs() -> dict[str, Any]:
    return {
        name: {
            "file_sha256": EXPECTED_REFERENCES[name]["file_sha256"],
            "relative_path": EXPECTED_REFERENCES[name]["relative_path"],
        }
        for name in (
            "compact_features", "compact_labels", "native_evidence", "native_report",
            "probe_checkpoint", "probe_evidence", "probe_report",
        )
    }


def _load_validation_metadata() -> tuple[tuple[int, ...], dict[int, dict[str, Any]]]:
    if sha256_file(COMPACT_LABELS) != EXPECTED_REFERENCES["compact_labels"]["file_sha256"]:
        raise ProbeVsNativeComparisonError("compact labels hash differs")
    document = _load_json(COMPACT_LABELS, "compact labels")
    records = document.get("records")
    if type(records) is not list:
        raise ProbeVsNativeComparisonError("compact label records differ")
    ordered: list[int] = []
    metadata: dict[int, dict[str, Any]] = {}
    for item in records:
        if type(item) is not dict or item.get("split") != "validation" or item.get("derived_tool_necessary") not in (0, 1):
            continue
        task_id = item.get("task_id")
        if type(task_id) is not int or task_id in metadata:
            raise ProbeVsNativeComparisonError("binary validation task identity differs")
        value = {
            "category": item.get("category"),
            "difficulty": item.get("difficulty"),
            "environment": item.get("environment"),
            "label": item.get("derived_tool_necessary"),
        }
        if (
            value["category"] not in {"computational_scale", "execution_reliability", "knowledge_boundaries"}
            or value["difficulty"] not in {"easy", "medium", "hard"}
            or value["environment"] not in {"CountingEnv", "DecodingEnv", "ListManipulationEnv"}
            or type(value["label"]) is not int
        ):
            raise ProbeVsNativeComparisonError("binary validation metadata differs")
        ordered.append(task_id)
        metadata[task_id] = value
    if len(ordered) != 167 or hashlib.sha256(canonical_json_bytes(ordered)).hexdigest() != "beeee9b69800e05975a73562a1deac375249f4ac52115934d98497e47f818fcb":
        raise ProbeVsNativeComparisonError("binary validation order differs")
    label_pairs = [{"label": metadata[task_id]["label"], "task_id": task_id} for task_id in ordered]
    if hashlib.sha256(canonical_json_bytes(label_pairs)).hexdigest() != "3dca0aa201fc9abb19420f2d277ea3574b4de02e16d128e30f4ab1b3adba29c8":
        raise ProbeVsNativeComparisonError("binary validation label pairs differ")
    return tuple(ordered), metadata


def _load_native_predictions() -> dict[int, int | None]:
    if sha256_file(NATIVE_REPORT) != EXPECTED_REFERENCES["native_report"]["file_sha256"]:
        raise ProbeVsNativeComparisonError("native report hash differs")
    report = _load_json(NATIVE_REPORT, "native report")
    if report.get("semantic_sha256") != semantic_sha256(report) or report.get("scope") != "phase2-qwen3-native-tool-choice-validation-result-v1":
        raise ProbeVsNativeComparisonError("native report envelope differs")
    records = report.get("records")
    if type(records) is not list or len(records) != 180:
        raise ProbeVsNativeComparisonError("native record count differs")
    result: dict[int, int | None] = {}
    for item in records:
        if type(item) is not dict:
            raise ProbeVsNativeComparisonError("native record schema differs")
        task_id = item.get("task_id")
        prediction = item.get("prediction")
        if type(task_id) is not int or task_id in result or prediction not in (0, 1, None) or type(prediction) is bool:
            raise ProbeVsNativeComparisonError("native record identity or prediction differs")
        result[task_id] = prediction
    if hashlib.sha256(canonical_json_bytes(list(result))).hexdigest() != "3a4237bde768e26c4d77324103611f1597a4d3b995327807fcb152ced444e077":
        raise ProbeVsNativeComparisonError("native record order differs")
    return result


def verify_production_inputs(*, require_clean: bool = True) -> ProductionInputs:
    verify_contract()
    observed_env = {name: os.environ.get(name) for name in _FIXED_ENV}
    if observed_env != _FIXED_ENV:
        raise ProbeVsNativeComparisonError(f"fixed environment differs: {observed_env}")
    execution = capture_execution(require_clean=require_clean)
    probe_context = verify_production_probe_context()
    native = _load_native_predictions()
    ids = set(probe_context.dataset.validation.task_ids)
    if len(ids) != 167 or not ids.issubset(native):
        raise ProbeVsNativeComparisonError("probe/native validation join differs")
    return ProductionInputs(probe_context, native, execution)


def _safe_div(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _binary_metrics(rows: Sequence[ComparisonRow], decision: str) -> dict[str, Any]:
    usable = [row for row in rows if getattr(row, decision) in (0, 1)]
    tn = sum(row.label == 0 and getattr(row, decision) == 0 for row in usable)
    fp = sum(row.label == 0 and getattr(row, decision) == 1 for row in usable)
    fn = sum(row.label == 1 and getattr(row, decision) == 0 for row in usable)
    tp = sum(row.label == 1 and getattr(row, decision) == 1 for row in usable)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    balanced = None if recall is None or specificity is None else (recall + specificity) / 2
    return {
        "count": len(usable),
        "accuracy": _safe_div(tn + tp, len(usable)),
        "balanced_accuracy": balanced,
        "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
        "precision": _safe_div(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
    }


def exact_mcnemar_two_sided(probe_only_correct: int, native_only_correct: int) -> float:
    if type(probe_only_correct) is not int or type(native_only_correct) is not int or probe_only_correct < 0 or native_only_correct < 0:
        raise ProbeVsNativeComparisonError("McNemar counts differ")
    total = probe_only_correct + native_only_correct
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, index) for index in range(min(probe_only_correct, native_only_correct) + 1))
    return min(1.0, 2.0 * tail / (2**total))


def compute_comparison(rows: Sequence[ComparisonRow]) -> dict[str, Any]:
    if len({row.task_id for row in rows}) != len(rows):
        raise ProbeVsNativeComparisonError("comparison task IDs differ")
    if any(type(row.label) is not int or row.label not in (0, 1) or type(row.probe_prediction) is not int or row.probe_prediction not in (0, 1) for row in rows):
        raise ProbeVsNativeComparisonError("comparison binary fields differ")
    common = [row for row in rows if row.native_prediction in (0, 1)]
    probe = _binary_metrics(common, "probe_prediction")
    native = _binary_metrics(common, "native_prediction")
    correctness = {
        "both_correct": 0,
        "probe_correct_native_wrong": 0,
        "probe_wrong_native_correct": 0,
        "both_wrong": 0,
    }
    decisions = {f"probe{a}_native{b}": 0 for a in (0, 1) for b in (0, 1)}
    for row in common:
        probe_correct = row.probe_prediction == row.label
        native_correct = row.native_prediction == row.label
        if probe_correct and native_correct:
            correctness["both_correct"] += 1
        elif probe_correct:
            correctness["probe_correct_native_wrong"] += 1
        elif native_correct:
            correctness["probe_wrong_native_correct"] += 1
        else:
            correctness["both_wrong"] += 1
        decisions[f"probe{row.probe_prediction}_native{row.native_prediction}"] += 1
    native_null = [row for row in rows if row.native_prediction is None]
    null_slice = {
        "count": len(native_null),
        "label_zero_count": sum(row.label == 0 for row in native_null),
        "label_one_count": sum(row.label == 1 for row in native_null),
        "probe_zero_count": sum(row.probe_prediction == 0 for row in native_null),
        "probe_one_count": sum(row.probe_prediction == 1 for row in native_null),
        "probe_correct_count": sum(row.probe_prediction == row.label for row in native_null),
        "probe_wrong_count": sum(row.probe_prediction != row.label for row in native_null),
    }
    p_value = exact_mcnemar_two_sided(
        correctness["probe_correct_native_wrong"], correctness["probe_wrong_native_correct"]
    )
    primary = {
        "common_count": len(common),
        "probe": probe,
        "native": native,
        "balanced_accuracy_difference_probe_minus_native": (
            None if probe["balanced_accuracy"] is None or native["balanced_accuracy"] is None
            else probe["balanced_accuracy"] - native["balanced_accuracy"]
        ),
        "accuracy_difference_probe_minus_native": (
            None if probe["accuracy"] is None or native["accuracy"] is None
            else probe["accuracy"] - native["accuracy"]
        ),
        "correctness_cells": correctness,
        "decision_cells": decisions,
        "mcnemar_exact_two_sided_p": p_value,
    }
    subgroups: dict[str, list[dict[str, Any]]] = {}
    for dimension in ("category", "environment", "difficulty"):
        values = sorted({getattr(row, dimension) for row in rows})
        subgroups[dimension] = [
            {"value": value, "comparison": compute_comparison_leaf([row for row in rows if getattr(row, dimension) == value])}
            for value in values
        ]
    return {
        "binary_label_count": len(rows),
        "common_primary": primary,
        "native_binary_decision_count": len(common),
        "native_binary_decision_coverage": _safe_div(len(common), len(rows)),
        "native_null_binary_label_slice": null_slice,
        "subgroups": subgroups,
    }


def compute_comparison_leaf(rows: Sequence[ComparisonRow]) -> dict[str, Any]:
    common = [row for row in rows if row.native_prediction in (0, 1)]
    probe = _binary_metrics(common, "probe_prediction")
    native = _binary_metrics(common, "native_prediction")
    correctness = {
        "both_correct": sum(row.probe_prediction == row.label and row.native_prediction == row.label for row in common),
        "probe_correct_native_wrong": sum(row.probe_prediction == row.label and row.native_prediction != row.label for row in common),
        "probe_wrong_native_correct": sum(row.probe_prediction != row.label and row.native_prediction == row.label for row in common),
        "both_wrong": sum(row.probe_prediction != row.label and row.native_prediction != row.label for row in common),
    }
    return {
        "binary_label_count": len(rows),
        "common_count": len(common),
        "probe": probe,
        "native": native,
        "balanced_accuracy_difference_probe_minus_native": (
            None if probe["balanced_accuracy"] is None or native["balanced_accuracy"] is None
            else probe["balanced_accuracy"] - native["balanced_accuracy"]
        ),
        "correctness_cells": correctness,
        "native_null_count": len(rows) - len(common),
    }


def _probe_predictions(context: ProbeProductionContext) -> np.ndarray:
    arrays, semantic = _load_checkpoint(CHECKPOINT, PRODUCTION_ARTIFACT_POLICY)
    if semantic != "20188750ec435214ad26949bcdd020a8a7187271a4672d76dffd7e62c88c00a5":
        raise ProbeVsNativeComparisonError("checkpoint semantic hash differs")
    values = flatten_hidden_states(context.dataset.validation.hidden_states)
    scaled = (values - arrays["scaler_mean"]) / arrays["scaler_scale"]
    logits = scaled @ arrays["candidate_coefficients"][4] + arrays["candidate_intercepts"][4]
    if logits.shape != (167,) or not bool(np.isfinite(logits).all()):
        raise ProbeVsNativeComparisonError("probe validation logits differ")
    predictions = (logits >= 0.0).astype(np.int64)
    labels = context.dataset.validation.labels
    confusion = [
        int(np.sum((labels == 0) & (predictions == 0))),
        int(np.sum((labels == 0) & (predictions == 1))),
        int(np.sum((labels == 1) & (predictions == 0))),
        int(np.sum((labels == 1) & (predictions == 1))),
    ]
    if confusion != [64, 9, 15, 79]:
        raise ProbeVsNativeComparisonError("saved probe validation confusion differs")
    return predictions


def _rows_from_inputs(inputs: ProductionInputs, predictions: np.ndarray) -> tuple[ComparisonRow, ...]:
    split = inputs.probe_context.dataset.validation
    return tuple(
        ComparisonRow(
            task_id=task_id,
            category=category,
            environment=environment,
            difficulty=difficulty,
            label=int(label),
            probe_prediction=int(probe),
            native_prediction=inputs.native_predictions[task_id],
        )
        for task_id, category, environment, difficulty, label, probe in zip(
            split.task_ids, split.categories, split.environments, split.difficulties,
            split.labels, predictions, strict=True,
        )
    )


def build_report(rows: Sequence[ComparisonRow], execution: Mapping[str, Any]) -> dict[str, Any]:
    contract = verify_contract()
    return _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "boundaries": {
                "fit_or_refit_performed": False,
                "native_regeneration_performed": False,
                "official_test_rows_accessed": False,
                "prompt_policy_or_threshold_selection_performed": False,
                "task_success_latency_or_cost_measured": False,
                "tool_execution_performed": False,
            },
            "contract": {
                "file_sha256": sha256_file(CONTRACT_PATH),
                "semantic_sha256": contract["semantic_sha256"],
            },
            "execution": dict(execution),
            "inputs": _expected_report_inputs(),
            "metrics": compute_comparison(rows),
            "records": [row.to_dict() for row in rows],
            "scope": REPORT_SCOPE,
            "status": "complete",
        }
    )


def validate_report(value: Mapping[str, Any]) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {"artifact_namespace", "boundaries", "contract", "execution", "inputs", "metrics", "records", "scope", "semantic_sha256", "status"}:
        raise ProbeVsNativeComparisonError("comparison report schema differs")
    if value.get("artifact_namespace") != ARTIFACT_NAMESPACE or value.get("scope") != REPORT_SCOPE or value.get("status") != "complete" or value.get("semantic_sha256") != semantic_sha256(value):
        raise ProbeVsNativeComparisonError("comparison report envelope differs")
    contract = verify_contract()
    if value.get("contract") != {
        "file_sha256": sha256_file(CONTRACT_PATH),
        "semantic_sha256": contract["semantic_sha256"],
    } or value.get("inputs") != _expected_report_inputs():
        raise ProbeVsNativeComparisonError("comparison report input anchors differ")
    _validate_execution(value["execution"])
    records = value["records"]
    if type(records) is not list or len(records) != 167:
        raise ProbeVsNativeComparisonError("comparison records differ")
    rows: list[ComparisonRow] = []
    expected_keys = set(ComparisonRow.__dataclass_fields__)
    ordered_ids, expected_metadata = _load_validation_metadata()
    native_predictions = _load_native_predictions()
    for expected_task_id, item in zip(ordered_ids, records, strict=True):
        if type(item) is not dict or set(item) != expected_keys:
            raise ProbeVsNativeComparisonError("comparison record schema differs")
        row = ComparisonRow(**item)
        if type(row.task_id) is not int or type(row.label) is not int or row.label not in (0, 1) or type(row.probe_prediction) is not int or row.probe_prediction not in (0, 1) or row.native_prediction not in (0, 1, None) or type(row.native_prediction) is bool:
            raise ProbeVsNativeComparisonError("comparison record value differs")
        if any(type(getattr(row, name)) is not str or not getattr(row, name) for name in ("category", "environment", "difficulty")):
            raise ProbeVsNativeComparisonError("comparison group value differs")
        expected = expected_metadata[expected_task_id]
        if (
            row.task_id != expected_task_id
            or row.category != expected["category"]
            or row.environment != expected["environment"]
            or row.difficulty != expected["difficulty"]
            or row.label != expected["label"]
            or row.native_prediction != native_predictions[expected_task_id]
        ):
            raise ProbeVsNativeComparisonError("comparison row does not match fixed inputs")
        rows.append(row)
    expected_metrics = compute_comparison(rows)
    if canonical_json_bytes(value["metrics"]) != canonical_json_bytes(expected_metrics):
        raise ProbeVsNativeComparisonError("comparison metrics differ from records")
    if value["metrics"]["binary_label_count"] != 167 or value["metrics"]["common_primary"]["common_count"] != 157:
        raise ProbeVsNativeComparisonError("comparison population differs")
    expected_boundaries = {
        "fit_or_refit_performed": False,
        "native_regeneration_performed": False,
        "official_test_rows_accessed": False,
        "prompt_policy_or_threshold_selection_performed": False,
        "task_success_latency_or_cost_measured": False,
        "tool_execution_performed": False,
    }
    if canonical_json_bytes(value["boundaries"]) != canonical_json_bytes(expected_boundaries):
        raise ProbeVsNativeComparisonError("comparison boundaries differ")
    return dict(value)


def _walk_forbidden(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _EVIDENCE_FORBIDDEN:
                raise ProbeVsNativeComparisonError(f"forbidden evidence key at {path}.{key}")
            _walk_forbidden(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_forbidden(item, f"{path}[{index}]")


def build_evidence(report: Mapping[str, Any], report_path: Path, root: Path) -> dict[str, Any]:
    value = _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "boundaries": dict(report["boundaries"]),
            "contract": dict(report["contract"]),
            "execution": dict(report["execution"]),
            "inputs": dict(report["inputs"]),
            "metrics": dict(report["metrics"]),
            "result": {
                "file_sha256": sha256_file(report_path),
                "relative_path": report_path.absolute().relative_to(root.absolute()).as_posix(),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": report_path.stat().st_size,
            },
            "scope": EVIDENCE_SCOPE,
            "status": "complete",
        }
    )
    _walk_forbidden(value)
    return value


def validate_evidence(value: Mapping[str, Any], report: Mapping[str, Any], report_path: Path, root: Path) -> dict[str, Any]:
    if type(value) is not dict or value.get("scope") != EVIDENCE_SCOPE or value.get("semantic_sha256") != semantic_sha256(value):
        raise ProbeVsNativeComparisonError("comparison evidence envelope differs")
    _walk_forbidden(value)
    if canonical_json_bytes(value) != canonical_json_bytes(build_evidence(report, report_path, root)):
        raise ProbeVsNativeComparisonError("comparison evidence differs")
    return dict(value)


def inspect_state(paths: ComparisonPaths) -> str:
    evidence_candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ProbeVsNativeComparisonError("orphan candidate blocks retry")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise ProbeVsNativeComparisonError("orphan evidence candidate blocks recovery")
    final = paths.final.exists() or paths.final.is_symlink()
    evidence = paths.evidence.exists() or paths.evidence.is_symlink()
    if not final and not evidence:
        return "start"
    if final and not evidence:
        return "finalize-evidence"
    if not final and evidence:
        raise ProbeVsNativeComparisonError("evidence exists without final")
    return "skip"


def _verify_final(paths: ComparisonPaths) -> dict[str, Any]:
    if not paths.final.is_dir() or paths.final.is_symlink() or {item.name for item in paths.final.iterdir()} != {REPORT_NAME}:
        raise ProbeVsNativeComparisonError("comparison final inventory differs")
    return validate_report(_load_json(paths.final / REPORT_NAME, "comparison result"))


def _write_evidence(paths: ComparisonPaths, evidence: Mapping[str, Any]) -> None:
    candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    _write_exclusive(candidate, pretty_json_bytes(evidence))
    _publish_file(candidate, paths.evidence)
    candidate.unlink()
    _fsync_dir(paths.evidence.parent)


def _summary(action: str, report: Mapping[str, Any], evidence: Mapping[str, Any], paths: ComparisonPaths, *, numeric: bool, metric: bool) -> ComparisonSummary:
    return ComparisonSummary(
        action=action,
        numerical_prediction_performed=numeric,
        metric_evaluation_performed=metric,
        fit_or_refit_performed=False,
        native_regeneration_performed=False,
        tool_execution_performed=False,
        report_file_sha256=sha256_file(paths.final / REPORT_NAME),
        report_semantic_sha256=report["semantic_sha256"],
        evidence_file_sha256=sha256_file(paths.evidence),
        evidence_semantic_sha256=evidence["semantic_sha256"],
        binary_label_count=report["metrics"]["binary_label_count"],
        common_count=report["metrics"]["common_primary"]["common_count"],
    )


def verify_outputs() -> ComparisonSummary:
    verify_contract()
    capture_execution(require_clean=True)
    paths = ComparisonPaths.production()
    if inspect_state(paths) != "skip":
        raise ProbeVsNativeComparisonError("complete comparison outputs are required")
    report = _verify_final(paths)
    evidence = validate_evidence(_load_json(paths.evidence, "comparison evidence"), report, paths.final / REPORT_NAME, paths.root)
    return _summary("verified", report, evidence, paths, numeric=False, metric=False)


def strict_replay() -> ComparisonSummary:
    inputs = verify_production_inputs(require_clean=True)
    paths = ComparisonPaths.production()
    if inspect_state(paths) != "skip":
        raise ProbeVsNativeComparisonError("complete comparison outputs are required")
    report = _verify_final(paths)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = _rows_from_inputs(inputs, _probe_predictions(inputs.probe_context))
        replay = build_report(rows, report["execution"])
    if canonical_json_bytes(replay["records"]) != canonical_json_bytes(report["records"]) or canonical_json_bytes(replay["metrics"]) != canonical_json_bytes(report["metrics"]):
        raise ProbeVsNativeComparisonError("strict replay differs")
    evidence = validate_evidence(_load_json(paths.evidence, "comparison evidence"), report, paths.final / REPORT_NAME, paths.root)
    return _summary("strict-replayed", report, evidence, paths, numeric=True, metric=True)


def _write_failure(paths: ComparisonPaths, error: BaseException) -> None:
    if not paths.candidate.is_dir() or (paths.candidate / FAILURE_NAME).exists():
        return
    value = _with_semantic({
        "category": f"{type(error).__module__}.{type(error).__qualname__}",
        "message": str(error)[:1024],
        "scope": "phase2-probe-vs-native-validation-failure-v1",
        "status": "terminal-failure",
    })
    _write_exclusive(paths.candidate / FAILURE_NAME, pretty_json_bytes(value))


def run_production_transaction() -> ComparisonSummary:
    inputs = verify_production_inputs(require_clean=True)
    paths = ComparisonPaths.production()
    action = inspect_state(paths)
    if action == "skip":
        return ComparisonSummary(**{**asdict(verify_outputs()), "action": "skip"})
    if action == "finalize-evidence":
        report = _verify_final(paths)
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("finalize-evidence", report, evidence, paths, numeric=False, metric=False)
    for label, path in (("candidate", paths.candidate), ("final", paths.final), ("evidence", paths.evidence)):
        _assert_below(paths.root, path, label)
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_dir(paths.candidate.parent)
    marker = _with_semantic({
        "attempt_number": 1,
        "automatic_retry_after_marker": False,
        "execution": dict(inputs.execution),
        "scope": ATTEMPT_SCOPE,
        "status": "probe-prediction-boundary-armed",
    })
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            predictions = _probe_predictions(inputs.probe_context)
            rows = _rows_from_inputs(inputs, predictions)
            report = build_report(rows, inputs.execution)
            report_path = paths.candidate / REPORT_NAME
            _write_exclusive(report_path, pretty_json_bytes(report))
            validate_report(_load_json(report_path, "candidate comparison"))
            if _load_json(paths.candidate / ATTEMPT_NAME, "attempt marker") != marker:
                raise ProbeVsNativeComparisonError("attempt marker changed")
            verify_contract()
            _validate_execution(inputs.execution)
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_dir(paths.candidate)
        _rename_no_replace(paths.candidate, paths.final)
        _fsync_dir(paths.final.parent)
        final_report = _verify_final(paths)
        evidence = build_evidence(final_report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("run", final_report, evidence, paths, numeric=True, metric=True)
    except BaseException as error:
        _write_failure(paths, error)
        raise


def run_fixture_transaction(
    *,
    paths: ComparisonPaths,
    rows_factory: Callable[[Path], Sequence[ComparisonRow]],
) -> ComparisonSummary:
    resolved = paths.root.resolve()
    if resolved == PROJECT_ROOT.resolve() or PROJECT_ROOT.resolve() in resolved.parents:
        raise ProbeVsNativeComparisonError("fixture may not use project namespace")
    action = inspect_state(paths)
    if action == "skip":
        report = _load_json(paths.final / REPORT_NAME, "fixture report")
        evidence = _load_json(paths.evidence, "fixture evidence")
        return _summary("skip", report, evidence, paths, numeric=False, metric=False)
    if action == "finalize-evidence":
        report = _load_json(paths.final / REPORT_NAME, "fixture report")
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("finalize-evidence", report, evidence, paths, numeric=False, metric=False)
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_dir(paths.candidate.parent)
    marker = _with_semantic({"attempt_number": 1, "automatic_retry_after_marker": False, "scope": ATTEMPT_SCOPE, "status": "probe-prediction-boundary-armed"})
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    rows = tuple(rows_factory(paths.candidate / ATTEMPT_NAME))
    report = _with_semantic({
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "boundaries": {"fit_or_refit_performed": False, "native_regeneration_performed": False, "official_test_rows_accessed": False, "prompt_policy_or_threshold_selection_performed": False, "task_success_latency_or_cost_measured": False, "tool_execution_performed": False},
        "contract": {"fixture": True}, "execution": {"fixture": True}, "inputs": {"fixture": True},
        "metrics": compute_comparison(rows), "records": [row.to_dict() for row in rows],
        "scope": REPORT_SCOPE, "status": "complete",
    })
    report_path = paths.candidate / REPORT_NAME
    _write_exclusive(report_path, pretty_json_bytes(report))
    (paths.candidate / ATTEMPT_NAME).unlink()
    _fsync_dir(paths.candidate)
    _rename_no_replace(paths.candidate, paths.final)
    _fsync_dir(paths.final.parent)
    report_path = paths.final / REPORT_NAME
    evidence = build_evidence(report, report_path, paths.root)
    _write_evidence(paths, evidence)
    return _summary("run", report, evidence, paths, numeric=True, metric=True)
