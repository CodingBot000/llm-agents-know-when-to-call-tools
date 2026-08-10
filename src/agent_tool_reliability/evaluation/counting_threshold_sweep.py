"""Fixed saved-parameter threshold sweep for the bounded CountingEnv pilot."""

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
from safetensors.numpy import load_file

from agent_tool_reliability.evaluation import counting_threshold_sweep_contract as contract
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "b12e399f71db6b35bac598560a5d48425723ebbb"
PREREGISTRATION_TREE = "4f0fed8cf2f331ef8e8a9df61c03e23dc9e5caeb"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_counting_threshold_sweep.py",
    "src/agent_tool_reliability/evaluation/counting_threshold_sweep.py",
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase5/qwen3_1_7b/.counting_threshold_sweep_v1.candidate"
)
FINAL_RELATIVE_PATH = (
    "experiments/local/phase5/qwen3_1_7b/counting_threshold_sweep_v1"
)
TRACKED_RESULT_RELATIVE_PATH = "experiments/threshold/counting_env_threshold_sweep.v1.json"
REPORT_NAME = "result.v1.json"
ATTEMPT_NAME = "attempt.v1.json"
FAILURE_NAME = "failure.v1.json"
REPORT_SCOPE = "phase5-qwen3-counting-threshold-sweep-local-result-v1"
TRACKED_SCOPE = "phase5-qwen3-counting-threshold-sweep-result-v1"
ATTEMPT_SCOPE = "phase5-qwen3-counting-threshold-sweep-attempt-v1"
THRESHOLDS = contract.THRESHOLDS
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PRODUCTION_AUTHORIZATION = object()
_RAW_TRACKED_KEYS = frozenset(
    {
        "answer", "answers", "argument", "arguments", "class_one_probability",
        "decoded_output", "gold", "instruction", "instructions", "message",
        "messages", "output", "outputs", "probabilities", "prompt", "prompts",
        "raw_output", "record", "records", "result_value", "task_id", "task_ids",
        "token_ids", "tool_result", "tools",
    }
)


class CountingThresholdSweepError(RuntimeError):
    """The fixed threshold sweep input, state, or result differs."""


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


@dataclass(frozen=True, slots=True)
class SweepInputRow:
    task_id: int
    label: int
    difficulty: str
    probe_prediction: int
    tool_correct: bool
    input_token_count: int
    generated_token_count: int
    generation_seconds: float


@dataclass(frozen=True, slots=True)
class SweepRow:
    task_id: int
    label: int
    difficulty: str
    frozen_probe_prediction: int
    tool_correct: bool
    input_token_count: int
    generated_token_count: int
    generation_seconds: float
    class_one_probability: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_one_probability": self.class_one_probability,
            "difficulty": self.difficulty,
            "frozen_probe_prediction": self.frozen_probe_prediction,
            "generated_token_count": self.generated_token_count,
            "generation_seconds": self.generation_seconds,
            "input_token_count": self.input_token_count,
            "label": self.label,
            "task_id": self.task_id,
            "tool_correct": self.tool_correct,
        }


@dataclass(frozen=True, slots=True)
class SweepMetadata:
    contract_value: Mapping[str, Any]
    execution: Mapping[str, Any]
    runtime: Mapping[str, Any]
    inputs_sha256: str


@dataclass(frozen=True, slots=True)
class SweepSummary:
    action: str
    assigned_count: int
    report_file_sha256: str
    report_semantic_sha256: str
    tracked_file_sha256: str
    tracked_semantic_sha256: str
    prediction_replay_performed: bool
    metric_evaluation_performed: bool


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    body = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingThresholdSweepError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingThresholdSweepError(f"{label} must be an object")
    return value


def _assert_no_symlink(path: Path, root: Path, label: str, *, require_file: bool = False) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingThresholdSweepError(f"{label} escapes root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingThresholdSweepError(f"{label} contains a symlink")
    if require_file and not path.is_file():
        raise CountingThresholdSweepError(f"{label} is not a regular file")


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise CountingThresholdSweepError(f"refusing to overwrite {path.name}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _rename_no_replace(source: Path, destination: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or destination.exists() or destination.is_symlink():
                raise CountingThresholdSweepError("final destination already exists")
            raise CountingThresholdSweepError(f"exclusive rename failed: errno={number}")
        return
    if destination.exists() or destination.is_symlink():
        raise CountingThresholdSweepError("final destination already exists")
    os.rename(source, destination)


def _publish_file(candidate: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise CountingThresholdSweepError("tracked result already exists")
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingThresholdSweepError("tracked result publish lost no-clobber race") from error


def _git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if check and completed.returncode != 0:
        raise CountingThresholdSweepError(
            f"git {' '.join(args)} failed: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def _execution_files() -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        if not path.is_file() or _git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise CountingThresholdSweepError("execution source is not tracked")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return files


def capture_execution(*, require_clean: bool) -> dict[str, Any]:
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    if require_clean and _git("status", "--porcelain", "--untracked-files=all"):
        raise CountingThresholdSweepError("threshold sweep requires a clean worktree")
    if (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode != 0
        or _git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE
    ):
        raise CountingThresholdSweepError("execution is not a preregistration descendant")
    for relative in EXECUTION_RELATIVE_PATHS:
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0:
            raise CountingThresholdSweepError("runner source existed before preregistration")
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
        raise CountingThresholdSweepError("stored execution schema differs")
    commit = value.get("execution_commit")
    if (
        type(commit) is not str
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or value.get("preregistration_commit") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree") != PREREGISTRATION_TREE
        or value.get("tracked_worktree_clean_before_attempt") is not True
    ):
        raise CountingThresholdSweepError("stored execution identity differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, _git("rev-parse", "HEAD")],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        raise CountingThresholdSweepError("stored execution commit is not current ancestor")
    if _git("rev-parse", f"{commit}^{{tree}}") != value.get("execution_tree"):
        raise CountingThresholdSweepError("stored execution tree differs")
    files = _execution_files()
    if value.get("files") != files or value.get("files_sha256") != hashlib.sha256(
        canonical_json_bytes(files)
    ).hexdigest():
        raise CountingThresholdSweepError("stored execution source differs")


def _input_digest(contract_value: Mapping[str, Any]) -> str:
    inputs = contract_value.get("fixed_inputs")
    if type(inputs) is not dict:
        raise CountingThresholdSweepError("contract inputs differ")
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
        "status": "checkpoint-feature-read-and-threshold-replay-boundary-armed",
    })


def _dataset_anchor(rows: Sequence[SweepInputRow]) -> dict[str, Any]:
    return {
        "assigned_count": len(rows),
        "difficulty_counts": dict(sorted(Counter(row.difficulty for row in rows).items())),
        "id_array_sha256": hashlib.sha256(
            canonical_json_bytes([row.task_id for row in rows])
        ).hexdigest(),
        "id_label_pairs_sha256": hashlib.sha256(canonical_json_bytes([
            {"label": row.label, "task_id": row.task_id} for row in rows
        ])).hexdigest(),
        "label_one_count": sum(row.label == 1 for row in rows),
        "label_zero_count": sum(row.label == 0 for row in rows),
    }


def load_counting_inputs() -> tuple[SweepInputRow, ...]:
    path = PROJECT_ROOT / contract.EXPECTED_INPUTS["counting_pilot_report"]["relative_path"]
    value = _load_json(path, "counting pilot report")
    if (
        sha256_file(path) != contract.EXPECTED_INPUTS["counting_pilot_report"]["file_sha256"]
        or value.get("semantic_sha256")
        != contract.EXPECTED_INPUTS["counting_pilot_report"]["semantic_sha256"]
        or semantic_sha256(value)
        != contract.EXPECTED_INPUTS["counting_pilot_report"]["semantic_sha256"]
    ):
        raise CountingThresholdSweepError("counting pilot report differs")
    raw = value.get("records")
    if type(raw) is not list or len(raw) != 55:
        raise CountingThresholdSweepError("counting pilot records differ")
    rows: list[SweepInputRow] = []
    for item in raw:
        if type(item) is not dict:
            raise CountingThresholdSweepError("counting pilot record differs")
        try:
            row = SweepInputRow(
                task_id=item["task_id"], label=item["label"],
                difficulty=item["difficulty"], probe_prediction=item["probe_prediction"],
                tool_correct=item["tool_correct"], input_token_count=item["input_token_count"],
                generated_token_count=item["generated_token_count"],
                generation_seconds=item["generation_seconds"],
            )
        except (KeyError, TypeError) as error:
            raise CountingThresholdSweepError("counting pilot record schema differs") from error
        if (
            type(row.task_id) is not int or type(row.label) is not int or row.label not in (0, 1)
            or row.difficulty not in {"easy", "medium", "hard"}
            or type(row.probe_prediction) is not int or row.probe_prediction not in (0, 1)
            or row.tool_correct is not True
            or type(row.input_token_count) is not int or row.input_token_count <= 0
            or type(row.generated_token_count) is not int or row.generated_token_count <= 0
            or type(row.generation_seconds) is not float or not math.isfinite(row.generation_seconds)
            or row.generation_seconds < 0.0
        ):
            raise CountingThresholdSweepError("counting pilot record value differs")
        rows.append(row)
    if len({row.task_id for row in rows}) != 55 or _dataset_anchor(rows) != {
        "assigned_count": 55,
        "difficulty_counts": {"easy": 20, "hard": 15, "medium": 20},
        "id_array_sha256": "66f6e5cc4bdbbfad0b948d0e878b8da88d94cbb818af9ff92a4c16e4f15791ed",
        "id_label_pairs_sha256": "999bb64feecec3b283978fbe33c0359e969fa6ef7d1dbb14ed350522eb0a5e62",
        "label_one_count": 15,
        "label_zero_count": 40,
    }:
        raise CountingThresholdSweepError("counting pilot dataset anchor differs")
    return tuple(rows)


def _safe_div(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _binary_metrics(rows: Sequence[SweepRow], predictions: Sequence[int]) -> dict[str, Any]:
    if len(rows) != len(predictions):
        raise CountingThresholdSweepError("prediction count differs")
    tn = sum(row.label == 0 and pred == 0 for row, pred in zip(rows, predictions, strict=True))
    fp = sum(row.label == 0 and pred == 1 for row, pred in zip(rows, predictions, strict=True))
    fn = sum(row.label == 1 and pred == 0 for row, pred in zip(rows, predictions, strict=True))
    tp = sum(row.label == 1 and pred == 1 for row, pred in zip(rows, predictions, strict=True))
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    reasons: dict[str, str] = {}
    precision = _safe_div(tp, tp + fp)
    if precision is None:
        reasons["precision"] = "zero_predicted_positive"
    if recall is None:
        reasons["recall"] = "zero_actual_positive"
    if specificity is None:
        reasons["specificity"] = "zero_actual_negative"
    balanced = None if recall is None or specificity is None else (recall + specificity) / 2
    if balanced is None:
        reasons["balanced_accuracy"] = "one_class"
    return {
        "accuracy": (tn + tp) / len(rows),
        "balanced_accuracy": balanced,
        "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
        "false_negative_count": fn,
        "false_positive_count": fp,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "undefined_reasons": reasons,
    }


def _threshold_point(rows: Sequence[SweepRow], threshold: str) -> dict[str, Any]:
    boundary = float(threshold)
    predictions = [int(row.class_one_probability >= boundary) for row in rows]
    successes = [
        row.tool_correct if prediction == 1 else row.label == 0
        for row, prediction in zip(rows, predictions, strict=True)
    ]
    tool_rows = [row for row, prediction in zip(rows, predictions, strict=True) if prediction == 1]
    success_count = sum(successes)
    return {
        "assigned_count": len(rows),
        "assigned_task_success_rate": success_count / len(rows),
        "decision_metrics": _binary_metrics(rows, predictions),
        "direct_count": len(rows) - len(tool_rows),
        "failure_count": len(rows) - success_count,
        "selected_action_generated_tokens": sum(row.generated_token_count for row in tool_rows),
        "selected_action_generation_seconds_sum": float(
            sum(row.generation_seconds for row in tool_rows)
        ),
        "selected_action_input_tokens": sum(row.input_token_count for row in tool_rows),
        "success_count": success_count,
        "threshold": threshold,
        "tool_call_count": len(tool_rows),
    }


def compute_sweep(rows: Sequence[SweepRow]) -> dict[str, Any]:
    if len(rows) != 55 or len({row.task_id for row in rows}) != 55:
        raise CountingThresholdSweepError("sweep rows differ")
    if any(
        type(row.class_one_probability) is not float
        or not math.isfinite(row.class_one_probability)
        or not 0.0 <= row.class_one_probability <= 1.0
        for row in rows
    ):
        raise CountingThresholdSweepError("class-one probability differs")
    threshold_half = [int(row.class_one_probability >= 0.5) for row in rows]
    if threshold_half != [row.frozen_probe_prediction for row in rows]:
        raise CountingThresholdSweepError("threshold 0.5 does not reproduce frozen probe decision")
    points = [_threshold_point(rows, threshold) for threshold in THRESHOLDS]
    difficulty = []
    for value in ("easy", "medium", "hard"):
        subset = [row for row in rows if row.difficulty == value]
        difficulty.append({
            "assigned_count": len(subset),
            "points": [_threshold_point(subset, threshold) for threshold in THRESHOLDS],
            "value": value,
        })
    return {
        "difficulty": difficulty,
        "points": points,
        "threshold_count": len(THRESHOLDS),
    }


def _load_checkpoint_arrays() -> Mapping[str, np.ndarray]:
    path = PROJECT_ROOT / contract.EXPECTED_INPUTS["probe_v2_checkpoint"]["relative_path"]
    if sha256_file(path) != contract.EXPECTED_INPUTS["probe_v2_checkpoint"]["file_sha256"]:
        raise CountingThresholdSweepError("probe checkpoint hash differs")
    arrays = load_file(str(path))
    expected = {
        "candidate_coefficients": (np.float64, (6, 59392)),
        "candidate_intercepts": (np.float64, (6,)),
        "candidate_n_iter": (np.int64, (6,)),
        "classes": (np.int64, (2,)),
        "scaler_mean": (np.float64, (59392,)),
        "scaler_n_samples_seen": (np.int64, ()),
        "scaler_scale": (np.float64, (59392,)),
        "scaler_var": (np.float64, (59392,)),
    }
    if set(arrays) != set(expected):
        raise CountingThresholdSweepError("probe checkpoint tensor set differs")
    for name, (dtype, shape) in expected.items():
        if arrays[name].dtype != dtype or arrays[name].shape != shape:
            raise CountingThresholdSweepError(f"probe checkpoint tensor differs: {name}")
    if not all(bool(np.isfinite(value).all()) for value in arrays.values() if value.dtype == np.float64):
        raise CountingThresholdSweepError("probe checkpoint contains non-finite value")
    if not np.array_equal(arrays["classes"], np.asarray([0, 1], dtype=np.int64)):
        raise CountingThresholdSweepError("probe checkpoint classes differ")
    return arrays


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    result = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0.0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def _evaluate_production_rows(
    metadata: SweepMetadata, input_rows: Sequence[SweepInputRow], authorization: object
) -> tuple[tuple[SweepRow, ...], Mapping[str, Any]]:
    if authorization is not _PRODUCTION_AUTHORIZATION:
        raise CountingThresholdSweepError("production numeric authorization differs")
    from agent_tool_reliability.models import probe_training_artifacts_v2 as probe_artifacts
    from agent_tool_reliability.models import probe_training_v2 as probe_core

    paths = SweepPaths.production()
    marker = paths.candidate / ATTEMPT_NAME
    if (
        not marker.is_file() or marker.is_symlink()
        or _load_json(marker, "threshold attempt marker") != _attempt_marker(metadata)
    ):
        raise CountingThresholdSweepError("durable threshold marker is not armed")
    context = probe_core.verify_production_probe_context()
    anchors = probe_artifacts.build_probe_v2_training_verification_context()
    probe_artifacts.verify_probe_training_evidence_structural(
        paths=probe_artifacts.ProbeTrainingArtifactPaths.production(),
        dataset=context.dataset,
        anchors=anchors,
        policy=probe_artifacts.PRODUCTION_ARTIFACT_POLICY,
    )
    validation = context.dataset.validation
    indices = [index for index, environment in enumerate(validation.environments) if environment == "CountingEnv"]
    if len(indices) != 55:
        raise CountingThresholdSweepError("validation CountingEnv population differs")
    ids = [validation.task_ids[index] for index in indices]
    if ids != [row.task_id for row in input_rows]:
        raise CountingThresholdSweepError("CountingEnv ID order differs")
    for index, row in zip(indices, input_rows, strict=True):
        if (
            int(validation.labels[index]) != row.label
            or validation.difficulties[index] != row.difficulty
        ):
            raise CountingThresholdSweepError("CountingEnv label metadata differs")
    arrays = _load_checkpoint_arrays()
    hidden = np.ascontiguousarray(validation.hidden_states[indices], dtype=np.float32)
    flattened = probe_core.flatten_hidden_states(hidden)
    scaled = (flattened - arrays["scaler_mean"]) / arrays["scaler_scale"]
    logits = (
        scaled @ arrays["candidate_coefficients"][4]
        + float(arrays["candidate_intercepts"][4])
    )
    probabilities = _stable_sigmoid(logits)
    if not all(bool(np.isfinite(value).all()) for value in (scaled, logits, probabilities)):
        raise CountingThresholdSweepError("replayed threshold values are non-finite")
    rows = tuple(
        SweepRow(
            task_id=row.task_id, label=row.label, difficulty=row.difficulty,
            frozen_probe_prediction=row.probe_prediction, tool_correct=row.tool_correct,
            input_token_count=row.input_token_count,
            generated_token_count=row.generated_token_count,
            generation_seconds=row.generation_seconds,
            class_one_probability=float(probability),
        )
        for row, probability in zip(input_rows, probabilities, strict=True)
    )
    return rows, context.runtime


def _fatal_numeric_evaluate(
    metadata: SweepMetadata, input_rows: Sequence[SweepInputRow]
) -> tuple[tuple[SweepRow, ...], Mapping[str, Any]]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                return _evaluate_production_rows(
                    metadata, input_rows, _PRODUCTION_AUTHORIZATION
                )
    except Warning as warning:
        raise CountingThresholdSweepError(
            f"threshold numeric path emitted fatal {type(warning).__name__}"
        ) from None
    except FloatingPointError as error:
        raise CountingThresholdSweepError("threshold numeric path raised floating-point error") from error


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
            task_id=row.task_id, label=row.label, difficulty=row.difficulty,
            probe_prediction=row.frozen_probe_prediction, tool_correct=row.tool_correct,
            input_token_count=row.input_token_count,
            generated_token_count=row.generated_token_count,
            generation_seconds=row.generation_seconds,
        ) for row in rows
    )
    return _with_semantic({
        "artifact_namespace": "phase5-counting-threshold-sweep-v1",
        "boundaries": {
            "additional_model_generation_performed": False,
            "fit_refit_reselection_or_threshold_change_performed": False,
            "official_test_rows_accessed": False,
            "saved_parameter_prediction_replay_performed": True,
            "threshold_metric_evaluation_performed": True,
            "tool_execution_performed": False,
            "winner_threshold_selected": False,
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


_REPORT_BOUNDARIES = {
    "additional_model_generation_performed": False,
    "fit_refit_reselection_or_threshold_change_performed": False,
    "official_test_rows_accessed": False,
    "saved_parameter_prediction_replay_performed": True,
    "threshold_metric_evaluation_performed": True,
    "tool_execution_performed": False,
    "winner_threshold_selected": False,
}
_ROW_KEYS = {
    "class_one_probability", "difficulty", "frozen_probe_prediction",
    "generated_token_count", "generation_seconds", "input_token_count",
    "label", "task_id", "tool_correct",
}
_POINT_KEYS = {
    "assigned_count", "assigned_task_success_rate", "decision_metrics",
    "direct_count", "failure_count", "selected_action_generated_tokens",
    "selected_action_generation_seconds_sum", "selected_action_input_tokens",
    "success_count", "threshold", "tool_call_count",
}
_DECISION_KEYS = {
    "accuracy", "balanced_accuracy", "confusion_tn_fp_fn_tp",
    "false_negative_count", "false_positive_count", "precision", "recall",
    "specificity", "undefined_reasons",
}


def _row_from_json(value: Any) -> SweepRow:
    if type(value) is not dict or set(value) != _ROW_KEYS:
        raise CountingThresholdSweepError("threshold report row schema differs")
    try:
        row = SweepRow(
            task_id=value["task_id"], label=value["label"],
            difficulty=value["difficulty"],
            frozen_probe_prediction=value["frozen_probe_prediction"],
            tool_correct=value["tool_correct"],
            input_token_count=value["input_token_count"],
            generated_token_count=value["generated_token_count"],
            generation_seconds=value["generation_seconds"],
            class_one_probability=value["class_one_probability"],
        )
    except (KeyError, TypeError) as error:
        raise CountingThresholdSweepError("threshold report row differs") from error
    if (
        type(row.task_id) is not int or type(row.label) is not int or row.label not in (0, 1)
        or row.difficulty not in {"easy", "medium", "hard"}
        or type(row.frozen_probe_prediction) is not int
        or row.frozen_probe_prediction not in (0, 1)
        or row.tool_correct is not True
        or type(row.input_token_count) is not int or row.input_token_count <= 0
        or type(row.generated_token_count) is not int or row.generated_token_count <= 0
        or type(row.generation_seconds) is not float or not math.isfinite(row.generation_seconds)
        or row.generation_seconds < 0.0
        or type(row.class_one_probability) is not float
        or not math.isfinite(row.class_one_probability)
        or not 0.0 <= row.class_one_probability <= 1.0
    ):
        raise CountingThresholdSweepError("threshold report row value differs")
    return row


def _validate_point_schema(value: Any, *, threshold: str, assigned: int) -> None:
    if type(value) is not dict or set(value) != _POINT_KEYS:
        raise CountingThresholdSweepError("threshold point schema differs")
    integers = (
        "assigned_count", "direct_count", "failure_count",
        "selected_action_generated_tokens", "selected_action_input_tokens",
        "success_count", "tool_call_count",
    )
    if (
        value.get("threshold") != threshold
        or any(type(value.get(key)) is not int or value[key] < 0 for key in integers)
        or value["assigned_count"] != assigned
        or value["success_count"] + value["failure_count"] != assigned
        or value["direct_count"] + value["tool_call_count"] != assigned
        or type(value.get("assigned_task_success_rate")) is not float
        or value["assigned_task_success_rate"] != value["success_count"] / assigned
        or type(value.get("selected_action_generation_seconds_sum")) is not float
        or not math.isfinite(value["selected_action_generation_seconds_sum"])
        or value["selected_action_generation_seconds_sum"] < 0.0
    ):
        raise CountingThresholdSweepError("threshold point value differs")
    decision = value.get("decision_metrics")
    if type(decision) is not dict or set(decision) != _DECISION_KEYS:
        raise CountingThresholdSweepError("threshold decision metric schema differs")
    confusion = decision.get("confusion_tn_fp_fn_tp")
    if (
        type(confusion) is not list or len(confusion) != 4
        or any(type(item) is not int or item < 0 for item in confusion)
        or sum(confusion) != assigned
        or type(decision.get("false_positive_count")) is not int
        or decision["false_positive_count"] != confusion[1]
        or type(decision.get("false_negative_count")) is not int
        or decision["false_negative_count"] != confusion[2]
        or type(decision.get("undefined_reasons")) is not dict
    ):
        raise CountingThresholdSweepError("threshold decision metric value differs")
    for key in ("accuracy", "balanced_accuracy", "precision", "recall", "specificity"):
        item = decision.get(key)
        if item is not None and (type(item) is not float or not math.isfinite(item) or not 0.0 <= item <= 1.0):
            raise CountingThresholdSweepError("threshold decision metric scalar differs")


def _validate_metrics_schema(value: Any, *, assigned: int) -> None:
    if type(value) is not dict or set(value) != {"difficulty", "points", "threshold_count"}:
        raise CountingThresholdSweepError("threshold metric schema differs")
    points = value.get("points")
    if type(points) is not list or len(points) != 11 or value.get("threshold_count") != 11:
        raise CountingThresholdSweepError("threshold metric grid differs")
    for point, threshold in zip(points, THRESHOLDS, strict=True):
        _validate_point_schema(point, threshold=threshold, assigned=assigned)
    difficulty = value.get("difficulty")
    if type(difficulty) is not list or len(difficulty) not in (0, 3):
        raise CountingThresholdSweepError("threshold difficulty schema differs")
    if difficulty:
        expected = (("easy", 20), ("medium", 20), ("hard", 15))
        for group, (name, count) in zip(difficulty, expected, strict=True):
            if (
                type(group) is not dict or set(group) != {"assigned_count", "points", "value"}
                or group.get("value") != name or group.get("assigned_count") != count
                or type(group.get("points")) is not list or len(group["points"]) != 11
            ):
                raise CountingThresholdSweepError("threshold difficulty value differs")
            for point, threshold in zip(group["points"], THRESHOLDS, strict=True):
                _validate_point_schema(point, threshold=threshold, assigned=count)


def _validate_report_structural(
    value: Any, *, validate_execution: bool = True
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "artifact_namespace", "boundaries", "contract", "dataset", "execution",
        "fixed_inputs_sha256", "metrics", "records", "runtime_identity", "scope",
        "semantic_sha256", "status",
    }:
        raise CountingThresholdSweepError("threshold report schema differs")
    if (
        value.get("artifact_namespace") != "phase5-counting-threshold-sweep-v1"
        or value.get("scope") != REPORT_SCOPE or value.get("status") != "complete"
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise CountingThresholdSweepError("threshold report identity differs")
    records = value.get("records")
    metrics = value.get("metrics")
    if type(records) is not list or len(records) != 55 or type(metrics) is not dict:
        raise CountingThresholdSweepError("threshold report payload differs")
    rows = tuple(_row_from_json(item) for item in records)
    if len({row.task_id for row in rows}) != 55:
        raise CountingThresholdSweepError("threshold report row identity differs")
    input_rows = tuple(SweepInputRow(
        task_id=row.task_id, label=row.label, difficulty=row.difficulty,
        probe_prediction=row.frozen_probe_prediction, tool_correct=row.tool_correct,
        input_token_count=row.input_token_count,
        generated_token_count=row.generated_token_count,
        generation_seconds=row.generation_seconds,
    ) for row in rows)
    if value.get("dataset") != _dataset_anchor(input_rows):
        raise CountingThresholdSweepError("threshold report dataset differs")
    _validate_metrics_schema(metrics, assigned=55)
    if value.get("boundaries") != _REPORT_BOUNDARIES:
        raise CountingThresholdSweepError("threshold report boundaries differ")
    if validate_execution:
        from agent_tool_reliability.models import probe_training_v2 as probe_core

        current_contract = contract.verify()
        if value.get("contract") != {
            "file_sha256": sha256_file(contract.CONTRACT_PATH),
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
            "semantic_sha256": current_contract["semantic_sha256"],
        } or value.get("fixed_inputs_sha256") != _input_digest(current_contract):
            raise CountingThresholdSweepError("threshold report contract input differs")
        _, current_runtime = probe_core.verify_probe_v2_metadata_context()
        if value.get("runtime_identity") != current_runtime:
            raise CountingThresholdSweepError("threshold report runtime differs")
        _validate_execution(value.get("execution"))
    return dict(value)


def _walk_tracked(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_TRACKED_KEYS:
                raise CountingThresholdSweepError(f"raw tracked key at {path}.{key}")
            _walk_tracked(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise CountingThresholdSweepError(f"large tracked array at {path}")
        for index, item in enumerate(value):
            _walk_tracked(item, f"{path}[{index}]")


def build_tracked_result(report: Mapping[str, Any], report_path: Path, root: Path) -> dict[str, Any]:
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


def validate_tracked_result(value: Any, report: Mapping[str, Any], report_path: Path, root: Path) -> dict[str, Any]:
    expected = build_tracked_result(report, report_path, root)
    if type(value) is not dict or value != expected:
        raise CountingThresholdSweepError("tracked threshold result differs")
    _walk_tracked(value)
    return dict(value)


def _inspect_state(paths: SweepPaths) -> str:
    evidence_candidate = paths.tracked_result.with_name(f".{paths.tracked_result.name}.candidate")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise CountingThresholdSweepError("threshold candidate/orphan blocks retry")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise CountingThresholdSweepError("tracked threshold candidate blocks recovery")
    final = paths.final.exists() or paths.final.is_symlink()
    tracked = paths.tracked_result.exists() or paths.tracked_result.is_symlink()
    if not final and not tracked:
        return "start"
    if final and not tracked:
        return "finalize-result"
    if not final and tracked:
        raise CountingThresholdSweepError("tracked threshold result exists without local final")
    return "skip"


def _load_final(paths: SweepPaths) -> dict[str, Any]:
    if (
        not paths.final.is_dir() or paths.final.is_symlink()
        or {item.name for item in paths.final.iterdir()} != {REPORT_NAME}
    ):
        raise CountingThresholdSweepError("threshold final inventory differs")
    return _validate_report_structural(
        _load_json(paths.final / REPORT_NAME, "threshold report"),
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
    action: str, report: Mapping[str, Any], tracked: Mapping[str, Any], paths: SweepPaths,
    *, prediction: bool, metric: bool,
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
        raise CountingThresholdSweepError("completed threshold outputs are missing")
    report = _load_final(paths)
    tracked = validate_tracked_result(
        _load_json(paths.tracked_result, "tracked threshold result"),
        report, paths.final / REPORT_NAME, paths.root,
    )
    return _summary(action, report, tracked, paths, prediction=False, metric=False)


def strict_replay() -> SweepSummary:
    paths = SweepPaths.production()
    if _inspect_state(paths) != "skip":
        raise CountingThresholdSweepError("completed threshold outputs are missing")
    stored = _load_final(paths)
    current = verify_input_metadata(require_clean=False)
    metadata = SweepMetadata(
        contract_value=current.contract_value,
        execution=stored["execution"],
        runtime=current.runtime,
        inputs_sha256=current.inputs_sha256,
    )
    input_rows = load_counting_inputs()
    rows, runtime = _fatal_numeric_evaluate(metadata, input_rows)
    expected = build_report(rows, metadata, runtime)
    if expected != stored:
        raise CountingThresholdSweepError("strict threshold replay differs")
    tracked = validate_tracked_result(
        _load_json(paths.tracked_result, "tracked threshold result"),
        stored, paths.final / REPORT_NAME, paths.root,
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
        "scope": "phase5-qwen3-counting-threshold-sweep-failure-v1",
        "status": "terminal-after-marker",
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
        rows, runtime = _fatal_numeric_evaluate(metadata, input_rows)
        report = build_report(rows, metadata, runtime)
        report_path = paths.candidate / REPORT_NAME
        _write_exclusive(report_path, pretty_json_bytes(report))
        _validate_report_structural(_load_json(report_path, "candidate threshold report"))
        if _load_json(paths.candidate / ATTEMPT_NAME, "threshold marker") != marker:
            raise CountingThresholdSweepError("threshold attempt marker changed")
        current = capture_execution(require_clean=True)
        if current != metadata.execution:
            raise CountingThresholdSweepError("execution changed during threshold sweep")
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
        raise CountingThresholdSweepError("fixture namespace overlaps project")


def run_fixture_transaction(
    paths: SweepPaths, rows: Sequence[SweepRow], *, crash_after_marker: bool = False
) -> SweepSummary:
    _validate_fixture_paths(paths)
    state = _inspect_state(paths)
    if state == "skip":
        report = _load_final(paths)
        tracked = validate_tracked_result(
            _load_json(paths.tracked_result, "fixture tracked result"),
            report, paths.final / REPORT_NAME, paths.root,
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
    marker = _with_semantic({"scope": ATTEMPT_SCOPE, "status": "fixture-boundary-armed"})
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    _fsync_dir(paths.candidate)
    if crash_after_marker:
        raise CountingThresholdSweepError("injected fixture crash")
    execution = {
        "execution_commit": "0" * 40, "execution_tree": "0" * 40,
        "files": {}, "files_sha256": hashlib.sha256(canonical_json_bytes({})).hexdigest(),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }
    metadata = SweepMetadata(
        contract_value={"semantic_sha256": "0" * 64}, execution=execution,
        runtime={"fixture": True}, inputs_sha256="0" * 64,
    )
    report = _with_semantic({
        "artifact_namespace": "phase5-counting-threshold-sweep-v1",
        "boundaries": {
            "additional_model_generation_performed": False,
            "fit_refit_reselection_or_threshold_change_performed": False,
            "official_test_rows_accessed": False,
            "saved_parameter_prediction_replay_performed": True,
            "threshold_metric_evaluation_performed": True,
            "tool_execution_performed": False,
            "winner_threshold_selected": False,
        },
        "contract": {"file_sha256": "0" * 64, "relative_path": contract.CONTRACT_RELATIVE_PATH, "semantic_sha256": "0" * 64},
        "dataset": {
            "assigned_count": len(rows), "difficulty_counts": dict(sorted(Counter(row.difficulty for row in rows).items())),
            "id_array_sha256": hashlib.sha256(canonical_json_bytes([row.task_id for row in rows])).hexdigest(),
            "id_label_pairs_sha256": hashlib.sha256(canonical_json_bytes([{"label": row.label, "task_id": row.task_id} for row in rows])).hexdigest(),
            "label_one_count": sum(row.label == 1 for row in rows), "label_zero_count": sum(row.label == 0 for row in rows),
        },
        "execution": execution, "fixed_inputs_sha256": "0" * 64,
        "metrics": {
            "difficulty": [], "points": [_threshold_point(rows, threshold) for threshold in THRESHOLDS],
            "threshold_count": 11,
        },
        "records": [row.to_dict() for row in rows], "runtime_identity": {"fixture": True},
        "scope": REPORT_SCOPE, "status": "complete",
    })
    _write_exclusive(paths.candidate / REPORT_NAME, pretty_json_bytes(report))
    (paths.candidate / ATTEMPT_NAME).unlink()
    _fsync_dir(paths.candidate)
    _rename_no_replace(paths.candidate, paths.final)
    _fsync_dir(paths.final.parent)
    tracked = build_tracked_result(report, paths.final / REPORT_NAME, paths.root)
    _write_tracked(paths, tracked)
    return _summary("sweep", report, tracked, paths, prediction=True, metric=True)
