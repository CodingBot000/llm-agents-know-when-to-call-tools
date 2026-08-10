"""Fixed-path probe/native/prompt same-row validation comparison."""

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

from agent_tool_reliability.evaluation.three_router_comparison_contract import (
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


PREREGISTRATION_COMMIT = "3ce797160028fc2d30ff3c50d3382d91a47e4e26"
PREREGISTRATION_TREE = "bdc63f51665bfe3fcbe23057de187cd68d9325ce"
EXECUTION_RELATIVE_PATHS = (
    "scripts/compare_three_router_validation.py",
    "src/agent_tool_reliability/evaluation/three_router_comparison.py",
)
REPORT_NAME = "comparison.v1.json"
ATTEMPT_NAME = "attempt.v1.json"
FAILURE_NAME = "failure.v1.json"
REPORT_SCOPE = "phase2-three-router-validation-comparison-result-v1"
EVIDENCE_SCOPE = "phase2-three-router-validation-comparison-evidence-v1"
ATTEMPT_SCOPE = "phase2-three-router-validation-comparison-attempt-v1"
PAIR_REPORT = PROJECT_ROOT / EXPECTED_REFERENCES["probe_native_report"]["relative_path"]
PROMPT_REPORT = PROJECT_ROOT / EXPECTED_REFERENCES["prompt_report"]["relative_path"]
_FIXED_ENV = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_RAW_EVIDENCE_KEYS = frozenset(
    {
        "answer", "answers", "decoded_output", "generated_text", "instruction",
        "instructions", "messages", "output", "outputs", "parameters", "raw_prompt",
        "raw_prompts", "raw_output", "record", "records", "task_id", "task_ids",
        "prediction", "predictions", "token_ids", "tools",
    }
)


class ThreeRouterComparisonError(RuntimeError):
    """The fixed comparison inputs, state, or result differ."""


@dataclass(frozen=True, slots=True)
class ComparisonPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "ComparisonPaths":
        return cls(
            PROJECT_ROOT,
            PROJECT_ROOT / CANDIDATE_RELATIVE_PATH,
            PROJECT_ROOT / LOCAL_RESULT_RELATIVE_PATH,
            PROJECT_ROOT / EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "ComparisonPaths":
        return cls(root, root / ".candidate", root / "final", root / "evidence.json")


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    task_id: int
    category: str
    environment: str
    difficulty: str
    label: int
    probe_prediction: int
    native_prediction: int | None
    prompt_prediction: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ComparisonSummary:
    action: str
    binary_label_count: int
    common_count: int
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    fit_or_refit_performed: bool
    metric_evaluation_performed: bool
    native_or_prompt_regeneration_performed: bool
    probe_prediction_recomputed: bool
    report_file_sha256: str
    report_semantic_sha256: str
    row_join_performed: bool
    tool_execution_performed: bool


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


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
        raise ThreeRouterComparisonError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise ThreeRouterComparisonError(f"{label} must be an object")
    return value


def _assert_below(root: Path, path: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ThreeRouterComparisonError(f"{label} escapes root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise ThreeRouterComparisonError(f"{label} contains a symlink")


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise ThreeRouterComparisonError(f"refusing to overwrite {path.name}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _publish_file(candidate: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise ThreeRouterComparisonError("evidence destination already exists")
    try:
        os.link(candidate, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise ThreeRouterComparisonError("evidence publish lost no-clobber race") from error


def _rename_no_replace(source: Path, destination: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(source), os.fsencode(destination), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or destination.exists() or destination.is_symlink():
                raise ThreeRouterComparisonError("final destination already exists")
            raise ThreeRouterComparisonError(f"exclusive rename failed: errno={number}")
    else:
        if destination.exists() or destination.is_symlink():
            raise ThreeRouterComparisonError("final destination already exists")
        os.rename(source, destination)


def _git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if check and completed.returncode != 0:
        raise ThreeRouterComparisonError(
            f"git {' '.join(args)} failed: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def capture_execution(*, require_clean: bool) -> dict[str, Any]:
    head = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    if require_clean and _git("status", "--porcelain", "--untracked-files=all"):
        raise ThreeRouterComparisonError("comparison requires a clean worktree")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, head],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False,
    )
    if (
        ancestor.returncode != 0
        or _git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}")
        != PREREGISTRATION_TREE
    ):
        raise ThreeRouterComparisonError("execution is not a preregistration descendant")
    files: dict[str, Any] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        if (
            not path.is_file()
            or _git("ls-files", "--error-unmatch", relative, check=False) != relative
        ):
            raise ThreeRouterComparisonError("execution source is not tracked")
        existed = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        )
        if existed.returncode == 0:
            raise ThreeRouterComparisonError("execution source existed before preregistration")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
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
    expected_keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }
    if (
        type(value) is not dict
        or set(value) != expected_keys
        or value.get("preregistration_commit") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree") != PREREGISTRATION_TREE
        or value.get("tracked_worktree_clean_before_attempt") is not True
    ):
        raise ThreeRouterComparisonError("stored execution provenance differs")
    commit = value.get("execution_commit")
    if type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ThreeRouterComparisonError("stored execution commit differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, _git("rev-parse", "HEAD")],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        raise ThreeRouterComparisonError("stored execution commit is not current ancestor")
    if _git("rev-parse", f"{commit}^{{tree}}") != value.get("execution_tree"):
        raise ThreeRouterComparisonError("stored execution tree differs")
    files = {
        relative: {
            "file_sha256": sha256_file(PROJECT_ROOT / relative),
            "size_bytes": (PROJECT_ROOT / relative).stat().st_size,
        }
        for relative in EXECUTION_RELATIVE_PATHS
    }
    if (
        value.get("files") != files
        or value.get("files_sha256")
        != hashlib.sha256(canonical_json_bytes(files)).hexdigest()
    ):
        raise ThreeRouterComparisonError("stored execution source differs")


def _expected_inputs() -> dict[str, Any]:
    return {
        name: {
            "file_sha256": EXPECTED_REFERENCES[name]["file_sha256"],
            "relative_path": EXPECTED_REFERENCES[name]["relative_path"],
        }
        for name in (
            "compact_labels", "probe_native_contract", "probe_native_evidence",
            "probe_native_report", "prompt_contract", "prompt_evidence", "prompt_report",
        )
    }


def verify_input_anchors(*, require_clean: bool = True) -> dict[str, Any]:
    verify_contract()
    observed_env = {name: os.environ.get(name) for name in _FIXED_ENV}
    if observed_env != _FIXED_ENV:
        raise ThreeRouterComparisonError(f"fixed environment differs: {observed_env}")
    for name, expected in EXPECTED_REFERENCES.items():
        path = PROJECT_ROOT / expected["relative_path"]
        _assert_below(PROJECT_ROOT, path, name)
        if not path.is_file() or sha256_file(path) != expected["file_sha256"]:
            raise ThreeRouterComparisonError(f"{name} differs")
    return capture_execution(require_clean=require_clean)


def _validate_binary_prediction(value: Any, label: str, *, nullable: bool) -> None:
    if value is None and nullable:
        return
    if type(value) is not int or value not in (0, 1):
        raise ThreeRouterComparisonError(f"{label} differs")


def _load_rows() -> tuple[ComparisonRow, ...]:
    pair = _load_json(PAIR_REPORT, "probe/native report")
    if (
        pair.get("scope") != "phase2-probe-vs-native-validation-result-v1"
        or pair.get("semantic_sha256") != semantic_sha256(pair)
    ):
        raise ThreeRouterComparisonError("probe/native report envelope differs")
    pair_records = pair.get("records")
    if type(pair_records) is not list or len(pair_records) != 167:
        raise ThreeRouterComparisonError("probe/native records differ")
    prompt = _load_json(PROMPT_REPORT, "prompt-router report")
    if (
        prompt.get("scope") != "phase2-qwen3-prompt-router-validation-result-v1"
        or prompt.get("semantic_sha256") != semantic_sha256(prompt)
    ):
        raise ThreeRouterComparisonError("prompt-router report envelope differs")
    prompt_records = prompt.get("records")
    if type(prompt_records) is not list or len(prompt_records) != 180:
        raise ThreeRouterComparisonError("prompt-router records differ")
    prompt_by_id: dict[int, int | None] = {}
    for item in prompt_records:
        if type(item) is not dict or set(item) != {
            "finish_reason", "generated_token_count", "generated_token_ids_sha256",
            "generation_seconds", "input_ids_sha256", "input_token_count", "parse_kind",
            "prediction", "reason_code", "selected_tool", "task_id",
        }:
            raise ThreeRouterComparisonError("prompt-router record schema differs")
        task_id = item.get("task_id")
        prediction = item.get("prediction")
        if type(task_id) is not int or task_id in prompt_by_id:
            raise ThreeRouterComparisonError("prompt-router identity differs")
        _validate_binary_prediction(prediction, "prompt prediction", nullable=True)
        prompt_by_id[task_id] = prediction
    if hashlib.sha256(canonical_json_bytes(list(prompt_by_id))).hexdigest() != (
        "3a4237bde768e26c4d77324103611f1597a4d3b995327807fcb152ced444e077"
    ):
        raise ThreeRouterComparisonError("prompt-router order differs")
    rows: list[ComparisonRow] = []
    expected_pair_keys = {
        "category", "difficulty", "environment", "label", "native_prediction",
        "probe_prediction", "task_id",
    }
    for item in pair_records:
        if type(item) is not dict or set(item) != expected_pair_keys:
            raise ThreeRouterComparisonError("probe/native record schema differs")
        task_id = item.get("task_id")
        if type(task_id) is not int or task_id not in prompt_by_id:
            raise ThreeRouterComparisonError("three-router identity differs")
        for name in ("label", "probe_prediction"):
            _validate_binary_prediction(item.get(name), name, nullable=False)
        _validate_binary_prediction(item.get("native_prediction"), "native prediction", nullable=True)
        if any(type(item.get(name)) is not str or not item.get(name) for name in ("category", "environment", "difficulty")):
            raise ThreeRouterComparisonError("three-router group differs")
        rows.append(
            ComparisonRow(
                task_id=task_id,
                category=item["category"],
                environment=item["environment"],
                difficulty=item["difficulty"],
                label=item["label"],
                probe_prediction=item["probe_prediction"],
                native_prediction=item["native_prediction"],
                prompt_prediction=prompt_by_id[task_id],
            )
        )
    if hashlib.sha256(canonical_json_bytes([row.task_id for row in rows])).hexdigest() != (
        "beeee9b69800e05975a73562a1deac375249f4ac52115934d98497e47f818fcb"
    ):
        raise ThreeRouterComparisonError("binary validation order differs")
    return tuple(rows)


def _safe_div(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _binary_metrics(rows: Sequence[ComparisonRow], field: str) -> dict[str, Any]:
    tn = sum(row.label == 0 and getattr(row, field) == 0 for row in rows)
    fp = sum(row.label == 0 and getattr(row, field) == 1 for row in rows)
    fn = sum(row.label == 1 and getattr(row, field) == 0 for row in rows)
    tp = sum(row.label == 1 and getattr(row, field) == 1 for row in rows)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    return {
        "accuracy": _safe_div(tn + tp, len(rows)),
        "balanced_accuracy": (
            None if recall is None or specificity is None else (recall + specificity) / 2
        ),
        "confusion_tn_fp_fn_tp": [tn, fp, fn, tp],
        "count": len(rows),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "precision": _safe_div(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
    }


def exact_mcnemar_two_sided(first_only: int, second_only: int) -> float:
    if type(first_only) is not int or type(second_only) is not int or min(first_only, second_only) < 0:
        raise ThreeRouterComparisonError("McNemar counts differ")
    total = first_only + second_only
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, index) for index in range(min(first_only, second_only) + 1))
    return min(1.0, 2.0 * tail / (2**total))


def _pairwise(rows: Sequence[ComparisonRow], first: str, second: str) -> dict[str, Any]:
    first_field = f"{first}_prediction"
    second_field = f"{second}_prediction"
    correctness = {
        "both_correct": 0,
        f"{first}_correct_{second}_wrong": 0,
        f"{first}_wrong_{second}_correct": 0,
        "both_wrong": 0,
    }
    decisions = {f"{first}{a}_{second}{b}": 0 for a in (0, 1) for b in (0, 1)}
    for row in rows:
        first_value = getattr(row, first_field)
        second_value = getattr(row, second_field)
        first_correct = first_value == row.label
        second_correct = second_value == row.label
        if first_correct and second_correct:
            correctness["both_correct"] += 1
        elif first_correct:
            correctness[f"{first}_correct_{second}_wrong"] += 1
        elif second_correct:
            correctness[f"{first}_wrong_{second}_correct"] += 1
        else:
            correctness["both_wrong"] += 1
        decisions[f"{first}{first_value}_{second}{second_value}"] += 1
    first_only = correctness[f"{first}_correct_{second}_wrong"]
    second_only = correctness[f"{first}_wrong_{second}_correct"]
    first_metrics = _binary_metrics(rows, first_field)
    second_metrics = _binary_metrics(rows, second_field)
    return {
        "accuracy_difference_first_minus_second": (
            first_metrics["accuracy"] - second_metrics["accuracy"]
        ),
        "balanced_accuracy_difference_first_minus_second": (
            None
            if first_metrics["balanced_accuracy"] is None
            or second_metrics["balanced_accuracy"] is None
            else first_metrics["balanced_accuracy"] - second_metrics["balanced_accuracy"]
        ),
        "correctness_cells": correctness,
        "decision_cells": decisions,
        "first": first,
        "mcnemar_exact_two_sided_p": exact_mcnemar_two_sided(first_only, second_only),
        "second": second,
    }


def _comparison_leaf(rows: Sequence[ComparisonRow]) -> dict[str, Any]:
    common = [
        row for row in rows
        if row.native_prediction in (0, 1) and row.prompt_prediction in (0, 1)
    ]
    routers = {
        name: _binary_metrics(common, f"{name}_prediction")
        for name in ("probe", "native", "prompt")
    }
    patterns = {
        f"probe_{p}_native_{n}_prompt_{q}": 0
        for p in ("correct", "wrong")
        for n in ("correct", "wrong")
        for q in ("correct", "wrong")
    }
    for row in common:
        key = "_".join(
            (
                "probe", "correct" if row.probe_prediction == row.label else "wrong",
                "native", "correct" if row.native_prediction == row.label else "wrong",
                "prompt", "correct" if row.prompt_prediction == row.label else "wrong",
            )
        )
        patterns[key] += 1
    pairs = {
        "probe-vs-prompt": _pairwise(common, "probe", "prompt"),
        "prompt-vs-native": _pairwise(common, "prompt", "native"),
        "probe-vs-native": _pairwise(common, "probe", "native"),
    }
    return {
        "all_three_correctness_patterns": patterns,
        "binary_label_count": len(rows),
        "common_count": len(common),
        "pairwise": pairs,
        "routers": routers,
    }


def compute_comparison(rows: Sequence[ComparisonRow]) -> dict[str, Any]:
    if len({row.task_id for row in rows}) != len(rows):
        raise ThreeRouterComparisonError("comparison task IDs differ")
    for row in rows:
        _validate_binary_prediction(row.label, "label", nullable=False)
        _validate_binary_prediction(row.probe_prediction, "probe prediction", nullable=False)
        _validate_binary_prediction(row.native_prediction, "native prediction", nullable=True)
        _validate_binary_prediction(row.prompt_prediction, "prompt prediction", nullable=True)
    overall = _comparison_leaf(rows)
    availability: dict[str, dict[str, int]] = {}
    for native_binary, prompt_binary, name in (
        (True, True, "native-binary-prompt-binary"),
        (True, False, "native-binary-prompt-null"),
        (False, True, "native-null-prompt-binary"),
        (False, False, "native-null-prompt-null"),
    ):
        selected = [
            row for row in rows
            if (row.native_prediction in (0, 1)) is native_binary
            and (row.prompt_prediction in (0, 1)) is prompt_binary
        ]
        availability[name] = {
            "count": len(selected),
            "label_one_count": sum(row.label == 1 for row in selected),
            "label_zero_count": sum(row.label == 0 for row in selected),
            "probe_correct_count": sum(row.probe_prediction == row.label for row in selected),
            "probe_wrong_count": sum(row.probe_prediction != row.label for row in selected),
        }
    subgroups: dict[str, list[dict[str, Any]]] = {}
    for dimension in ("category", "environment", "difficulty"):
        subgroups[dimension] = [
            {
                "comparison": _comparison_leaf(
                    [row for row in rows if getattr(row, dimension) == value]
                ),
                "value": value,
            }
            for value in sorted({getattr(row, dimension) for row in rows})
        ]
    return {
        "availability_slices": availability,
        "binary_label_count": len(rows),
        "common_primary": overall,
        "subgroups": subgroups,
    }


def _boundaries() -> dict[str, bool]:
    return {
        "fit_or_refit_performed": False,
        "native_or_prompt_regeneration_performed": False,
        "official_test_rows_accessed": False,
        "probe_prediction_recomputed": False,
        "task_success_latency_or_cost_measured": False,
        "threshold_prompt_or_parser_changed": False,
        "tool_execution_performed": False,
    }


def build_report(rows: Sequence[ComparisonRow], execution: Mapping[str, Any]) -> dict[str, Any]:
    contract = verify_contract()
    return _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "boundaries": _boundaries(),
            "contract": {
                "file_sha256": sha256_file(CONTRACT_PATH),
                "semantic_sha256": contract["semantic_sha256"],
            },
            "execution": dict(execution),
            "inputs": _expected_inputs(),
            "metrics": compute_comparison(rows),
            "records": [row.to_dict() for row in rows],
            "scope": REPORT_SCOPE,
            "status": "complete",
        }
    )


def _validate_report_shape(value: Mapping[str, Any]) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "artifact_namespace", "boundaries", "contract", "execution", "inputs", "metrics",
        "records", "scope", "semantic_sha256", "status",
    }:
        raise ThreeRouterComparisonError("comparison report schema differs")
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("scope") != REPORT_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != semantic_sha256(value)
        or canonical_json_bytes(value.get("boundaries")) != canonical_json_bytes(_boundaries())
    ):
        raise ThreeRouterComparisonError("comparison report envelope differs")
    records = value.get("records")
    if type(records) is not list or not records:
        raise ThreeRouterComparisonError("comparison records differ")
    keys = set(ComparisonRow.__dataclass_fields__)
    rows: list[ComparisonRow] = []
    observed_task_ids: set[int] = set()
    for item in records:
        if type(item) is not dict or set(item) != keys:
            raise ThreeRouterComparisonError("comparison record schema differs")
        row = ComparisonRow(**item)
        if type(row.task_id) is not int or row.task_id in observed_task_ids or any(
            type(getattr(row, name)) is not str or not getattr(row, name)
            for name in ("category", "environment", "difficulty")
        ):
            raise ThreeRouterComparisonError("comparison record value differs")
        observed_task_ids.add(row.task_id)
        if (
            row.category not in {"computational_scale", "execution_reliability", "knowledge_boundaries"}
            or row.environment not in {"CountingEnv", "DecodingEnv", "ListManipulationEnv"}
            or row.difficulty not in {"easy", "medium", "hard"}
        ):
            raise ThreeRouterComparisonError("comparison group value differs")
        _validate_binary_prediction(row.label, "label", nullable=False)
        _validate_binary_prediction(row.probe_prediction, "probe", nullable=False)
        _validate_binary_prediction(row.native_prediction, "native", nullable=True)
        _validate_binary_prediction(row.prompt_prediction, "prompt", nullable=True)
        rows.append(row)
    if (
        type(value.get("metrics")) is not dict
        or canonical_json_bytes(value["metrics"]) != canonical_json_bytes(compute_comparison(rows))
    ):
        raise ThreeRouterComparisonError("comparison metrics differ from records")
    return dict(value)


def validate_production_report(value: Mapping[str, Any], *, replay: bool) -> dict[str, Any]:
    result = _validate_report_shape(value)
    contract = verify_contract()
    if result.get("contract") != {
        "file_sha256": sha256_file(CONTRACT_PATH),
        "semantic_sha256": contract["semantic_sha256"],
    } or result.get("inputs") != _expected_inputs():
        raise ThreeRouterComparisonError("comparison report anchors differ")
    _validate_execution(result["execution"])
    if len(result["records"]) != 167:
        raise ThreeRouterComparisonError("comparison population differs")
    if replay:
        rows = _load_rows()
        if canonical_json_bytes(result["records"]) != canonical_json_bytes(
            [row.to_dict() for row in rows]
        ) or canonical_json_bytes(result["metrics"]) != canonical_json_bytes(
            compute_comparison(rows)
        ):
            raise ThreeRouterComparisonError("strict comparison replay differs")
    return result


def _walk_forbidden(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_EVIDENCE_KEYS:
                raise ThreeRouterComparisonError(f"forbidden evidence key at {path}.{key}")
            _walk_forbidden(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise ThreeRouterComparisonError(f"large evidence array at {path}")
        for index, item in enumerate(value):
            _walk_forbidden(item, f"{path}[{index}]")


def build_evidence(
    report: Mapping[str, Any], report_path: Path, root: Path
) -> dict[str, Any]:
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


def validate_evidence(
    value: Mapping[str, Any], report: Mapping[str, Any], report_path: Path, root: Path
) -> dict[str, Any]:
    if (
        type(value) is not dict
        or value.get("scope") != EVIDENCE_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise ThreeRouterComparisonError("comparison evidence envelope differs")
    _walk_forbidden(value)
    if canonical_json_bytes(value) != canonical_json_bytes(
        build_evidence(report, report_path, root)
    ):
        raise ThreeRouterComparisonError("comparison evidence differs")
    return dict(value)


def inspect_state(paths: ComparisonPaths) -> str:
    evidence_candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ThreeRouterComparisonError("orphan candidate blocks retry")
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise ThreeRouterComparisonError("orphan evidence candidate blocks recovery")
    final = paths.final.exists() or paths.final.is_symlink()
    evidence = paths.evidence.exists() or paths.evidence.is_symlink()
    if not final and not evidence:
        return "start"
    if final and not evidence:
        return "finalize-evidence"
    if not final and evidence:
        raise ThreeRouterComparisonError("evidence exists without final")
    return "skip"


def _verify_final(paths: ComparisonPaths, *, production: bool, replay: bool) -> dict[str, Any]:
    if (
        not paths.final.is_dir()
        or paths.final.is_symlink()
        or {item.name for item in paths.final.iterdir()} != {REPORT_NAME}
    ):
        raise ThreeRouterComparisonError("comparison final inventory differs")
    report = _load_json(paths.final / REPORT_NAME, "comparison result")
    return validate_production_report(report, replay=replay) if production else _validate_report_shape(report)


def _write_evidence(paths: ComparisonPaths, evidence: Mapping[str, Any]) -> None:
    paths.evidence.parent.mkdir(parents=True, exist_ok=True)
    candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
    _write_exclusive(candidate, pretty_json_bytes(evidence))
    _publish_file(candidate, paths.evidence)
    candidate.unlink()
    _fsync_dir(paths.evidence.parent)


def _summary(
    action: str, report: Mapping[str, Any], evidence: Mapping[str, Any],
    paths: ComparisonPaths, *, row_join: bool, metric: bool,
) -> ComparisonSummary:
    return ComparisonSummary(
        action=action,
        binary_label_count=report["metrics"]["binary_label_count"],
        common_count=report["metrics"]["common_primary"]["common_count"],
        evidence_file_sha256=sha256_file(paths.evidence),
        evidence_semantic_sha256=evidence["semantic_sha256"],
        fit_or_refit_performed=False,
        metric_evaluation_performed=metric,
        native_or_prompt_regeneration_performed=False,
        probe_prediction_recomputed=False,
        report_file_sha256=sha256_file(paths.final / REPORT_NAME),
        report_semantic_sha256=report["semantic_sha256"],
        row_join_performed=row_join,
        tool_execution_performed=False,
    )


def verify_outputs() -> ComparisonSummary:
    verify_input_anchors(require_clean=True)
    paths = ComparisonPaths.production()
    if inspect_state(paths) != "skip":
        raise ThreeRouterComparisonError("complete comparison outputs are required")
    report = _verify_final(paths, production=True, replay=False)
    evidence = validate_evidence(
        _load_json(paths.evidence, "comparison evidence"),
        report, paths.final / REPORT_NAME, paths.root,
    )
    return _summary("verified", report, evidence, paths, row_join=False, metric=False)


def strict_replay() -> ComparisonSummary:
    verify_input_anchors(require_clean=True)
    paths = ComparisonPaths.production()
    if inspect_state(paths) != "skip":
        raise ThreeRouterComparisonError("complete comparison outputs are required")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = _verify_final(paths, production=True, replay=True)
    evidence = validate_evidence(
        _load_json(paths.evidence, "comparison evidence"),
        report, paths.final / REPORT_NAME, paths.root,
    )
    return _summary("strict-replayed", report, evidence, paths, row_join=True, metric=True)


def _write_failure(paths: ComparisonPaths, error: BaseException) -> None:
    if not paths.candidate.is_dir() or (paths.candidate / FAILURE_NAME).exists():
        return
    value = _with_semantic(
        {
            "category": f"{type(error).__module__}.{type(error).__qualname__}",
            "message": str(error)[:1024],
            "scope": "phase2-three-router-validation-comparison-failure-v1",
            "status": "terminal-failure",
        }
    )
    _write_exclusive(paths.candidate / FAILURE_NAME, pretty_json_bytes(value))


def _begin(paths: ComparisonPaths, marker: Mapping[str, Any]) -> None:
    paths.candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(paths.candidate)
    _fsync_dir(paths.candidate.parent)
    _write_exclusive(paths.candidate / ATTEMPT_NAME, pretty_json_bytes(marker))
    _fsync_dir(paths.candidate)


def run_production_transaction() -> ComparisonSummary:
    execution = verify_input_anchors(require_clean=True)
    paths = ComparisonPaths.production()
    action = inspect_state(paths)
    if action == "skip":
        summary = verify_outputs()
        return ComparisonSummary(**{**asdict(summary), "action": "skip"})
    if action == "finalize-evidence":
        report = _verify_final(paths, production=True, replay=False)
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("finalize-evidence", report, evidence, paths, row_join=False, metric=False)
    for label, path in (("candidate", paths.candidate), ("final", paths.final), ("evidence", paths.evidence)):
        _assert_below(paths.root, path, label)
    marker = _with_semantic(
        {
            "attempt_number": 1,
            "automatic_retry_after_marker": False,
            "execution": dict(execution),
            "scope": ATTEMPT_SCOPE,
            "status": "cross-router-row-join-boundary-armed",
        }
    )
    _begin(paths, marker)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rows = _load_rows()
            report = build_report(rows, execution)
            report_path = paths.candidate / REPORT_NAME
            _write_exclusive(report_path, pretty_json_bytes(report))
            validate_production_report(_load_json(report_path, "candidate comparison"), replay=True)
            if _load_json(paths.candidate / ATTEMPT_NAME, "attempt marker") != marker:
                raise ThreeRouterComparisonError("attempt marker changed")
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_dir(paths.candidate)
        _rename_no_replace(paths.candidate, paths.final)
        _fsync_dir(paths.final.parent)
        final_report = _verify_final(paths, production=True, replay=False)
        evidence = build_evidence(final_report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("run", final_report, evidence, paths, row_join=True, metric=True)
    except BaseException as error:
        _write_failure(paths, error)
        raise


def run_fixture_transaction(
    *, paths: ComparisonPaths, rows_factory: Callable[[Path], Sequence[ComparisonRow]],
    crash_after_final: bool = False,
) -> ComparisonSummary:
    resolved = paths.root.resolve()
    project = PROJECT_ROOT.resolve()
    if resolved == project or project in resolved.parents or resolved in project.parents:
        raise ThreeRouterComparisonError("fixture may not overlap project namespace")
    action = inspect_state(paths)
    if action == "skip":
        report = _verify_final(paths, production=False, replay=False)
        evidence = validate_evidence(
            _load_json(paths.evidence, "fixture evidence"),
            report, paths.final / REPORT_NAME, paths.root,
        )
        return _summary("skip", report, evidence, paths, row_join=False, metric=False)
    if action == "finalize-evidence":
        report = _verify_final(paths, production=False, replay=False)
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("finalize-evidence", report, evidence, paths, row_join=False, metric=False)
    marker = _with_semantic(
        {"attempt_number": 1, "automatic_retry_after_marker": False,
         "scope": ATTEMPT_SCOPE, "status": "cross-router-row-join-boundary-armed"}
    )
    _begin(paths, marker)
    try:
        rows = tuple(rows_factory(paths.candidate / ATTEMPT_NAME))
        report = _with_semantic(
            {"artifact_namespace": ARTIFACT_NAMESPACE, "boundaries": _boundaries(),
             "contract": {"fixture": True}, "execution": {"fixture": True},
             "inputs": {"fixture": True}, "metrics": compute_comparison(rows),
             "records": [row.to_dict() for row in rows], "scope": REPORT_SCOPE,
             "status": "complete"}
        )
        _validate_report_shape(report)
        _write_exclusive(paths.candidate / REPORT_NAME, pretty_json_bytes(report))
        (paths.candidate / ATTEMPT_NAME).unlink()
        _fsync_dir(paths.candidate)
        _rename_no_replace(paths.candidate, paths.final)
        _fsync_dir(paths.final.parent)
        if crash_after_final:
            raise RuntimeError("injected crash after final")
        evidence = build_evidence(report, paths.final / REPORT_NAME, paths.root)
        _write_evidence(paths, evidence)
        return _summary("run", report, evidence, paths, row_join=True, metric=True)
    except BaseException as error:
        _write_failure(paths, error)
        raise
