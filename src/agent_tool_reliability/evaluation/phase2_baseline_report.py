"""Build the tracked raw-free Phase 2 decision-baseline summary."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULT_RELATIVE_PATH = "experiments/baseline/result.v1.json"
SUMMARY_RELATIVE_PATH = "experiments/baseline/summary.md"
RESULT_PATH = PROJECT_ROOT / RESULT_RELATIVE_PATH
SUMMARY_PATH = PROJECT_ROOT / SUMMARY_RELATIVE_PATH
SCOPE = "phase2-qwen3-decision-baseline-summary-v1"
EXPECTED_EVIDENCE = {
    "native": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_native_tool_choice_validation.v1.json",
        "file_sha256": "9ec90a11875dd27e90b8347bbee6745739ba0c8492b84b28f321e7d461906cb4",
        "semantic_sha256": "b7a234b18d2d36f2d76359d65b7c63912f7e5c85cfc773e1bafb3a6e063c0b8f",
    },
    "prompt": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_prompt_router_validation.v1.json",
        "file_sha256": "ed2bc888e62db7c6f0f683a46ef59bb235d4073fd7c78ae89caf5b2a8aab3550",
        "semantic_sha256": "0c9874dd203d83072954fd3f22626864fe09df3f35a0ae46fc5b8894ec5c0035",
    },
    "three_way": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_three_router_validation_comparison.v1.json",
        "file_sha256": "6b3faa4c0baa949ee7b2678b29140990c5a206378187acb446514391bd29a82a",
        "semantic_sha256": "a2462e4ee2945bd1ca812d9633789b173fdcbf314601d547d11e5079a63bce8f",
    },
}
_RAW_KEYS = frozenset(
    {
        "answer", "answers", "instruction", "instructions", "messages", "output",
        "outputs", "raw_output", "raw_prompt", "record", "records", "task_id",
        "task_ids", "prediction", "predictions", "token_ids", "tools",
    }
)


class Phase2BaselineReportError(RuntimeError):
    """The fixed Phase 2 summary inputs or outputs differ."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json_bytes({key: item for key, item in value.items() if key != "semantic_sha256"})
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise Phase2BaselineReportError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise Phase2BaselineReportError(f"{label} must be an object")
    return value


def _assert_no_symlink(path: Path, root: Path, label: str, *, require_file: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise Phase2BaselineReportError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise Phase2BaselineReportError(f"{label} contains a symlink")
    if require_file and not path.is_file():
        raise Phase2BaselineReportError(f"{label} is not a regular file")


def _evidence(name: str, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = EXPECTED_EVIDENCE[name]
    path = root / expected["relative_path"]
    _assert_no_symlink(path, root, name, require_file=True)
    if sha256_file(path) != expected["file_sha256"]:
        raise Phase2BaselineReportError(f"{name} evidence hash differs")
    value = _load_json(path, f"{name} evidence")
    if value.get("semantic_sha256") != expected["semantic_sha256"]:
        raise Phase2BaselineReportError(f"{name} evidence semantic hash differs")
    return value, {
        "file_sha256": expected["file_sha256"],
        "relative_path": expected["relative_path"],
        "semantic_sha256": expected["semantic_sha256"],
        "size_bytes": path.stat().st_size,
    }


def _walk_raw(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_KEYS:
                raise Phase2BaselineReportError(f"raw key at {path}.{key}")
            _walk_raw(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise Phase2BaselineReportError(f"large array at {path}")
        for index, item in enumerate(value):
            _walk_raw(item, f"{path}[{index}]")


def build_result(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    native, native_ref = _evidence("native", root)
    prompt, prompt_ref = _evidence("prompt", root)
    three, three_ref = _evidence("three_way", root)
    native_metrics = native.get("metrics", {}).get("overall", {})
    prompt_metrics = prompt.get("metrics", {}).get("overall", {})
    common = three.get("metrics", {}).get("common_primary", {})
    if (
        native_metrics.get("evaluable_count") != 157
        or prompt_metrics.get("evaluable_count") != 111
        or common.get("common_count") != 103
    ):
        raise Phase2BaselineReportError("baseline populations differ")
    result: dict[str, Any] = {
        "boundaries": {
            "descriptive_validation_only": True,
            "fit_or_refit_performed": False,
            "native_or_prompt_regeneration_performed": False,
            "official_test_rows_accessed": False,
            "task_success_latency_or_cost_measured": False,
            "tool_execution_performed": False,
            "unbiased_final_evaluation": False,
        },
        "dataset": {
            "assigned_validation_count": 180,
            "binary_label_count": 167,
            "role": "development-model-selection-validation",
        },
        "evidence": {
            "native": native_ref,
            "prompt": prompt_ref,
            "three_way": three_ref,
        },
        "independent_baselines": {
            "native": {
                "accuracy": native_metrics["accuracy"],
                "balanced_accuracy": native_metrics["balanced_accuracy"],
                "confusion_tn_fp_fn_tp": native_metrics["confusion_tn_fp_fn_tp"],
                "evaluable_count": native_metrics["evaluable_count"],
                "router_decision_count": native_metrics["router_decision_count"],
            },
            "prompt": {
                "accuracy": prompt_metrics["accuracy"],
                "balanced_accuracy": prompt_metrics["balanced_accuracy"],
                "confusion_tn_fp_fn_tp": prompt_metrics["confusion_tn_fp_fn_tp"],
                "evaluable_count": prompt_metrics["evaluable_count"],
                "router_decision_count": prompt_metrics["router_decision_count"],
            },
            "warning": "independent baseline rows differ; do not subtract these metrics",
        },
        "same_row_comparison": {
            "availability_slices": three["metrics"]["availability_slices"],
            "common_count": common["common_count"],
            "pairwise": common["pairwise"],
            "routers": common["routers"],
        },
        "scope": SCOPE,
        "status": "complete",
    }
    result["semantic_sha256"] = semantic_sha256(result)
    _walk_raw(result)
    return result


def build_summary(result: Mapping[str, Any]) -> str:
    common = result["same_row_comparison"]
    routers = common["routers"]
    pairs = common["pairwise"]
    native = result["independent_baselines"]["native"]
    prompt = result["independent_baselines"]["prompt"]
    return f"""# Phase 2 decision baseline summary

## 목적

Qwen3-1.7B의 probe-free tool routing interface 두 가지를 behavioral label에 대해 평가하고,
frozen hidden-state linear probe와 동일 행에서 기술적으로 비교한다.

## 독립 baseline 결과

| Router | Evaluable | Accuracy | Balanced accuracy | Confusion TN/FP/FN/TP |
|---|---:|---:|---:|---:|
| Native tool choice | {native['evaluable_count']} | {native['accuracy']:.10f} | {native['balanced_accuracy']:.10f} | {'/'.join(map(str, native['confusion_tn_fp_fn_tp']))} |
| Explicit TOOL/DIRECT prompt | {prompt['evaluable_count']} | {prompt['accuracy']:.10f} | {prompt['balanced_accuracy']:.10f} | {'/'.join(map(str, prompt['confusion_tn_fp_fn_tp']))} |

두 행 집합은 다르므로 위 balanced accuracy를 직접 빼지 않는다.

## Same-row 3-way comparison

세 router가 모두 binary decision을 낸 common population은 **{common['common_count']}행**이다.

| Router | Accuracy | Balanced accuracy | Confusion TN/FP/FN/TP |
|---|---:|---:|---:|
| Probe | {routers['probe']['accuracy']:.10f} | {routers['probe']['balanced_accuracy']:.10f} | {'/'.join(map(str, routers['probe']['confusion_tn_fp_fn_tp']))} |
| Prompt | {routers['prompt']['accuracy']:.10f} | {routers['prompt']['balanced_accuracy']:.10f} | {'/'.join(map(str, routers['prompt']['confusion_tn_fp_fn_tp']))} |
| Native | {routers['native']['accuracy']:.10f} | {routers['native']['balanced_accuracy']:.10f} | {'/'.join(map(str, routers['native']['confusion_tn_fp_fn_tp']))} |

- Probe − prompt balanced accuracy: {pairs['probe-vs-prompt']['balanced_accuracy_difference_first_minus_second']:+.10f}
- Prompt − native balanced accuracy: {pairs['prompt-vs-native']['balanced_accuracy_difference_first_minus_second']:+.10f}
- Probe − native balanced accuracy: {pairs['probe-vs-native']['balanced_accuracy_difference_first_minus_second']:+.10f}

## Coverage

- Native binary + prompt binary: {common['availability_slices']['native-binary-prompt-binary']['count']}
- Native binary + prompt null: {common['availability_slices']['native-binary-prompt-null']['count']}
- Native null + prompt binary: {common['availability_slices']['native-null-prompt-binary']['count']}
- Native null + prompt null: {common['availability_slices']['native-null-prompt-null']['count']}

Null은 0/1로 대체하지 않았다.

## 해석 한계

이 보고서는 development/model-selection validation의 decision-only 기술 통계다. Tool을 실제로 실행하지
않았고 task success, latency, token/cost 절감도 측정하지 않았다. 따라서 end-to-end agent baseline이나
unbiased final evaluation으로 해석하지 않는다.

Result semantic SHA-256: `{result['semantic_sha256']}`
"""


def _assert_fixed_paths(result_path: Path, summary_path: Path, root: Path) -> None:
    if (
        result_path.absolute() != (root / RESULT_RELATIVE_PATH).absolute()
        or summary_path.absolute() != (root / SUMMARY_RELATIVE_PATH).absolute()
    ):
        raise Phase2BaselineReportError("report paths are not fixed")


def _write_no_clobber(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise Phase2BaselineReportError(f"refusing to overwrite {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise Phase2BaselineReportError(f"orphan candidate for {path.name}")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    finally:
        if candidate.exists():
            candidate.unlink()


def author(
    result_path: Path = RESULT_PATH,
    summary_path: Path = SUMMARY_PATH,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    _assert_fixed_paths(result_path, summary_path, root)
    result = build_result(root)
    _write_no_clobber(result_path, pretty_json_bytes(result))
    _write_no_clobber(summary_path, build_summary(result).encode("utf-8"))
    return result


def verify(
    result_path: Path = RESULT_PATH,
    summary_path: Path = SUMMARY_PATH,
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    _assert_fixed_paths(result_path, summary_path, root)
    _assert_no_symlink(result_path, root, "result", require_file=True)
    _assert_no_symlink(summary_path, root, "summary", require_file=True)
    expected = build_result(root)
    if result_path.read_bytes() != pretty_json_bytes(expected):
        raise Phase2BaselineReportError("stored result differs")
    if summary_path.read_bytes() != build_summary(expected).encode("utf-8"):
        raise Phase2BaselineReportError("stored summary differs")
    return expected
