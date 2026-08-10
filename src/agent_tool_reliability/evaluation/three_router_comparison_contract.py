"""Preregister the frozen probe/native/prompt same-row validation comparison."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = (
    "configs/baselines/qwen3_1_7b_three_router_validation_comparison.v1.json"
)
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
ARTIFACT_NAMESPACE = "phase2-three-router-validation-comparison-v1"
CONTRACT_VERSION = 1
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/compare_three_router_validation.py",
    "src/agent_tool_reliability/evaluation/three_router_comparison.py",
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/.three_router_validation_comparison_v1.candidate"
)
LOCAL_RESULT_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/three_router_validation_comparison_v1"
)
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase2_qwen3_1_7b_three_router_validation_comparison.v1.json"
)

EXPECTED_REFERENCES: dict[str, dict[str, str]] = {
    "root_python": {
        "relative_path": ".python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
    },
    "root_pyproject": {
        "relative_path": "pyproject.toml",
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
    },
    "root_lock": {
        "relative_path": "uv.lock",
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
    },
    "compact_labels": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json",
        "file_sha256": "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1",
    },
    "probe_native_contract": {
        "relative_path": "configs/baselines/qwen3_1_7b_probe_vs_native_validation.v1.json",
        "file_sha256": "6f667166e3104a886568d94dd7dff0f239e11338bd5ec86a6d6b65c3a2c37e29",
    },
    "probe_native_report": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/probe_vs_native_validation_v1/comparison.v1.json",
        "file_sha256": "b7c670e0113b2f56c8236f0f2a9ce945314e8b11d0d9f4088531af104bae3f06",
    },
    "probe_native_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_probe_vs_native_validation.v1.json",
        "file_sha256": "8df5d76518c912bbae22ee5b58c3436c94289528222422b6750a0bafb6bc7029",
    },
    "prompt_contract": {
        "relative_path": "configs/baselines/qwen3_1_7b_prompt_router_validation.v1.json",
        "file_sha256": "72b53c78d854ca2534ffe59026030750d6dc127a8d443e18cf67b4eca857ef1b",
    },
    "prompt_report": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/prompt_router_validation_v1/result.v1.json",
        "file_sha256": "fdd72556c16d917e9e151f58357a9988d2e37eb2acacb75957a3876695fb8595",
    },
    "prompt_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_prompt_router_validation.v1.json",
        "file_sha256": "ed2bc888e62db7c6f0f683a46ef59bb235d4073fd7c78ae89caf5b2a8aab3550",
    },
}

_IMPLEMENTATION_PATHS = (
    "scripts/prepare_three_router_comparison.py",
    "src/agent_tool_reliability/evaluation/three_router_comparison_contract.py",
)


class ThreeRouterContractError(RuntimeError):
    """The frozen three-router comparison contract differs."""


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
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        raise ThreeRouterContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise ThreeRouterContractError(f"{label} must be an object")
    return value


def _require_regular_no_symlink(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ThreeRouterContractError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError as error:
            raise ThreeRouterContractError(f"{label} is missing") from error
        if stat.S_ISLNK(mode):
            raise ThreeRouterContractError(f"{label} contains a symlink")
    if not path.is_file():
        raise ThreeRouterContractError(f"{label} is not a regular file")


def _reference(name: str, root: Path) -> dict[str, Any]:
    expected = EXPECTED_REFERENCES[name]
    path = root / expected["relative_path"]
    _require_regular_no_symlink(path, root, name)
    observed = sha256_file(path)
    if observed != expected["file_sha256"]:
        raise ThreeRouterContractError(f"{name} hash differs")
    return {
        "file_sha256": observed,
        "relative_path": expected["relative_path"],
        "size_bytes": path.stat().st_size,
    }


def _implementation(root: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in _IMPLEMENTATION_PATHS:
        path = root / relative
        _require_regular_no_symlink(path, root, relative)
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return {
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    }


def _verify_predecessors(root: Path) -> None:
    paired = _load_json(
        root / EXPECTED_REFERENCES["probe_native_evidence"]["relative_path"],
        "probe/native evidence",
    )
    if (
        paired.get("scope") != "phase2-probe-vs-native-validation-evidence-v1"
        or paired.get("status") != "complete"
        or paired.get("semantic_sha256")
        != "999fd6b963eb12dcb4ff8a4202625b05badbbfd401d1fcaf6ff3e69b803be90a"
        or paired.get("result", {}).get("file_sha256")
        != EXPECTED_REFERENCES["probe_native_report"]["file_sha256"]
        or paired.get("metrics", {}).get("binary_label_count") != 167
        or paired.get("metrics", {}).get("common_primary", {}).get("common_count") != 157
    ):
        raise ThreeRouterContractError("probe/native predecessor differs")
    prompt = _load_json(
        root / EXPECTED_REFERENCES["prompt_evidence"]["relative_path"],
        "prompt-router evidence",
    )
    overall = prompt.get("metrics", {}).get("overall", {})
    if (
        prompt.get("scope") != "phase2-qwen3-prompt-router-validation-evidence-v1"
        or prompt.get("status") != "complete"
        or prompt.get("semantic_sha256")
        != "0c9874dd203d83072954fd3f22626864fe09df3f35a0ae46fc5b8894ec5c0035"
        or prompt.get("result", {}).get("file_sha256")
        != EXPECTED_REFERENCES["prompt_report"]["file_sha256"]
        or overall.get("assigned_count") != 180
        or overall.get("label_binary_count") != 167
        or overall.get("evaluable_count") != 111
        or overall.get("router_decision_count") != 120
    ):
        raise ThreeRouterContractError("prompt-router predecessor differs")


def build_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    _verify_predecessors(root)
    references = {name: _reference(name, root) for name in sorted(EXPECTED_REFERENCES)}
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "probe_vs_native_paired_metrics_already_observed": True,
            "prompt_aggregate_metrics_already_observed": True,
            "prompt_per_row_records_read_only_for_own_result_verification": True,
            "prompt_involving_row_join_observed": False,
            "prompt_vs_native_paired_correctness_observed": False,
            "probe_vs_prompt_paired_correctness_observed": False,
            "three_way_common_count_observed": False,
            "comparison_rules_fixed_before_prompt_involving_join": True,
        },
        "comparison_policy": {
            "assigned_validation_count": 180,
            "binary_label_count": 167,
            "positive_class": 1,
            "routers": ["probe", "native", "prompt"],
            "common_primary_population": (
                "binary-label-and-probe-binary-and-native-binary-and-prompt-binary"
            ),
            "common_primary_count": "derive-once-at-comparison",
            "probe_source": "frozen-probe-native-report-v1-record-probe-prediction",
            "native_source": "frozen-probe-native-report-v1-record-native-prediction",
            "prompt_source": "frozen-prompt-router-result-v1-record-prediction",
            "null_handling": {
                "never_impute_router_null": True,
                "primary_excludes_any_native_or_prompt_null": True,
                "report_four_native_prompt_availability_slices": True,
                "slice_names": [
                    "native-binary-prompt-binary",
                    "native-binary-prompt-null",
                    "native-null-prompt-binary",
                    "native-null-prompt-null",
                ],
            },
            "primary_estimands": [
                "balanced-accuracy-difference-probe-minus-prompt-on-three-way-common",
                "balanced-accuracy-difference-prompt-minus-native-on-three-way-common",
            ],
            "also_report": [
                "balanced-accuracy-difference-probe-minus-native-on-three-way-common",
                "accuracy-and-confusion-for-each-router-on-three-way-common",
                "all-three-correctness-pattern-counts",
                "pairwise-correctness-cells-and-exact-two-sided-mcnemar",
                "pairwise-decision-cells",
                "coverage-and-null-slice-label-counts",
            ],
            "pair_order": ["probe-vs-prompt", "prompt-vs-native", "probe-vs-native"],
            "mcnemar_exact_two_sided": (
                "min(1,2*sum(comb(b+c,k) for k=0..min(b,c))/2**(b+c))"
            ),
            "subgroups": ["category", "environment", "difficulty"],
            "subgroups_descriptive_only": True,
            "one_class_balanced_accuracy": None,
            "zero_denominator_metric": None,
            "model_or_prompt_selection_from_comparison": False,
        },
        "contract_version": CONTRACT_VERSION,
        "fixed_inputs": references,
        "future_execution": {
            "commands": ["verify-input", "compare", "verify", "strict-replay"],
            "compare_requires_explicit_confirmation": True,
            "future_runner_must_be_committed_clean_descendant": True,
            "future_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "row_join_and_metric_attempt_limit": 1,
            "path_overrides_allowed": False,
            "synthetic_tests_must_not_read_production_reports": True,
        },
        "implementation": _implementation(root),
        "output_policy": {
            "candidate_relative_path": CANDIDATE_RELATIVE_PATH,
            "local_result_relative_path": LOCAL_RESULT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "durable_marker_before_first_cross_router_row_join": True,
            "warning_crash_or_candidate_forbids_same_version_retry": True,
            "final_publish_no_clobber": True,
            "tracked_evidence_raw_free_and_aggregate_only": True,
            "local_per_row_task_label_and_three_decisions_allowed": True,
        },
        "scope_boundaries": {
            "fit_partial_fit_refit": False,
            "native_or_prompt_regeneration": False,
            "probe_prediction_recomputation": False,
            "threshold_prompt_or_parser_change": False,
            "official_test_access": False,
            "tool_execution": False,
            "task_success_latency_or_cost_measured": False,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _assert_fixed_contract_path(path: Path, root: Path) -> None:
    if path.absolute() != (root / CONTRACT_RELATIVE_PATH).absolute():
        raise ThreeRouterContractError("contract path is not fixed")


def write_contract_atomic(
    path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    _assert_fixed_contract_path(path, root)
    for relative in (CANDIDATE_RELATIVE_PATH, LOCAL_RESULT_RELATIVE_PATH, EVIDENCE_RELATIVE_PATH):
        target = root / relative
        if target.exists() or target.is_symlink():
            raise ThreeRouterContractError("comparison output already exists during authoring")
    value = build_contract(root)
    payload = pretty_json_bytes(value)
    if path.exists() or path.is_symlink():
        _require_regular_no_symlink(path, root, "comparison contract")
        if path.read_bytes() != payload:
            raise ThreeRouterContractError("refusing to overwrite distinct contract bytes")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ThreeRouterContractError("orphan contract candidate exists")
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
    return value


def verify_contract(
    path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    _assert_fixed_contract_path(path, root)
    stored = _load_json(path, "three-router comparison contract")
    if stored.get("semantic_sha256") != semantic_sha256(stored):
        raise ThreeRouterContractError("stored contract semantic hash differs")
    fresh = build_contract(root)
    if canonical_json_bytes(stored) != canonical_json_bytes(fresh):
        raise ThreeRouterContractError("stored contract differs from fresh derivation")
    return stored
