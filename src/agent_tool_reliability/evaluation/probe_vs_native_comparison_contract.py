"""Performance-blind contract for the Phase 2 probe-vs-native comparison."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = "configs/baselines/qwen3_1_7b_probe_vs_native_validation.v1.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
ARTIFACT_NAMESPACE = "phase2-probe-vs-native-validation-v1"
CONTRACT_VERSION = 1
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/compare_probe_vs_native_validation.py",
    "src/agent_tool_reliability/evaluation/probe_vs_native_comparison.py",
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/.probe_vs_native_validation_v1.candidate"
)
LOCAL_RESULT_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/probe_vs_native_validation_v1"
)
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase2_qwen3_1_7b_probe_vs_native_validation.v1.json"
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
    "probe_v2_python": {
        "relative_path": "environments/probe_v2/.python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
    },
    "probe_v2_pyproject": {
        "relative_path": "environments/probe_v2/pyproject.toml",
        "file_sha256": "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c",
    },
    "probe_v2_lock": {
        "relative_path": "environments/probe_v2/uv.lock",
        "file_sha256": "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa",
    },
    "probe_contract": {
        "relative_path": "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json",
        "file_sha256": "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20",
    },
    "probe_checkpoint": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors",
        "file_sha256": "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
    },
    "probe_report": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json",
        "file_sha256": "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
    },
    "probe_evidence": {
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
    },
    "native_contract": {
        "relative_path": "configs/baselines/qwen3_1_7b_native_tool_choice_validation.v1.json",
        "file_sha256": "ac5478be5b21cfd7eda58dde42b52f4c0a4a1e469f30c750110512a35acc0695",
    },
    "native_report": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/native_tool_choice_validation_v1/result.v1.json",
        "file_sha256": "a7273ab088f3f221aaeebd150e9b39087f42dd46d626c4e734e5302baee0d428",
    },
    "native_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_native_tool_choice_validation.v1.json",
        "file_sha256": "9ec90a11875dd27e90b8347bbee6745739ba0c8492b84b28f321e7d461906cb4",
    },
    "compact_labels": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json",
        "file_sha256": "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1",
    },
    "compact_feature_report": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json",
        "file_sha256": "e15a7cc504fecf185113618cf89fffb30c6c5045f26fce792f3011e244d852c2",
    },
    "compact_features": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.safetensors",
        "file_sha256": "e8ee4719d460d4b8f6c62dc71dbc3cb5eff76f04998892148ef24b33c2d19407",
    },
}

_IMPLEMENTATION_PATHS = (
    "scripts/prepare_probe_vs_native_comparison.py",
    "src/agent_tool_reliability/evaluation/probe_vs_native_comparison_contract.py",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ProbeVsNativeContractError(RuntimeError):
    """The preregistered paired-comparison contract differs."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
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


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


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
        raise ProbeVsNativeContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise ProbeVsNativeContractError(f"{label} must be an object")
    return value


def _require_regular_no_symlink(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ProbeVsNativeContractError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError as error:
            raise ProbeVsNativeContractError(f"{label} is missing") from error
        if stat.S_ISLNK(mode):
            raise ProbeVsNativeContractError(f"{label} contains a symlink")
    if not path.is_file():
        raise ProbeVsNativeContractError(f"{label} is not a regular file")


def _reference(name: str, root: Path) -> dict[str, Any]:
    expected = EXPECTED_REFERENCES[name]
    path = root / expected["relative_path"]
    _require_regular_no_symlink(path, root, name)
    observed = sha256_file(path)
    if observed != expected["file_sha256"]:
        raise ProbeVsNativeContractError(f"{name} hash differs")
    return {
        "file_sha256": observed,
        "relative_path": expected["relative_path"],
        "size_bytes": path.stat().st_size,
    }


def _implementation(root: Path) -> dict[str, Any]:
    files = {
        relative: {
            "file_sha256": sha256_file(root / relative),
            "size_bytes": (root / relative).stat().st_size,
        }
        for relative in _IMPLEMENTATION_PATHS
    }
    return {
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    }


def _verify_predecessors(root: Path) -> None:
    probe = _load_json(root / EXPECTED_REFERENCES["probe_evidence"]["relative_path"], "probe evidence")
    if (
        probe.get("scope") != "phase1h-qwen3-linear-probe-evidence-v2"
        or probe.get("status") != "verified_complete"
        or probe.get("semantic_sha256")
        != "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504"
        or probe.get("selection")
        != {"selected_c": 0.0001, "selected_candidate_index": 4}
        or probe.get("dataset", {}).get("validation", {}).get("binary_valid_count") != 167
    ):
        raise ProbeVsNativeContractError("probe predecessor differs")
    native = _load_json(root / EXPECTED_REFERENCES["native_evidence"]["relative_path"], "native evidence")
    if (
        native.get("scope") != "phase2-qwen3-native-tool-choice-validation-evidence-v1"
        or native.get("status") != "complete"
        or native.get("semantic_sha256")
        != "b7a234b18d2d36f2d76359d65b7c63912f7e5c85cfc773e1bafb3a6e063c0b8f"
        or native.get("result", {}).get("file_sha256")
        != EXPECTED_REFERENCES["native_report"]["file_sha256"]
        or native.get("metrics", {}).get("overall", {}).get("assigned_count") != 180
        or native.get("metrics", {}).get("overall", {}).get("router_decision_count") != 167
    ):
        raise ProbeVsNativeContractError("native predecessor differs")


def build_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    _verify_predecessors(root)
    references = {
        name: _reference(name, root) for name in sorted(EXPECTED_REFERENCES)
    }
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "native_aggregate_metrics_already_observed": True,
            "native_per_row_output_exists_local_but_was_not_read_by_author": True,
            "paired_disagreement_or_correctness_counts_observed": False,
            "probe_aggregate_metrics_already_observed": True,
            "probe_predictions_recomputed": False,
            "performance_blind_to_paired_comparison": True,
            "tool_execution_performed": False,
        },
        "comparison_policy": {
            "assigned_validation_count": 180,
            "binary_label_count": 167,
            "common_primary_population": "binary-label-and-native-binary-decision",
            "common_primary_expected_count_from_native_coverage": 157,
            "positive_class": 1,
            "probe": {
                "candidate_index": 4,
                "c": 0.0001,
                "decision_rule": "class-one-probability-greater-than-or-equal-0.5",
                "fit_or_refit_allowed": False,
                "scaler": "saved-train602-only-scaler",
            },
            "native": {
                "decision_source": "frozen-native-result-v1-record-prediction",
                "null_handling": "exclude-from-common-primary-and-report-separate-slice",
                "regeneration_allowed": False,
            },
            "primary": {
                "metric": "paired-common-balanced-accuracy-difference-probe-minus-native",
                "also_report": [
                    "paired-common-probe-balanced-accuracy",
                    "paired-common-native-balanced-accuracy",
                    "paired-common-accuracy-difference-probe-minus-native",
                ],
            },
            "paired_descriptive": {
                "correctness_cells": [
                    "both_correct", "probe_correct_native_wrong",
                    "probe_wrong_native_correct", "both_wrong",
                ],
                "decision_cells": ["probe0_native0", "probe0_native1", "probe1_native0", "probe1_native1"],
                "mcnemar_exact_two_sided": (
                    "min(1,2*sum(comb(b+c,k) for k=0..min(b,c))/2**(b+c)); "
                    "b=probe-correct-native-wrong;c=probe-wrong-native-correct"
                ),
                "mcnemar_is_descriptive_not_model_selection": True,
            },
            "coverage": {
                "native_null_binary_label_slice_reported_separately": True,
                "native_null_never_imputed_as_0_or_1": True,
                "probe_correctness_on_native_null_slice_descriptive_only": True,
            },
            "subgroups": ["category", "environment", "difficulty"],
            "subgroups_affect_policy": False,
            "zero_denominator_value": None,
        },
        "contract_version": CONTRACT_VERSION,
        "fixed_inputs": references,
        "future_execution": {
            "commands": ["verify-input", "compare", "verify", "strict-replay"],
            "compare_requires_explicit_confirmation": True,
            "future_runner_must_be_committed_clean_descendant": True,
            "future_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "numeric_attempt_limit": 1,
            "path_overrides_allowed": False,
            "synthetic_tests_must_not_read_production_rows_or_checkpoint": True,
        },
        "implementation": _implementation(root),
        "output_policy": {
            "candidate_relative_path": CANDIDATE_RELATIVE_PATH,
            "local_result_relative_path": LOCAL_RESULT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "durable_marker_before_first_probe_numeric_prediction": True,
            "warning_crash_or_candidate_forbids_same_version_retry": True,
            "final_publish_no_clobber": True,
            "tracked_evidence_raw_free_and_aggregate_only": True,
            "local_per_row_task_label_and_two_decisions_allowed": True,
        },
        "runtime_policy": {
            "environment": "environments/probe_v2",
            "python": "3.11.15",
            "numpy": "2.3.1",
            "safetensors": "0.5.3",
            "scikit_learn": "1.9.0",
            "threads": 1,
        },
        "scope_boundaries": {
            "fit_partial_fit_refit": False,
            "native_regeneration": False,
            "official_test_access": False,
            "prompt_policy_or_threshold_selection": False,
            "task_success_latency_or_cost_measured": False,
            "tool_execution": False,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _assert_fixed_contract_path(path: Path, root: Path) -> None:
    if path.absolute() != (root / CONTRACT_RELATIVE_PATH).absolute():
        raise ProbeVsNativeContractError("contract path is not fixed")


def write_contract_atomic(path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    _assert_fixed_contract_path(path, root)
    for relative in (CANDIDATE_RELATIVE_PATH, LOCAL_RESULT_RELATIVE_PATH, EVIDENCE_RELATIVE_PATH):
        target = root / relative
        if target.exists() or target.is_symlink():
            raise ProbeVsNativeContractError("comparison output already exists during authoring")
    value = build_contract(root)
    payload = pretty_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise ProbeVsNativeContractError("refusing to overwrite distinct contract bytes")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ProbeVsNativeContractError("orphan contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(candidate, path, follow_symlinks=False)
    candidate.unlink()
    return value


def verify_contract(path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    _assert_fixed_contract_path(path, root)
    stored = _load_json(path, "paired comparison contract")
    if stored.get("semantic_sha256") != semantic_sha256(stored):
        raise ProbeVsNativeContractError("stored contract semantic hash differs")
    fresh = build_contract(root)
    if canonical_json_bytes(stored) != canonical_json_bytes(fresh):
        raise ProbeVsNativeContractError("stored contract differs from fresh derivation")
    return stored
