"""Failure-informed v2 preregistration for the CountingEnv threshold sweep."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from agent_tool_reliability.evaluation import counting_threshold_sweep_contract as v1


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = "configs/thresholds/qwen3_1_7b_counting_threshold_sweep.v2.json"
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
SCOPE = "phase5-qwen3-counting-threshold-sweep-contract-v2"
THRESHOLDS = v1.THRESHOLDS
V1_UNCHANGED_SECTIONS = (
    "metric_policy",
    "population",
    "probe_replay",
    "proxy_cost_policy",
    "routing_outcome_policy",
    "threshold_grid",
)
EXPECTED_PREDECESSORS = {
    "v1_contract": {
        "relative_path": v1.CONTRACT_RELATIVE_PATH,
        "file_sha256": "0ca39f8019b6cd8e6275f9686a771584e5788b8277ba970a410872b71b78b52a",
        "semantic_sha256": "522381cc1531bdcb99a990fb9199d67c3a9d7f21966c471dc037569d51dfd8b7",
    },
    "v1_failure_evidence": {
        "relative_path": "experiments/manifests/phase5_qwen3_1_7b_counting_threshold_sweep_attempt1_failure.v1.json",
        "file_sha256": "09f0c9a3858ae0cf7308849985bd3da980ebe071260281cfb965cc7afbb5f283",
        "semantic_sha256": "d88150f706772dc0315419b6541fc6a228216740ba32f086333b5de44cae5e0e",
    },
    "v1_attempt_marker": {
        "relative_path": "experiments/local/phase5/qwen3_1_7b/.counting_threshold_sweep_v1.candidate/attempt.v1.json",
        "file_sha256": "d982b28254ec026e32fa2b493f66daa56ccd334d565b6fc519213efe1c340fb9",
        "semantic_sha256": "25d299fcb40afe463f57422f19fbf434feed09545fd51095d229132558f43f72",
    },
    "v1_failure_record": {
        "relative_path": "experiments/local/phase5/qwen3_1_7b/.counting_threshold_sweep_v1.candidate/failure.v1.json",
        "file_sha256": "2e0866fa20a73ab74fdd7b0eebf55da78fc04ccfabe44cef0e02e187b99a395a",
        "semantic_sha256": "05e98ac6f6295d7f0754c939525d203d9afc65117c2daa91d6d0af6be1192661",
    },
}
_RAW_KEYS = v1._RAW_KEYS


class CountingThresholdSweepContractV2Error(RuntimeError):
    """The fixed failure-informed threshold-sweep v2 contract differs."""


canonical_json_bytes = v1.canonical_json_bytes
pretty_json_bytes = v1.pretty_json_bytes
semantic_sha256 = v1.semantic_sha256
sha256_file = v1.sha256_file


def _assert_file(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingThresholdSweepContractV2Error(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingThresholdSweepContractV2Error(f"{label} contains a symlink")
    if not path.is_file():
        raise CountingThresholdSweepContractV2Error(f"{label} is not a regular file")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingThresholdSweepContractV2Error(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingThresholdSweepContractV2Error(f"{label} must be an object")
    return value


def _capture_predecessors(root: Path) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    for name, expected in EXPECTED_PREDECESSORS.items():
        path = root / expected["relative_path"]
        _assert_file(path, root, name)
        value = _load_json(path, name)
        if (
            sha256_file(path) != expected["file_sha256"]
            or value.get("semantic_sha256") != expected["semantic_sha256"]
            or semantic_sha256(value) != expected["semantic_sha256"]
        ):
            raise CountingThresholdSweepContractV2Error(f"{name} differs")
        captured[name] = {
            "file_sha256": expected["file_sha256"],
            "relative_path": expected["relative_path"],
            "semantic_sha256": expected["semantic_sha256"],
            "size_bytes": path.stat().st_size,
        }
    candidate = root / "experiments/local/phase5/qwen3_1_7b/.counting_threshold_sweep_v1.candidate"
    if candidate.is_symlink() or not candidate.is_dir():
        raise CountingThresholdSweepContractV2Error("preserved v1 candidate differs")
    if {path.name for path in candidate.iterdir()} != {"attempt.v1.json", "failure.v1.json"}:
        raise CountingThresholdSweepContractV2Error("preserved v1 candidate inventory differs")
    for absent in (
        root / "experiments/local/phase5/qwen3_1_7b/counting_threshold_sweep_v1",
        root / "experiments/threshold/counting_env_threshold_sweep.v1.json",
    ):
        if absent.exists() or absent.is_symlink():
            raise CountingThresholdSweepContractV2Error("illicit v1 success output exists")
    return captured


def _policy_digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json_bytes({key: value[key] for key in V1_UNCHANGED_SECTIONS})
    ).hexdigest()


def _walk_raw(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _RAW_KEYS:
                raise CountingThresholdSweepContractV2Error(f"raw key at {path}.{key}")
            _walk_raw(item, f"{path}.{key}")
    elif type(value) is list:
        if len(value) >= 100:
            raise CountingThresholdSweepContractV2Error(f"large array at {path}")
        for index, item in enumerate(value):
            _walk_raw(item, f"{path}[{index}]")


def build_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    original = v1.build_contract(root)
    value = deepcopy(original)
    value.pop("semantic_sha256")
    value["artifact_namespace"] = "phase5-counting-threshold-sweep-v2"
    value["authoring_boundary"] = {
        **value["authoring_boundary"],
        "v1_saved_parameter_prediction_replay_reexecuted": False,
        "v1_threshold_metrics_recomputed": False,
    }
    value["fixed_inputs"] = {
        **value["fixed_inputs"],
        **_capture_predecessors(root),
    }
    value["implementation_plan"] = {
        "planned_execution_files": [
            "scripts/run_counting_threshold_sweep_v2.py",
            "src/agent_tool_reliability/evaluation/counting_threshold_sweep_v2.py",
        ],
        "runner_must_be_committed_after_this_contract": True,
        "synthetic_tests_before_production": True,
    }
    value["output_policy"] = {
        **value["output_policy"],
        "local_report": "experiments/local/phase5/qwen3_1_7b/counting_threshold_sweep_v2/result.v2.json",
        "raw_free_tracked_result": "experiments/threshold/counting_env_threshold_sweep.v2.json",
    }
    value["persistence_policy"] = {
        **value["persistence_policy"],
        "preserve_v1_candidate_and_failure_bytes": True,
        "v2_uses_disjoint_candidate_final_and_result_paths": True,
    }
    value["prior_observations"] = {
        **value["prior_observations"],
        "known_at_authoring": [
            *value["prior_observations"]["known_at_authoring"],
            "v1 marker was armed before a structural-verifier argument TypeError",
            "v1 saved-parameter probability replay and threshold metrics remained unobserved",
        ],
        "v1_failure_informed": True,
    }
    value["correction_policy"] = {
        "population_grid_metrics_selected_candidate_and_cost_proxy_unchanged": True,
        "result_matching_or_grid_adjustment_forbidden": True,
        "sole_behavioral_code_change": (
            "pass ProbeV2ExecutionContext.execution_anchors to "
            "verify_probe_training_evidence_structural"
        ),
        "v1_policy_sha256": _policy_digest(original),
        "v2_policy_sha256": _policy_digest(value),
    }
    value["scope"] = SCOPE
    value["status"] = "preregistered-after-v1-type-error-before-threshold-replay"
    value["semantic_sha256"] = semantic_sha256(value)
    if value["correction_policy"]["v1_policy_sha256"] != value["correction_policy"]["v2_policy_sha256"]:
        raise CountingThresholdSweepContractV2Error("inherited v1 policy differs")
    _walk_raw(value)
    return value


def validate_contract(value: Mapping[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    expected = build_contract(root)
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise CountingThresholdSweepContractV2Error("threshold v2 contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise CountingThresholdSweepContractV2Error("threshold v2 semantic hash differs")
    return dict(value)


def _assert_contract_path(path: Path, root: Path) -> None:
    if path.absolute() != (root / CONTRACT_RELATIVE_PATH).absolute():
        raise CountingThresholdSweepContractV2Error("contract path is not fixed")


def write_contract_atomic(
    value: Mapping[str, Any], path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> None:
    _assert_contract_path(path, root)
    payload = pretty_json_bytes(validate_contract(value, root))
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise CountingThresholdSweepContractV2Error("refusing to overwrite contract")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise CountingThresholdSweepContractV2Error("orphan contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise CountingThresholdSweepContractV2Error("contract publish lost no-clobber race") from error
    finally:
        if candidate.exists():
            candidate.unlink()


def author() -> dict[str, Any]:
    value = build_contract()
    write_contract_atomic(value)
    return value


def verify() -> dict[str, Any]:
    _assert_contract_path(CONTRACT_PATH, PROJECT_ROOT)
    _assert_file(CONTRACT_PATH, PROJECT_ROOT, "threshold v2 contract")
    return validate_contract(_load_json(CONTRACT_PATH, "threshold v2 contract"))
