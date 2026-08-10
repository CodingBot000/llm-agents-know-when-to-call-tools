"""Preregister the v3-materialization handoff for official-test evaluation.

This module is deliberately standard-library-only.  It does not import a
numeric package, open the Safetensors payload as an array, predict, or compute
an official-test metric.  Version 2 changes only the materialization input
namespace; the scientific choices are copied exactly from the v1 contract.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_VERSION = 2
SCOPE = "phase1h-qwen3-official-test-evaluation-handoff-contract-v2"
ARTIFACT_NAMESPACE = "project_independent_official_test_evaluation_v2"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_evaluation.v2.json"
)
PREDECESSOR_CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_evaluation.v1.json"
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_probe_official_test_evaluation_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_evaluation_contract_v2.py"
    ),
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/evaluate_probe_official_test_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_v2.py"
    ),
)
LOCAL_RESULT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/official_test_evaluation_v2"
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_evaluation_v2.candidate"
)
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_evaluation.v2.json"
)

SCIENTIFIC_POLICY_KEYS = (
    "access_policy",
    "change_control",
    "claims",
    "evaluation_model",
    "materialization_policy",
    "metric_policy",
    "runtime_policy",
    "terminal_evaluation",
)

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "predecessor_contract": {
        "relative_path": PREDECESSOR_CONTRACT_RELATIVE_PATH,
        "file_sha256": "074a5d6b3c2182fd734d7c4d04b4a770165d0d41d4540b72a2c9b65d0414354b",
        "semantic_sha256": "a39e33f17bd5ca44857ed36c4376058e68da531a8e2b7c7065b1c683069ce464",
        "size_bytes": 17_424,
    },
    "baseline_checkpoint": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors",
        "file_sha256": "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
        "semantic_sha256": "20188750ec435214ad26949bcdd020a8a7187271a4672d76dffd7e62c88c00a5",
        "size_bytes": 4_276_968,
    },
    "baseline_report": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json",
        "file_sha256": "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
        "semantic_sha256": "84c5f85179cb3ce23802b9eed43934d3c1594e6a60aa47a2f9d33467451c6771",
        "size_bytes": 164_151,
    },
    "baseline_evidence": {
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "semantic_sha256": "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504",
        "size_bytes": 9_682,
    },
    "probe_v2_project": {
        "relative_path": "environments/probe_v2/pyproject.toml",
        "file_sha256": "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c",
        "size_bytes": 531,
    },
    "probe_v2_python": {
        "relative_path": "environments/probe_v2/.python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
        "size_bytes": 8,
    },
    "probe_v2_lock": {
        "relative_path": "environments/probe_v2/uv.lock",
        "file_sha256": "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa",
        "size_bytes": 7_934,
    },
    "source_index": {
        "relative_path": "data/processed/when2tool_single_hop_official_test_source.v2/index.v2.json",
        "file_sha256": "47ffb173642275245e8743c4fa68e0b54566864ef668c756a4741e9e5e4e49d6",
        "semantic_sha256": "8d475b33e750189d289c5dc30b92a92fdc45d49e0debc327591086d2a8419bb1",
        "size_bytes": 11_848_928,
    },
    "materialization_v3_contract": {
        "relative_path": "configs/probes/qwen3_1_7b_single_hop_official_test_materialization.v3.json",
        "file_sha256": "9fd6c781b8fc9a006d3fff587c2aca54ff2eb12182dc5674ab7b166926aa1a50",
        "size_bytes": 65_868,
    },
    "materialization_v3_readiness_evidence": {
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_official_test_materialization_readiness.v3.json",
        "file_sha256": "3e94faa46f4118b4d0bd5388315b3f375a5ae7eadf2cc45ccad7f214d52ed210",
        "semantic_sha256": "075c6fbd59fa77349fff0c2d66fe6634f79a4045b5122534cc12ece074bb38db",
        "size_bytes": 5_015,
    },
    "compact_labels_v3": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v3/consolidated/labels.v3.json",
        "file_sha256": "1b9f7fd20f4d9fa943f26c76ab8d5938282eb3783f2ff8cb149ff632de188420",
        "semantic_sha256": "9f7331c16e224599a63525e67de9249ec8e7b8666e72ef7b343cc0205b2e4917",
        "size_bytes": 695_763,
    },
    "compact_features_report_v3": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v3/consolidated/features.v3.json",
        "file_sha256": "76b1c154effd6bf05064ec53b1a17bddcf6acd097d1da550352594d858dc8eac",
        "semantic_sha256": "e8f03fbeba3a5093f0f40739f2120d7d1002108bc71b28d111dba8245e2f6f14",
        "size_bytes": 1_097_655,
    },
    "compact_features_tensor_v3": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v3/consolidated/features.v3.safetensors",
        "file_sha256": "6062e52d8d2e6d0f246a851f308319e50be405fceb7715902b8abeb40bbd5504",
        "size_bytes": 534_564_552,
    },
    "compact_readiness_v3": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v3/consolidated/readiness.v3.json",
        "file_sha256": "cca8e25d58c1b21c71a31fb7142e08e556b6e59fc48ddc98d2e9a2f591b42318",
        "semantic_sha256": "1482baa706f1e6c16a7b360bc9ddb3584743cba1298fc82484388eaefaf93af7",
        "size_bytes": 1_893,
    },
    "legacy_evaluator_source": {
        "relative_path": "src/agent_tool_reliability/evaluation/probe_official_test.py",
        "file_sha256": "057741499b3864c25b07e53819c3729fd04355e2982756d3224a2059365afea2",
        "size_bytes": 126_992,
    },
}

_FORBIDDEN_KEYS = frozenset(
    {
        "answer", "answers", "coefficient", "coefficients", "feature_values",
        "hidden_states", "hidden_values", "instruction", "instructions",
        "intercept", "intercepts", "label", "labels", "logits", "messages",
        "observations", "predictions", "probabilities", "prompt", "prompts",
        "records", "scaler_mean", "scaler_scale", "scaler_var", "task_id",
        "task_ids", "token_ids",
    }
)
_FORBIDDEN_IMPORTS = ("numpy", "safetensors", "scipy", "sklearn", "torch", "transformers")


class OfficialTestEvaluationContractV2Error(RuntimeError):
    """The v2 evaluation handoff contract or an anchor differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestEvaluationContractV2Error(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestEvaluationContractV2Error(f"non-string JSON key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise OfficialTestEvaluationContractV2Error(f"unsupported JSON type at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise OfficialTestEvaluationContractV2Error(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise OfficialTestEvaluationContractV2Error(f"{label} must be an object")
    _json_safe(value)
    return value


def _assert_no_symlink(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise OfficialTestEvaluationContractV2Error(f"{label} escapes project root") from error
    cursor = root
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise OfficialTestEvaluationContractV2Error(f"{label} contains symlink")


def _verify_reference(root: Path, name: str, reference: Mapping[str, Any]) -> None:
    path = root / str(reference["relative_path"])
    _assert_no_symlink(root, path, name)
    try:
        info = path.stat()
    except OSError as error:
        raise OfficialTestEvaluationContractV2Error(f"missing reference: {name}") from error
    if not stat.S_ISREG(info.st_mode):
        raise OfficialTestEvaluationContractV2Error(f"reference is not a regular file: {name}")
    if info.st_size != reference["size_bytes"] or sha256_file(path) != reference["file_sha256"]:
        raise OfficialTestEvaluationContractV2Error(f"reference bytes differ: {name}")
    if "semantic_sha256" in reference and path.suffix == ".json":
        value = _load_json(path, name)
        if value.get("semantic_sha256") != reference["semantic_sha256"] or semantic_sha256(value) != reference["semantic_sha256"]:
            raise OfficialTestEvaluationContractV2Error(f"reference semantic hash differs: {name}")


def _walk_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key.lower() in _FORBIDDEN_KEYS:
                raise OfficialTestEvaluationContractV2Error(f"forbidden key at {path}.{key}")
            _walk_raw_free(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _walk_raw_free(item, f"{path}[{index}]")


def _implementation_value(root: Path) -> dict[str, Any]:
    files = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative
        _assert_no_symlink(root, path, relative)
        if not path.is_file():
            raise OfficialTestEvaluationContractV2Error(f"implementation file absent: {relative}")
        files[relative] = {"file_sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    aggregate = hashlib.sha256(canonical_json_bytes(files)).hexdigest()
    return {"files": files, "files_sha256": aggregate}


def build_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    for name, reference in EXPECTED_REFERENCES.items():
        _verify_reference(root, name, reference)
    predecessor = _load_json(root / PREDECESSOR_CONTRACT_RELATIVE_PATH, "predecessor contract")
    inherited = {key: deepcopy(predecessor[key]) for key in SCIENTIFIC_POLICY_KEYS}
    readiness = _load_json(
        root / EXPECTED_REFERENCES["materialization_v3_readiness_evidence"]["relative_path"],
        "v3 readiness evidence",
    )
    if readiness.get("outcome") != {
        "checks": {
            "exact-source-order-2250": True,
            "feature-row-all-2250-finite-nonzero": True,
            "feature-shape-2250x29x2048": True,
            "label-feature-source-order-exact": True,
            "label-observation-all-2250-including-null": True,
        },
        "gate": {"materialization_ready": True, "official_metric_evaluation_performed": False},
        "row_count": 2250,
        "summary": {
            "assigned_count": 2250,
            "binary_valid_count": 1959,
            "label_one_count": 1217,
            "label_zero_count": 742,
            "null_count": 291,
        },
    }:
        raise OfficialTestEvaluationContractV2Error("v3 readiness outcome differs")
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "official_test_aggregate_label_counts_already_observed": True,
            "official_test_materialization_complete": True,
            "official_test_metric_or_prediction_observed": False,
            "performance_blind_to_official_test": True,
            "fit_refit_selection_or_threshold_search_performed": False,
            "numeric_packages_imported_by_contract_author": False,
        },
        "change_scope": {
            "only_materialization_handoff_version_changed": True,
            "legacy_v1_materialization_paths_are_absent": True,
            "scientific_policy_exactly_inherited_from_v1": True,
            "selected_checkpoint_or_candidate_changed": False,
            "threshold_metric_null_or_subgroup_policy_changed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "fixed_inputs": {name: deepcopy(dict(reference)) for name, reference in EXPECTED_REFERENCES.items()},
        "future_execution": {
            "commands": ["verify-input", "evaluate", "verify", "strict-replay"],
            "evaluate_requires_explicit_confirmation": True,
            "future_runner_must_be_committed_clean_descendant": True,
            "future_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "official_metric_attempt_limit": 1,
            "path_overrides_allowed": False,
            "runner_implementation_must_precede_metric_access": True,
        },
        "implementation": _implementation_value(root),
        "inherited_scientific_policy": inherited,
        "output_policy": {
            "candidate_relative_path": CANDIDATE_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "local_result_relative_path": LOCAL_RESULT_RELATIVE_PATH,
            "candidate_marker_before_prediction_or_metric": True,
            "candidate_or_warning_or_crash_forbids_same_version_retry": True,
            "final_without_evidence_allows_nonnumeric_evidence_finalize": True,
            "final_publish_no_clobber": True,
            "tracked_evidence_raw_free": True,
        },
        "scope": SCOPE,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _walk_raw_free(value)
    return value


def validate_contract(value: Mapping[str, Any], project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    if type(value) is not dict:
        raise OfficialTestEvaluationContractV2Error("contract must be an object")
    expected = build_contract(project_root)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestEvaluationContractV2Error("contract differs from current frozen derivation")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise OfficialTestEvaluationContractV2Error("contract semantic hash differs")
    return dict(value)


def verify_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    path = root / CONTRACT_RELATIVE_PATH
    _assert_no_symlink(root, path, "v2 evaluation contract")
    return validate_contract(_load_json(path, "v2 evaluation contract"), root)


def write_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    destination = root / CONTRACT_RELATIVE_PATH
    _assert_no_symlink(root, destination, "v2 evaluation contract")
    value = build_contract(root)
    payload = pretty_json_bytes(value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != payload:
            raise OfficialTestEvaluationContractV2Error("existing contract bytes differ")
        return value
    candidate = destination.with_name(f".{destination.name}.{os.getpid()}.candidate")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, destination)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if candidate.exists():
            candidate.unlink()
    return verify_contract(root)


def numeric_modules_loaded() -> list[str]:
    import sys
    return sorted(name for name in sys.modules if name.split(".", 1)[0] in _FORBIDDEN_IMPORTS)
