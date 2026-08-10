"""Preregister the recovered-materialization handoff to pilot evaluation v2."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/toolfailbench_routing_pilot_evaluation.v2.json"
)
ORIGINAL_CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/toolfailbench_routing_pilot.v1.json"
)
RECOVERY_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot_materialization_recovery.v2.json"
)
RECOVERY_REPORT_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_materialization_recovery_v2/recovery.v2.json"
)
SOURCE_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_materialization_v1.candidate"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_evaluation_v2.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_evaluation_v2"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot.v2.json"
)
SCOPE = "phase8-toolfailbench-routing-pilot-evaluation-v2"
PREDECESSOR_COMMIT = "4718e86c36505d2689d1e5d600cbfdeba37ffeb0"
PREDECESSOR_TREE = "7e80a1624172a42e9c17c11e9d07e56ac04f9b8c"
ORIGINAL_CONTRACT_FILE_SHA256 = (
    "c789746baa8089d79f6ffb8341ac77cf8b06b84a810eb7e87507772c44de8d76"
)
ORIGINAL_CONTRACT_SEMANTIC_SHA256 = (
    "b1e458bd980f8e3ac2809a0125e364fbe184dacbea605fbd73dcb8483f185fa7"
)
RECOVERY_EVIDENCE_FILE_SHA256 = (
    "2c719b7f9ef33b8ebbdc0e006c39a2f7a76cdd9b571524462423e6862dc70af2"
)
RECOVERY_EVIDENCE_SEMANTIC_SHA256 = (
    "94ffd4ce766dde4a19c7042afed0ac832a0c8f704056263d401489fea32a631b"
)
RECOVERY_REPORT_FILE_SHA256 = (
    "618ba75fe2ca9ccde27d43d3f36a019dca7e3b337fc13026815a3b54e0d23bfc"
)
RECOVERY_REPORT_SEMANTIC_SHA256 = (
    "71853fc48b3628716938e12bb5109f9773faf4680d4ecca29a2e8ae206d1343b"
)
SOURCE_FILES = {
    "attempt.v1.json": {
        "file_sha256": "9350d2f2e52c6006dcb435c73c4cf5653f41d495ee526c1565363445a71af99d",
        "size_bytes": 2_532,
    },
    "features.v1.safetensors": {
        "file_sha256": "1728037136f55e152dc952442f85a98476233a7e14032c5fb784b88760479513",
        "size_bytes": 9_503_896,
    },
    "materialization.v1.json": {
        "file_sha256": "df2cd6ed8032eb8d59d49714abd1704d1a664866fe689e7edf8f8162de458bc4",
        "size_bytes": 71_461,
    },
}
AUTHORING_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_toolfailbench_routing_pilot_evaluation_v2.py",
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_routing_pilot_evaluation_v2_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/evaluate_toolfailbench_routing_pilot_v2.py",
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot_evaluation_v2.py",
)
POLICY_KEYS = (
    "metrics",
    "routers",
    "runtime_policy",
    "selection",
    "study_boundary",
)
_FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "prediction", "predictions", "probabilities",
    "prompt", "prompts", "records", "row_ids", "selected_tool", "task_id",
    "task_ids", "token_ids", "tool_payload",
}


class ToolFailBenchEvaluationV2ContractError(RuntimeError):
    """The evaluation-v2 contract or recovered handoff is inconsistent."""


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchEvaluationV2ContractError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, child in enumerate(value):
            _validate_json(child, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ToolFailBenchEvaluationV2ContractError(
                    f"non-string JSON key at {path}"
                )
            _validate_json(child, f"{path}.{key}")
        return
    raise ToolFailBenchEvaluationV2ContractError(f"unsupported JSON at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _validate_json(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    _validate_json(value)
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {key: child for key, child in value.items() if key != "semantic_sha256"}
        )
    )


def _assert_no_symlink(path: Path, *, allow_missing: bool) -> None:
    try:
        relative = path.relative_to(PROJECT_ROOT)
    except ValueError:
        raise ToolFailBenchEvaluationV2ContractError("path escapes project root") from None
    current = PROJECT_ROOT
    if current.is_symlink():
        raise ToolFailBenchEvaluationV2ContractError("project root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolFailBenchEvaluationV2ContractError(
                f"symlink path component is forbidden: {current}"
            )
        if not current.exists():
            if allow_missing:
                return
            raise ToolFailBenchEvaluationV2ContractError(f"required path is absent: {current}")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_no_symlink(path, allow_missing=False)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchEvaluationV2ContractError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchEvaluationV2ContractError(f"{label} must be an object")
    _validate_json(value)
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ToolFailBenchEvaluationV2ContractError(
                    f"forbidden contract key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _file_reference(path: Path) -> dict[str, Any]:
    _assert_no_symlink(path, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchEvaluationV2ContractError(f"required file is absent: {path}")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
        "size_bytes": path.stat().st_size,
    }


def _verify_handoff() -> tuple[dict[str, Any], dict[str, Any]]:
    original_path = PROJECT_ROOT / ORIGINAL_CONTRACT_RELATIVE_PATH
    if sha256_file(original_path) != ORIGINAL_CONTRACT_FILE_SHA256:
        raise ToolFailBenchEvaluationV2ContractError("original contract bytes differ")
    original = _load_json(original_path, "original routing contract")
    if (
        original.get("semantic_sha256") != ORIGINAL_CONTRACT_SEMANTIC_SHA256
        or semantic_sha256(original) != ORIGINAL_CONTRACT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchEvaluationV2ContractError("original contract semantics differ")
    evidence_path = PROJECT_ROOT / RECOVERY_EVIDENCE_RELATIVE_PATH
    if sha256_file(evidence_path) != RECOVERY_EVIDENCE_FILE_SHA256:
        raise ToolFailBenchEvaluationV2ContractError("recovery evidence bytes differ")
    evidence = _load_json(evidence_path, "recovery evidence")
    if (
        evidence.get("semantic_sha256") != RECOVERY_EVIDENCE_SEMANTIC_SHA256
        or semantic_sha256(evidence) != RECOVERY_EVIDENCE_SEMANTIC_SHA256
        or evidence.get("status") != "recovery-evidence-complete"
        or evidence.get("pilot_rows") != 40
        or evidence.get("recovered_source", {}).get("source_files") != SOURCE_FILES
    ):
        raise ToolFailBenchEvaluationV2ContractError("recovery evidence semantics differ")
    report_path = PROJECT_ROOT / RECOVERY_REPORT_RELATIVE_PATH
    if (
        sha256_file(report_path) != RECOVERY_REPORT_FILE_SHA256
        or evidence.get("local_recovery_report") != _file_reference(report_path)
    ):
        raise ToolFailBenchEvaluationV2ContractError("recovery report reference differs")
    report = _load_json(report_path, "recovery report")
    if (
        report.get("semantic_sha256") != RECOVERY_REPORT_SEMANTIC_SHA256
        or semantic_sha256(report) != RECOVERY_REPORT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchEvaluationV2ContractError("recovery report semantics differ")
    source = PROJECT_ROOT / SOURCE_CANDIDATE_RELATIVE_PATH
    _assert_no_symlink(source, allow_missing=False)
    if not source.is_dir() or {item.name for item in source.iterdir()} != set(SOURCE_FILES):
        raise ToolFailBenchEvaluationV2ContractError("source candidate inventory differs")
    for name, reference in SOURCE_FILES.items():
        path = source / name
        if (
            _file_reference(path)["file_sha256"] != reference["file_sha256"]
            or path.stat().st_size != reference["size_bytes"]
        ):
            raise ToolFailBenchEvaluationV2ContractError(
                f"source candidate bytes differ: {name}"
            )
    return original, evidence


def _implementation_references() -> dict[str, dict[str, Any]]:
    return {
        relative: _file_reference(PROJECT_ROOT / relative)
        for relative in AUTHORING_IMPLEMENTATION_RELATIVE_PATHS
    }


def build_contract(*, require_future_runner_absent: bool = True) -> dict[str, Any]:
    original, recovery_evidence = _verify_handoff()
    if require_future_runner_absent:
        for relative in PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchEvaluationV2ContractError(
                    f"future evaluation runner already exists: {relative}"
                )
    implementation = _implementation_references()
    policy = {key: original[key] for key in POLICY_KEYS}
    policy_hashes = {
        key: sha256_bytes(canonical_json_bytes(value)) for key, value in policy.items()
    }
    value: dict[str, Any] = {
        "boundaries": {
            "default_or_prompt_generation_allowed": False,
            "official_test_access_allowed": False,
            "probe_fit_partial_fit_or_refit_allowed": False,
            "threshold_search_or_winner_selection_allowed": False,
            "tool_execution_allowed": False,
        },
        "contract_version": 2,
        "execution_plan": {
            "marker_before_checkpoint_tensor_prediction_or_metric": True,
            "no_fit_saved_parameter_replay": True,
            "structural_verify_separate_from_strict_replay": True,
            "tracked_evidence_last_no_clobber": True,
            "warning_crash_or_orphan_retry_allowed": False,
        },
        "handoff": {
            "recovery_evidence": {
                "file_sha256": RECOVERY_EVIDENCE_FILE_SHA256,
                "relative_path": RECOVERY_EVIDENCE_RELATIVE_PATH,
                "semantic_sha256": RECOVERY_EVIDENCE_SEMANTIC_SHA256,
            },
            "recovery_report": {
                "file_sha256": RECOVERY_REPORT_FILE_SHA256,
                "relative_path": RECOVERY_REPORT_RELATIVE_PATH,
                "semantic_sha256": RECOVERY_REPORT_SEMANTIC_SHA256,
            },
            "source_candidate": {
                "directory": SOURCE_CANDIDATE_RELATIVE_PATH,
                "files": {name: dict(reference) for name, reference in SOURCE_FILES.items()},
            },
        },
        "implementation": {
            "authoring_files": implementation,
            "authoring_files_sha256": sha256_bytes(canonical_json_bytes(implementation)),
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
        },
        "inherited_policy": {
            "original_contract_file_sha256": ORIGINAL_CONTRACT_FILE_SHA256,
            "original_contract_semantic_sha256": ORIGINAL_CONTRACT_SEMANTIC_SHA256,
            "policy": policy,
            "policy_hashes": policy_hashes,
            "policy_changed": False,
        },
        "outputs": {
            "candidate_directory": EVALUATION_CANDIDATE_RELATIVE_PATH,
            "final_directory": EVALUATION_FINAL_RELATIVE_PATH,
            "tracked_evidence": EVALUATION_EVIDENCE_RELATIVE_PATH,
        },
        "predecessor": {
            "commit": PREDECESSOR_COMMIT,
            "tree": PREDECESSOR_TREE,
        },
        "scope": SCOPE,
        "status": "preregistered-before-recovered-evaluation",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_contract(
    value: Mapping[str, Any], *, require_future_runner_absent: bool = False
) -> None:
    expected = build_contract(
        require_future_runner_absent=require_future_runner_absent
    )
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(
        expected
    ):
        raise ToolFailBenchEvaluationV2ContractError("evaluation-v2 contract differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchEvaluationV2ContractError("contract semantic hash differs")
    _scan_raw_free(value)


def _write_no_clobber(path: Path, payload: bytes) -> None:
    if path != PROJECT_ROOT / CONTRACT_RELATIVE_PATH:
        raise ToolFailBenchEvaluationV2ContractError("contract destination differs")
    _assert_no_symlink(path.parent, allow_missing=False)
    _assert_no_symlink(path, allow_missing=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchEvaluationV2ContractError("distinct contract exists")
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".candidate",
            delete=False,
        ) as destination:
            temporary = Path(destination.name)
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(temporary, path, follow_symlinks=False)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except FileExistsError:
        if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
            raise ToolFailBenchEvaluationV2ContractError(
                "competing contract bytes were preserved"
            ) from None
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def author_contract() -> dict[str, Any]:
    value = build_contract(require_future_runner_absent=True)
    _write_no_clobber(
        PROJECT_ROOT / CONTRACT_RELATIVE_PATH, pretty_json_bytes(value)
    )
    return verify_contract_file()


def verify_contract_file() -> dict[str, Any]:
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    value = _load_json(path, "evaluation-v2 contract")
    validate_contract(value, require_future_runner_absent=False)
    return {
        "contract_file_sha256": sha256_file(path),
        "contract_semantic_sha256": value["semantic_sha256"],
        "contract_size_bytes": path.stat().st_size,
        "recovery_evidence_file_sha256": RECOVERY_EVIDENCE_FILE_SHA256,
    }
