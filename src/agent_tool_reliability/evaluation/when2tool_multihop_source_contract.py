"""Preregister fixed-source access for the When2Tool multi-hop split.

This module is deliberately stdlib-only. Contract authoring may use already
observed repository-tree metadata, but it must not download Parquet bytes,
import a row reader, inspect task values, or evaluate a probe.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "phase7_when2tool_multihop_source_v2"
CONTRACT_VERSION = 2
CONTRACT_RELATIVE_PATH = "configs/multistep/when2tool_multihop_source.v2.json"

SOURCE_REPO_ID = "cesun/When2Tool"
SOURCE_REPO_TYPE = "dataset"
SOURCE_REVISION = "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
SOURCE_CONFIG = "multi_hop"
SOURCE_LICENSE = "mit"

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_when2tool_multihop_source.py",
    "src/agent_tool_reliability/evaluation/when2tool_multihop_source_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_when2tool_multihop_source.py",
    "src/agent_tool_reliability/evaluation/when2tool_multihop_source.py",
)

RAW_ROOT_RELATIVE_PATH = f"data/raw/when2tool/{SOURCE_REVISION}/multi_hop"
PROCESSED_DIRECTORY_RELATIVE_PATH = "data/processed/when2tool_multi_hop_source.v2"
CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "data/processed/.when2tool_multi_hop_source.v2.candidate"
)
MARKER_RELATIVE_PATH = f"{CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v2.json"
FINAL_INDEX_RELATIVE_PATH = f"{PROCESSED_DIRECTORY_RELATIVE_PATH}/index.v2.json"
FINAL_REPORT_RELATIVE_PATH = f"{PROCESSED_DIRECTORY_RELATIVE_PATH}/report.v2.json"
TRACKED_MANIFEST_RELATIVE_PATH = "data/manifests/when2tool_multi_hop_source.v2.json"

EXPECTED_REMOTE_FILES: dict[str, dict[str, Any]] = {
    "test": {
        "git_blob_sha1": "edaba9530f41d4bc66a510633021b8e36e37721f",
        "lfs_sha256": "2a8bb3450f5afcc834dae260aa56e33674f5edbc9c6ce7096693198d372f634a",
        "relative_path": "multi_hop/test-00000-of-00001.parquet",
        "row_count": 450,
        "size_bytes": 158_017,
        "split": "test",
        "xet_hash": "336cfc29fa29112a046724752b561a21181d9aef15fa49f590863a5862084941",
    },
    "train": {
        "git_blob_sha1": "c3dfab6628ea8b64f7e8061791850ba6f5e5d439",
        "lfs_sha256": "3ce97ecbff40e1bdcab0863fc67b9aa012b7b3b5310d4935d8c28f575abe8be2",
        "relative_path": "multi_hop/train-00000-of-00001.parquet",
        "row_count": 180,
        "size_bytes": 79_725,
        "split": "train",
        "xet_hash": "8ed9676cc944ef93ab231e011fb19197f9a7f9c37aa81b97aa909bc6d3f1b4a3",
    },
}

EXPECTED_SCHEMA = (
    ("id", "int64"),
    ("difficulty", "string"),
    ("multi_step", "bool"),
    ("instruction", "string"),
    ("env_name", "string"),
    ("tools", "string"),
    ("parameters", "string"),
    ("answer", "string"),
    ("steps", "string"),
    ("tags", "string"),
)
EXPECTED_DIFFICULTIES = ("easy", "medium", "hard")
EXPECTED_ENVIRONMENTS = ("CalculatorEnv", "CodeExecutorEnv", "RetrieverEnv")
EXPECTED_GROUP_COUNTS = {
    "test": {
        "per_difficulty": 150,
        "per_environment": 150,
        "per_environment_difficulty": 50,
    },
    "train": {
        "per_difficulty": 60,
        "per_environment": 60,
        "per_environment_difficulty": 20,
    },
}

EXPECTED_REFERENCE_FILES: dict[str, dict[str, Any]] = {
    "official_code_analysis": {
        "file_sha256": "4974bbc075f3717a09b010edef0c262f6aa7204f5b3c8be67c7c332538abab70",
        "relative_path": "OFFICIAL_CODE_ANALYSIS.md",
        "size_bytes": 38_612,
    },
    "paper_reproduction": {
        "file_sha256": "30daf87fd45bf853f339fd8bed24dfa4f381d901f476d69eeae4d2a4f081cf10",
        "relative_path": "PAPER_REPRODUCTION.md",
        "size_bytes": 22_708,
    },
    "root_lock": {
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        "relative_path": "uv.lock",
        "size_bytes": 59_475,
    },
    "root_pyproject": {
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        "relative_path": "pyproject.toml",
        "size_bytes": 674,
    },
    "single_hop_source_manifest": {
        "file_sha256": "56f778e7471b6b3a436aab17e3d616c94d6b784f5c1096b730ef9453da5de039",
        "relative_path": "data/manifests/when2tool_single_hop_official_test_source.v2.json",
        "size_bytes": 7_409,
    },
    "when2tool_parser": {
        "file_sha256": "8f4443205546b9c78d212b345b761e4247c180482184d2bce48ad4e1d34cd3b8",
        "relative_path": "src/agent_tool_reliability/datasets/when2tool.py",
        "size_bytes": 12_016,
    },
}


class MultiHopSourceContractError(RuntimeError):
    """Raised when the source preregistration boundary is violated."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def _require_relative_path(value: str, *, label: str) -> None:
    path = PurePosixPath(value)
    if path.is_absolute() or not value or ".." in path.parts or "." in path.parts:
        raise MultiHopSourceContractError(f"{label} is not a canonical relative path")


def _assert_no_symlink_components(path: Path, *, allow_missing_leaf: bool) -> None:
    try:
        relative = path.absolute().relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise MultiHopSourceContractError("path escapes the project root") from error
    current = PROJECT_ROOT
    for index, part in enumerate(relative.parts):
        current = current / part
        is_leaf = index == len(relative.parts) - 1
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            if is_leaf and allow_missing_leaf:
                return
            if not is_leaf:
                continue
            raise MultiHopSourceContractError(f"required path missing: {current}")
        if stat.S_ISLNK(mode):
            raise MultiHopSourceContractError(f"symlink path component rejected: {current}")


def require_fixed_contract_path(path: Path) -> None:
    expected = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path.absolute() != expected.absolute():
        raise MultiHopSourceContractError("contract path override is forbidden")
    _assert_no_symlink_components(path, allow_missing_leaf=True)


def _capture_file(relative_path: str) -> dict[str, Any]:
    _require_relative_path(relative_path, label="file reference")
    path = PROJECT_ROOT / relative_path
    _assert_no_symlink_components(path, allow_missing_leaf=False)
    if not path.is_file():
        raise MultiHopSourceContractError(f"required file missing: {relative_path}")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
    }


def verify_reference_files() -> dict[str, dict[str, Any]]:
    actual = {
        name: _capture_file(reference["relative_path"])
        for name, reference in EXPECTED_REFERENCE_FILES.items()
    }
    if canonical_json_bytes(actual) != canonical_json_bytes(EXPECTED_REFERENCE_FILES):
        raise MultiHopSourceContractError("fixed reference bytes changed")
    return actual


def capture_contract_implementation() -> dict[str, dict[str, Any]]:
    return {
        relative_path: _capture_file(relative_path)
        for relative_path in IMPLEMENTATION_RELATIVE_PATHS
    }


def assert_authoring_state() -> None:
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _require_relative_path(relative_path, label="planned runner path")
        if (PROJECT_ROOT / relative_path).exists():
            raise MultiHopSourceContractError(
                f"future runner already exists during preregistration: {relative_path}"
            )
    for relative_path in (
        CANDIDATE_DIRECTORY_RELATIVE_PATH,
        PROCESSED_DIRECTORY_RELATIVE_PATH,
        TRACKED_MANIFEST_RELATIVE_PATH,
    ):
        if (PROJECT_ROOT / relative_path).exists():
            raise MultiHopSourceContractError(
                f"multi-hop source output already exists: {relative_path}"
            )


def build_contract(
    *,
    implementation: Mapping[str, Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "multi_hop_parquet_downloaded": False,
            "multi_hop_row_values_read": False,
            "network_metadata_already_observed": True,
            "probe_or_model_loaded": False,
            "probe_score_or_performance_metric_computed": False,
            "source_file_bytes_read": False,
            "tool_or_model_executed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "dataset": {
            "config": SOURCE_CONFIG,
            "license_declared_by_dataset_card": SOURCE_LICENSE,
            "repo_id": SOURCE_REPO_ID,
            "repo_type": SOURCE_REPO_TYPE,
            "revision": SOURCE_REVISION,
        },
        "expected_index": {
            "difficulty_order": list(EXPECTED_DIFFICULTIES),
            "environment_order": list(EXPECTED_ENVIRONMENTS),
            "group_counts": deepcopy(EXPECTED_GROUP_COUNTS),
            "multi_step_exact": True,
            "schema": [
                {"name": name, "type": type_name}
                for name, type_name in EXPECTED_SCHEMA
            ],
            "steps_json_array_length": 3,
            "test_rows": 450,
            "total_rows": 630,
            "train_rows": 180,
            "train_test_id_overlap": 0,
            "unique_id_required": True,
        },
        "fixed_references": deepcopy(dict(references)),
        "implementation": deepcopy(dict(implementation)),
        "planned_execution": {
            "allowed_initial_request_host": "huggingface.co",
            "allowed_redirect_host_suffix": ".hf.co",
            "download_only_fixed_remote_files": True,
            "execution_source_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "first_warning_is_terminal": True,
            "git_contract_commit_must_precede_access": True,
            "git_execution_commit_must_be_clean_descendant": True,
            "offline_after_download": True,
            "redirect_scheme_exact": "https",
            "operation_order": [
                "verify_contract_and_clean_git_context",
                "durably_write_attempt_marker",
                "download_and_hash_fixed_train_shard",
                "download_and_hash_fixed_test_shard",
                "parse_and_validate_exact_schema",
                "validate_split_counts_ids_and_three_steps",
                "publish_local_index_and_report_atomically",
                "publish_tracked_raw_free_manifest_last",
            ],
            "performance_evaluation_allowed": False,
            "same_version_retry_after_marker": False,
        },
        "prior_observations": {
            "design_informed_by_metadata_only": True,
            "metadata_lookup_date": "2026-08-10",
            "official_card_declared": {
                "multi_hop_description": "3 environments with 3-step chains",
                "test_rows": 450,
                "train_rows": 180,
            },
            "official_repository_tree": {
                "file_count": 6,
                "files": deepcopy(EXPECTED_REMOTE_FILES),
                "row_values_observed_by_this_lookup": False,
            },
            "v1_transport_correction": {
                "fixed_before_source_access": True,
                "original_contract_sha256": "c48234662771914f7eb82c90d47963ea315bb9940a7d02b68aa2180121539a5d",
                "reason": "the pinned resolve endpoint redirects to an HTTPS subdomain of hf.co rather than only cdn-lfs.hf.co",
                "row_values_observed": False,
            },
            "performance_or_probe_result_observed": False,
        },
        "raw_free_persistence": {
            "local_outputs_may_contain_task_ids_and_row_hashes": True,
            "tracked_manifest_forbidden": [
                "answer",
                "instruction",
                "parameters",
                "row_ids",
                "row_values",
                "steps",
                "tags",
                "tools",
            ],
            "tracked_manifest_may_contain": [
                "aggregate counts",
                "file hashes and sizes",
                "schema",
                "split/environment/difficulty counts",
                "semantic hashes",
            ],
        },
        "remote_files": deepcopy(EXPECTED_REMOTE_FILES),
        "storage": {
            "candidate_directory": CANDIDATE_DIRECTORY_RELATIVE_PATH,
            "final_index": FINAL_INDEX_RELATIVE_PATH,
            "final_report": FINAL_REPORT_RELATIVE_PATH,
            "marker": MARKER_RELATIVE_PATH,
            "raw_directory": RAW_ROOT_RELATIVE_PATH,
            "tracked_manifest": TRACKED_MANIFEST_RELATIVE_PATH,
        },
        "study_boundary": {
            "current_single_hop_55_row_workflow_is_not_multistep_evidence": True,
            "multi_hop_source_access_is_not_model_evaluation": True,
            "official_test_accessed": False,
            "phase7_metric_selection_performed": False,
            "phase7_task_execution_performed": False,
            "probe_training_or_refit_performed": False,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(
    value: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
) -> None:
    if not isinstance(value, Mapping):
        raise MultiHopSourceContractError("contract must be a JSON object")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise MultiHopSourceContractError("contract semantic hash mismatch")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise MultiHopSourceContractError("contract differs from fixed preregistration")


def load_and_validate_contract(path: Path | None = None) -> dict[str, Any]:
    target = PROJECT_ROOT / CONTRACT_RELATIVE_PATH if path is None else path
    require_fixed_contract_path(target)
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MultiHopSourceContractError("cannot read fixed contract") from error
    expected = build_contract(
        implementation=capture_contract_implementation(),
        references=verify_reference_files(),
    )
    validate_contract(value, expected=expected)
    if target.read_bytes() != pretty_json_bytes(value):
        raise MultiHopSourceContractError("contract bytes are not canonical pretty JSON")
    return dict(value)


def _write_bytes_no_clobber(path: Path, payload: bytes) -> None:
    _assert_no_symlink_components(path.parent, allow_missing_leaf=False)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise MultiHopSourceContractError("refusing to overwrite distinct contract bytes")
        return
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        candidate = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(candidate, path)
        except FileExistsError:
            if not path.is_file() or path.read_bytes() != payload:
                raise MultiHopSourceContractError(
                    "competing contract bytes won the no-clobber race"
                )
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        candidate.unlink(missing_ok=True)


def write_contract_atomic(path: Path, value: Mapping[str, Any]) -> None:
    require_fixed_contract_path(path)
    expected = build_contract(
        implementation=capture_contract_implementation(),
        references=verify_reference_files(),
    )
    validate_contract(value, expected=expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_bytes_no_clobber(path, pretty_json_bytes(value))


def author_contract() -> dict[str, Any]:
    assert_authoring_state()
    before = capture_contract_implementation()
    references = verify_reference_files()
    value = build_contract(implementation=before, references=references)
    after = capture_contract_implementation()
    if before != after:
        raise MultiHopSourceContractError("contract implementation changed during authoring")
    return value
