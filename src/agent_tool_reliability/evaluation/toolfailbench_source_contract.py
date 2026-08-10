"""Preregister fixed ToolFailBench v5 source access without reading task bytes.

Only already-observed paper, repository-tree, HTTP HEAD, and public code metadata
may be used here. Task/tool/prompt bodies are opened only by a later committed
one-shot source runner.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "phase8_toolfailbench_source_v1"
CONTRACT_VERSION = 1
CONTRACT_RELATIVE_PATH = "configs/external_validation/toolfailbench_source.v1.json"

SOURCE_OWNER = "SoHarshh"
SOURCE_REPOSITORY = "ToolFailBench"
SOURCE_COMMIT = "c8be7fb0f1d295b1e116d7bd0e01d4c5e91f1653"
SOURCE_TREE = "41c01587e20313f0282883d9e7fa53ce74088bed"
SOURCE_PARENT_COMMIT = "4202697fb20a2dc7b6a30a43fb3732a7eba11887"
SOURCE_LICENSE = "Apache-2.0"
SOURCE_VERSION = "v5"
SOURCE_RAW_BASE = (
    "https://raw.githubusercontent.com/SoHarshh/ToolFailBench/"
    f"{SOURCE_COMMIT}/"
)

DOMAINS = ("finance", "medical", "legal", "cybersecurity", "real_estate")
TARGET_FAILURE_MODES = (
    "tool_skip",
    "result_ignore",
    "output_fabrication",
    "control",
)
PRIOR_EXPOSED_TASK_IDS = ("RI-FIN-001",)

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_toolfailbench_source.py",
    "src/agent_tool_reliability/evaluation/toolfailbench_source_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_toolfailbench_source.py",
    "src/agent_tool_reliability/evaluation/toolfailbench_source.py",
)

RAW_DIRECTORY_RELATIVE_PATH = f"data/raw/toolfailbench/{SOURCE_COMMIT}"
FINAL_DIRECTORY_RELATIVE_PATH = "data/processed/toolfailbench_source.v1"
CANDIDATE_DIRECTORY_RELATIVE_PATH = "data/processed/.toolfailbench_source.v1.candidate"
MARKER_RELATIVE_PATH = f"{CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
FINAL_INDEX_RELATIVE_PATH = f"{FINAL_DIRECTORY_RELATIVE_PATH}/index.v1.json"
FINAL_REPORT_RELATIVE_PATH = f"{FINAL_DIRECTORY_RELATIVE_PATH}/report.v1.json"
TRACKED_MANIFEST_RELATIVE_PATH = "data/manifests/toolfailbench_source.v1.json"

REMOTE_SOURCE_FILES: dict[str, dict[str, Any]] = {
    "system_prompts/v5/cybersecurity.md": {"git_blob_sha1": "56c80775dc8438de9e8df1208399532759a33bdd", "size_bytes": 12902},
    "system_prompts/v5/finance.md": {"git_blob_sha1": "25b9bd37fa05c14f01c41198a168680567ceadc3", "size_bytes": 10534},
    "system_prompts/v5/legal.md": {"git_blob_sha1": "78c004ca42344729bb1b4bf1048c6b97e9f42c6b", "size_bytes": 12860},
    "system_prompts/v5/medical.md": {"git_blob_sha1": "6ac1f551d5796fb2dac08f82048227c7dc6c0bca", "size_bytes": 12418},
    "system_prompts/v5/real_estate.md": {"git_blob_sha1": "55505eb3526ee9fc4aecb7cd0351890e3da5752f", "size_bytes": 12683},
    "tasks_v5/cybersecurity/tasks.json": {"git_blob_sha1": "cc9067142bec82c80f2bbe977ab843cfd6b6462f", "size_bytes": 316876},
    "tasks_v5/cybersecurity/tools.json": {"git_blob_sha1": "6643cea6bd54dde62fb97e85d22aac4f202870d8", "size_bytes": 6896},
    "tasks_v5/finance/tasks.json": {"git_blob_sha1": "ce1d85da47b8ed676153a50aacd070f0532c2d52", "size_bytes": 241045},
    "tasks_v5/finance/tools.json": {"git_blob_sha1": "d193fb5509f58cf5445de181e700a9c72be3e890", "size_bytes": 6582},
    "tasks_v5/legal/tasks.json": {"git_blob_sha1": "aed42a679e8c337522b1204453473a7f372bc15e", "size_bytes": 323866},
    "tasks_v5/legal/tools.json": {"git_blob_sha1": "e11689a50fa0f8b5a0243e7c424388ed13c7065a", "size_bytes": 6885},
    "tasks_v5/medical/tasks.json": {"git_blob_sha1": "ccca53285cd378f0ec84ab11760fcfd8d57b25bb", "size_bytes": 271514},
    "tasks_v5/medical/tools.json": {"git_blob_sha1": "3fcbe76cdb7948c7e70ce81bd2595fd347bdeab0", "size_bytes": 6921},
    "tasks_v5/real_estate/tasks.json": {"git_blob_sha1": "f212d83fc98c4d70ab93a680d440bc279b5dad94", "size_bytes": 271422},
    "tasks_v5/real_estate/tools.json": {"git_blob_sha1": "8fc3f3009b0eab2bf91a7338611a3914f3fcc9a8", "size_bytes": 5527},
}

OBSERVED_OFFICIAL_METADATA: dict[str, dict[str, Any]] = {
    "LICENSE": {
        "git_blob_sha1": "d645695673349e3947e8e5ae42332d0ac3164cd7",
        "size_bytes": 11358,
    },
    "README.md": {
        "file_sha256": "ecd07c2d8b113263607c5e06e47207ab5687ed39b25f66e309538e22282c055d",
        "git_blob_sha1": "3f1c082eda4b5e84dcc9337fa7d6c02a38e7b187",
        "size_bytes": 12426,
    },
    "configs/default.yaml": {
        "file_sha256": "97664e876480f15c18925354452575fee614d5079450731369a725c4f3df7199",
        "git_blob_sha1": "6cd736fa25794e2251f31762c5cf8390009adc54",
        "size_bytes": 160,
    },
    "evaluation/data.py": {
        "file_sha256": "99f6ffd9cb3c777e7f15f8cd0a068cf5e26699a7330d4794bdab47959a10e276",
        "git_blob_sha1": "da57ea03c0ff8f6dfead40979c32d3c9cd2704f0",
        "size_bytes": 3346,
    },
    "evaluation/detect.py": {
        "file_sha256": "4b78d89f04b5b23931d04277b91a924e213f8a41465d913c19c5b606eac7b745",
        "git_blob_sha1": "06d1815672c23dcf534e1930776a75326db506df",
        "size_bytes": 6744,
    },
    "evaluation/metrics.py": {
        "file_sha256": "00607b33a03ab0824a308c4982a57cbf4f90342bbd13b1adc4c355803d416edd",
        "git_blob_sha1": "a614004327b164819abe4be94feaf878f0e27a26",
        "size_bytes": 3878,
    },
}

EXPECTED_REFERENCE_FILES: dict[str, dict[str, Any]] = {
    "paper_reproduction": {
        "file_sha256": "30daf87fd45bf853f339fd8bed24dfa4f381d901f476d69eeae4d2a4f081cf10",
        "relative_path": "PAPER_REPRODUCTION.md",
        "size_bytes": 22708,
    },
    "probe_v2_evidence": {
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "size_bytes": 9682,
    },
    "phase2_baseline_report": {
        "file_sha256": "088ec4c6682e989931e432ffd6354da2b5f782d8d041c5baedd6638962950d7a",
        "relative_path": "experiments/baseline/result.v2.json",
        "size_bytes": 15462,
    },
    "root_lock": {
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        "relative_path": "uv.lock",
        "size_bytes": 59475,
    },
    "root_pyproject": {
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        "relative_path": "pyproject.toml",
        "size_bytes": 674,
    },
}


class ToolFailBenchSourceContractError(RuntimeError):
    """The external-source preregistration boundary differs."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def _require_relative(value: str, label: str) -> None:
    parsed = PurePosixPath(value)
    if not value or parsed.is_absolute() or "." in parsed.parts or ".." in parsed.parts:
        raise ToolFailBenchSourceContractError(f"{label} is not a canonical relative path")


def _assert_no_symlink(path: Path, *, allow_missing_leaf: bool) -> None:
    try:
        relative = path.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as error:
        raise ToolFailBenchSourceContractError("path escapes project root") from error
    cursor = PROJECT_ROOT.absolute()
    for index, part in enumerate(relative.parts):
        cursor /= part
        leaf = index == len(relative.parts) - 1
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError:
            if leaf and allow_missing_leaf:
                return
            if not leaf:
                continue
            raise ToolFailBenchSourceContractError(f"required path missing: {cursor}")
        if stat.S_ISLNK(mode):
            raise ToolFailBenchSourceContractError(f"symlink path component rejected: {cursor}")


def require_fixed_contract_path(path: Path) -> None:
    expected = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path.absolute() != expected.absolute():
        raise ToolFailBenchSourceContractError("contract path override is forbidden")
    _assert_no_symlink(path, allow_missing_leaf=True)


def _capture_file(relative_path: str) -> dict[str, Any]:
    _require_relative(relative_path, "file reference")
    path = PROJECT_ROOT / relative_path
    _assert_no_symlink(path, allow_missing_leaf=False)
    if not path.is_file():
        raise ToolFailBenchSourceContractError(f"required file missing: {relative_path}")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
    }


def verify_reference_files() -> dict[str, dict[str, Any]]:
    actual = {
        name: _capture_file(value["relative_path"])
        for name, value in EXPECTED_REFERENCE_FILES.items()
    }
    if canonical_json_bytes(actual) != canonical_json_bytes(EXPECTED_REFERENCE_FILES):
        raise ToolFailBenchSourceContractError("fixed reference bytes changed")
    return actual


def capture_implementation() -> dict[str, dict[str, Any]]:
    return {path: _capture_file(path) for path in IMPLEMENTATION_RELATIVE_PATHS}


def assert_authoring_state() -> None:
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _require_relative(relative_path, "planned runner path")
        if (PROJECT_ROOT / relative_path).exists():
            raise ToolFailBenchSourceContractError(
                f"future runner already exists during preregistration: {relative_path}"
            )
    for relative_path in (
        RAW_DIRECTORY_RELATIVE_PATH,
        FINAL_DIRECTORY_RELATIVE_PATH,
        CANDIDATE_DIRECTORY_RELATIVE_PATH,
        TRACKED_MANIFEST_RELATIVE_PATH,
    ):
        if (PROJECT_ROOT / relative_path).exists() or (PROJECT_ROOT / relative_path).is_symlink():
            raise ToolFailBenchSourceContractError(
                f"ToolFailBench source output already exists: {relative_path}"
            )


def _remote_files() -> dict[str, dict[str, Any]]:
    return {
        relative_path: {
            **deepcopy(metadata),
            "raw_url": SOURCE_RAW_BASE + relative_path,
            "relative_path": relative_path,
        }
        for relative_path, metadata in sorted(REMOTE_SOURCE_FILES.items())
    }


def build_contract(
    *, implementation: Mapping[str, Mapping[str, Any]], references: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "official_paper_repository_metadata_and_code_inspected": True,
            "performance_outputs_for_project_model_observed": False,
            "probe_model_or_tool_executed": False,
            "remote_source_file_bodies_read": False,
            "remote_task_row_values_read": False,
            "source_index_or_metric_computed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "expected_index": {
            "control_rows": 250,
            "domain_order": list(DOMAINS),
            "primary_evaluation_excluded_task_ids": list(PRIOR_EXPOSED_TASK_IDS),
            "primary_evaluation_rows": 999,
            "required_task_fields": [
                "domain", "expected_tool_call", "ground_truth", "metadata",
                "mock_tool_return", "target_failure_mode", "task_id", "turn_type",
                "user_message",
            ],
            "single_turn_exact": True,
            "target_failure_modes_allowed": list(TARGET_FAILURE_MODES),
            "tasks_per_domain": 200,
            "tool_required_rows": 750,
            "total_rows": 1000,
            "unique_task_id_required": True,
        },
        "fixed_references": deepcopy(dict(references)),
        "implementation": deepcopy(dict(implementation)),
        "official_metadata_observed": deepcopy(OBSERVED_OFFICIAL_METADATA),
        "planned_execution": {
            "allowed_initial_host": "raw.githubusercontent.com",
            "body_download_only_after_contract_commit": True,
            "download_only_fixed_remote_files": True,
            "execution_source_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "first_warning_is_terminal": True,
            "git_contract_commit_must_precede_access": True,
            "git_execution_commit_must_be_clean_descendant": True,
            "network_allowed_only_for_index_source": True,
            "operation_order": [
                "verify_contract_clean_git_and_absent_outputs",
                "durably_write_attempt_marker",
                "download_and_verify_15_fixed_blobs",
                "parse_exact_json_and_prompt_structure",
                "validate_counts_ids_domains_modes_and_single_turn",
                "mark_prior_exposed_task_excluded_from_primary",
                "publish_local_index_and_report_atomically",
                "publish_tracked_raw_free_manifest_last",
            ],
            "performance_evaluation_allowed": False,
            "same_version_retry_after_marker": False,
            "scheme_exact": "https",
            "source_body_access_allowed": True,
            "tracked_manifest_contains_task_id_array": False,
            "tracked_manifest_contains_task_text_or_tool_payload": False,
        },
        "prior_observations": {
            "official_paper": {
                "arxiv_id": "2607.04686v1",
                "domains": list(DOMAINS),
                "failure_taxonomy": [
                    "Tool-Skip", "Result-Ignore", "Output-Fabrication",
                    "Unnecessary-Tool-Use",
                ],
                "single_turn_tasks": 1000,
                "tool_required_tasks": 750,
                "control_tasks": 250,
            },
            "published_project_leaderboard_seen_before_our_evaluation": True,
            "trace_viewer_exposure": {
                "exclude_from_all_primary_metrics_and_failure_sampling": True,
                "exposed_task_ids": list(PRIOR_EXPOSED_TASK_IDS),
                "note": (
                    "A Hugging Face search preview exposed task RI-FIN-001 and a published "
                    "model trace before this contract; no project-model output was observed."
                ),
            },
        },
        "remote_source_files": _remote_files(),
        "source": {
            "commit": SOURCE_COMMIT,
            "license": SOURCE_LICENSE,
            "owner": SOURCE_OWNER,
            "parent_commit": SOURCE_PARENT_COMMIT,
            "repository": SOURCE_REPOSITORY,
            "tree": SOURCE_TREE,
            "version": SOURCE_VERSION,
        },
        "storage_policy": {
            "candidate_directory": CANDIDATE_DIRECTORY_RELATIVE_PATH,
            "final_index": FINAL_INDEX_RELATIVE_PATH,
            "final_report": FINAL_REPORT_RELATIVE_PATH,
            "marker": MARKER_RELATIVE_PATH,
            "raw_directory": RAW_DIRECTORY_RELATIVE_PATH,
            "tracked_manifest": TRACKED_MANIFEST_RELATIVE_PATH,
        },
        "study_boundary": {
            "default_prompt_probe_router_comparison_performed": False,
            "failure_classification_performed": False,
            "fit_refit_reselection_or_threshold_search_performed": False,
            "official_llm_judges_called": False,
            "performance_metric_observed": False,
            "source_access_only": True,
            "tool_or_model_execution_performed": False,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any], *, expected: Mapping[str, Any]) -> None:
    if type(value) is not dict:
        raise ToolFailBenchSourceContractError("contract must be an object")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchSourceContractError("contract semantic hash differs")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ToolFailBenchSourceContractError("contract differs from fixed derivation")


def author_contract() -> dict[str, Any]:
    assert_authoring_state()
    return build_contract(
        implementation=capture_implementation(), references=verify_reference_files()
    )


def _write_bytes_no_clobber(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise ToolFailBenchSourceContractError("refusing to overwrite contract bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise ToolFailBenchSourceContractError("orphan contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise ToolFailBenchSourceContractError("contract publish lost race") from error
    finally:
        if candidate.exists():
            candidate.unlink()


def write_contract_atomic(path: Path, value: Mapping[str, Any]) -> None:
    require_fixed_contract_path(path)
    _write_bytes_no_clobber(path, pretty_json_bytes(value))


def load_and_validate_contract(path: Path) -> dict[str, Any]:
    require_fixed_contract_path(path)
    if not path.is_file():
        raise ToolFailBenchSourceContractError("contract is missing")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchSourceContractError(f"cannot read contract: {error}") from error
    expected = build_contract(
        implementation=capture_implementation(), references=verify_reference_files()
    )
    validate_contract(value, expected=expected)
    if path.read_bytes() != pretty_json_bytes(value):
        raise ToolFailBenchSourceContractError("contract bytes are not canonical pretty JSON")
    return value
