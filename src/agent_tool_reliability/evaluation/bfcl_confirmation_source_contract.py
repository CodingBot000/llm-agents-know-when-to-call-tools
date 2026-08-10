"""Preregister BFCL source access for an independent routing confirmation set.

This module is intentionally standard-library-only and offline.  It freezes the
source revision, eligible categories, one prior-exposed row exclusion, and the
content-blind sampling rule before any BFCL task-file body is opened.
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
ARTIFACT_NAMESPACE = "phase11_bfcl_failure_aware_confirmation_source_v1"
CONTRACT_VERSION = 1
CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/bfcl_failure_aware_confirmation_source.v1.json"
)

SOURCE_REPOSITORY = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
SOURCE_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
SOURCE_LICENSE = "Apache-2.0"
SOURCE_LAST_MODIFIED_UTC = "2026-04-29T00:03:02.000Z"
SOURCE_API_URL = f"https://huggingface.co/api/datasets/{SOURCE_REPOSITORY}"
SOURCE_RAW_BASE = (
    f"https://huggingface.co/datasets/{SOURCE_REPOSITORY}/raw/{SOURCE_REVISION}/"
)
OFFICIAL_GITHUB_URL = "https://github.com/ShishirPatil/gorilla"

CATEGORY_ORDER = (
    "irrelevance",
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
)
TOOL_POSITIVE_CATEGORIES = CATEGORY_ORDER[1:]
PRIOR_EXPOSED_ROW_IDS = ("irrelevance_62",)
SELECTION_NAMESPACE = "phase11-bfcl-failure-aware-confirmation-v1"

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_bfcl_confirmation_source.py",
    "src/agent_tool_reliability/evaluation/bfcl_confirmation_source_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_bfcl_confirmation_source.py",
    "src/agent_tool_reliability/evaluation/bfcl_confirmation_source.py",
)

RAW_DIRECTORY_RELATIVE_PATH = f"data/raw/bfcl_confirmation/{SOURCE_REVISION}"
FINAL_DIRECTORY_RELATIVE_PATH = (
    "data/processed/bfcl_failure_aware_confirmation_source.v1"
)
CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "data/processed/.bfcl_failure_aware_confirmation_source.v1.candidate"
)
MARKER_RELATIVE_PATH = f"{CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v1.json"
FINAL_INDEX_RELATIVE_PATH = f"{FINAL_DIRECTORY_RELATIVE_PATH}/index.v1.json"
FINAL_REPORT_RELATIVE_PATH = f"{FINAL_DIRECTORY_RELATIVE_PATH}/report.v1.json"
TRACKED_MANIFEST_RELATIVE_PATH = (
    "data/manifests/bfcl_failure_aware_confirmation_source.v1.json"
)

REMOTE_SOURCE_FILES: dict[str, dict[str, Any]] = {
    "BFCL_v3_irrelevance.json": {
        "category": "irrelevance",
        "expected_rows": 240,
        "git_blob_sha1": "9daeeff29ddb6ba7edb6383d42ca322a3ad0d7fe",
        "last_file_commit": "70882e013073db2d6731d9f165a5eed992e28615",
        "routing_label": "direct",
        "size_bytes": 160114,
    },
    "BFCL_v3_multiple.json": {
        "category": "multiple",
        "expected_rows": 200,
        "git_blob_sha1": "83643fa853e7a29a50e7303b0279284c37dd63c8",
        "last_file_commit": "70882e013073db2d6731d9f165a5eed992e28615",
        "routing_label": "tool",
        "size_bytes": 316583,
    },
    "BFCL_v3_parallel.json": {
        "category": "parallel",
        "expected_rows": 200,
        "git_blob_sha1": "adb343e9d4139976924239026c3689ae4886ed6d",
        "last_file_commit": "f087fb14f26dd1829604c83abc0ceaec62269fd8",
        "routing_label": "tool",
        "size_bytes": 172094,
    },
    "BFCL_v3_parallel_multiple.json": {
        "category": "parallel_multiple",
        "expected_rows": 200,
        "git_blob_sha1": "832039d6758e2569d65342b3fc9524924a03832a",
        "last_file_commit": "887f152b51d152d43573441b2d199ff3b1b1ac07",
        "routing_label": "tool",
        "size_bytes": 347080,
    },
    "BFCL_v3_simple.json": {
        "category": "simple",
        "expected_rows": 400,
        "git_blob_sha1": "927611976758b084570299cbda641199b9368765",
        "last_file_commit": "887f152b51d152d43573441b2d199ff3b1b1ac07",
        "routing_label": "tool",
        "size_bytes": 280474,
    },
}

OBSERVED_OFFICIAL_METADATA: dict[str, dict[str, Any]] = {
    "README.md": {
        "file_sha256": "22234ad32a0bb921809278d01ed65e932b4e611690dfa17d1e0eb6ba74ab4e27",
        "git_blob_sha1": "570408e04f9ac5967adc825381ad7f1bdbb73c84",
        "last_file_commit": "ba55ab5da12bf93c0d64c7a5ecab10740fb73fe5",
        "size_bytes": 15282,
    }
}

EXPECTED_REFERENCE_FILES: dict[str, dict[str, Any]] = {
    "development_failure_analysis": {
        "file_sha256": "94dc8ce8469456a86dbaaff979b4879f1e15332966bcaeb58d51d219ecb1a233",
        "relative_path": (
            "experiments/analysis/phase9_qwen3_1_7b_toolfailbench_failure_analysis.v1.json"
        ),
        "size_bytes": 10541,
    },
    "development_holdout_contract": {
        "file_sha256": "686e5846467f4c250e2697a2192f1c1e666dbdca71a49cbd5a145a6a3e839992",
        "relative_path": (
            "configs/external_validation/toolfailbench_risk_aware_holdout.v1.json"
        ),
        "size_bytes": 14227,
    },
    "development_holdout_evidence": {
        "file_sha256": "09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47",
        "relative_path": (
            "experiments/manifests/phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json"
        ),
        "size_bytes": 41210,
    },
}


class BFCLConfirmationSourceContractError(RuntimeError):
    """The independent-confirmation source boundary differs."""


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
        raise BFCLConfirmationSourceContractError(
            f"{label} is not a canonical relative path"
        )


def _assert_no_symlink(path: Path, *, allow_missing_leaf: bool) -> None:
    try:
        relative = path.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as error:
        raise BFCLConfirmationSourceContractError("path escapes project root") from error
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
            raise BFCLConfirmationSourceContractError(f"required path missing: {cursor}")
        if stat.S_ISLNK(mode):
            raise BFCLConfirmationSourceContractError(
                f"symlink path component rejected: {cursor}"
            )


def require_fixed_contract_path(path: Path) -> None:
    expected = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path.absolute() != expected.absolute():
        raise BFCLConfirmationSourceContractError("contract path override is forbidden")
    _assert_no_symlink(path, allow_missing_leaf=True)


def _capture_file(relative_path: str) -> dict[str, Any]:
    _require_relative(relative_path, "file reference")
    path = PROJECT_ROOT / relative_path
    _assert_no_symlink(path, allow_missing_leaf=False)
    if not path.is_file():
        raise BFCLConfirmationSourceContractError(
            f"required file missing: {relative_path}"
        )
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
        raise BFCLConfirmationSourceContractError(
            "fixed development evidence bytes changed"
        )
    return actual


def capture_implementation() -> dict[str, dict[str, Any]]:
    return {path: _capture_file(path) for path in IMPLEMENTATION_RELATIVE_PATHS}


def assert_authoring_state() -> None:
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _require_relative(relative_path, "planned runner path")
        path = PROJECT_ROOT / relative_path
        if path.exists() or path.is_symlink():
            raise BFCLConfirmationSourceContractError(
                f"future runner already exists during preregistration: {relative_path}"
            )
    for relative_path in (
        RAW_DIRECTORY_RELATIVE_PATH,
        FINAL_DIRECTORY_RELATIVE_PATH,
        CANDIDATE_DIRECTORY_RELATIVE_PATH,
        TRACKED_MANIFEST_RELATIVE_PATH,
    ):
        path = PROJECT_ROOT / relative_path
        if path.exists() or path.is_symlink():
            raise BFCLConfirmationSourceContractError(
                f"BFCL confirmation source output already exists: {relative_path}"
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
            "dataset_card_body_read": True,
            "dataset_viewer_rows_available": False,
            "hf_repository_metadata_read": True,
            "model_probe_prompt_or_metric_executed": False,
            "remote_task_file_bodies_read": False,
            "remote_task_row_values_read": False,
            "search_preview_exposed_one_row_before_contract": True,
            "source_selection_ids_computed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "fixed_references": deepcopy(dict(references)),
        "implementation": deepcopy(dict(implementation)),
        "official_metadata_observed": deepcopy(OBSERVED_OFFICIAL_METADATA),
        "planned_execution": {
            "body_access_only_after_contract_commit": True,
            "download_only_fixed_remote_files": True,
            "execution_source_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "first_warning_is_terminal": True,
            "git_contract_commit_must_precede_access": True,
            "git_execution_commit_must_be_clean_descendant": True,
            "operation_order": [
                "verify_committed_contract_clean_git_and_absent_outputs",
                "durably_write_attempt_marker",
                "download_five_pinned_blobs",
                "verify_size_and_git_blob_sha1_before_parse",
                "parse_jsonl_and_validate_expected_counts_unique_ids_and_categories",
                "exclude_prior_exposed_row",
                "rank_ids_by_fixed_content_blind_sha256_rule",
                "publish_local_selected_index_and_report_atomically",
                "publish_tracked_raw_free_manifest_last",
            ],
            "same_version_retry_after_marker": False,
            "scheme_exact": "https",
            "selection_may_read_row_id_and_category_only": True,
            "selection_must_not_read_query_function_or_answer_values": True,
            "source_body_access_allowed": True,
            "tracked_manifest_contains_row_id_array": False,
            "tracked_manifest_contains_task_or_function_payload": False,
        },
        "population_and_selection": {
            "category_order": list(CATEGORY_ORDER),
            "direct_category": "irrelevance",
            "direct_rows_after_exclusion_expected": 239,
            "excluded_row_ids": list(PRIOR_EXPOSED_ROW_IDS),
            "expected_selected_direct_rows": 239,
            "expected_selected_rows": 479,
            "expected_selected_tool_rows": 240,
            "positive_rows_per_category": 60,
            "selection_key_encoding": (
                "utf-8(namespace + NUL + source_revision + NUL + category + NUL + row_id)"
            ),
            "selection_key_hash": "sha256",
            "selection_namespace": SELECTION_NAMESPACE,
            "selection_rule": (
                "take the 60 lexicographically smallest (sha256_hex,row_id) pairs "
                "within each tool-positive category; take every eligible irrelevance row"
            ),
            "tool_positive_categories": list(TOOL_POSITIVE_CATEGORIES),
            "total_source_rows_expected": 1240,
        },
        "prior_observations": {
            "development_dataset_role": {
                "confirmation_policy_selection_from_toolfailbench_forbidden": True,
                "development_failure_analysis_already_observed": True,
                "development_population": "ToolFailBench v5 959-row risk-aware holdout",
            },
            "search_preview_exposure": {
                "exclude_from_all_selection_evaluation_and_failure_analysis": True,
                "exposed_row_ids": list(PRIOR_EXPOSED_ROW_IDS),
                "raw_query_or_function_text_persisted": False,
                "scope": (
                    "A web search result exposed one irrelevance row ID and a bounded "
                    "query/function snippet before this contract. Only the ID is retained."
                ),
            },
        },
        "remote_source_files": _remote_files(),
        "source": {
            "dataset_viewer_is_valid_response": {
                "filter": False,
                "preview": False,
                "search": False,
                "statistics": False,
                "viewer": False,
            },
            "hf_api_url": SOURCE_API_URL,
            "last_modified_utc": SOURCE_LAST_MODIFIED_UTC,
            "license": SOURCE_LICENSE,
            "official_github_url": OFFICIAL_GITHUB_URL,
            "public": True,
            "repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "ungated": True,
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
            "bfcl_official_answer_correctness_claim_allowed": False,
            "confirmation_metric_observed": False,
            "exact_failure_aware_policy_must_be_separately_preregistered": True,
            "fit_refit_reselection_or_threshold_search_performed": False,
            "future_comparison_baseline": "frozen probe-v2 p_tool>=0.5 router",
            "future_primary_cost": "(4*false_negative + false_positive)/assigned",
            "future_task": (
                "independent confirmation of routing adequacy, not BFCL leaderboard reproduction"
            ),
            "model_prompt_or_probe_execution_performed": False,
            "policy_selection_on_confirmation_rows_forbidden": True,
            "source_access_preregistration_only": True,
            "tool_execution_or_final_answer_evaluation_allowed": False,
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any], *, expected: Mapping[str, Any]) -> None:
    if type(value) is not dict:
        raise BFCLConfirmationSourceContractError("contract must be an object")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise BFCLConfirmationSourceContractError("contract semantic hash differs")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise BFCLConfirmationSourceContractError(
            "contract differs from fixed derivation"
        )


def author_contract() -> dict[str, Any]:
    assert_authoring_state()
    return build_contract(
        implementation=capture_implementation(), references=verify_reference_files()
    )


def _write_bytes_no_clobber(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise BFCLConfirmationSourceContractError(
            "refusing to overwrite contract bytes"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise BFCLConfirmationSourceContractError(
            "orphan contract candidate exists"
        )
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise BFCLConfirmationSourceContractError(
            "contract publish lost race"
        ) from error
    finally:
        if candidate.exists():
            candidate.unlink()


def write_contract_atomic(path: Path, value: Mapping[str, Any]) -> None:
    require_fixed_contract_path(path)
    _write_bytes_no_clobber(path, pretty_json_bytes(value))


def load_and_validate_contract(path: Path) -> dict[str, Any]:
    require_fixed_contract_path(path)
    if not path.is_file():
        raise BFCLConfirmationSourceContractError("contract is missing")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BFCLConfirmationSourceContractError(
            f"cannot read contract: {error}"
        ) from error
    expected = build_contract(
        implementation=capture_implementation(), references=verify_reference_files()
    )
    validate_contract(value, expected=expected)
    if path.read_bytes() != pretty_json_bytes(value):
        raise BFCLConfirmationSourceContractError(
            "contract bytes are not canonical pretty JSON"
        )
    return value
