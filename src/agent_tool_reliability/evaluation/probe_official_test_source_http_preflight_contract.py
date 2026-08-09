"""Preregister the one-shot HTTP transport preflight for official-test source.

The contract is authored only after the terminal Xet diagnostic result is
committed.  It keeps the root dependency graph byte-for-byte fixed and changes
one runtime input: ``HF_HUB_DISABLE_XET=1`` must be present before importing
``huggingface_hub``.  The future preflight may download and hash the pinned
shard, but it may not import a Parquet reader or inspect any row.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import NamedTemporaryFile
import tomllib
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    probe_official_test_source_diagnostic_contract as diagnostic_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "project_independent_official_test_source_http_preflight_v2"
CONTRACT_VERSION = 2
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_source_http_preflight.v2.json"
)

SOURCE_REPO_ID = diagnostic_contract.SOURCE_REPO_ID
SOURCE_REPO_TYPE = diagnostic_contract.SOURCE_REPO_TYPE
SOURCE_REVISION = diagnostic_contract.SOURCE_REVISION
SOURCE_FILE = diagnostic_contract.SOURCE_FILE
EXPECTED_REPOSITORY_TREE_FILE_COUNT = 6

RESULT_COMMIT = "0f794ddd8fe98baaad332f75eb690bf24ebb1cd7"
RESULT_TREE = "c802eb23d1f3569f5c01cbb444d224aa5caabadc"
RUNNER_COMMIT = "41aedc97a4036d74f5f8971ab5c5071ff6c33d0a"
RUNNER_TREE = "cf80b706187915f1c75a9ff27a141a7b11136459"

PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_official_test_source_http_preflight.py",
    "src/agent_tool_reliability/evaluation/"
    "probe_official_test_source_http_preflight.py",
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_official_test_source_http_preflight.py",
    "src/agent_tool_reliability/evaluation/"
    "probe_official_test_source_http_preflight_contract.py",
)

PREFLIGHT_CACHE_RELATIVE_PATH = (
    "data/cache/phase1h/official_test_source_http_preflight_v2/huggingface/hub"
)
PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_source_http_preflight_v2.candidate"
)
PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "official_test_source_http_preflight_v2"
)
PREFLIGHT_MARKER_RELATIVE_PATH = (
    f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/attempt.v2.json"
)
PREFLIGHT_CANDIDATE_REPORT_RELATIVE_PATH = (
    f"{PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/preflight.v2.json"
)
PREFLIGHT_FINAL_REPORT_RELATIVE_PATH = (
    f"{PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/preflight.v2.json"
)
PREFLIGHT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_http_preflight.v2.json"
)
PREFLIGHT_OUTPUT_RELATIVE_PATHS = (
    PREFLIGHT_CACHE_RELATIVE_PATH,
    PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH,
    PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH,
    PREFLIGHT_EVIDENCE_RELATIVE_PATH,
)

DIAGNOSTIC_CONTRACT_RELATIVE_PATH = diagnostic_contract.CONTRACT_RELATIVE_PATH
DIAGNOSTIC_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "official_test_source_download_diagnostic_v1/diagnostic.v1.json"
)
DIAGNOSTIC_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_download_diagnostic.v1.json"
)
OFFICIAL_TEST_CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop_official_test_evaluation.v1.json"
)

EXPECTED_REFERENCES: dict[str, dict[str, Any]] = {
    "root_pyproject": {
        "relative_path": "pyproject.toml",
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        "size_bytes": 674,
    },
    "root_lock": {
        "relative_path": "uv.lock",
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        "size_bytes": 59_475,
    },
    "official_test_contract": {
        "relative_path": OFFICIAL_TEST_CONTRACT_RELATIVE_PATH,
        "file_sha256": "074a5d6b3c2182fd734d7c4d04b4a770165d0d41d4540b72a2c9b65d0414354b",
        "size_bytes": 17_424,
    },
    "source_v1_marker": {
        "relative_path": diagnostic_contract.V1_MARKER_RELATIVE_PATH,
        "file_sha256": "4b9062de209210535de28ad5b3161028c01bc1bd316d9f613203795862f5ccfb",
        "size_bytes": 1_565,
    },
    "source_v1_failure_evidence": {
        "relative_path": diagnostic_contract.V1_FAILURE_EVIDENCE_RELATIVE_PATH,
        "file_sha256": "3aaf9068f648daa11478a742e76e13bb8ce93b72699a0623bb000e6219438f0b",
        "size_bytes": 4_150,
    },
    "diagnostic_contract": {
        "relative_path": DIAGNOSTIC_CONTRACT_RELATIVE_PATH,
        "file_sha256": "379963d8caa8048fa9d724f65960e4835bfd59e42025798a49c047b6465db814",
        "size_bytes": 16_491,
    },
    "diagnostic_report": {
        "relative_path": DIAGNOSTIC_REPORT_RELATIVE_PATH,
        "file_sha256": "271e70a5f58bf30cafd0ded24ad083de1db9f6055989a56e1f0a80332dd117e1",
        "size_bytes": 6_338,
        "semantic_sha256": "7679e1fa49685f81979c77163222b0696a666cd128d91163bfb99f5548fe582d",
    },
    "diagnostic_evidence": {
        "relative_path": DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
        "file_sha256": "4036bc14e3fd90a9638228fbeac9fd816a3aab6631d930ca45167fad57f588fd",
        "size_bytes": 6_691,
        "semantic_sha256": "02c38d98814b877bc100a2ad9ae9a398e8dc004d3e2fd07277e119c0d927d096",
    },
}

RUNTIME_FILE_REFERENCES: dict[str, dict[str, Any]] = {
    "huggingface_hub.constants": {
        "relative_path": (
            ".venv/lib/python3.11/site-packages/huggingface_hub/constants.py"
        ),
        "file_sha256": "9c82ec780a78aea2eefca413643a4f18e85ea5500f6a70fb6b36e8980be8be3d",
        "size_bytes": 10_313,
    },
    "huggingface_hub.file_download": {
        "relative_path": (
            ".venv/lib/python3.11/site-packages/huggingface_hub/file_download.py"
        ),
        "file_sha256": "0bbe85320d5183be34d4af54a703809c5775506da4a346cbf40112da633b36d8",
        "size_bytes": 79_254,
    },
    "huggingface_hub.utils._runtime": {
        "relative_path": (
            ".venv/lib/python3.11/site-packages/huggingface_hub/utils/_runtime.py"
        ),
        "file_sha256": "2fb48e61ecddc4a7307780e8bc0634506637aaddbbb685cef908dc7880f01319",
        "size_bytes": 11_634,
    },
}

EXPECTED_REMOTE_METADATA = {
    "file": SOURCE_FILE,
    "git_blob_sha1": "61353d7b233b5aa353233ab0dd09ca69511646e6",
    "lfs_sha256": "d8e4997be7bf697a1d8ffa9b273c7f81c30f47a70d92d2fad40b2ad7c20cfc55",
    "repo_id": SOURCE_REPO_ID,
    "repo_type": SOURCE_REPO_TYPE,
    "repository_tree_file_count": EXPECTED_REPOSITORY_TREE_FILE_COUNT,
    "revision": SOURCE_REVISION,
    "size_bytes": 513_056,
}
EXPECTED_WARNING = {
    "category": "builtins.DeprecationWarning",
    "message_exact": (
        "hf_xet.download_files() is deprecated. Use "
        "XetSession().new_file_download_group().start_download_file() instead."
    ),
    "message_sha256": "8d09b9c03adaf3ab3a460efbc034535b8c55e3c58eb48df240f86858043b0ebe",
    "operation": "shard_download",
    "source_line": 1727,
    "source_path_normalized": (
        ".venv/lib/python3.11/site-packages/huggingface_hub/file_download.py"
    ),
}

REQUIRED_ENVIRONMENT = {"HF_HUB_DISABLE_XET": "1"}
REQUIRED_ABSENT_ENVIRONMENT = (
    "HF_HUB_ENABLE_HF_TRANSFER",
    "HF_HUB_OFFLINE",
    "HF_XET_HIGH_PERFORMANCE",
)
DIAGNOSTIC_OPERATION_ORDER = (
    "runtime_transport_validation",
    "metadata_lookup",
    "metadata_validation",
    "shard_download",
    "downloaded_file_validation",
)
PREFLIGHT_OUTCOMES = (
    "http-preflight-passed",
    "warning-captured",
    "operation-failed-without-warning",
)
NO_WARNING_CHECKS = {
    "download_returned_regular_file": True,
    "hf_hub_disable_xet_observed_true": True,
    "hf_xet_available_observed_false": True,
    "http_transport_selected": True,
    "local_sha256_matches_remote_lfs_sha256": True,
    "local_size_matches_remote_size": True,
    "warning_count": 0,
}
RESULT_BOUNDARIES = {
    "automatic_retry_after_marker": False,
    "dependency_graph_changed": False,
    "downstream_source_campaign_started": False,
    "fit_prediction_or_metric_performed": False,
    "official_test_performance_observed": False,
    "official_test_row_parser_imported_or_called": False,
    "official_test_row_values_read": False,
    "original_v1_or_diagnostic_artifact_modified": False,
    "same_preflight_version_retry_allowed": False,
    "source_index_or_success_manifest_built": False,
    "warnings_filtered_ignored_or_suppressed": False,
    "xet_transport_used": False,
}

LOCAL_REPORT_SCOPE = "phase1h-official-test-source-http-preflight-result-v2"
TRACKED_EVIDENCE_SCOPE = "phase1h-official-test-source-http-preflight-evidence-v2"
MARKER_STATUS = "http_transport_preflight_boundary_armed"

OFFICIAL_SOURCES = {
    "environment_variables": {
        "claim": (
            "HF_HUB_DISABLE_XET disables hf-xet even when it is installed, "
            "and Hub environment variables are read at import time."
        ),
        "retrieved_on": "2026-08-09",
        "url": (
            "https://huggingface.co/docs/huggingface_hub/main/en/"
            "package_reference/environment_variables"
        ),
    },
    "source_constants": {
        "claim": "HF_HUB_DISABLE_XET is parsed as a boolean environment value.",
        "retrieved_on": "2026-08-09",
        "url": (
            "https://github.com/huggingface/huggingface_hub/blob/main/"
            "src/huggingface_hub/constants.py"
        ),
    },
    "source_file_download": {
        "claim": (
            "The pinned local 0.36.2 source selects xet_get only when Xet is "
            "available; otherwise it falls through to regular HTTP http_get."
        ),
        "retrieved_on": "2026-08-09",
        "url": (
            "https://github.com/huggingface/huggingface_hub/blob/v0.36.2/"
            "src/huggingface_hub/file_download.py"
        ),
    },
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_QUALIFIED_CLASS = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+"
)
_FORBIDDEN_RESULT_KEYS = {
    "answer",
    "answers",
    "coefficient",
    "coefficients",
    "hidden",
    "hidden_values",
    "instruction",
    "instructions",
    "label",
    "labels",
    "logit",
    "logits",
    "observation",
    "observations",
    "prediction",
    "predictions",
    "probability",
    "probabilities",
    "prompt",
    "prompts",
    "row",
    "rows",
    "scaler_mean",
    "scaler_scale",
    "scaler_var",
    "task_id",
    "task_ids",
    "token_ids",
}


class OfficialTestSourceHttpPreflightContractError(RuntimeError):
    """The v2 HTTP preflight contract or evidence is unsafe."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> None:
    if value is None or type(value) in {str, bool, int}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestSourceHttpPreflightContractError(
                "non-finite JSON number is forbidden"
            )
        return
    if type(value) is list:
        for item in value:
            _json_safe(item)
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise OfficialTestSourceHttpPreflightContractError(
                    "JSON object keys must be text"
                )
            _json_safe(child)
        return
    raise OfficialTestSourceHttpPreflightContractError(
        f"unsupported JSON value: {type(value).__name__}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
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


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _strict_json(path: Path, label: str) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, child in pairs:
            if key in value:
                raise OfficialTestSourceHttpPreflightContractError(
                    f"duplicate key in {label}: {key}"
                )
            value[key] = child
        return value

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} is not strict JSON"
        ) from error
    if type(value) is not dict:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} must be a JSON object"
        )
    _json_safe(value)
    return value


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} must be an object"
        )
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} schema differs"
        )


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} is not SHA-256"
        )
    return value


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.expanduser().absolute()
    path = path.expanduser().absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} escapes project root"
        ) from None
    current = root
    if current.is_symlink():
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} root is a symlink"
        )
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise OfficialTestSourceHttpPreflightContractError(
                f"{label} contains a symlink"
            )


def require_fixed_project_path(
    path: Path, *, expected_relative_path: str, label: str
) -> Path:
    expected = (PROJECT_ROOT / expected_relative_path).absolute()
    actual = path.expanduser().absolute()
    if actual != expected:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} must use its sole fixed path"
        )
    _assert_no_symlink_components(PROJECT_ROOT, actual, label)
    return actual


def _regular_file(path: Path, label: str) -> os.stat_result:
    _assert_no_symlink_components(PROJECT_ROOT, path, label)
    try:
        details = path.stat(follow_symlinks=False)
    except OSError as error:
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} is missing"
        ) from error
    if not stat.S_ISREG(details.st_mode):
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} is not a regular file"
        )
    return details


def _verify_reference(name: str, reference: Mapping[str, Any]) -> None:
    _require_exact_keys(
        reference,
        {"file_sha256", "relative_path", "size_bytes"}
        | ({"semantic_sha256"} if "semantic_sha256" in reference else set()),
        f"reference {name}",
    )
    path = PROJECT_ROOT / str(reference["relative_path"])
    details = _regular_file(path, name)
    if (
        details.st_size != reference["size_bytes"]
        or sha256_file(path) != reference["file_sha256"]
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            f"reference differs: {name}"
        )


def _assert_absent(relative_path: str, label: str) -> None:
    path = PROJECT_ROOT / relative_path
    _assert_no_symlink_components(PROJECT_ROOT, path, label)
    if path.exists() or path.is_symlink():
        raise OfficialTestSourceHttpPreflightContractError(
            f"{label} must remain absent"
        )


def _verify_root_dependency_graph() -> dict[str, Any]:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    dependencies = pyproject.get("project", {}).get("dependencies")
    if type(dependencies) is not list or "huggingface-hub==0.36.2" not in dependencies:
        raise OfficialTestSourceHttpPreflightContractError(
            "root Hugging Face dependency differs"
        )
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    packages = lock.get("package")
    if type(packages) is not list:
        raise OfficialTestSourceHttpPreflightContractError("root lock is invalid")
    versions = {
        package.get("name"): package.get("version")
        for package in packages
        if package.get("name") in {"hf-xet", "huggingface-hub"}
    }
    if versions != {"hf-xet": "1.6.0", "huggingface-hub": "0.36.2"}:
        raise OfficialTestSourceHttpPreflightContractError(
            "locked Hub/Xet versions differ"
        )
    return {
        "hf_xet_version": "1.6.0",
        "huggingface_hub_version": "0.36.2",
        "package_versions_changed": False,
        "pyproject": dict(EXPECTED_REFERENCES["root_pyproject"]),
        "uv_lock": dict(EXPECTED_REFERENCES["root_lock"]),
    }


def _verify_diagnostic_result() -> dict[str, Any]:
    candidate_directory = (
        PROJECT_ROOT / diagnostic_contract.DIAGNOSTIC_CANDIDATE_DIRECTORY_RELATIVE_PATH
    )
    final_directory = (
        PROJECT_ROOT / diagnostic_contract.DIAGNOSTIC_FINAL_DIRECTORY_RELATIVE_PATH
    )
    report_path = PROJECT_ROOT / DIAGNOSTIC_REPORT_RELATIVE_PATH
    evidence_path = PROJECT_ROOT / DIAGNOSTIC_EVIDENCE_RELATIVE_PATH
    _assert_no_symlink_components(
        PROJECT_ROOT, candidate_directory, "source diagnostic candidate"
    )
    if candidate_directory.exists() or candidate_directory.is_symlink():
        raise OfficialTestSourceHttpPreflightContractError(
            "source diagnostic candidate must remain absent"
        )
    _assert_no_symlink_components(
        PROJECT_ROOT, final_directory, "source diagnostic final directory"
    )
    if (
        not final_directory.is_dir()
        or final_directory.is_symlink()
        or {item.name for item in final_directory.iterdir()} != {"diagnostic.v1.json"}
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "source diagnostic final inventory differs"
        )
    evidence_orphans = list(
        evidence_path.parent.glob(f".{evidence_path.name}.*.candidate")
    )
    if evidence_orphans:
        raise OfficialTestSourceHttpPreflightContractError(
            "source diagnostic evidence orphan exists"
        )
    report = _strict_json(report_path, "source diagnostic report")
    evidence = _strict_json(evidence_path, "source diagnostic evidence")
    try:
        diagnostic_contract.validate_source_diagnostic_local_report(report)
        diagnostic_contract.validate_source_diagnostic_tracked_evidence(evidence)
    except diagnostic_contract.OfficialTestSourceDiagnosticContractError as error:
        raise OfficialTestSourceHttpPreflightContractError(str(error)) from error
    if report_path.read_bytes() != diagnostic_contract.pretty_json_bytes(report):
        raise OfficialTestSourceHttpPreflightContractError(
            "source diagnostic report formatting differs"
        )
    if evidence_path.read_bytes() != diagnostic_contract.pretty_json_bytes(evidence):
        raise OfficialTestSourceHttpPreflightContractError(
            "source diagnostic evidence formatting differs"
        )
    if evidence.get("outcome") != report.get("outcome"):
        raise OfficialTestSourceHttpPreflightContractError(
            "diagnostic report/evidence outcome differs"
        )
    terminal = _require_mapping(evidence.get("terminal_report"), "terminal report")
    if terminal != {
        "file_sha256": EXPECTED_REFERENCES["diagnostic_report"]["file_sha256"],
        "relative_path": DIAGNOSTIC_REPORT_RELATIVE_PATH,
        "semantic_sha256": EXPECTED_REFERENCES["diagnostic_report"]["semantic_sha256"],
        "size_bytes": EXPECTED_REFERENCES["diagnostic_report"]["size_bytes"],
    }:
        raise OfficialTestSourceHttpPreflightContractError(
            "diagnostic terminal report linkage differs"
        )
    outcome = _require_mapping(report.get("outcome"), "diagnostic outcome")
    warning = _require_mapping(outcome.get("warning"), "diagnostic warning")
    for key, expected in EXPECTED_WARNING.items():
        if warning.get(key) != expected:
            raise OfficialTestSourceHttpPreflightContractError(
                f"diagnostic warning differs: {key}"
            )
    if outcome.get("kind") != "warning-captured" or outcome.get(
        "remote_metadata"
    ) != EXPECTED_REMOTE_METADATA:
        raise OfficialTestSourceHttpPreflightContractError(
            "diagnostic outcome or remote metadata differs"
        )
    execution = _require_mapping(report.get("execution"), "diagnostic execution")
    if (
        execution.get("execution_commit") != RUNNER_COMMIT
        or execution.get("execution_tree") != RUNNER_TREE
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "diagnostic execution Git identity differs"
        )
    boundaries = _require_mapping(report.get("boundaries"), "diagnostic boundaries")
    if (
        boundaries.get("official_test_row_values_read") is not False
        or boundaries.get("official_test_row_parser_imported_or_called") is not False
        or boundaries.get("source_index_or_success_manifest_built") is not False
        or boundaries.get("same_diagnostic_version_retry_allowed") is not False
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "diagnostic result boundary differs"
        )
    return {
        "contract": dict(EXPECTED_REFERENCES["diagnostic_contract"]),
        "evidence": dict(EXPECTED_REFERENCES["diagnostic_evidence"]),
        "execution_commit": RUNNER_COMMIT,
        "execution_tree": RUNNER_TREE,
        "outcome_kind": "warning-captured",
        "persistence_state": {
            "candidate_directory": "absent",
            "evidence_orphans": 0,
            "final_directory_inventory": ["diagnostic.v1.json"],
        },
        "remote_metadata": dict(EXPECTED_REMOTE_METADATA),
        "report": dict(EXPECTED_REFERENCES["diagnostic_report"]),
        "same_version_retry_allowed": False,
        "warning": dict(EXPECTED_WARNING),
    }


def _expected_input_anchors() -> dict[str, Any]:
    """Rebuild immutable predecessor anchors without future-state assumptions."""

    for name, reference in EXPECTED_REFERENCES.items():
        _verify_reference(name, reference)
    for name, reference in RUNTIME_FILE_REFERENCES.items():
        _verify_reference(name, reference)
    try:
        diagnostic_contract._validate_v1_marker(PROJECT_ROOT)
        diagnostic_contract._validate_failure_evidence(PROJECT_ROOT)
    except diagnostic_contract.OfficialTestSourceDiagnosticContractError as error:
        raise OfficialTestSourceHttpPreflightContractError(str(error)) from error
    for relative_path in diagnostic_contract.V1_SUCCESS_AND_DOWNSTREAM_RELATIVE_PATHS:
        _assert_absent(relative_path, f"v1 success/downstream {relative_path}")
    dependency_graph = _verify_root_dependency_graph()
    diagnostic_result = _verify_diagnostic_result()
    return {
        "dependency_graph": dependency_graph,
        "diagnostic_result": diagnostic_result,
        "official_test_contract": dict(
            EXPECTED_REFERENCES["official_test_contract"]
        ),
        "result_commit": RESULT_COMMIT,
        "result_tree": RESULT_TREE,
        "runtime_source_files": {
            name: dict(reference)
            for name, reference in RUNTIME_FILE_REFERENCES.items()
        },
        "source_v1_failure_evidence": dict(
            EXPECTED_REFERENCES["source_v1_failure_evidence"]
        ),
        "source_v1_marker": dict(EXPECTED_REFERENCES["source_v1_marker"]),
    }


def verify_http_preflight_inputs(
    *, project_root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    if project_root.expanduser().absolute() != PROJECT_ROOT:
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight authoring requires the fixed project root"
        )
    anchors = _expected_input_anchors()
    for relative_path in PREFLIGHT_OUTPUT_RELATIVE_PATHS:
        _assert_absent(relative_path, f"future HTTP preflight output {relative_path}")
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _assert_absent(relative_path, f"future HTTP preflight runner {relative_path}")
    return anchors


def capture_contract_implementation() -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        path = require_fixed_project_path(
            PROJECT_ROOT / relative_path,
            expected_relative_path=relative_path,
            label=f"HTTP preflight contract implementation {relative_path}",
        )
        details = _regular_file(path, f"implementation {relative_path}")
        files[relative_path] = {
            "file_sha256": sha256_file(path),
            "relative_path": relative_path,
            "size_bytes": details.st_size,
        }
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def _prior_observations() -> dict[str, Any]:
    return {
        "design_informed_by_terminal_diagnostic": True,
        "diagnostic_result": {
            "evidence_file_sha256": EXPECTED_REFERENCES["diagnostic_evidence"][
                "file_sha256"
            ],
            "exact_warning_message_observed": True,
            "official_test_performance_observed": False,
            "operation": "shard_download",
            "outcome_kind": "warning-captured",
            "row_values_observed": False,
            "warning": dict(EXPECTED_WARNING),
        },
        "official_sources": {
            name: dict(value) for name, value in OFFICIAL_SOURCES.items()
        },
        "root_cause_scope": {
            "deprecated_xet_api_call_observed": True,
            "http_preflight_result_observed": False,
            "original_v1_exact_warning_identity_established": False,
            "warning_suppression_proven_safe": False,
        },
    }


def build_http_preflight_contract(
    *, input_anchors: Mapping[str, Any], implementation: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "dependency_install_or_lock_change_performed": False,
            "huggingface_hub_imported": False,
            "network_or_download_performed": False,
            "official_test_row_read": False,
            "preflight_result_observed": False,
            "subprocess_executed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "http_preflight_execution": {
            "cache_dir": PREFLIGHT_CACHE_RELATIVE_PATH,
            "download": {
                "api": "huggingface_hub.hf_hub_download",
                "fixed_filename": SOURCE_FILE,
                "fixed_repo_id": SOURCE_REPO_ID,
                "fixed_repo_type": SOURCE_REPO_TYPE,
                "fixed_revision": SOURCE_REVISION,
                "local_files_only": False,
                "maximum_call_count": 1,
            },
            "fixed_operation_order": list(DIAGNOSTIC_OPERATION_ORDER),
            "metadata_lookup": {
                "api": "huggingface_hub.HfApi.dataset_info",
                "files_metadata": True,
                "maximum_call_count": 1,
            },
            "success_checks": dict(NO_WARNING_CHECKS),
            "warning_capture": {
                "all_warning_subclasses_terminal": True,
                "capture_only_first_warning": True,
                "continue_after_warning": False,
                "display_origin_from_showwarning_hook_required": True,
                "record_locals": False,
                "warnings_filter": "always",
            },
        },
        "implementation": dict(implementation),
        "input_anchors": dict(input_anchors),
        "persistence": {
            "fixed_paths": {
                "cache": PREFLIGHT_CACHE_RELATIVE_PATH,
                "candidate_directory": PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH,
                "candidate_report": PREFLIGHT_CANDIDATE_REPORT_RELATIVE_PATH,
                "final_directory": PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH,
                "final_report": PREFLIGHT_FINAL_REPORT_RELATIVE_PATH,
                "marker": PREFLIGHT_MARKER_RELATIVE_PATH,
                "tracked_evidence": PREFLIGHT_EVIDENCE_RELATIVE_PATH,
            },
            "git_boundary": {
                "contract_commit_must_precede_preflight": True,
                "execution_commit_must_be_clean_distinct_descendant": True,
                "planned_runner_paths_absent_in_contract_commit": list(
                    PLANNED_RUNNER_RELATIVE_PATHS
                ),
                "runner_sources_hashed_before_marker_and_after_operations": True,
            },
            "marker": {
                "attempt_number": 1,
                "automatic_retry_after_marker": False,
                "durable_before_hub_import_or_network": True,
                "file_and_parent_fsync_required": True,
                "status": MARKER_STATUS,
            },
            "state_machine": {
                "absent": "arm-marker-then-run-once",
                "candidate_or_partial": "terminal-no-retry-preserve",
                "final_and_evidence": "verify-only-no-network",
                "final_without_evidence": "evidence-only-no-network",
                "outcomes": list(PREFLIGHT_OUTCOMES),
                "tracked_evidence_written_last": True,
            },
            "storage": {
                "candidate_to_final_directory_rename_no_replace": True,
                "final_directory_inventory": ["preflight.v2.json"],
                "marker_unlinked_only_after_report_fsync_and_strict_verify": True,
                "no_clobber_or_symlink_follow": True,
                "raw_free_tracked_evidence": True,
            },
        },
        "preregistration_boundary": {
            "failure_informed": True,
            "http_preflight_result_already_observed": False,
            "official_test_performance_blind": True,
            "official_test_row_blind": True,
            "transport_choice_fixed_before_preflight": True,
        },
        "prior_observations": _prior_observations(),
        "prohibitions": {
            "dependency_graph_change_allowed": False,
            "diagnostic_or_source_v1_retry_allowed": False,
            "original_artifact_mutation_allowed": False,
            "parquet_or_row_parser_allowed": False,
            "preflight_retry_after_marker_allowed": False,
            "source_index_or_downstream_stage_allowed": False,
            "warning_filter_relaxation_or_suppression_allowed": False,
            "xet_transport_allowed": False,
        },
        "result_contract": {
            "allowed_outcomes": list(PREFLIGHT_OUTCOMES),
            "common_boundaries": dict(RESULT_BOUNDARIES),
            "local_report_scope": LOCAL_REPORT_SCOPE,
            "no_warning_checks": dict(NO_WARNING_CHECKS),
            "tracked_evidence_scope": TRACKED_EVIDENCE_SCOPE,
            "warning_message_exact_only_for_warning_outcome": True,
        },
        "runtime_transport_delta": {
            "fixed_package_versions": {
                "hf-xet": "1.6.0",
                "huggingface-hub": "0.36.2",
            },
            "required_absent_environment_before_import": list(
                REQUIRED_ABSENT_ENVIRONMENT
            ),
            "required_environment_before_import": dict(REQUIRED_ENVIRONMENT),
            "root_pyproject_and_lock_unchanged": True,
            "single_change": "HF_HUB_DISABLE_XET unset-to-1",
            "transport_after_change": "regular-http",
            "warning_policy_changed": False,
            "xet_package_uninstalled": False,
        },
        "scope": "phase1h-official-test-source-http-preflight-preregistration-v2",
    }


def validate_http_preflight_contract(value: Any) -> None:
    contract_value = _require_mapping(value, "HTTP preflight contract")
    expected = build_http_preflight_contract(
        input_anchors=_expected_input_anchors(),
        implementation=capture_contract_implementation(),
    )
    if canonical_json_bytes(contract_value) != canonical_json_bytes(expected):
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight contract differs from frozen derivation"
        )


def _walk_result_raw_free(value: Any, *, key: str | None = None) -> None:
    if key is not None and key.lower().replace("-", "_") in _FORBIDDEN_RESULT_KEYS:
        raise OfficialTestSourceHttpPreflightContractError(
            f"HTTP preflight result contains forbidden field: {key}"
        )
    if type(value) is dict:
        for child_key, child in value.items():
            if type(child_key) is not str:
                raise OfficialTestSourceHttpPreflightContractError(
                    "result keys must be text"
                )
            _walk_result_raw_free(child, key=child_key)
    elif type(value) is list:
        if len(value) > 128:
            raise OfficialTestSourceHttpPreflightContractError(
                "result array is too large"
            )
        for child in value:
            _walk_result_raw_free(child)
    else:
        _json_safe(value)


def _validate_normalized_path(value: Any, label: str) -> None:
    if (
        type(value) is not str
        or not value
        or not value.isprintable()
        or "\\" in value
        or "//" in value
    ):
        raise OfficialTestSourceHttpPreflightContractError(f"{label} differs")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise OfficialTestSourceHttpPreflightContractError(f"{label} differs")


def _validate_trace(value: Any) -> None:
    if type(value) is not list or not value or len(value) > 24:
        raise OfficialTestSourceHttpPreflightContractError(
            "sanitized trace length differs"
        )
    for index, frame_value in enumerate(value):
        frame = _require_mapping(frame_value, f"trace frame {index}")
        _require_exact_keys(
            frame, {"function", "line", "path_normalized"}, f"trace frame {index}"
        )
        if (
            type(frame.get("function")) is not str
            or not frame.get("function")
            or not frame.get("function").isprintable()
            or type(frame.get("line")) is not int
            or frame.get("line") <= 0
        ):
            raise OfficialTestSourceHttpPreflightContractError(
                f"trace frame {index} differs"
            )
        _validate_normalized_path(frame.get("path_normalized"), f"trace frame {index}")


def _validate_issue(value: Any, *, warning: bool) -> None:
    issue = _require_mapping(value, "preflight issue")
    keys = {
        "category",
        "message_sha256",
        "operation",
        "sanitized_trace",
        "source_line",
        "source_path_normalized",
    }
    if warning:
        keys.add("message_exact")
    _require_exact_keys(issue, keys, "preflight issue")
    category = issue.get("category")
    if type(category) is not str or _QUALIFIED_CLASS.fullmatch(category) is None:
        raise OfficialTestSourceHttpPreflightContractError(
            "preflight issue category differs"
        )
    if issue.get("operation") not in DIAGNOSTIC_OPERATION_ORDER:
        raise OfficialTestSourceHttpPreflightContractError(
            "preflight issue operation differs"
        )
    _require_sha256(issue.get("message_sha256"), "issue message hash")
    if warning:
        message = issue.get("message_exact")
        if (
            type(message) is not str
            or not message
            or not message.isprintable()
            or len(message.encode("utf-8")) > 2048
            or sha256_bytes(message.encode("utf-8"))
            != issue.get("message_sha256")
        ):
            raise OfficialTestSourceHttpPreflightContractError(
                "warning message differs"
            )
    if type(issue.get("source_line")) is not int or issue.get("source_line") <= 0:
        raise OfficialTestSourceHttpPreflightContractError(
            "issue source line differs"
        )
    _validate_normalized_path(issue.get("source_path_normalized"), "issue source")
    _validate_trace(issue.get("sanitized_trace"))


def _validate_remote_metadata(value: Any) -> None:
    if canonical_json_bytes(value) != canonical_json_bytes(EXPECTED_REMOTE_METADATA):
        raise OfficialTestSourceHttpPreflightContractError(
            "remote metadata differs from observed fixed source"
        )


def _validate_execution(value: Any) -> None:
    execution = _require_mapping(value, "HTTP preflight execution")
    _require_exact_keys(
        execution,
        {
            "contract_commit",
            "contract_tree",
            "execution_commit",
            "execution_files",
            "execution_files_sha256",
            "execution_tree",
            "tracked_worktree_clean_before_attempt",
        },
        "HTTP preflight execution",
    )
    for name in ("contract_commit", "contract_tree", "execution_commit", "execution_tree"):
        if type(execution.get(name)) is not str or _SHA1.fullmatch(execution.get(name)) is None:
            raise OfficialTestSourceHttpPreflightContractError(
                f"execution {name} differs"
            )
    if execution.get("contract_commit") == execution.get("execution_commit"):
        raise OfficialTestSourceHttpPreflightContractError(
            "runner must be committed after HTTP preflight contract"
        )
    if execution.get("tracked_worktree_clean_before_attempt") is not True:
        raise OfficialTestSourceHttpPreflightContractError(
            "worktree was not clean before HTTP preflight"
        )
    files = _require_mapping(execution.get("execution_files"), "execution files")
    if tuple(files) != PLANNED_RUNNER_RELATIVE_PATHS:
        raise OfficialTestSourceHttpPreflightContractError(
            "execution source inventory differs"
        )
    for relative_path, reference_value in files.items():
        reference = _require_mapping(reference_value, relative_path)
        _require_exact_keys(
            reference, {"file_sha256", "relative_path", "size_bytes"}, relative_path
        )
        if (
            reference.get("relative_path") != relative_path
            or type(reference.get("size_bytes")) is not int
            or reference.get("size_bytes") <= 0
        ):
            raise OfficialTestSourceHttpPreflightContractError(
                f"execution reference differs: {relative_path}"
            )
        _require_sha256(reference.get("file_sha256"), relative_path)
    if execution.get("execution_files_sha256") != sha256_bytes(
        canonical_json_bytes(files)
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "execution aggregate differs"
        )


def _validate_contract_reference(value: Any) -> None:
    reference = _require_mapping(value, "HTTP preflight contract reference")
    _require_exact_keys(reference, {"file_sha256", "relative_path"}, "contract reference")
    if reference.get("relative_path") != CONTRACT_RELATIVE_PATH:
        raise OfficialTestSourceHttpPreflightContractError(
            "contract reference path differs"
        )
    digest = _require_sha256(reference.get("file_sha256"), "contract reference hash")
    tracked = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if tracked.is_file() and not tracked.is_symlink() and sha256_file(tracked) != digest:
        raise OfficialTestSourceHttpPreflightContractError(
            "result contract reference is stale"
        )


def _validate_marker_reference(value: Any) -> None:
    marker = _require_mapping(value, "HTTP preflight marker reference")
    _require_exact_keys(
        marker,
        {"file_sha256", "relative_path", "semantic_sha256", "status"},
        "marker reference",
    )
    if (
        marker.get("relative_path") != PREFLIGHT_MARKER_RELATIVE_PATH
        or marker.get("status") != MARKER_STATUS
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "marker reference differs"
        )
    _require_sha256(marker.get("file_sha256"), "marker file hash")
    _require_sha256(marker.get("semantic_sha256"), "marker semantic hash")


def _validate_environment(value: Any) -> None:
    environment = _require_mapping(value, "HTTP preflight environment")
    expected = {
        "required_absent_before_import": list(REQUIRED_ABSENT_ENVIRONMENT),
        "required_before_import": dict(REQUIRED_ENVIRONMENT),
    }
    if canonical_json_bytes(environment) != canonical_json_bytes(expected):
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight environment differs"
        )


def _validate_outcome(value: Any) -> None:
    outcome = _require_mapping(value, "HTTP preflight outcome")
    kind = outcome.get("kind")
    if kind == "http-preflight-passed":
        _require_exact_keys(
            outcome,
            {"checks", "kind", "local_file", "remote_metadata", "transport"},
            "passed outcome",
        )
        if canonical_json_bytes(outcome.get("checks")) != canonical_json_bytes(
            NO_WARNING_CHECKS
        ):
            raise OfficialTestSourceHttpPreflightContractError(
                "passed checks differ"
            )
        _validate_remote_metadata(outcome.get("remote_metadata"))
        transport = {
            "hf_hub_disable_xet": True,
            "hf_xet_available": False,
            "selected_transport": "regular-http",
        }
        if canonical_json_bytes(outcome.get("transport")) != canonical_json_bytes(
            transport
        ):
            raise OfficialTestSourceHttpPreflightContractError(
                "passed transport observation differs"
            )
        local = _require_mapping(outcome.get("local_file"), "local file")
        _require_exact_keys(
            local,
            {"cache_role", "file_sha256", "size_bytes", "upstream_relative_path"},
            "local file",
        )
        if (
            local.get("cache_role") != "ignored-http-preflight-cache"
            or local.get("upstream_relative_path") != SOURCE_FILE
            or type(local.get("size_bytes")) is not int
            or local.get("size_bytes") != EXPECTED_REMOTE_METADATA["size_bytes"]
            or local.get("file_sha256") != EXPECTED_REMOTE_METADATA["lfs_sha256"]
        ):
            raise OfficialTestSourceHttpPreflightContractError(
                "local HTTP preflight file differs"
            )
    elif kind in {"warning-captured", "operation-failed-without-warning"}:
        issue_key = "warning" if kind == "warning-captured" else "failure"
        _require_exact_keys(
            outcome, {issue_key, "kind", "remote_metadata"}, f"{kind} outcome"
        )
        operation = _require_mapping(outcome.get(issue_key), issue_key).get("operation")
        if operation in {"runtime_transport_validation", "metadata_lookup"}:
            if outcome.get("remote_metadata") is not None:
                raise OfficialTestSourceHttpPreflightContractError(
                    "pre-metadata issue cannot claim remote metadata"
                )
        else:
            _validate_remote_metadata(outcome.get("remote_metadata"))
        _validate_issue(outcome.get(issue_key), warning=kind == "warning-captured")
    else:
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight outcome kind differs"
        )


def _validate_result_common(value: Mapping[str, Any]) -> None:
    if value.get("artifact_namespace") != ARTIFACT_NAMESPACE:
        raise OfficialTestSourceHttpPreflightContractError(
            "result namespace differs"
        )
    if type(value.get("attempt_number")) is not int or value.get("attempt_number") != 1:
        raise OfficialTestSourceHttpPreflightContractError(
            "attempt number differs"
        )
    if canonical_json_bytes(value.get("boundaries")) != canonical_json_bytes(
        RESULT_BOUNDARIES
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "result boundaries differ"
        )
    _validate_contract_reference(value.get("contract"))
    _validate_environment(value.get("environment"))
    _validate_execution(value.get("execution"))
    _validate_marker_reference(value.get("marker"))
    _validate_outcome(value.get("outcome"))
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise OfficialTestSourceHttpPreflightContractError(
            "result semantic hash differs"
        )
    _walk_result_raw_free(value)


def validate_http_preflight_local_report(value: Any) -> None:
    report = _require_mapping(value, "HTTP preflight local report")
    _require_exact_keys(
        report,
        {
            "artifact_namespace",
            "attempt_number",
            "boundaries",
            "contract",
            "environment",
            "execution",
            "marker",
            "outcome",
            "preflight_version",
            "scope",
            "semantic_sha256",
            "status",
        },
        "HTTP preflight local report",
    )
    if (
        type(report.get("preflight_version")) is not int
        or report.get("preflight_version") != 2
        or report.get("scope") != LOCAL_REPORT_SCOPE
        or report.get("status") != "complete"
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight local report identity differs"
        )
    _validate_result_common(report)


def validate_http_preflight_tracked_evidence(value: Any) -> None:
    evidence = _require_mapping(value, "HTTP preflight tracked evidence")
    _require_exact_keys(
        evidence,
        {
            "artifact_namespace",
            "attempt_number",
            "boundaries",
            "contract",
            "environment",
            "evidence_version",
            "execution",
            "marker",
            "outcome",
            "scope",
            "semantic_sha256",
            "status",
            "terminal_report",
        },
        "HTTP preflight tracked evidence",
    )
    if (
        type(evidence.get("evidence_version")) is not int
        or evidence.get("evidence_version") != 2
        or evidence.get("scope") != TRACKED_EVIDENCE_SCOPE
        or evidence.get("status") != "recorded"
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight tracked evidence identity differs"
        )
    terminal = _require_mapping(evidence.get("terminal_report"), "terminal report")
    _require_exact_keys(
        terminal,
        {"file_sha256", "relative_path", "semantic_sha256", "size_bytes"},
        "terminal report",
    )
    if (
        terminal.get("relative_path") != PREFLIGHT_FINAL_REPORT_RELATIVE_PATH
        or type(terminal.get("size_bytes")) is not int
        or terminal.get("size_bytes") <= 0
    ):
        raise OfficialTestSourceHttpPreflightContractError(
            "terminal report reference differs"
        )
    _require_sha256(terminal.get("file_sha256"), "terminal report file hash")
    _require_sha256(terminal.get("semantic_sha256"), "terminal report semantic hash")
    _validate_result_common(evidence)


def assert_http_preflight_contract_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    fixed = require_fixed_project_path(
        path,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="HTTP preflight contract",
    )
    _regular_file(fixed, "HTTP preflight contract")
    expected = _strict_json(fixed, "HTTP preflight contract")
    validate_http_preflight_contract(expected)
    if fixed.read_bytes() != pretty_json_bytes(expected):
        raise OfficialTestSourceHttpPreflightContractError(
            "tracked HTTP preflight contract formatting differs"
        )
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise OfficialTestSourceHttpPreflightContractError(
            "tracked HTTP preflight contract differs from fresh derivation"
        )


def _publish_no_clobber(path: Path, payload: bytes) -> None:
    _assert_no_symlink_components(PROJECT_ROOT, path, "contract destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(PROJECT_ROOT, path.parent, "contract parent")
    orphans = list(path.parent.glob(f".{path.name}.*.candidate"))
    if orphans:
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight contract orphan candidate exists"
        )
    if path.exists() or path.is_symlink():
        _regular_file(path, "existing HTTP preflight contract")
        if path.read_bytes() != payload:
            raise OfficialTestSourceHttpPreflightContractError(
                "refusing to overwrite distinct contract bytes"
            )
        return
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".candidate",
            delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            candidate = Path(temporary.name)
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != payload:
                raise OfficialTestSourceHttpPreflightContractError(
                    "competing contract destination differs"
                ) from None
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def write_http_preflight_contract_atomic(
    path: Path, value: Mapping[str, Any]
) -> None:
    validate_http_preflight_contract(value)
    fixed = require_fixed_project_path(
        path,
        expected_relative_path=CONTRACT_RELATIVE_PATH,
        label="HTTP preflight contract",
    )
    _publish_no_clobber(fixed, pretty_json_bytes(value))
