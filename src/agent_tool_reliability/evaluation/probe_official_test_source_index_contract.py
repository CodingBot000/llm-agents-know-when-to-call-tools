"""Preregister the offline official-test source-index v2 campaign.

The verified regular-HTTP blob is already present, but no Parquet decoder has
opened it.  This standard-library-only module freezes the exact first row
access before a future runner may import PyArrow.  Contract authoring hashes
the blob and predecessor artifacts; it never decodes a Parquet row.
"""

from __future__ import annotations

import hashlib
from importlib import metadata as importlib_metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping

from agent_tool_reliability.evaluation import (
    probe_official_test_contract as official_contract,
)
from agent_tool_reliability.evaluation import (
    probe_official_test_source_diagnostic_contract as diagnostic_contract,
)
from agent_tool_reliability.evaluation import (
    probe_official_test_source_http_preflight_contract as http_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "project_independent_official_test_source_index_v2"
CONTRACT_VERSION = 2
CONTRACT_SCOPE = "phase1h-official-test-source-index-contract-v2"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_source_index.v2.json"
)

PREDECESSOR_RESULT_COMMIT = "aa317dfb5027e818a4188e3c5b98ea23f0c02016"
PREDECESSOR_RESULT_TREE = "42f468fc3b24353270a1ca613a4c87d35329a8d9"

SOURCE_REPO_ID = "cesun/When2Tool"
SOURCE_REPO_TYPE = "dataset"
SOURCE_REVISION = "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
SOURCE_FILE = "single_hop/test-00000-of-00001.parquet"
EXPECTED_BLOB_SHA256 = (
    "d8e4997be7bf697a1d8ffa9b273c7f81c30f47a70d92d2fad40b2ad7c20cfc55"
)
EXPECTED_BLOB_SIZE = 513_056
EXPECTED_ROW_COUNT = 2_250
EXPECTED_ENVIRONMENT_COUNT = 15
EXPECTED_GROUP_COUNT = 45

HTTP_CACHE_RELATIVE_PATH = (
    "data/cache/phase1h/official_test_source_http_preflight_v2/huggingface/hub"
)
HTTP_REPOSITORY_CACHE_RELATIVE_PATH = (
    f"{HTTP_CACHE_RELATIVE_PATH}/datasets--cesun--When2Tool"
)
HTTP_BLOB_RELATIVE_PATH = (
    f"{HTTP_REPOSITORY_CACHE_RELATIVE_PATH}/blobs/{EXPECTED_BLOB_SHA256}"
)
HTTP_SNAPSHOT_RELATIVE_PATH = (
    f"{HTTP_REPOSITORY_CACHE_RELATIVE_PATH}/snapshots/{SOURCE_REVISION}/"
    f"{SOURCE_FILE}"
)
EXPECTED_SNAPSHOT_TARGET = f"../../../blobs/{EXPECTED_BLOB_SHA256}"

SOURCE_V1_MARKER_RELATIVE_PATH = (
    "data/processed/.when2tool_single_hop_official_test_source.v1.candidate/"
    "attempt.v1.json"
)
SOURCE_V1_FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_attempt1_failure.v1.json"
)
DIAGNOSTIC_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "official_test_source_download_diagnostic_v1/diagnostic.v1.json"
)
DIAGNOSTIC_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_download_diagnostic.v1.json"
)
HTTP_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "official_test_source_http_preflight_v2/preflight.v2.json"
)
HTTP_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_source_http_preflight.v2.json"
)

SOURCE_V2_CANDIDATE_DIRECTORY_RELATIVE_PATH = (
    "data/processed/.when2tool_single_hop_official_test_source.v2.candidate"
)
SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH = (
    "data/processed/when2tool_single_hop_official_test_source.v2"
)
SOURCE_V2_INDEX_RELATIVE_PATH = (
    f"{SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH}/index.v2.json"
)
SOURCE_V2_REPORT_RELATIVE_PATH = (
    f"{SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH}/report.v2.json"
)
SOURCE_V2_EVIDENCE_RELATIVE_PATH = (
    "data/manifests/when2tool_single_hop_official_test_source.v2.json"
)
SOURCE_V2_OUTPUT_RELATIVE_PATHS = (
    SOURCE_V2_CANDIDATE_DIRECTORY_RELATIVE_PATH,
    SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH,
    SOURCE_V2_EVIDENCE_RELATIVE_PATH,
)

PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/index_probe_official_test_source_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_source_index_v2.py"
    ),
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_official_test_source_index_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_source_index_contract.py"
    ),
)

EXPECTED_ARROW_SCHEMA = (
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
EXPECTED_ENVIRONMENTS = (
    "CalculatorEnv",
    "CodeExecutorEnv",
    "CountingEnv",
    "DateTimeEnv",
    "DecodingEnv",
    "GameRuleEnv",
    "HashEnv",
    "HistoricalYearEnv",
    "ListManipulationEnv",
    "MatrixEnv",
    "PrimeEnv",
    "RegexMatchEnv",
    "RetrieverEnv",
    "ScheduleEnv",
    "StatisticsEnv",
)
EXPECTED_DIFFICULTY_COUNTS = {"easy": 750, "hard": 750, "medium": 750}
CATEGORY_ENVIRONMENTS = {
    "computational_scale": (
        "CalculatorEnv",
        "CountingEnv",
        "MatrixEnv",
        "PrimeEnv",
        "StatisticsEnv",
    ),
    "execution_reliability": (
        "CodeExecutorEnv",
        "DateTimeEnv",
        "ListManipulationEnv",
        "RegexMatchEnv",
        "ScheduleEnv",
    ),
    "knowledge_boundaries": (
        "DecodingEnv",
        "GameRuleEnv",
        "HashEnv",
        "HistoricalYearEnv",
        "RetrieverEnv",
    ),
}

FIXED_OPERATION_ORDER = (
    "verified_blob_validation",
    "parquet_schema_and_null_validation",
    "full_row_decode",
    "dataset_invariant_validation",
    "source_index_build",
)
OUTCOME_KINDS = (
    "source-index-passed",
    "warning-captured",
    "operation-failed-without-warning",
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_RAW_TRACKED_KEYS = frozenset(
    {
        "answer",
        "answers",
        "instruction",
        "instructions",
        "label",
        "labels",
        "observations",
        "parameters",
        "predictions",
        "probabilities",
        "prompt",
        "prompts",
        "records",
        "row",
        "rows",
        "steps",
        "task_id",
        "task_ids",
        "tools",
    }
)
_FORBIDDEN_AUTHOR_IMPORTS = frozenset(
    {
        "datasets",
        "huggingface_hub",
        "numpy",
        "pandas",
        "pyarrow",
        "safetensors",
        "sklearn",
        "torch",
        "transformers",
    }
)


class OfficialTestSourceIndexContractError(RuntimeError):
    """The source-index preregistration state or contract differs."""


def canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise OfficialTestSourceIndexContractError(
            f"value is not canonical JSON: {error}"
        ) from error
    return text.encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise OfficialTestSourceIndexContractError(
            f"value is not pretty JSON serializable: {error}"
        ) from error
    return (text + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    """Hash one regular non-symlink file without interpreting its contents."""

    if path.is_symlink() or not path.is_file():
        raise OfficialTestSourceIndexContractError(
            f"file to hash is not a regular non-symlink file: {path}"
        )
    return sha256_bytes(path.read_bytes())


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
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    def no_constant(value: str) -> Any:
        raise ValueError(f"non-finite constant: {value}")

    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"non-finite float: {value}")
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=no_duplicates,
            parse_constant=no_constant,
            parse_float=finite_float,
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise OfficialTestSourceIndexContractError(
            f"{label} is not strict JSON"
        ) from error
    if type(value) is not dict:
        raise OfficialTestSourceIndexContractError(f"{label} must be an object")
    return value


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.expanduser().absolute()
    path = path.expanduser().absolute()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise OfficialTestSourceIndexContractError(
            f"{label} escapes the project root"
        ) from None
    current = root
    if current.is_symlink():
        raise OfficialTestSourceIndexContractError(f"{label} root is symlinked")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise OfficialTestSourceIndexContractError(
                f"{label} has a symlink component"
            )


def _regular_file_bytes(root: Path, path: Path, label: str) -> bytes:
    _assert_no_symlink_components(root, path, label)
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise OfficialTestSourceIndexContractError(
            f"{label} is missing, unreadable, or symlinked"
        ) from error
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise OfficialTestSourceIndexContractError(
                f"{label} is not a regular file"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _file_reference(root: Path, relative_path: str) -> dict[str, Any]:
    path = root / relative_path
    payload = _regular_file_bytes(root, path, relative_path)
    return {
        "file_sha256": sha256_bytes(payload),
        "relative_path": relative_path,
        "size_bytes": len(payload),
    }


def _json_reference(root: Path, relative_path: str) -> dict[str, Any]:
    reference = _file_reference(root, relative_path)
    value = _strict_json(root / relative_path, relative_path)
    semantic = value.get("semantic_sha256")
    if type(semantic) is str and _SHA256.fullmatch(semantic):
        reference["semantic_sha256"] = semantic
    return reference


def _require_reference(
    reference: Mapping[str, Any], *, sha256: str, size_bytes: int, label: str
) -> None:
    if (
        reference.get("file_sha256") != sha256
        or reference.get("size_bytes") != size_bytes
    ):
        raise OfficialTestSourceIndexContractError(f"{label} identity differs")


def _assert_absent(root: Path, relative_path: str, label: str) -> None:
    path = root / relative_path
    _assert_no_symlink_components(root, path.parent, f"{label} parent")
    if path.exists() or path.is_symlink():
        raise OfficialTestSourceIndexContractError(f"{label} must be absent")


def _verified_blob_anchor(root: Path) -> dict[str, Any]:
    cache = root / HTTP_CACHE_RELATIVE_PATH
    snapshot = root / HTTP_SNAPSHOT_RELATIVE_PATH
    blob = root / HTTP_BLOB_RELATIVE_PATH
    _assert_no_symlink_components(root, cache, "HTTP preflight cache")
    _assert_no_symlink_components(root, snapshot.parent, "HTTP snapshot parent")
    _assert_no_symlink_components(root, blob, "HTTP blob")
    if not cache.is_dir() or snapshot.is_symlink() is not True:
        raise OfficialTestSourceIndexContractError(
            "verified HTTP cache or snapshot symlink is absent"
        )
    target = os.readlink(snapshot)
    if target != EXPECTED_SNAPSHOT_TARGET or PurePosixPath(target).is_absolute():
        raise OfficialTestSourceIndexContractError(
            "HTTP snapshot symlink target differs"
        )
    try:
        resolved = snapshot.resolve(strict=True)
        expected_blob = blob.resolve(strict=True)
        resolved.relative_to(cache.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise OfficialTestSourceIndexContractError(
            "HTTP snapshot escapes the verified cache"
        ) from error
    if resolved != expected_blob:
        raise OfficialTestSourceIndexContractError(
            "HTTP snapshot resolves to an unexpected blob"
        )
    payload = _regular_file_bytes(root, blob, "verified HTTP blob")
    if (
        len(payload) != EXPECTED_BLOB_SIZE
        or sha256_bytes(payload) != EXPECTED_BLOB_SHA256
    ):
        raise OfficialTestSourceIndexContractError(
            "verified HTTP blob identity differs"
        )
    return {
        "blob_relative_path": HTTP_BLOB_RELATIVE_PATH,
        "file_sha256": EXPECTED_BLOB_SHA256,
        "size_bytes": EXPECTED_BLOB_SIZE,
        "snapshot_relative_path": HTTP_SNAPSHOT_RELATIVE_PATH,
        "snapshot_symlink_target": EXPECTED_SNAPSHOT_TARGET,
    }


def _validate_failure_predecessor(root: Path) -> None:
    marker = _strict_json(
        root / SOURCE_V1_MARKER_RELATIVE_PATH, "source v1 marker"
    )
    failure = _strict_json(
        root / SOURCE_V1_FAILURE_EVIDENCE_RELATIVE_PATH,
        "source v1 failure evidence",
    )
    if (
        marker.get("status") != "attempt-armed"
        or marker.get("automatic_retry_after_marker") is not False
        or failure.get("status") != "source-attempt-failed"
        or failure.get("boundaries", {}).get(
            "same_version_manual_retry_allowed"
        )
        is not False
        or failure.get("boundaries", {}).get(
            "automatic_retry_after_marker"
        )
        is not False
        or failure.get("boundaries", {}).get(
            "official_test_row_values_read"
        )
        is not False
        or failure.get("marker", {}).get("file_sha256")
        != "4b9062de209210535de28ad5b3161028c01bc1bd316d9f613203795862f5ccfb"
    ):
        raise OfficialTestSourceIndexContractError(
            "source v1 terminal failure predecessor differs"
        )


def _validate_diagnostic_predecessor(root: Path) -> None:
    report = _strict_json(
        root / DIAGNOSTIC_REPORT_RELATIVE_PATH, "source diagnostic report"
    )
    evidence = _strict_json(
        root / DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
        "source diagnostic evidence",
    )
    try:
        diagnostic_contract.validate_source_diagnostic_local_report(report)
        diagnostic_contract.validate_source_diagnostic_tracked_evidence(evidence)
    except diagnostic_contract.OfficialTestSourceDiagnosticContractError as error:
        raise OfficialTestSourceIndexContractError(str(error)) from error
    terminal = evidence.get("terminal_report", {})
    if (
        evidence.get("outcome", {}).get("kind") != "warning-captured"
        or terminal.get("file_sha256")
        != "271e70a5f58bf30cafd0ded24ad083de1db9f6055989a56e1f0a80332dd117e1"
        or terminal.get("semantic_sha256") != report.get("semantic_sha256")
    ):
        raise OfficialTestSourceIndexContractError(
            "source diagnostic report/evidence linkage differs"
        )


def _validate_http_predecessor(root: Path) -> None:
    report = _strict_json(root / HTTP_REPORT_RELATIVE_PATH, "HTTP report")
    evidence = _strict_json(root / HTTP_EVIDENCE_RELATIVE_PATH, "HTTP evidence")
    try:
        http_contract.validate_http_preflight_local_report(report)
        http_contract.validate_http_preflight_tracked_evidence(evidence)
    except http_contract.OfficialTestSourceHttpPreflightContractError as error:
        raise OfficialTestSourceIndexContractError(str(error)) from error
    terminal = evidence.get("terminal_report", {})
    outcome = evidence.get("outcome", {})
    if (
        outcome.get("kind") != "http-preflight-passed"
        or outcome.get("local_file", {}).get("file_sha256")
        != EXPECTED_BLOB_SHA256
        or outcome.get("local_file", {}).get("size_bytes")
        != EXPECTED_BLOB_SIZE
        or terminal.get("file_sha256")
        != "126e40a6bd00d1b8de362b5cd09a9c648764137b831742355a4c64ac39673cb7"
        or terminal.get("semantic_sha256") != report.get("semantic_sha256")
    ):
        raise OfficialTestSourceIndexContractError(
            "HTTP preflight predecessor linkage differs"
        )


def capture_source_index_inputs(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Verify predecessor bytes without importing PyArrow or decoding rows."""

    root = project_root.expanduser().absolute()
    if any(
        name == "pyarrow" or name.startswith("pyarrow.")
        for name in sys.modules
    ):
        raise OfficialTestSourceIndexContractError(
            "PyArrow was imported before contract input capture"
        )
    for relative_path in SOURCE_V2_OUTPUT_RELATIVE_PATHS:
        _assert_absent(root, relative_path, f"source-index v2 output {relative_path}")
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _assert_absent(root, relative_path, f"future runner {relative_path}")

    evaluation = _strict_json(
        root / official_contract.CONTRACT_RELATIVE_PATH,
        "official-test evaluation contract",
    )
    try:
        official_contract.validate_official_test_contract(evaluation)
    except official_contract.ProbeOfficialTestContractError as error:
        raise OfficialTestSourceIndexContractError(str(error)) from error
    _validate_failure_predecessor(root)
    _validate_diagnostic_predecessor(root)
    _validate_http_predecessor(root)
    blob = _verified_blob_anchor(root)

    pyarrow_version = importlib_metadata.version("pyarrow")
    if pyarrow_version != "21.0.0":
        raise OfficialTestSourceIndexContractError("PyArrow version differs")

    anchors = {
        "http_preflight_evidence": _json_reference(
            root, HTTP_EVIDENCE_RELATIVE_PATH
        ),
        "http_preflight_report": _json_reference(root, HTTP_REPORT_RELATIVE_PATH),
        "official_test_evaluation_contract": _json_reference(
            root, official_contract.CONTRACT_RELATIVE_PATH
        ),
        "root_lock": _file_reference(root, "uv.lock"),
        "root_pyproject": _file_reference(root, "pyproject.toml"),
        "source_diagnostic_evidence": _json_reference(
            root, DIAGNOSTIC_EVIDENCE_RELATIVE_PATH
        ),
        "source_diagnostic_report": _json_reference(
            root, DIAGNOSTIC_REPORT_RELATIVE_PATH
        ),
        "source_v1_failure_evidence": _json_reference(
            root, SOURCE_V1_FAILURE_EVIDENCE_RELATIVE_PATH
        ),
        "source_v1_marker": _json_reference(
            root, SOURCE_V1_MARKER_RELATIVE_PATH
        ),
        "verified_http_blob": blob,
        "when2tool_parser_source": _file_reference(
            root, "src/agent_tool_reliability/datasets/when2tool.py"
        ),
    }
    _require_reference(
        anchors["http_preflight_evidence"],
        sha256="4bad47d70e78800df5e0c31fb8216cef9b67a37a9bb309a4b5644204e72ede73",
        size_bytes=4_386,
        label="HTTP preflight evidence",
    )
    _require_reference(
        anchors["source_v1_failure_evidence"],
        sha256="3aaf9068f648daa11478a742e76e13bb8ce93b72699a0623bb000e6219438f0b",
        size_bytes=4_150,
        label="source v1 failure evidence",
    )
    _require_reference(
        anchors["source_diagnostic_evidence"],
        sha256="4036bc14e3fd90a9638228fbeac9fd816a3aab6631d930ca45167fad57f588fd",
        size_bytes=6_691,
        label="source diagnostic evidence",
    )
    _require_reference(
        anchors["root_pyproject"],
        sha256="c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        size_bytes=674,
        label="root pyproject",
    )
    _require_reference(
        anchors["root_lock"],
        sha256="0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        size_bytes=59_475,
        label="root lock",
    )
    return {
        "anchors": anchors,
        "pyarrow_version": pyarrow_version,
        "predecessor_result_commit": PREDECESSOR_RESULT_COMMIT,
        "predecessor_result_tree": PREDECESSOR_RESULT_TREE,
    }


def capture_contract_implementation(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root.expanduser().absolute()
    files = {
        relative_path: _file_reference(root, relative_path)
        for relative_path in IMPLEMENTATION_RELATIVE_PATHS
    }
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def _parser_policy() -> dict[str, Any]:
    return {
        "canonicalization": "project-json-v1",
        "expected_arrow_schema": [
            {"name": name, "type": type_name}
            for name, type_name in EXPECTED_ARROW_SCHEMA
        ],
        "exact_package": {"name": "pyarrow", "version": "21.0.0"},
        "full_table_read_call_count": 1,
        "import_after_durable_marker": True,
        "json_string_columns": ["parameters", "steps", "tags", "tools"],
        "manual_or_exploratory_read_allowed": False,
        "null_allowed": False,
        "reader": "pyarrow.parquet.read_table",
        "row_conversion": "Arrow Table.to_pylist exactly once after schema/null checks",
        "strict_json_duplicate_or_nonfinite_allowed": False,
    }


def _access_policy() -> dict[str, Any]:
    return {
        "allowed_campaign_count": 1,
        "allowed_input": {
            "file_sha256": EXPECTED_BLOB_SHA256,
            "relative_path": HTTP_SNAPSHOT_RELATIVE_PATH,
            "resolved_blob_relative_path": HTTP_BLOB_RELATIVE_PATH,
            "size_bytes": EXPECTED_BLOB_SIZE,
        },
        "allowed_row_purpose": (
            "strict full-source validation and deterministic local source-index build"
        ),
        "automatic_retry_after_marker": False,
        "network_allowed": False,
        "official_metric_allowed": False,
        "qwen_model_or_tokenizer_allowed": False,
        "row_access_after_contract_and_runner_commits_only": True,
        "row_access_before_durable_marker_allowed": False,
        "source_index_only_no_materialization": True,
        "warning_policy": "first-warning-terminal-no-filter-no-continue",
    }


def _validation_policy() -> dict[str, Any]:
    return {
        "category_environments": {
            key: list(value) for key, value in CATEGORY_ENVIRONMENTS.items()
        },
        "difficulty_counts": dict(EXPECTED_DIFFICULTY_COUNTS),
        "environment_count": EXPECTED_ENVIRONMENT_COUNT,
        "environments": list(EXPECTED_ENVIRONMENTS),
        "expected_group_count": EXPECTED_GROUP_COUNT,
        "expected_row_count": EXPECTED_ROW_COUNT,
        "group_key": ["category", "environment", "difficulty"],
        "group_presence": "all 15 environments cross easy medium hard",
        "id_type": "exact-int-not-bool",
        "ids_unique": True,
        "manual_row_exclusion_or_reorder_allowed": False,
        "multi_step": False,
        "source_order_preserved": True,
    }


def _local_index_policy() -> dict[str, Any]:
    return {
        "index_envelope": {
            "index_version": 2,
            "scope": "when2tool-single-hop-official-test-index-v2",
        },
        "index_schema": {
            "row_fields_exact": [
                "category",
                "source_position",
                "source_semantic_sha256",
                "task",
            ],
            "summary_fields_exact": [
                "difficulty_counts",
                "environment_counts",
                "group_counts",
                "group_inventory_sha256",
                "source_row_order_sha256",
                "task_id_order_sha256",
            ],
            "task_fields_exact": [
                "answer",
                "difficulty",
                "env_name",
                "id",
                "instruction",
                "multi_step",
                "parameters",
                "steps",
                "tags",
                "tools",
            ],
            "top_level_fields_exact": [
                "artifact_namespace",
                "index_version",
                "rows",
                "scope",
                "semantic_sha256",
                "source",
                "summary",
            ],
        },
        "local_only_fields": [
            "source position",
            "task id",
            "category environment difficulty",
            "instruction answer tools parameters steps tags",
            "per-row semantic SHA-256",
        ],
        "summary_digests": [
            "canonical task-id order SHA-256",
            "canonical source-row order SHA-256",
            "group inventory SHA-256",
        ],
        "tracked_evidence_forbidden": sorted(_RAW_TRACKED_KEYS),
        "tracked_evidence_required": [
            "contract and execution provenance",
            "verified blob hash and size",
            "row environment difficulty and group counts",
            "digest-only task-id and source-order commitments",
            "local index and terminal report hash size semantic references",
            "no-network no-materialization no-performance boundaries",
        ],
    }


def _result_schema_policy() -> dict[str, Any]:
    return {
        "common_boundary_fields_exact": [
            "automatic_retry_after_marker",
            "fit_prediction_or_metric_performed",
            "network_performed",
            "official_test_performance_observed",
            "qwen_model_or_tokenizer_used",
            "same_version_manual_retry_allowed",
            "warnings_filtered_ignored_or_suppressed",
        ],
        "common_boundary_fixed_false": [
            "automatic_retry_after_marker",
            "fit_prediction_or_metric_performed",
            "network_performed",
            "official_test_performance_observed",
            "qwen_model_or_tokenizer_used",
            "same_version_manual_retry_allowed",
            "warnings_filtered_ignored_or_suppressed",
        ],
        "error_schema": {
            "fields_exact": [
                "category_module",
                "category_qualname",
                "message_sha256",
                "operation",
            ],
            "raw_message_persisted": False,
        },
        "evidence_top_level_fields_by_outcome": {
            "operation-failed-without-warning": [
                "artifact_namespace",
                "boundaries",
                "contract",
                "execution",
                "input",
                "outcome",
                "scope",
                "semantic_sha256",
                "status",
                "terminal_report",
            ],
            "source-index-passed": [
                "artifact_namespace",
                "boundaries",
                "contract",
                "execution",
                "index_reference",
                "input",
                "outcome",
                "scope",
                "semantic_sha256",
                "status",
                "terminal_report",
            ],
            "warning-captured": [
                "artifact_namespace",
                "boundaries",
                "contract",
                "execution",
                "input",
                "outcome",
                "scope",
                "semantic_sha256",
                "status",
                "terminal_report",
            ],
        },
        "marker_schema": {
            "attempt_number": 1,
            "status": "source_index_v2_boundary_armed",
            "top_level_fields_exact": [
                "artifact_namespace",
                "attempt_number",
                "boundaries",
                "contract",
                "execution",
                "input",
                "operation_order",
                "semantic_sha256",
                "status",
            ],
        },
        "outcome_fields_exact": {
            "operation-failed-without-warning": [
                "checks",
                "completed_operations",
                "error",
                "kind",
                "warning_count",
            ],
            "source-index-passed": [
                "checks",
                "completed_operations",
                "counts",
                "digests",
                "kind",
                "warning_count",
            ],
            "warning-captured": [
                "completed_operations",
                "kind",
                "warning",
                "warning_count",
            ],
        },
        "passed_checks_exact": [
            "blob_identity_exact",
            "difficulty_counts_exact",
            "environment_inventory_exact",
            "group_inventory_exact",
            "ids_unique_exact_int",
            "index_strictly_verified",
            "multi_step_all_false",
            "null_count_zero",
            "row_count_exact",
            "schema_exact",
            "strict_json_decode_all_rows",
        ],
        "report_top_level_fields_exact": [
            "artifact_namespace",
            "boundaries",
            "contract",
            "execution",
            "input",
            "marker",
            "outcome",
            "relative_path",
            "scope",
            "semantic_sha256",
            "status",
        ],
        "warning_schema": {
            "absolute_source_paths_allowed": False,
            "fields_exact": [
                "category_module",
                "category_qualname",
                "message",
                "message_sha256",
                "operation",
                "source_line",
                "source_path",
                "traceback_frames",
            ],
            "locals_captured": False,
            "maximum_message_characters": 1024,
            "maximum_traceback_frames": 64,
            "first_warning_only": True,
        },
    }


def _persistence_policy() -> dict[str, Any]:
    return {
        "attempt_limit": 1,
        "candidate_directory": SOURCE_V2_CANDIDATE_DIRECTORY_RELATIVE_PATH,
        "evidence": SOURCE_V2_EVIDENCE_RELATIVE_PATH,
        "evidence_publish": "temporary-file-fsync-hard-link-no-clobber-last",
        "failure_final_inventory": ["report.v2.json"],
        "final_directory": SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH,
        "final_publish": "same-parent-exclusive-directory-rename",
        "final_without_evidence": "evidence-only-recovery-with-zero-row-reread",
        "marker": {
            "file_name": "attempt.v2.json",
            "fsync_before_pyarrow_import_or_row_read": True,
            "status": "source_index_v2_boundary_armed",
        },
        "orphan_candidate": "terminal-preserve-no-auto-retry",
        "operation_order": list(FIXED_OPERATION_ORDER),
        "outcome_kinds": list(OUTCOME_KINDS),
        "result_schema": _result_schema_policy(),
        "success_final_inventory": ["index.v2.json", "report.v2.json"],
        "tracked_raw_free": True,
    }


def _future_execution_policy() -> dict[str, Any]:
    return {
        "commands": ["verify-input", "index", "verify"],
        "contract_commit_must_precede_any_parquet_import_or_row_access": True,
        "future_runner_commit_must_be_clean_descendant": True,
        "future_runner_paths_absent_in_contract_commit": list(
            PLANNED_RUNNER_RELATIVE_PATHS
        ),
        "future_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
        "index_command": "index --offline --confirm-source-access",
        "no_path_or_source_override": True,
        "synthetic_audit_before_row_access": True,
        "verify_commands_are_offline_and_row-free": True,
    }


def build_source_index_contract(
    *,
    input_anchors: Mapping[str, Any],
    implementation: Mapping[str, Any],
) -> dict[str, Any]:
    value = {
        "access_policy": _access_policy(),
        "anchors": dict(input_anchors),
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "blob_bytes_read_only_for_sha256": True,
            "contract_author_imported_pyarrow_or_numeric_packages": False,
            "contract_author_opened_parquet": False,
            "contract_author_read_official_row_values": False,
            "contract_author_used_network_or_subprocess": False,
            "local_row_count_known": False,
            "official_test_performance_observed": False,
            "performance_blind_to_official_test": True,
            "transport_and_file_identity_already_observed": True,
        },
        "claims": {
            "downloaded_blob_identity_verified": True,
            "official_test_local_row_count_verified": False,
            "official_test_performance_observed": False,
            "official_test_row_schema_verified": False,
            "official_test_row_values_accessed": False,
            "source_v1_failure_preserved": True,
        },
        "contract_version": CONTRACT_VERSION,
        "future_execution": _future_execution_policy(),
        "implementation": dict(implementation),
        "local_index_policy": _local_index_policy(),
        "parser_policy": _parser_policy(),
        "persistence": _persistence_policy(),
        "scope": CONTRACT_SCOPE,
        "source": {
            "expected_row_count": EXPECTED_ROW_COUNT,
            "file": SOURCE_FILE,
            "repo_id": SOURCE_REPO_ID,
            "repo_type": SOURCE_REPO_TYPE,
            "revision": SOURCE_REVISION,
        },
        "validation_policy": _validation_policy(),
    }
    return _with_semantic(value)


def _require_exact_types(value: Any, label: str = "contract") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestSourceIndexContractError(
                    f"{label} key is not a string"
                )
            _require_exact_types(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_exact_types(item, f"{label}[{index}]")
    elif value is not None and type(value) not in {str, int, float, bool}:
        raise OfficialTestSourceIndexContractError(
            f"{label} contains unsupported type {type(value).__name__}"
        )
    if type(value) is float and not math.isfinite(value):
        raise OfficialTestSourceIndexContractError(f"{label} is non-finite")


def validate_source_index_contract(
    value: Any,
    *,
    expected_inputs: Mapping[str, Any] | None = None,
    expected_implementation: Mapping[str, Any] | None = None,
    project_root: Path = PROJECT_ROOT,
) -> None:
    if type(value) is not dict:
        raise OfficialTestSourceIndexContractError("contract must be an object")
    _require_exact_types(value)
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise OfficialTestSourceIndexContractError("contract semantic hash differs")
    inputs = (
        dict(expected_inputs)
        if expected_inputs is not None
        else capture_source_index_inputs(project_root)
    )
    implementation = (
        dict(expected_implementation)
        if expected_implementation is not None
        else capture_contract_implementation(project_root)
    )
    expected = build_source_index_contract(
        input_anchors=inputs, implementation=implementation
    )
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestSourceIndexContractError(
            "source-index contract differs from the fixed preregistration"
        )


def assert_source_index_contract_matches(
    path: Path,
    expected: Mapping[str, Any] | None = None,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root.expanduser().absolute()
    fixed = root / CONTRACT_RELATIVE_PATH
    if path.expanduser().absolute() != fixed:
        raise OfficialTestSourceIndexContractError(
            "contract verifier accepts only the fixed path"
        )
    value = _strict_json(path, "source-index contract")
    validate_source_index_contract(value, project_root=root)
    if expected is not None and canonical_json_bytes(value) != canonical_json_bytes(
        expected
    ):
        raise OfficialTestSourceIndexContractError("tracked contract differs")
    if path.read_bytes() != pretty_json_bytes(value):
        raise OfficialTestSourceIndexContractError(
            "tracked contract formatting differs"
        )
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_contract_no_clobber(
    path: Path,
    value: Mapping[str, Any],
    *,
    project_root: Path,
    before_publish: Callable[[], None] | None = None,
) -> str:
    root = project_root.expanduser().absolute()
    fixed = root / CONTRACT_RELATIVE_PATH
    if path.expanduser().absolute() != fixed:
        raise OfficialTestSourceIndexContractError(
            "contract writer accepts only the fixed path"
        )
    validate_source_index_contract(value, project_root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(root, path.parent, "contract parent")
    orphans = sorted(path.parent.glob(f".{path.name}.*.candidate"))
    if orphans:
        raise OfficialTestSourceIndexContractError(
            "source-index contract candidate orphan exists"
        )
    payload = pretty_json_bytes(value)
    if path.exists() or path.is_symlink():
        existing = assert_source_index_contract_matches(path, value, project_root=root)
        if pretty_json_bytes(existing) != payload:
            raise OfficialTestSourceIndexContractError(
                "existing source-index contract differs"
            )
        return "skip"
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
    candidate_value = _strict_json(candidate, "contract candidate")
    validate_source_index_contract(candidate_value, project_root=root)
    if candidate.read_bytes() != payload:
        raise OfficialTestSourceIndexContractError("contract candidate differs")
    if before_publish is not None:
        before_publish()
    if candidate.read_bytes() != payload:
        raise OfficialTestSourceIndexContractError(
            "contract candidate changed before publish"
        )
    try:
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError:
        raise OfficialTestSourceIndexContractError(
            "competing source-index contract appeared"
        ) from None
    _fsync_directory(path.parent)
    candidate.unlink()
    _fsync_directory(path.parent)
    assert_source_index_contract_matches(path, value, project_root=root)
    return "written"


def write_source_index_contract_atomic(
    value: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> str:
    root = project_root.expanduser().absolute()
    return _write_contract_no_clobber(
        root / CONTRACT_RELATIVE_PATH,
        value,
        project_root=root,
    )


def forbidden_author_imports_loaded() -> tuple[str, ...]:
    modules = sys.modules
    return tuple(
        sorted(
            root
            for root in _FORBIDDEN_AUTHOR_IMPORTS
            if root in modules
            or any(name.startswith(f"{root}.") for name in modules)
        )
    )
