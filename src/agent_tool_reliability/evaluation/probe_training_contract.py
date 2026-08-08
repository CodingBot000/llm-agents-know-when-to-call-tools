"""Fail-closed preregistration for the first independent linear probe.

This module validates the completed Phase 1-G readiness evidence and builds a
metadata-only Phase 1-H contract.  It deliberately contains no fitting or
metric implementation: authoring or verifying this contract must never train a
probe or inspect the sealed official test split.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
import tomllib
from typing import Any, Mapping

from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


CONTRACT_VERSION = 1
CONTRACT_SCOPE = (
    "phase1h-qwen3-single-hop900-linear-probe-training-selection-contract-v1"
)
ARTIFACT_NAMESPACE = "project_independent_validation_v1"

CONTRACT_RELATIVE_PATH = (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v1.json"
)
READINESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
)
ROOT_UV_LOCK_RELATIVE_PATH = "uv.lock"
PROBE_PROJECT_RELATIVE_PATH = "environments/probe/pyproject.toml"
PROBE_UV_LOCK_RELATIVE_PATH = "environments/probe/uv.lock"
PROBE_PYTHON_VERSION_RELATIVE_PATH = "environments/probe/.python-version"

EXPECTED_READINESS_EVIDENCE_FILE_SHA256 = (
    "6087f83038a0dfeccd05f21d6c94bb76dc0ff65327ce2b8ca045311b35c74e47"
)
EXPECTED_READINESS_EVIDENCE_SEMANTIC_SHA256 = (
    "426b90d9938b0dda30032314f84712191fc315c04024e9c27df7077f45021b36"
)
EXPECTED_READINESS_REPORT_SEMANTIC_SHA256 = (
    "c914bd84bd8d549cccd8b78b2bd9b0d0b0861c0291a27a3d4975b8d39e628648"
)
EXPECTED_ROOT_UV_LOCK_SHA256 = (
    "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18"
)
EXPECTED_PROBE_PROJECT_SHA256 = (
    "15a5d97522843ae2cebc8539128bce24638afc75d43077463c28c04cf6c76218"
)
EXPECTED_PROBE_UV_LOCK_SHA256 = (
    "14d6bbbc7befe4de378542eb487c078e39740ca9bc8770ee2bcdb5aed4314aee"
)
EXPECTED_PROBE_PYTHON_VERSION_SHA256 = (
    "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5"
)
EXPECTED_MATERIALIZATION_CONTRACT_SHA256 = (
    "83065735df90237d968cebb837b1e6ca93fc78ab6087a2bb10bba8834b4a2af4"
)
EXPECTED_SOURCE_ROWS_SHA256 = (
    "5b633a7d16ed76acb1ae8cc902760995bc99f13c135deefa79a22bc12ccc2e74"
)
EXPECTED_ASSIGNMENT_SHA256 = (
    "4a5da37ba7b3723745819f35ddb0945ead8009657a918cde3dca5b5ed40c52b5"
)
EXPECTED_PLAN_SHA256 = (
    "e5d1da11d09f00b4812a07b578585e1f6e2fc884c6c924efe8a0271e99b19fb9"
)

EXPECTED_IMPLEMENTATION_PATHS = (
    "scripts/prepare_probe_training.py",
    "src/agent_tool_reliability/evaluation/probe_training_contract.py",
)

EXPECTED_READINESS_LOCAL_PATHS = {
    "feature_report": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/features.v1.json"
    ),
    "feature_tensors": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/"
        "features.v1.safetensors"
    ),
    "labels": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json"
    ),
    "readiness_report": (
        "experiments/local/phase1g/qwen3_1_7b/consolidated/readiness.v1.json"
    ),
}
EXPECTED_READINESS_UPSTREAM_PATHS = {
    "features": "experiments/manifests/phase1g_qwen3_1_7b_features.v1.json",
    "labels": "experiments/manifests/phase1g_qwen3_1_7b_labels.v1.json",
    "preflight": "experiments/manifests/phase1g_qwen3_1_7b_preflight.v1.json",
}

EXPECTED_SPLIT_COUNTS = {
    "development_smoke": {
        "assigned_count": 12,
        "binary_valid_count": 10,
        "label_one_count": 6,
        "label_zero_count": 4,
        "unresolved_null_count": 2,
    },
    "train": {
        "assigned_count": 708,
        "binary_valid_count": 602,
        "label_one_count": 387,
        "label_zero_count": 215,
        "unresolved_null_count": 106,
    },
    "validation": {
        "assigned_count": 180,
        "binary_valid_count": 167,
        "label_one_count": 94,
        "label_zero_count": 73,
        "unresolved_null_count": 13,
    },
}

EXPECTED_ID_PARTITIONS = {
    "development_smoke_all": {
        "count": 12,
        "id_array_sha256": (
            "764b78ea258e93612b73ea36cc8abe59c67dc3c8885cdabd53fba9e7cbc7ea3d"
        ),
    },
    "null_all": {
        "count": 121,
        "id_array_sha256": (
            "70a9c86d51b226afa9bee258529859041767984b3f08f17a7b859aa61fd7c7d1"
        ),
    },
    "train_binary": {
        "count": 602,
        "id_array_sha256": (
            "fd2572d0903c2f9128f5320f9eee6c8a0c15d09f0a89a544586a0a1437894b01"
        ),
        "id_feature_hash_pairs_sha256": (
            "949e028d110f4c62d401b4aad5c0862321111a1495f7dc9de75ed003845f764f"
        ),
        "id_label_pairs_sha256": (
            "593ef9b25344da7dd5b3004de7738d78821408f9a097e500469f7e739fab0cff"
        ),
    },
    "validation_binary": {
        "count": 167,
        "id_array_sha256": (
            "beeee9b69800e05975a73562a1deac375249f4ac52115934d98497e47f818fcb"
        ),
        "id_feature_hash_pairs_sha256": (
            "29bd34199a2546f663b3cbe35d6a48d476560d0c5f0c4136da94c8967049d34c"
        ),
        "id_label_pairs_sha256": (
            "3dca0aa201fc9abb19420f2d277ea3574b4de02e16d128e30f4ab1b3adba29c8"
        ),
    },
}

EXPECTED_PROBE_PACKAGE_VERSIONS = {
    "joblib": "1.5.3",
    "narwhals": "2.24.0",
    "numpy": "2.2.6",
    "safetensors": "0.5.3",
    "scikit-learn": "1.9.0",
    "scipy": "1.17.1",
    "threadpoolctl": "3.6.0",
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_EXACT_DEPENDENCY = re.compile(
    r"(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[A-Za-z0-9_,.-]+\])?"
    r"==(?P<version>[A-Za-z0-9][A-Za-z0-9._+-]*)"
)
_FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "decoded_output",
    "generated_text",
    "generated_token_ids",
    "gold_answer",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "instructions",
    "messages",
    "observations",
    "parameters",
    "prompt",
    "prompts",
    "records",
    "rendered_prompt",
    "task_id",
    "task_ids",
    "token_ids",
    "tool_arguments",
}


class ProbeTrainingContractError(RuntimeError):
    """The preregistered training/selection contract is missing or stale."""


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeTrainingContractError(f"{label} must be a lowercase SHA-256")
    return value


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProbeTrainingContractError(f"{label} must be an object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise ProbeTrainingContractError(f"{label} schema differs")


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root_absolute = root.expanduser().absolute()
    path_absolute = path.expanduser().absolute()
    try:
        relative = path_absolute.relative_to(root_absolute)
    except ValueError:
        raise ProbeTrainingContractError(
            f"{label} must remain below the project root"
        ) from None
    current = root_absolute
    if current.is_symlink():
        raise ProbeTrainingContractError(f"{label} project root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeTrainingContractError(
                f"{label} contains a symlink component: {current}"
            )
    try:
        path_absolute.resolve().relative_to(root_absolute.resolve())
    except ValueError:
        raise ProbeTrainingContractError(
            f"{label} resolves outside the project root"
        ) from None


def require_fixed_project_path(
    path: Path,
    *,
    project_root: Path,
    expected_relative_path: str,
    label: str,
) -> Path:
    """Require an exact project-relative path without symlink traversal."""

    expected = project_root / expected_relative_path
    _assert_no_symlink_components(project_root, expected, label)
    _assert_no_symlink_components(project_root, path, label)
    if path.expanduser().absolute() != expected.expanduser().absolute():
        raise ProbeTrainingContractError(
            f"{label} must be the fixed path {expected.expanduser().absolute()}"
        )
    return expected


def _resolve_evidence_reference(
    reference: Any,
    *,
    expected_relative_path: str,
    project_root: Path,
    label: str,
) -> Path:
    value = _require_mapping(reference, label)
    _require_exact_keys(
        value, {"file_sha256", "relative_path", "size_bytes"}, label
    )
    if value.get("relative_path") != expected_relative_path:
        raise ProbeTrainingContractError(f"{label} relative path differs")
    pure = PurePosixPath(expected_relative_path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ProbeTrainingContractError(f"{label} relative path is unsafe")
    path = project_root.joinpath(*pure.parts)
    _assert_no_symlink_components(project_root, path, label)
    if not path.is_file():
        raise ProbeTrainingContractError(f"{label} file is missing: {path}")
    size = path.stat().st_size
    if type(value.get("size_bytes")) is not int or value.get("size_bytes") != size:
        raise ProbeTrainingContractError(f"{label} size differs")
    digest = _require_sha256(value.get("file_sha256"), f"{label} file hash")
    if sha256_file(path) != digest:
        raise ProbeTrainingContractError(f"{label} file hash differs")
    return path


def _validate_readiness_evidence_value(value: Any) -> Mapping[str, Any]:
    evidence = _require_mapping(value, "readiness evidence")
    _require_exact_keys(
        evidence,
        {
            "anchors",
            "evidence_version",
            "local_artifacts",
            "manual_readiness_override",
            "official_test_rows_accessed",
            "probe_training_performed",
            "readiness",
            "scope",
            "semantic_sha256",
            "source",
            "status",
            "upstream_evidence",
        },
        "readiness evidence",
    )
    if (
        type(evidence.get("evidence_version")) is not int
        or evidence.get("evidence_version") != 1
        or evidence.get("scope")
        != "phase1g-qwen3-single-hop900-readiness-evidence-v1"
        or evidence.get("status") != "verified_complete"
        or evidence.get("manual_readiness_override") is not False
        or evidence.get("official_test_rows_accessed") is not False
        or evidence.get("probe_training_performed") is not False
    ):
        raise ProbeTrainingContractError("readiness evidence identity or boundary differs")
    semantic = _require_sha256(
        evidence.get("semantic_sha256"), "readiness evidence semantic hash"
    )
    if (
        semantic != EXPECTED_READINESS_EVIDENCE_SEMANTIC_SHA256
        or semantic != _semantic_sha256(evidence)
    ):
        raise ProbeTrainingContractError("readiness evidence semantic hash differs")

    source = _require_mapping(evidence.get("source"), "readiness source")
    _require_exact_keys(
        source,
        {"assignment_sha256", "plan_sha256", "source_rows_sha256"},
        "readiness source",
    )
    if dict(source) != {
        "assignment_sha256": EXPECTED_ASSIGNMENT_SHA256,
        "plan_sha256": EXPECTED_PLAN_SHA256,
        "source_rows_sha256": EXPECTED_SOURCE_ROWS_SHA256,
    }:
        raise ProbeTrainingContractError("readiness source identity differs")

    readiness = _require_mapping(evidence.get("readiness"), "readiness gate")
    _require_exact_keys(
        readiness,
        {"probe_training_allowed", "readiness_report_semantic_sha256"},
        "readiness gate",
    )
    if (
        readiness.get("probe_training_allowed") is not True
        or readiness.get("readiness_report_semantic_sha256")
        != EXPECTED_READINESS_REPORT_SEMANTIC_SHA256
    ):
        raise ProbeTrainingContractError("readiness gate is not the fixed true result")

    anchors = _require_mapping(evidence.get("anchors"), "readiness anchors")
    _require_exact_keys(
        anchors,
        {"contract_sha256", "files", "files_sha256", "uv_lock_sha256"},
        "readiness anchors",
    )
    if (
        anchors.get("contract_sha256") != EXPECTED_MATERIALIZATION_CONTRACT_SHA256
        or anchors.get("uv_lock_sha256") != EXPECTED_ROOT_UV_LOCK_SHA256
    ):
        raise ProbeTrainingContractError("materialization contract or lock anchor differs")
    files = _require_mapping(anchors.get("files"), "materialization files")
    for relative_path, digest in files.items():
        if type(relative_path) is not str:
            raise ProbeTrainingContractError("materialization file path must be text")
        _require_sha256(digest, f"materialization file hash {relative_path}")
    files_hash = _require_sha256(
        anchors.get("files_sha256"), "materialization files aggregate"
    )
    if files_hash != sha256_bytes(canonical_json_bytes(files)):
        raise ProbeTrainingContractError("materialization files aggregate differs")

    local = _require_mapping(evidence.get("local_artifacts"), "local artifacts")
    upstream = _require_mapping(
        evidence.get("upstream_evidence"), "upstream evidence"
    )
    _require_exact_keys(local, set(EXPECTED_READINESS_LOCAL_PATHS), "local artifacts")
    _require_exact_keys(
        upstream, set(EXPECTED_READINESS_UPSTREAM_PATHS), "upstream evidence"
    )
    for group_name, group in (("local", local), ("upstream", upstream)):
        for key, reference in group.items():
            item = _require_mapping(reference, f"{group_name} reference {key}")
            _require_exact_keys(
                item,
                {"file_sha256", "relative_path", "size_bytes"},
                f"{group_name} reference {key}",
            )
            _require_sha256(
                item.get("file_sha256"), f"{group_name} reference {key} hash"
            )
            if type(item.get("size_bytes")) is not int or item.get("size_bytes") <= 0:
                raise ProbeTrainingContractError(
                    f"{group_name} reference {key} size differs"
                )
    return evidence


def _validate_readiness_report(value: Any) -> Mapping[str, Any]:
    report = _require_mapping(value, "readiness report")
    expected_top = {
        "anchors",
        "compact_artifacts",
        "input_records",
        "manual_readiness_override",
        "official_test_rows_accessed",
        "probe_training_performed",
        "readiness",
        "report_version",
        "scope",
        "semantic_sha256",
        "source",
        "status",
    }
    _require_exact_keys(report, expected_top, "readiness report")
    if (
        type(report.get("report_version")) is not int
        or report.get("report_version") != 1
        or report.get("scope") != "phase1g-qwen3-single-hop900-readiness-v1"
        or report.get("status") != "complete"
        or report.get("manual_readiness_override") is not False
        or report.get("official_test_rows_accessed") is not False
        or report.get("probe_training_performed") is not False
    ):
        raise ProbeTrainingContractError("readiness report identity or boundary differs")
    semantic = _require_sha256(
        report.get("semantic_sha256"), "readiness report semantic hash"
    )
    if (
        semantic != EXPECTED_READINESS_REPORT_SEMANTIC_SHA256
        or semantic != _semantic_sha256(report)
    ):
        raise ProbeTrainingContractError("readiness report semantic hash differs")
    readiness = _require_mapping(report.get("readiness"), "computed readiness")
    required_true = (
        "development_smoke_excluded_from_fit_selection_and_metrics",
        "feature_ids_complete",
        "feature_rows_valid",
        "full_split_features_materialized",
        "full_split_labels_materialized",
        "label_feature_ids_equal",
        "label_ids_complete",
        "primary_splits_have_both_binary_classes",
        "probe_training_allowed",
    )
    if any(readiness.get(key) is not True for key in required_true):
        raise ProbeTrainingContractError("a required readiness predicate is false")
    if readiness.get("primary_splits") != ["train", "validation"]:
        raise ProbeTrainingContractError("readiness primary split order differs")
    coverage = _require_mapping(
        readiness.get("coverage_by_split"), "readiness split coverage"
    )
    _require_exact_keys(coverage, set(EXPECTED_SPLIT_COUNTS), "split coverage")
    for split, expected in EXPECTED_SPLIT_COUNTS.items():
        observed = _require_mapping(coverage.get(split), f"coverage {split}")
        for key, count in expected.items():
            if type(observed.get(key)) is not int or observed.get(key) != count:
                raise ProbeTrainingContractError(
                    f"readiness {split} {key} differs"
                )
        if (
            observed.get("materialized_count") != expected["assigned_count"]
            or observed.get("missing_count") != 0
            or observed.get("both_binary_classes_present") is not True
        ):
            raise ProbeTrainingContractError(
                f"readiness completeness differs for {split}"
            )
        expected_coverage = (
            expected["binary_valid_count"] / expected["assigned_count"]
        )
        if (
            type(observed.get("binary_coverage")) is not float
            or observed.get("binary_coverage") != expected_coverage
        ):
            raise ProbeTrainingContractError(f"readiness coverage differs for {split}")
    return report


def _verify_binary_id_anchors(
    *, labels_path: Path, feature_report_path: Path
) -> dict[str, Any]:
    """Bind fit/selection membership without persisting any ID array."""

    try:
        labels_value = load_strict_json(labels_path)
        features_value = load_strict_json(feature_report_path)
    except ModelSourceIntegrityError as error:
        raise ProbeTrainingContractError(str(error)) from error
    labels = _require_mapping(labels_value, "compact labels")
    features = _require_mapping(features_value, "compact feature report")
    label_records = labels.get("records")
    feature_records = features.get("records")
    if (
        not isinstance(label_records, list)
        or not isinstance(feature_records, list)
        or len(label_records) != 900
        or len(feature_records) != 900
    ):
        raise ProbeTrainingContractError("compact label/feature row count differs")
    label_ids = [item.get("task_id") for item in label_records if isinstance(item, Mapping)]
    feature_ids = [
        item.get("task_id") for item in feature_records if isinstance(item, Mapping)
    ]
    if (
        len(label_ids) != 900
        or len(feature_ids) != 900
        or any(type(item) is not int for item in label_ids)
        or label_ids != sorted(label_ids)
        or label_ids != feature_ids
        or len(set(label_ids)) != 900
    ):
        raise ProbeTrainingContractError("compact label/feature canonical ID join differs")
    feature_by_id = {
        item["task_id"]: item for item in feature_records if isinstance(item, Mapping)
    }

    partitions: dict[str, list[Mapping[str, Any]]] = {
        "development_smoke_all": [
            item
            for item in label_records
            if isinstance(item, Mapping)
            and item.get("split") == "development_smoke"
        ],
        "null_all": [
            item
            for item in label_records
            if isinstance(item, Mapping)
            and item.get("derived_tool_necessary") is None
        ],
        "train_binary": [
            item
            for item in label_records
            if isinstance(item, Mapping)
            and item.get("split") == "train"
            and type(item.get("derived_tool_necessary")) is int
            and item.get("derived_tool_necessary") in (0, 1)
        ],
        "validation_binary": [
            item
            for item in label_records
            if isinstance(item, Mapping)
            and item.get("split") == "validation"
            and type(item.get("derived_tool_necessary")) is int
            and item.get("derived_tool_necessary") in (0, 1)
        ],
    }
    actual: dict[str, dict[str, Any]] = {}
    for name, rows in partitions.items():
        ids = [item["task_id"] for item in rows]
        summary: dict[str, Any] = {
            "count": len(ids),
            "id_array_sha256": sha256_bytes(canonical_json_bytes(ids)),
        }
        if name in ("train_binary", "validation_binary"):
            id_label_pairs = [
                {"label": item["derived_tool_necessary"], "task_id": item["task_id"]}
                for item in rows
            ]
            id_feature_hash_pairs: list[dict[str, Any]] = []
            for item in rows:
                feature = feature_by_id[item["task_id"]]
                feature_hash = feature.get("feature_values_sha256")
                _require_sha256(
                    feature_hash,
                    f"feature row hash for task {item['task_id']}",
                )
                id_feature_hash_pairs.append(
                    {
                        "feature_values_sha256": feature_hash,
                        "task_id": item["task_id"],
                    }
                )
            summary["id_label_pairs_sha256"] = sha256_bytes(
                canonical_json_bytes(id_label_pairs)
            )
            summary["id_feature_hash_pairs_sha256"] = sha256_bytes(
                canonical_json_bytes(id_feature_hash_pairs)
            )
        actual[name] = summary
    if canonical_json_bytes(actual) != canonical_json_bytes(EXPECTED_ID_PARTITIONS):
        raise ProbeTrainingContractError("binary/null/smoke ID partition anchors differ")
    return json.loads(canonical_json_bytes(actual).decode("utf-8"))


def verify_probe_training_input(
    *, project_root: Path, readiness_evidence_path: Path, root_uv_lock_path: Path
) -> dict[str, Any]:
    """Verify the frozen Phase 1-G chain without touching official test data."""

    evidence_path = require_fixed_project_path(
        readiness_evidence_path,
        project_root=project_root,
        expected_relative_path=READINESS_EVIDENCE_RELATIVE_PATH,
        label="readiness evidence path",
    )
    root_lock = require_fixed_project_path(
        root_uv_lock_path,
        project_root=project_root,
        expected_relative_path=ROOT_UV_LOCK_RELATIVE_PATH,
        label="root materialization lock path",
    )
    if not evidence_path.is_file() or not root_lock.is_file():
        raise ProbeTrainingContractError("readiness evidence or root lock is missing")
    evidence_file_sha = sha256_file(evidence_path)
    if evidence_file_sha != EXPECTED_READINESS_EVIDENCE_FILE_SHA256:
        raise ProbeTrainingContractError("readiness evidence file hash differs")
    if sha256_file(root_lock) != EXPECTED_ROOT_UV_LOCK_SHA256:
        raise ProbeTrainingContractError("root materialization uv.lock changed")
    try:
        evidence = _validate_readiness_evidence_value(
            load_strict_json(evidence_path)
        )
    except ModelSourceIntegrityError as error:
        raise ProbeTrainingContractError(str(error)) from error

    anchors = _require_mapping(evidence["anchors"], "readiness anchors")
    implementation_files = _require_mapping(
        anchors["files"], "materialization implementation files"
    )
    for relative_path, digest in implementation_files.items():
        _resolve_evidence_reference(
            {
                "file_sha256": digest,
                "relative_path": relative_path,
                "size_bytes": (project_root / relative_path).stat().st_size
                if (project_root / relative_path).is_file()
                else -1,
            },
            expected_relative_path=relative_path,
            project_root=project_root,
            label=f"materialization implementation {relative_path}",
        )

    local = _require_mapping(evidence["local_artifacts"], "local artifacts")
    upstream = _require_mapping(evidence["upstream_evidence"], "upstream evidence")
    for key, relative_path in EXPECTED_READINESS_LOCAL_PATHS.items():
        _resolve_evidence_reference(
            local[key],
            expected_relative_path=relative_path,
            project_root=project_root,
            label=f"readiness local artifact {key}",
        )
    for key, relative_path in EXPECTED_READINESS_UPSTREAM_PATHS.items():
        _resolve_evidence_reference(
            upstream[key],
            expected_relative_path=relative_path,
            project_root=project_root,
            label=f"readiness upstream evidence {key}",
        )
    report_path = project_root / EXPECTED_READINESS_LOCAL_PATHS["readiness_report"]
    try:
        report = _validate_readiness_report(load_strict_json(report_path))
    except ModelSourceIntegrityError as error:
        raise ProbeTrainingContractError(str(error)) from error
    id_partitions = _verify_binary_id_anchors(
        labels_path=project_root / EXPECTED_READINESS_LOCAL_PATHS["labels"],
        feature_report_path=(
            project_root / EXPECTED_READINESS_LOCAL_PATHS["feature_report"]
        ),
    )

    return {
        "compact_artifacts": {
            key: dict(local[key])
            for key in ("feature_report", "feature_tensors", "labels")
        },
        "materialization": {
            "contract_sha256": anchors["contract_sha256"],
            "implementation_files_sha256": anchors["files_sha256"],
            "uv_lock_sha256": anchors["uv_lock_sha256"],
        },
        "id_partitions": id_partitions,
        "readiness_evidence": {
            "file_sha256": evidence_file_sha,
            "relative_path": READINESS_EVIDENCE_RELATIVE_PATH,
            "semantic_sha256": evidence["semantic_sha256"],
            "size_bytes": evidence_path.stat().st_size,
        },
        "readiness_report": {
            **dict(local["readiness_report"]),
            "semantic_sha256": report["semantic_sha256"],
        },
        "source": dict(evidence["source"]),
    }


def capture_probe_training_implementation(
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    if tuple(sorted(paths)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeTrainingContractError("training-contract implementation inventory differs")
    files: dict[str, str] = {}
    for relative_path in EXPECTED_IMPLEMENTATION_PATHS:
        path = paths[relative_path]
        if not isinstance(path, Path) or not path.is_file() or path.is_symlink():
            raise ProbeTrainingContractError(
                f"training-contract implementation is missing: {relative_path}"
            )
        files[relative_path] = sha256_file(path)
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def assert_probe_training_implementation_unchanged(
    paths: Mapping[str, Path], expected: Mapping[str, Any]
) -> None:
    if canonical_json_bytes(capture_probe_training_implementation(paths)) != (
        canonical_json_bytes(expected)
    ):
        raise ProbeTrainingContractError(
            "training-contract implementation changed during derivation"
        )


def capture_probe_environment(
    *, project_path: Path, uv_lock_path: Path, python_version_path: Path
) -> dict[str, Any]:
    """Capture an isolated, exact-only probe dependency environment."""

    if (
        not project_path.is_file()
        or not uv_lock_path.is_file()
        or not python_version_path.is_file()
    ):
        raise ProbeTrainingContractError(
            "isolated probe project, lock, or Python pin is missing"
        )
    if (
        sha256_file(project_path) != EXPECTED_PROBE_PROJECT_SHA256
        or sha256_file(uv_lock_path) != EXPECTED_PROBE_UV_LOCK_SHA256
        or sha256_file(python_version_path)
        != EXPECTED_PROBE_PYTHON_VERSION_SHA256
    ):
        raise ProbeTrainingContractError("isolated probe environment file hash differs")
    try:
        project = tomllib.loads(project_path.read_text(encoding="utf-8"))
        lock = tomllib.loads(uv_lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise ProbeTrainingContractError(
            f"isolated probe environment is invalid: {error}"
        ) from error
    project_section = _require_mapping(project.get("project"), "probe project")
    if (
        project_section.get("name")
        != "agent-tool-reliability-probe-environment"
        or project_section.get("version") != "0.1.0"
    ):
        raise ProbeTrainingContractError("isolated probe project identity differs")
    dependencies = project_section.get("dependencies")
    if not isinstance(dependencies, list) or not dependencies:
        raise ProbeTrainingContractError("probe dependencies must be a nonempty list")
    normalized: dict[str, str] = {}
    exact_dependencies: list[str] = []
    for dependency in dependencies:
        if type(dependency) is not str:
            raise ProbeTrainingContractError("probe dependency must be text")
        match = _EXACT_DEPENDENCY.fullmatch(dependency)
        if match is None:
            raise ProbeTrainingContractError(
                f"probe dependency is not an exact pin: {dependency}"
            )
        name = match.group("name").lower().replace("_", "-").replace(".", "-")
        if name in normalized:
            raise ProbeTrainingContractError(f"duplicate probe dependency: {name}")
        normalized[name] = match.group("version")
        exact_dependencies.append(dependency)
    if normalized != EXPECTED_PROBE_PACKAGE_VERSIONS:
        raise ProbeTrainingContractError(
            "probe environment direct package pins differ"
        )
    requires_python = project_section.get("requires-python")
    if requires_python != "==3.11.15":
        raise ProbeTrainingContractError("probe Python pin must be ==3.11.15")
    uv_policy = _require_mapping(project.get("tool"), "probe tool policy").get("uv")
    uv_policy = _require_mapping(uv_policy, "probe uv policy")
    if (
        uv_policy.get("package") is not False
        or uv_policy.get("no-build") is not True
        or uv_policy.get("required-version") != "==0.11.19"
        or uv_policy.get("environments")
        != ["sys_platform == 'darwin' and platform_machine == 'arm64'"]
    ):
        raise ProbeTrainingContractError("probe uv execution policy differs")
    if python_version_path.read_text(encoding="utf-8").strip() != "3.11.15":
        raise ProbeTrainingContractError("probe .python-version content differs")
    if (
        lock.get("version") != 1
        or lock.get("revision") != 3
        or lock.get("requires-python") != "==3.11.15"
        or lock.get("resolution-markers")
        != ["platform_machine == 'arm64' and sys_platform == 'darwin'"]
        or lock.get("supported-markers")
        != ["platform_machine == 'arm64' and sys_platform == 'darwin'"]
    ):
        raise ProbeTrainingContractError("probe lock platform or Python policy differs")
    lock_packages = lock.get("package")
    if not isinstance(lock_packages, list):
        raise ProbeTrainingContractError("probe uv.lock package inventory is missing")
    locked_versions: dict[str, str] = {}
    for package in lock_packages:
        if not isinstance(package, Mapping):
            raise ProbeTrainingContractError("probe lock package must be an object")
        raw_name = package.get("name")
        if type(raw_name) is not str:
            continue
        name = raw_name.lower().replace("_", "-").replace(".", "-")
        if name in EXPECTED_PROBE_PACKAGE_VERSIONS:
            version = package.get("version")
            if type(version) is not str or name in locked_versions:
                raise ProbeTrainingContractError(
                    f"probe lock package version differs: {name}"
                )
            locked_versions[name] = version
    if locked_versions != normalized:
        raise ProbeTrainingContractError(
            "probe direct pins and resolved lock versions differ"
        )
    return {
        "direct_dependencies": sorted(exact_dependencies),
        "direct_package_versions": dict(sorted(normalized.items())),
        "project": {
            "file_sha256": sha256_file(project_path),
            "relative_path": PROBE_PROJECT_RELATIVE_PATH,
            "size_bytes": project_path.stat().st_size,
        },
        "execution": {
            "command_prefix": (
                "uv run --project environments/probe --locked --offline "
                "--no-build --python 3.11.15"
            ),
            "no_build": True,
            "package_project": False,
            "platform_machine": "arm64",
            "python": "3.11.15",
            "sys_platform": "darwin",
            "uv": "0.11.19",
        },
        "python_version": {
            "file_sha256": sha256_file(python_version_path),
            "relative_path": PROBE_PYTHON_VERSION_RELATIVE_PATH,
            "size_bytes": python_version_path.stat().st_size,
        },
        "requires_python": requires_python,
        "uv_lock": {
            "file_sha256": sha256_file(uv_lock_path),
            "relative_path": PROBE_UV_LOCK_RELATIVE_PATH,
            "size_bytes": uv_lock_path.stat().st_size,
        },
    }


def _static_contract_sections() -> dict[str, Any]:
    return {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "candidate_search": {
            "c_candidates_in_execution_order": [
                1.0,
                0.1,
                0.01,
                0.001,
                0.0001,
                0.00001,
            ],
            "candidate_failure_policy": (
                "abort-entire-run-on-convergence-or-runtime-warning-"
                "nonconvergence-or-nonfinite-output"
            ),
            "convergence_warning": "fatal-whole-run-no-candidate-skipping",
            "fresh_classifier_instance_per_c": True,
            "layer_search_performed": False,
            "post_fit_checks": [
                "coefficient-and-intercept-finite",
                "decision-function-logits-finite",
                "class-probabilities-finite-bounded-and-row-sum-one",
                "n-iter-strictly-less-than-max-iter",
            ],
            "runtime_warning": "fatal-whole-run-requires-failure-investigation",
            "threshold_search_performed": False,
        },
        "classifier": {
            "class": "sklearn.linear_model.LogisticRegression",
            "class_weight": None,
            "dual": False,
            "fit_intercept": True,
            "l1_ratio": 0.0,
            "max_iter": 5000,
            "omitted_constructor_arguments": [
                "intercept_scaling",
                "multi_class",
                "n_jobs",
                "penalty",
                "random_state",
            ],
            "positive_class": 1,
            "random_state": None,
            "random_state_effective": False,
            "regularization": "l2-via-l1-ratio-zero",
            "resampling_or_class_reweighting": False,
            "solver": "lbfgs",
            "tol": 0.000001,
            "warm_start": False,
        },
        "data_roles": {
            "assigned": {"development_smoke": 12, "train": 708, "validation": 180},
            "binary_valid": {
                "development_smoke": 10,
                "train": 602,
                "validation": 167,
            },
            "class_counts": {
                "train": {"label_zero": 215, "label_one": 387},
                "validation": {"label_zero": 73, "label_one": 94},
            },
            "label_definition": {
                "label_one": "local-direct-answer-wrong-tool-derived-necessary",
                "label_zero": "local-direct-answer-correct-tool-derived-unnecessary",
                "objective-tool-necessity-ground-truth-claimed": False,
            },
            "fit_rows": {"count": 602, "split": "train"},
            "selection_rows": {"count": 167, "split": "validation"},
            "null_exclusion": {
                "count": 121,
                "preserve_original_assignment": True,
                "relabel_reassign_or_backfill": False,
            },
            "smoke_exclusion": {
                "count": 12,
                "excluded_from_fit_selection_and_metrics": True,
            },
            "null_smoke_overlap_count": 2,
            "excluded_row_union_count": 131,
        },
        "evaluation": {
            "classification_threshold": 0.5,
            "classification_rule": "positive-iff-class-one-probability-greater-or-equal-0.5",
            "coverage_denominator": "all-assigned-rows-in-original-split",
            "descriptive_metrics": [
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "specificity",
                "f1",
                "auroc",
                "log_loss",
                "prevalence",
                "majority_class_accuracy_baseline",
                "confusion_tn_fp_fn_tp",
            ],
            "metric_positive_class": 1,
            "metric_apis": {
                "auroc": "sklearn.metrics.roc_auc_score(y_true,decision_function_logits)",
                "log_loss": "sklearn.metrics.log_loss(y_true,predict_proba_p1,labels=[0,1])",
            },
            "one_class_subgroup_auroc": None,
            "one_class_subgroup_reason": "undefined-one-class-subgroup",
            "coverage_dimensions": ["split", "category", "environment", "difficulty"],
            "subgroup_dimensions": ["category", "environment", "difficulty"],
            "subgroup_metrics_affect_selection": False,
            "validation_role": "model_selection_validation",
            "validation_is_unbiased_final_or_ood_test": False,
            "zero_denominator_metric_reason": "undefined-zero-denominator",
            "zero_denominator_metric_value": None,
        },
        "persistence": {
            "checkpoint_format": "json-plus-safetensors-no-pickle-or-joblib",
            "checkpoint_safetensors_metadata_empty": True,
            "checkpoint_tensor_schema": {
                "candidate_coefficients": {"dtype": "float64", "shape": [6, 59392]},
                "candidate_intercepts": {"dtype": "float64", "shape": [6]},
                "candidate_n_iter": {"dtype": "int64", "shape": [6]},
                "classes": {"dtype": "int64", "shape": [2]},
                "scaler_mean": {"dtype": "float64", "shape": [59392]},
                "scaler_n_samples_seen": {"dtype": "int64", "shape": []},
                "scaler_scale": {"dtype": "float64", "shape": [59392]},
                "scaler_var": {"dtype": "float64", "shape": [59392]},
            },
            "candidate_parameter_sets_persisted": 6,
            "detailed_artifacts_git_tracked": False,
            "local_artifact_root": "experiments/local/phase1h",
            "raw_source_or_model_text_persisted": False,
            "tracked_evidence_contains_per_row_values_or_id_arrays": False,
            "tracked_evidence_root": "experiments/manifests",
            "selected_candidate_checkpoint": (
                "already-fitted-train-only-candidate-no-post-selection-refit"
            ),
            "selection_replay_requires_all_candidate_parameters_and_metrics": True,
            "single_train_fitted_scaler_persisted": True,
        },
        "preregistration_boundary": {
            "materialization_and_label_distribution_already_observed": True,
            "performance_blind_not_label_blind": True,
            "probe_candidate_fit_already_observed": False,
            "probe_predictions_already_observed": False,
            "probe_train_or_validation_metrics_already_observed": False,
            "result_matching_or_post_hoc_paper_number_tuning_allowed": False,
            "v1_overwrite_after_any_probe_fit": False,
            "policy_change_after_fit_requires_new_version": True,
        },
        "preprocessing": {
            "class": "sklearn.preprocessing.StandardScaler",
            "copy": True,
            "fit_count": 1,
            "fit_scope": "binary-valid-train-only-602",
            "mean_or_scale_fit_on_validation": False,
            "output_dtype": "float64",
            "pca_or_feature_selection": False,
            "reuse_one_fitted_scaler_for_all_c_candidates": True,
            "second_scaler_or_double_transform": False,
            "with_mean": True,
            "with_std": True,
            "working_dtype_before_fit": "float64",
            "zero_variance_scale_behavior": "sklearn-standardscaler-scale-one",
            "post_fit_checks": [
                "mean-finite",
                "scale-finite-and-strictly-positive",
                "train-and-validation-transform-finite",
            ],
        },
        "representation": {
            "flat_offset_formula": "layer-index-times-2048-plus-hidden-index",
            "flatten_order": "layer-major-row-major-c-order",
            "input_shape_per_row": [29, 2048],
            "layers": "embedding-plus-all-28-transformer-layers",
            "operation": "reshape-without-layer-selection-averaging-or-pooling",
            "output_dimension": 59392,
            "stored_input_dtype": "float32",
        },
        "reproducibility": {
            "candidate_execution_order_fixed": True,
            "deterministic_scope": (
                "fixed-input-bytes-code-dependencies-seed-and-single-thread-policy; "
                "cross-platform-byte-identity-not-claimed"
            ),
            "environment_variables_required": {
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "17",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
            "estimator_random_state": None,
            "python_hash_seed": 17,
            "seed_selection_performed": False,
            "stochastic_training_seed_count": 0,
        },
        "selection": {
            "candidate_fit_split": "train",
            "auroc_input": "decision-function-logits",
            "log_loss_input": "class-one-predict-proba",
            "metric_quantization": "decimal-1e-12-round-half-even",
            "metric_quantization_input": "decimal-from-python-float-shortest-string",
            "ranking": [
                "maximum-q12-half-even-validation-auroc",
                "minimum-q12-half-even-validation-log-loss",
                "smaller-c-stronger-l2",
            ],
            "selected_model_action": "keep-already-fitted-train-only-candidate",
            "selection_split": "validation",
            "threshold_fixed_before_selection": True,
            "threshold_value": 0.5,
            "training_metric_used_for_selection": False,
            "validation_refit_after_selection": False,
        },
        "test_boundary": {
            "official_test_access_allowed": False,
            "official_test_card_reported_rows": 2250,
            "official_test_download_or_row_bytes_allowed": False,
            "official_test_metric_or_threshold_selection_allowed": False,
            "official_test_status": "sealed",
            "final_refit_performed": False,
        },
    }


def _validate_implementation(value: Any) -> None:
    implementation = _require_mapping(value, "training-contract implementation")
    _require_exact_keys(
        implementation, {"files", "files_sha256"}, "training-contract implementation"
    )
    files = _require_mapping(implementation.get("files"), "implementation files")
    if tuple(sorted(files)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeTrainingContractError("implementation file inventory differs")
    for path, digest in files.items():
        if type(path) is not str:
            raise ProbeTrainingContractError("implementation path must be text")
        _require_sha256(digest, f"implementation hash {path}")
    if implementation.get("files_sha256") != sha256_bytes(
        canonical_json_bytes(files)
    ):
        raise ProbeTrainingContractError("implementation aggregate hash differs")


def _validate_probe_environment(value: Any) -> None:
    environment = _require_mapping(value, "isolated probe environment")
    _require_exact_keys(
        environment,
        {
            "direct_dependencies",
            "direct_package_versions",
            "execution",
            "project",
            "python_version",
            "requires_python",
            "uv_lock",
        },
        "isolated probe environment",
    )
    dependencies = environment.get("direct_dependencies")
    versions = _require_mapping(
        environment.get("direct_package_versions"), "direct package versions"
    )
    if (
        not isinstance(dependencies, list)
        or len(dependencies) != 7
        or dependencies != sorted(dependencies)
        or dict(versions) != EXPECTED_PROBE_PACKAGE_VERSIONS
        or environment.get("requires_python") != "==3.11.15"
    ):
        raise ProbeTrainingContractError("isolated probe dependency policy differs")
    parsed: dict[str, str] = {}
    for dependency in dependencies:
        if type(dependency) is not str:
            raise ProbeTrainingContractError("probe dependency must be text")
        match = _EXACT_DEPENDENCY.fullmatch(dependency)
        if match is None:
            raise ProbeTrainingContractError("probe dependency must be exactly pinned")
        name = match.group("name").lower().replace("_", "-").replace(".", "-")
        parsed[name] = match.group("version")
    if parsed != dict(versions):
        raise ProbeTrainingContractError("probe dependency versions differ")
    execution = _require_mapping(environment.get("execution"), "probe execution")
    if dict(execution) != {
        "command_prefix": (
            "uv run --project environments/probe --locked --offline "
            "--no-build --python 3.11.15"
        ),
        "no_build": True,
        "package_project": False,
        "platform_machine": "arm64",
        "python": "3.11.15",
        "sys_platform": "darwin",
        "uv": "0.11.19",
    }:
        raise ProbeTrainingContractError("probe execution policy differs")
    for key, expected_path, expected_hash in (
        ("project", PROBE_PROJECT_RELATIVE_PATH, EXPECTED_PROBE_PROJECT_SHA256),
        ("uv_lock", PROBE_UV_LOCK_RELATIVE_PATH, EXPECTED_PROBE_UV_LOCK_SHA256),
        (
            "python_version",
            PROBE_PYTHON_VERSION_RELATIVE_PATH,
            EXPECTED_PROBE_PYTHON_VERSION_SHA256,
        ),
    ):
        reference = _require_mapping(environment.get(key), f"probe {key}")
        _require_exact_keys(
            reference,
            {"file_sha256", "relative_path", "size_bytes"},
            f"probe {key}",
        )
        if reference.get("relative_path") != expected_path:
            raise ProbeTrainingContractError(f"probe {key} path differs")
        if (
            _require_sha256(reference.get("file_sha256"), f"probe {key} hash")
            != expected_hash
        ):
            raise ProbeTrainingContractError(f"probe {key} fixed hash differs")
        if type(reference.get("size_bytes")) is not int or reference.get("size_bytes") <= 0:
            raise ProbeTrainingContractError(f"probe {key} size differs")


def build_probe_training_contract(
    *,
    input_anchor: Mapping[str, Any],
    implementation: Mapping[str, Any],
    probe_environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the complete contract without loading feature values or fitting."""

    _validate_implementation(implementation)
    _validate_probe_environment(probe_environment)
    value: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "scope": CONTRACT_SCOPE,
        "input_anchor": dict(input_anchor),
        "implementation": {
            "files": dict(implementation["files"]),
            "files_sha256": implementation["files_sha256"],
        },
        "toolchain": {
            "materialization_root_environment": {
                "role": "read-and-verify-phase1g-inputs-only",
                "uv_lock_sha256": EXPECTED_ROOT_UV_LOCK_SHA256,
                "uv_lock_relative_path": ROOT_UV_LOCK_RELATIVE_PATH,
            },
            "probe_environment": dict(probe_environment),
            "root_and_probe_locks_have_distinct_roles": True,
        },
        **_static_contract_sections(),
    }
    validate_probe_training_contract_safety(value)
    return value


def validate_probe_training_contract_safety(value: Any) -> None:
    contract = _require_mapping(value, "probe training contract")
    static = _static_contract_sections()
    expected_top = {
        "contract_version",
        "scope",
        "input_anchor",
        "implementation",
        "toolchain",
        *static.keys(),
    }
    _require_exact_keys(contract, expected_top, "probe training contract")
    if (
        type(contract.get("contract_version")) is not int
        or contract.get("contract_version") != CONTRACT_VERSION
        or contract.get("scope") != CONTRACT_SCOPE
    ):
        raise ProbeTrainingContractError("probe training contract identity differs")

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            overlap = _FORBIDDEN_KEYS & set(item)
            if overlap:
                raise ProbeTrainingContractError(
                    f"probe training contract contains forbidden keys: {sorted(overlap)}"
                )
            for key, nested in item.items():
                if type(key) is not str:
                    raise ProbeTrainingContractError("contract key must be text")
                walk(nested)
        elif isinstance(item, list):
            if len(item) > 32:
                raise ProbeTrainingContractError(
                    "tracked contract contains an unexpectedly large array"
                )
            for nested in item:
                walk(nested)
        elif isinstance(item, float) and not math.isfinite(item):
            raise ProbeTrainingContractError("contract contains a non-finite number")

    walk(contract)
    for key, expected in static.items():
        if canonical_json_bytes(contract.get(key)) != canonical_json_bytes(expected):
            raise ProbeTrainingContractError(f"fixed {key} policy differs")
    _validate_implementation(contract.get("implementation"))
    input_anchor = _require_mapping(contract.get("input_anchor"), "input anchor")
    _require_exact_keys(
        input_anchor,
        {
            "compact_artifacts",
            "id_partitions",
            "materialization",
            "readiness_evidence",
            "readiness_report",
            "source",
        },
        "input anchor",
    )
    source = _require_mapping(input_anchor.get("source"), "input source")
    if dict(source) != {
        "assignment_sha256": EXPECTED_ASSIGNMENT_SHA256,
        "plan_sha256": EXPECTED_PLAN_SHA256,
        "source_rows_sha256": EXPECTED_SOURCE_ROWS_SHA256,
    }:
        raise ProbeTrainingContractError("input source anchor differs")
    id_partitions = _require_mapping(
        input_anchor.get("id_partitions"), "input ID partitions"
    )
    if canonical_json_bytes(id_partitions) != canonical_json_bytes(
        EXPECTED_ID_PARTITIONS
    ):
        raise ProbeTrainingContractError("input ID partition anchors differ")
    readiness_evidence = _require_mapping(
        input_anchor.get("readiness_evidence"), "input readiness evidence"
    )
    if (
        readiness_evidence.get("file_sha256")
        != EXPECTED_READINESS_EVIDENCE_FILE_SHA256
        or readiness_evidence.get("semantic_sha256")
        != EXPECTED_READINESS_EVIDENCE_SEMANTIC_SHA256
        or readiness_evidence.get("relative_path")
        != READINESS_EVIDENCE_RELATIVE_PATH
    ):
        raise ProbeTrainingContractError("input readiness evidence anchor differs")
    report = _require_mapping(input_anchor.get("readiness_report"), "readiness report anchor")
    if report.get("semantic_sha256") != EXPECTED_READINESS_REPORT_SEMANTIC_SHA256:
        raise ProbeTrainingContractError("input readiness report anchor differs")
    materialization = _require_mapping(
        input_anchor.get("materialization"), "materialization input anchor"
    )
    if (
        materialization.get("contract_sha256")
        != EXPECTED_MATERIALIZATION_CONTRACT_SHA256
        or materialization.get("uv_lock_sha256")
        != EXPECTED_ROOT_UV_LOCK_SHA256
    ):
        raise ProbeTrainingContractError("materialization input anchor differs")
    toolchain = _require_mapping(contract.get("toolchain"), "toolchain")
    _require_exact_keys(
        toolchain,
        {
            "materialization_root_environment",
            "probe_environment",
            "root_and_probe_locks_have_distinct_roles",
        },
        "toolchain",
    )
    if toolchain.get("root_and_probe_locks_have_distinct_roles") is not True:
        raise ProbeTrainingContractError("root/probe lock role boundary differs")
    root_environment = _require_mapping(
        toolchain.get("materialization_root_environment"), "root environment"
    )
    if dict(root_environment) != {
        "role": "read-and-verify-phase1g-inputs-only",
        "uv_lock_sha256": EXPECTED_ROOT_UV_LOCK_SHA256,
        "uv_lock_relative_path": ROOT_UV_LOCK_RELATIVE_PATH,
    }:
        raise ProbeTrainingContractError("root environment anchor differs")
    _validate_probe_environment(toolchain.get("probe_environment"))


def assert_probe_training_contract_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    if not path.is_file() or path.is_symlink():
        raise ProbeTrainingContractError(f"tracked probe contract is missing: {path}")
    try:
        expected = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise ProbeTrainingContractError(str(error)) from error
    validate_probe_training_contract_safety(expected)
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeTrainingContractError(
            "tracked probe training contract differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def write_probe_training_contract_atomic(
    path: Path, value: Mapping[str, Any]
) -> None:
    """Create v1 atomically; never overwrite different preregistered bytes."""

    validate_probe_training_contract_safety(value)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ProbeTrainingContractError("probe training contract path is a symlink")
    orphan_pattern = f".{path.name}.*.candidate"
    if list(path.parent.glob(orphan_pattern)):
        raise ProbeTrainingContractError("orphan probe contract candidate exists")
    if path.exists():
        assert_probe_training_contract_matches(path, value)
        if path.read_bytes() != payload:
            raise ProbeTrainingContractError(
                "existing probe contract formatting differs; refusing overwrite"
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
        assert_probe_training_contract_matches(candidate, value)
        os.replace(candidate, path)
        candidate = None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
