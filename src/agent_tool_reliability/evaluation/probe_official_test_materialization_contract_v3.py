"""Preregister the official-test ID-domain adapter for materialization v3.

This module is deliberately standard-library-only.  It reads already observed
metadata and the preserved v2 failure, but never imports or runs the Qwen
runtime, tokenizer, NumPy, Torch, Safetensors, prediction, or metric code.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "project_independent_official_test_materialization_v3"
CONTRACT_VERSION = 3
CONTRACT_SCOPE = "phase1h-official-test-materialization-contract-v3"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_materialization.v3.json"
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_probe_official_test_materialization_v3.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_materialization_contract_v3.py"
    ),
)
TEST_RELATIVE_PATH = (
    "tests/unit/test_probe_official_test_materialization_contract_v3.py"
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_probe_official_test_v3.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_materialization_v3.py"
    ),
)
LOCAL_ROOT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    "official_test_materialization_v3"
)
CANDIDATE_RELATIVE_PATHS = {
    stage: (
        "experiments/local/phase1h/qwen3_1_7b/"
        f".official_test_materialization_v3.{stage}.candidate"
    )
    for stage in ("preflight", "labels", "features", "readiness")
}
EVIDENCE_RELATIVE_PATHS = {
    stage: (
        "experiments/manifests/"
        "phase1h_qwen3_1_7b_official_test_materialization_"
        f"{stage}.v3.json"
    )
    for stage in ("preflight", "labels", "features", "readiness")
}
OUTPUT_RELATIVE_PATHS = (
    LOCAL_ROOT_RELATIVE_PATH,
    *CANDIDATE_RELATIVE_PATHS.values(),
    *EVIDENCE_RELATIVE_PATHS.values(),
)

V2_RUNNER_COMMIT = "8af278c0f987249b77930a229963d28ac5b3424c"
V2_FAILURE_COMMIT = "b4d10f0d1d7b296ecc5573acf69dc8eae9058f57"
EXPECTED_REFERENCES: dict[str, dict[str, Any]] = {
    "v2_contract": {
        "relative_path": (
            "configs/probes/"
            "qwen3_1_7b_single_hop_official_test_materialization.v2.json"
        ),
        "file_sha256": (
            "76472717f0908608af683bd011fae0618fb805bdb9b5a807fbc09141d4217a72"
        ),
        "semantic_sha256": (
            "4fa5ce473d273c59e8209eba66589e72430e5a73160044f1124be4fa85295649"
        ),
        "size_bytes": 122_346,
    },
    "v2_failure_evidence": {
        "relative_path": (
            "experiments/manifests/"
            "phase1h_qwen3_1_7b_official_test_materialization_"
            "preflight_attempt1_failure.v2.json"
        ),
        "file_sha256": (
            "5474826881f27a021640ed448c8c9450a9bcb07de6171b795c419de0c49cb7ba"
        ),
        "semantic_sha256": (
            "ee72f0dff2783a7c57f87ac14607c2d63845023384a715963e976d2c8948ab99"
        ),
        "size_bytes": 1_834,
    },
    "v2_attempt_marker": {
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/"
            ".official_test_materialization_v2.preflight.candidate/"
            "attempt.v2.json"
        ),
        "file_sha256": (
            "86d71dd3110cb950c89a61e3154f8812c0ce33919782062dadb8b252bcbd2e62"
        ),
        "semantic_sha256": (
            "e65d11aac9fbdca6a9bf52908aa4e2c3eeb9137a01690ce0e0783698bc7d1c6d"
        ),
        "size_bytes": 4_633,
    },
    "v2_failure_record": {
        "relative_path": (
            "experiments/local/phase1h/qwen3_1_7b/"
            ".official_test_materialization_v2.preflight.candidate/"
            "failure.v2.json"
        ),
        "file_sha256": (
            "592ef4c9ffad21c9ed1178441e58b0e3bda900b1118862abe4719f6fec7c80e8"
        ),
        "semantic_sha256": (
            "d29ac2b1901ded6b1ff071f9ea900077a08f5a73b0b2f8ff09fd2b67f1cf565e"
        ),
        "size_bytes": 647,
    },
    "source_index": {
        "relative_path": (
            "data/processed/when2tool_single_hop_official_test_source.v2/"
            "index.v2.json"
        ),
        "file_sha256": (
            "47ffb173642275245e8743c4fa68e0b54566864ef668c756a4741e9e5e4e49d6"
        ),
        "semantic_sha256": (
            "8d475b33e750189d289c5dc30b92a92fdc45d49e0debc327591086d2a8419bb1"
        ),
        "size_bytes": 11_848_928,
    },
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_CONTRACT_KEYS = frozenset(
    {
        "answer", "answers", "decoded_output", "feature_values",
        "hidden_states", "hidden_values", "input_ids", "instruction",
        "instructions", "logits", "messages",
        "observations", "parameters", "predictions", "probabilities",
        "prompt", "prompts", "records", "steps", "task_id", "task_ids",
        "token_ids", "tools",
    }
)
_FORBIDDEN_IMPORT_PREFIXES = (
    "numpy", "safetensors", "sklearn", "torch", "transformers",
)


class OfficialTestMaterializationContractV3Error(RuntimeError):
    """The v3 preregistration or one of its preserved inputs differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestMaterializationContractV3Error(
                f"non-finite JSON at {path}"
            )
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestMaterializationContractV3Error(
                    f"non-string JSON key at {path}"
                )
            _json_safe(item, f"{path}.{key}")
        return
    raise OfficialTestMaterializationContractV3Error(
        f"unsupported JSON type at {path}"
    )


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {key: item for key, item in value.items() if key != "semantic_sha256"}
        )
    )


def forbidden_author_imports_loaded() -> tuple[str, ...]:
    return tuple(
        sorted(
            name
            for name in __import__("sys").modules
            if name.split(".", 1)[0] in _FORBIDDEN_IMPORT_PREFIXES
        )
    )


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise OfficialTestMaterializationContractV3Error(
            f"{label} escapes project root"
        ) from error
    current = root
    if root.is_symlink():
        raise OfficialTestMaterializationContractV3Error(
            "project root must not be a symlink"
        )
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise OfficialTestMaterializationContractV3Error(
                f"{label} has a symlink component"
            )


def _read_regular(root: Path, relative: str, label: str) -> bytes:
    path = root / relative
    _assert_no_symlink_components(root, path, label)
    observed = os.lstat(path)
    if not stat.S_ISREG(observed.st_mode):
        raise OfficialTestMaterializationContractV3Error(
            f"{label} is not a regular file"
        )
    return path.read_bytes()


def _strict_json(payload: bytes, label: str) -> dict[str, Any]:
    try:
        text = payload.decode("utf-8")
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite token {token}")
            ),
        )
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
        raise OfficialTestMaterializationContractV3Error(
            f"{label} is not strict JSON"
        ) from error
    if type(value) is not dict:
        raise OfficialTestMaterializationContractV3Error(
            f"{label} is not an object"
        )
    _json_safe(value)
    if "semantic_sha256" in value and value["semantic_sha256"] != semantic_sha256(value):
        raise OfficialTestMaterializationContractV3Error(
            f"{label} semantic hash differs"
        )
    return value


def _reject_duplicate_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def _reference(
    root: Path, name: str, expected: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = _read_regular(root, expected["relative_path"], name)
    value = _strict_json(payload, name)
    if (
        len(payload) != expected["size_bytes"]
        or sha256_bytes(payload) != expected["file_sha256"]
        or value.get("semantic_sha256") != expected["semantic_sha256"]
    ):
        raise OfficialTestMaterializationContractV3Error(
            f"preserved reference differs: {name}"
        )
    return deepcopy(dict(expected)), value


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise OfficialTestMaterializationContractV3Error(
            f"git {' '.join(args)} failed"
        )
    return result.stdout.strip()


def assert_authoring_git_boundary(project_root: Path = PROJECT_ROOT) -> None:
    root = project_root.absolute()
    if _git(root, "rev-parse", "HEAD") != V2_FAILURE_COMMIT:
        raise OfficialTestMaterializationContractV3Error(
            "v3 contract must be authored immediately after the recorded v2 failure"
        )
    allowed = set(IMPLEMENTATION_RELATIVE_PATHS) | {
        TEST_RELATIVE_PATH,
        CONTRACT_RELATIVE_PATH,
    }
    observed: set[str] = set()
    for line in _git(root, "status", "--porcelain", "--untracked-files=all").splitlines():
        if not line:
            continue
        relative = line[3:]
        if " -> " in relative:
            relative = relative.split(" -> ", 1)[1]
        if relative not in allowed:
            raise OfficialTestMaterializationContractV3Error(
                f"unexpected authoring worktree path: {relative}"
            )
        observed.add(relative)
    for relative in PLANNED_RUNNER_RELATIVE_PATHS + OUTPUT_RELATIVE_PATHS:
        path = root / relative
        if path.exists() or path.is_symlink():
            raise OfficialTestMaterializationContractV3Error(
                f"future v3 output or runner already exists: {relative}"
            )


def _hash_section(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _derive_adapter_plan(
    source_index: Mapping[str, Any], v2_contract: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_rows = source_index.get("rows")
    if type(raw_rows) is not list or len(raw_rows) != 2_250:
        raise OfficialTestMaterializationContractV3Error(
            "official source row count differs"
        )
    rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    all_ids: list[int] = []
    ordinal_counts: Counter[int] = Counter()
    for position, item in enumerate(raw_rows):
        if type(item) is not dict or type(item.get("task")) is not dict:
            raise OfficialTestMaterializationContractV3Error(
                "official source row schema differs"
            )
        task = item["task"]
        task_id = task.get("id")
        if type(task_id) is not int or type(item.get("source_position")) is not int:
            raise OfficialTestMaterializationContractV3Error(
                "official source task identity differs"
            )
        if item["source_position"] != position:
            raise OfficialTestMaterializationContractV3Error(
                "official source position differs"
            )
        ordinal = task_id % 1_000
        if not 501 <= ordinal <= 550:
            raise OfficialTestMaterializationContractV3Error(
                "official source ordinal domain differs"
            )
        row = {
            "category": item.get("category"),
            "difficulty": task.get("difficulty"),
            "environment": task.get("env_name"),
            "official_id": task_id,
            "prefix": task_id - ordinal,
            "source_position": position,
        }
        if not all(type(row[key]) is str and row[key] for key in ("category", "difficulty", "environment")):
            raise OfficialTestMaterializationContractV3Error(
                "official source grouping differs"
            )
        rows.append(row)
        groups[(row["category"], row["environment"], row["difficulty"])].append(row)
        all_ids.append(task_id)
        ordinal_counts[ordinal] += 1
    if len(set(all_ids)) != 2_250 or len(groups) != 45:
        raise OfficialTestMaterializationContractV3Error(
            "official source ID/group count differs"
        )
    expected_ordinals = list(range(501, 551))
    for grouped in groups.values():
        if [row["official_id"] % 1_000 for row in grouped] != expected_ordinals:
            raise OfficialTestMaterializationContractV3Error(
                "official source group ordinal order differs"
            )
        if len({row["prefix"] for row in grouped}) != 1:
            raise OfficialTestMaterializationContractV3Error(
                "official source group prefix differs"
            )
    if ordinal_counts != Counter({ordinal: 45 for ordinal in expected_ordinals}):
        raise OfficialTestMaterializationContractV3Error(
            "official source ordinal counts differ"
        )
    plan = v2_contract.get("inputs", {}).get("materialization_plan")
    if type(plan) is not dict:
        raise OfficialTestMaterializationContractV3Error(
            "v2 materialization plan differs"
        )
    row_by_position = {row["source_position"]: row for row in rows}
    units: list[dict[str, Any]] = []
    preflight_rows = [row_by_position[item["source_position"]] for item in plan["preflight"]]
    preflight_pairs = [
        [row["official_id"], row["prefix"] + 1] for row in preflight_rows
    ]
    units.append(_adapter_unit("preflight-exact15", preflight_pairs))
    for shard in plan["shards"]:
        key = (shard["category"], shard["environment"], shard["difficulty"])
        grouped = groups[key]
        start = (shard["shard_ordinal"] - 1) * 20
        selected = grouped[start : start + shard["row_count"]]
        pairs = [
            [row["official_id"], row["prefix"] + index]
            for index, row in enumerate(selected, start=1)
        ]
        units.append(_adapter_unit(shard["shard_id"], pairs))
    if len(units) != 136 or sum(unit["row_count"] for unit in units[1:]) != 2_250:
        raise OfficialTestMaterializationContractV3Error(
            "adapter unit inventory differs"
        )
    summary = {
        "group_count": 45,
        "official_ordinal_max": 550,
        "official_ordinal_min": 501,
        "official_ordinal_set_sha256": _hash_section(expected_ordinals),
        "official_task_id_count": 2_250,
        "official_task_id_order_sha256": _hash_section(all_ids),
        "ordinal_count_per_value": 45,
    }
    adapter_plan = {
        "preflight_unit_count": 1,
        "shard_unit_count": 135,
        "unit_bindings": units,
        "unit_bindings_sha256": _hash_section(units),
    }
    return summary, adapter_plan


def _adapter_unit(unit_id: str, pairs: list[list[int]]) -> dict[str, Any]:
    originals = [pair[0] for pair in pairs]
    transients = [pair[1] for pair in pairs]
    if len(pairs) != len(set(originals)) or len(pairs) != len(set(transients)):
        raise OfficialTestMaterializationContractV3Error(
            "adapter unit is not bijective"
        )
    return {
        "binding_sha256": _hash_section(pairs),
        "official_ids_sha256": _hash_section(originals),
        "row_count": len(pairs),
        "transient_ids_sha256": _hash_section(transients),
        "unit_id": unit_id,
    }


def capture_materialization_v3_inputs(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root.absolute()
    references: dict[str, Any] = {}
    values: dict[str, dict[str, Any]] = {}
    for name, expected in EXPECTED_REFERENCES.items():
        reference, value = _reference(root, name, expected)
        references[name] = reference
        values[name] = value
    candidate = (
        root
        / "experiments/local/phase1h/qwen3_1_7b/"
        ".official_test_materialization_v2.preflight.candidate"
    )
    if candidate.is_symlink() or not candidate.is_dir() or {
        item.name for item in candidate.iterdir()
    } != {"attempt.v2.json", "failure.v2.json"}:
        raise OfficialTestMaterializationContractV3Error(
            "preserved v2 candidate inventory differs"
        )
    attempt = values["v2_attempt_marker"]
    failure = values["v2_failure_record"]
    evidence = values["v2_failure_evidence"]
    if (
        attempt.get("execution", {}).get("runner_commit") != V2_RUNNER_COMMIT
        or failure.get("outcome") != "operation-failed-without-warning"
        or failure.get("detail", {}).get("operation") != "label-operation"
        or failure.get("detail", {}).get("message")
        != (
            "task 11501 violates the materialization protocol: "
            "ProbeMaterializationProtocolError"
        )
        or evidence.get("outcome", {}).get("same_version_retry_allowed") is not False
    ):
        raise OfficialTestMaterializationContractV3Error(
            "preserved v2 terminal failure differs"
        )
    v2_contract = values["v2_contract"]
    source_summary, adapter_plan = _derive_adapter_plan(
        values["source_index"], v2_contract
    )
    scientific_sections = {
        "execution_order": v2_contract["execution_order"],
        "materialization_plan": v2_contract["inputs"]["materialization_plan"],
        "runtime_policy": v2_contract["runtime_policy"],
        "scientific_materialization_policy": v2_contract["inputs"][
            "scientific_materialization_policy"
        ],
        "train_protocol": v2_contract["inputs"]["train_protocol"],
    }
    return {
        "adapter_plan": adapter_plan,
        "files": references,
        "files_sha256": _hash_section(references),
        "official_id_domain": source_summary,
        "predecessor_git": {
            "v2_failure_commit": V2_FAILURE_COMMIT,
            "v2_runner_commit": V2_RUNNER_COMMIT,
        },
        "scientific_sections_sha256": {
            name: _hash_section(value)
            for name, value in scientific_sections.items()
        },
        "v2_contract_semantic_sha256": v2_contract["semantic_sha256"],
    }


def capture_contract_implementation(
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    root = project_root.absolute()
    files: dict[str, Any] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        payload = _read_regular(root, relative, f"implementation {relative}")
        files[relative] = {
            "file_sha256": sha256_bytes(payload),
            "size_bytes": len(payload),
        }
    return {"files": files, "files_sha256": _hash_section(files)}


def _adapter_policy() -> dict[str, Any]:
    return {
        "adapter_is_the_only_scientific_runtime_delta_from_v2": True,
        "applied_after_fixed_source_selection_before_qwen_primitive": True,
        "bijection_scope": "one-preflight-or-one-shard-operation",
        "failure_informed_not_performance_informed": True,
        "full_shard_mapping": (
            "official-prefix-plus-501-to-550-source-order-to-"
            "same-prefix-plus-1-to-row-count"
        ),
        "official_id_and_source_semantic_hash_restored_before_persistence": True,
        "official_ordinal_domain": [501, 550],
        "preflight_mapping": (
            "each-environment-official-prefix-plus-501-to-"
            "same-prefix-plus-1"
        ),
        "prompt_content_tool_schema_generation_and_feature_values_must_not_use_official_or_transient_id": True,
        "qwen_input_task_hash_is_recomputed_for_transient_id": True,
        "result_fields_restored": [
            "feature-observation-task-id-and-source-hash",
            "feature-tensor-task-ids",
            "input-summary-task-id-and-source-hash",
            "label-observation-task-id-and-source-hash",
        ],
        "source_fields_other_than_task_id_byte_semantically_unchanged": True,
        "transient_id_never_persisted": True,
        "transient_ordinal_domain_per_operation": [1, "row_count"],
        "v2_failure_marker_and_failure_evidence_remain_immutable": True,
    }


def _persistence_policy() -> dict[str, Any]:
    return {
        "attempt_limit_per_stage": 1,
        "candidate_directories": deepcopy(CANDIDATE_RELATIVE_PATHS),
        "complete_verified_shard_resume_allowed": True,
        "crash_warning_or_operation_failure_after_marker": (
            "preserve-candidate-and-fail-terminal-no-retry"
        ),
        "durable_marker_before_model_tokenizer_or_numeric_operation": True,
        "evidence_paths": deepcopy(EVIDENCE_RELATIVE_PATHS),
        "evidence_published_last_after_strict_verification": True,
        "final_local_root": LOCAL_ROOT_RELATIVE_PATH,
        "first_warning_is_terminal": True,
        "manual_candidate_cleanup_or_same_version_retry": False,
        "no_clobber_hard_link_or_exclusive_rename": True,
        "orphan_or_impossible_state_is_fail_closed": True,
        "stage_order": ["preflight", "labels", "features", "readiness"],
        "tracked_evidence_raw_free": True,
        "v2_candidate_and_evidence_are_read_only_predecessors": True,
    }


def build_materialization_v3_contract(
    *, input_anchors: Mapping[str, Any], implementation: Mapping[str, Any]
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "feature_materialization_executed": False,
            "label_materialization_executed": False,
            "model_or_tokenizer_loaded": False,
            "network_accessed": False,
            "official_test_metric_or_performance_observed": False,
            "prediction_or_metric_computed": False,
            "qwen_or_numeric_packages_imported": False,
            "source_index_rows_read_only_for_id_domain_plan": True,
        },
        "contract_version": CONTRACT_VERSION,
        "failure_interpretation": {
            "cause": "official-test-id-domain-rejected-by-train-id-grammar",
            "first_rejected_official_id": 11_501,
            "model_behavior_or_performance_failure_established": False,
            "operation": "label-operation",
            "same_v2_retry_allowed": False,
            "v2_failed_before_chat_template_model_generation_label_feature_or_metric": True,
        },
        "future_execution": {
            "commands": [
                "verify-input",
                "preflight",
                "materialize-labels",
                "materialize-features",
                "readiness",
                "verify",
            ],
            "contract_and_runner_commits_must_precede_new_qwen_access": True,
            "no_path_source_shard_adapter_or_policy_override": True,
            "planned_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "runner_paths_absent_in_contract_commit": list(
                PLANNED_RUNNER_RELATIVE_PATHS
            ),
            "stage_evidence_clean_commit_gate": True,
            "stop_before_prediction_or_metric": True,
            "synthetic_adapter_and_runner_tests_before_production": True,
        },
        "id_domain_adapter": _adapter_policy(),
        "implementation": deepcopy(dict(implementation)),
        "inputs": deepcopy(dict(input_anchors)),
        "persistence": _persistence_policy(),
        "scientific_policy": {
            "all_v2_scientific_section_hashes_must_remain_exact": True,
            "feature_extraction_changed": False,
            "generation_or_label_policy_changed": False,
            "model_or_runtime_changed": False,
            "preflight_and_shard_membership_changed": False,
            "selection_metric_threshold_or_refit_policy_changed": False,
            "sole_delta": "official-test-id-domain-adapter",
        },
        "scope": CONTRACT_SCOPE,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _scan_raw_keys(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key in _FORBIDDEN_CONTRACT_KEYS:
                raise OfficialTestMaterializationContractV3Error(
                    f"raw contract key at {path}.{key}"
                )
            _scan_raw_keys(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _scan_raw_keys(item, f"{path}[{index}]")


def validate_materialization_v3_contract(
    value: Any,
    *,
    expected_inputs: Mapping[str, Any],
    expected_implementation: Mapping[str, Any],
) -> None:
    if type(value) is not dict:
        raise OfficialTestMaterializationContractV3Error(
            "v3 contract is not an object"
        )
    _json_safe(value)
    _scan_raw_keys(value)
    expected = build_materialization_v3_contract(
        input_anchors=expected_inputs,
        implementation=expected_implementation,
    )
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationContractV3Error(
            "v3 contract differs from fresh derivation"
        )


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> str:
    _assert_no_symlink_components(root, path.parent, "contract parent")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(root, path, "contract destination")
    candidate = path.parent / f".{path.name}.candidate"
    if candidate.exists() or candidate.is_symlink():
        raise OfficialTestMaterializationContractV3Error(
            "orphan contract candidate exists"
        )
    if path.exists() or path.is_symlink():
        if (
            path.is_file()
            and not path.is_symlink()
            and path.read_bytes() == payload
        ):
            return "unchanged"
        raise OfficialTestMaterializationContractV3Error(
            "refusing to overwrite v3 contract"
        )
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise OfficialTestMaterializationContractV3Error(
            "competing v3 contract exists"
        ) from error
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    candidate.unlink()
    return "created"


def write_materialization_v3_contract_atomic(
    value: Mapping[str, Any], *, project_root: Path = PROJECT_ROOT
) -> str:
    root = project_root.absolute()
    expected_inputs = capture_materialization_v3_inputs(root)
    expected_implementation = capture_contract_implementation(root)
    validate_materialization_v3_contract(
        value,
        expected_inputs=expected_inputs,
        expected_implementation=expected_implementation,
    )
    return _write_no_clobber(
        root / CONTRACT_RELATIVE_PATH,
        pretty_json_bytes(value),
        root=root,
    )


def assert_materialization_v3_contract_matches(
    path: Path,
    expected: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> None:
    root = project_root.absolute()
    destination = (root / CONTRACT_RELATIVE_PATH).absolute()
    if path.absolute() != destination:
        raise OfficialTestMaterializationContractV3Error(
            "v3 contract path differs"
        )
    payload = _read_regular(root, CONTRACT_RELATIVE_PATH, "tracked v3 contract")
    value = _strict_json(payload, "tracked v3 contract")
    validate_materialization_v3_contract(
        value,
        expected_inputs=capture_materialization_v3_inputs(root),
        expected_implementation=capture_contract_implementation(root),
    )
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationContractV3Error(
            "tracked v3 contract differs"
        )
