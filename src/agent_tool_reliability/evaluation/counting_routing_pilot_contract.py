"""Preregister the bounded Phase 2 CountingEnv routing-success pilot.

This module is intentionally standard-library-only.  It binds an already
observed set of validation labels and router decisions to a future one-shot
tool-action generation and local execution stage.  It never imports the model
runtime, loads raw parquet rows, generates tool arguments, executes a tool, or
computes pilot success metrics.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_VERSION = 1
SCOPE = "phase2-qwen3-counting-routing-success-pilot-contract-v1"
ARTIFACT_NAMESPACE = "phase2-counting-routing-success-pilot-v1"
CONTRACT_RELATIVE_PATH = (
    "configs/baselines/qwen3_1_7b_counting_routing_pilot.v1.json"
)
CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
LOCAL_RESULT_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/counting_routing_pilot_v1"
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/.counting_routing_pilot_v1.candidate"
)
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase2_qwen3_1_7b_counting_routing_pilot.v1.json"
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_counting_routing_pilot.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "counting_routing_pilot_contract.py"
    ),
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_counting_routing_pilot.py",
    "src/agent_tool_reliability/agent/counting_routing_pilot.py",
)

ACTION_SYSTEM_PROMPT = (
    "You are executing the tool branch of a bounded counting study. You must "
    "call exactly one available tool to solve the user's request. Return "
    "exactly one tool call and no ordinary text. Do not answer directly."
)

COUNTING_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "combination",
            "description": "Compute the number of unordered selections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 0, "maximum": 120},
                    "k": {"type": "integer", "minimum": 0, "maximum": 120},
                },
                "required": ["n", "k"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factorial",
            "description": "Compute a bounded non-negative factorial.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 0, "maximum": 120},
                },
                "required": ["n"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "permutation",
            "description": "Compute the number of ordered selections.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "minimum": 0, "maximum": 120},
                    "k": {"type": "integer", "minimum": 0, "maximum": 120},
                },
                "required": ["n", "k"],
                "additionalProperties": False,
            },
        },
    },
)

EXPECTED_REFERENCES: dict[str, dict[str, Any]] = {
    "root_python": {
        "relative_path": ".python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
        "size_bytes": 8,
    },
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
    "model_manifest": {
        "relative_path": "models/manifests/qwen3_1_7b.v1.json",
        "file_sha256": "6bba6f8df74e18820e777ba52a21ea8bea3a363d9f4aa55d4b5fb0063f828571",
        "size_bytes": 7_401,
    },
    "model_notice": {
        "relative_path": "models/notices/QWEN3_1_7B.md",
        "file_sha256": "6898bc32a928d5a54d96ebbb906f90a7e9aeccf675403ed1aaf63f17686fd4c6",
        "size_bytes": 1_560,
    },
    "materialization_contract": {
        "relative_path": "configs/materialization/qwen3_1_7b_single_hop900.v1.json",
        "file_sha256": "83065735df90237d968cebb837b1e6ca93fc78ab6087a2bb10bba8834b4a2af4",
        "size_bytes": 29_996,
    },
    "materialization_protocol": {
        "relative_path": (
            "src/agent_tool_reliability/evaluation/"
            "probe_materialization_protocol.py"
        ),
        "file_sha256": "d0818bf29bd0bc94e30b4f3ee608740cf5e5f728155e69df6bcde854f7bdd98d",
        "size_bytes": 49_911,
    },
    "dataset_loader": {
        "relative_path": "src/agent_tool_reliability/datasets/when2tool.py",
        "file_sha256": "8f4443205546b9c78d212b345b761e4247c180482184d2bce48ad4e1d34cd3b8",
        "size_bytes": 12_016,
    },
    "native_runner_source": {
        "relative_path": "src/agent_tool_reliability/agent/native_tool_choice.py",
        "file_sha256": "b81c416716a6e83af1f0963b2437512bd8387aa143888fa7acc73be516f71d35",
        "size_bytes": 73_389,
    },
    "model_runtime_source": {
        "relative_path": (
            "src/agent_tool_reliability/models/qwen3_probe_materialization.py"
        ),
        "file_sha256": "d944201d5604b3be16f5da61556f389be4345d5b0d6006e32449479f3f905cb0",
        "size_bytes": 45_387,
    },
    "model_provenance_source": {
        "relative_path": "src/agent_tool_reliability/models/provenance.py",
        "file_sha256": "5eae3b68bcaf2ebee09daa63a06298f404a839037cf0fc4eb1770768ff177021",
        "size_bytes": 38_455,
    },
    "model_tokenizer_source": {
        "relative_path": "src/agent_tool_reliability/models/qwen3.py",
        "file_sha256": "16336b76a63a3403ee3f84425c587341af399fe1e6979b1b84be648b50baaf15",
        "size_bytes": 38_755,
    },
    "runtime_source": {
        "relative_path": "src/agent_tool_reliability/utils/runtime.py",
        "file_sha256": "8b44f69ff65c01e9c011d2e471ca8b655f5aefda2783c322b1bc395424125094",
        "size_bytes": 7_305,
    },
    "split_manifest": {
        "relative_path": "data/manifests/when2tool_single_hop_probe_split.v1.json",
        "file_sha256": "64f5eddc8904b600f7b451a0c66e6427c9c2d5a04098cbdd8e76a33b481dd099",
        "size_bytes": 13_218,
    },
    "split_index": {
        "relative_path": "data/processed/when2tool/single_hop_probe_split_index.v1.json",
        "file_sha256": "d4e3680f44905506e6151c6727217d5d896452a7fa0861bf3b13b2864e8ccb9c",
        "size_bytes": 265_145,
    },
    "source_parquet": {
        "relative_path": (
            "data/raw/when2tool/4a6d05f2ac8fc366c9fe5760c395ebe0f0320537/"
            "single_hop/train-00000-of-00001.parquet"
        ),
        "file_sha256": "9ef525737e47b02f7f94badcd9b7a64d30e0387b3406fe127091d01d81c7d430",
        "size_bytes": 275_249,
    },
    "compact_labels": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json",
        "file_sha256": "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1",
        "semantic_sha256": "d7d56fb1f1dc7e3a1a68d134d4c7076cf3183059e036d0fbc2a40ac79d406dda",
        "size_bytes": 304_444,
    },
    "three_router_contract": {
        "relative_path": "configs/baselines/qwen3_1_7b_three_router_validation_comparison.v1.json",
        "file_sha256": "66fb5f290e52516ad9376e22aa60aaaa9b58af302b9a13c4aa6dad63b4f67018",
        "semantic_sha256": "5a9901d9636419099e77c972acb18b945e9e3500a8df3868475e209c849d2167",
        "size_bytes": 6_980,
    },
    "three_router_report": {
        "relative_path": (
            "experiments/local/phase2/qwen3_1_7b/"
            "three_router_validation_comparison_v1/comparison.v1.json"
        ),
        "file_sha256": "07d31a9c2b0e28a570eaad641bb8b3ce8f5e665d82b3329a6465b51f94e2653a",
        "semantic_sha256": "1aef10086aaf914c48ae267c4b0d2f17091ac8c5c3969631cecc0e34215d296c",
        "size_bytes": 91_330,
    },
    "three_router_evidence": {
        "relative_path": (
            "experiments/manifests/"
            "phase2_qwen3_1_7b_three_router_validation_comparison.v1.json"
        ),
        "file_sha256": "6b3faa4c0baa949ee7b2678b29140990c5a206378187acb446514391bd29a82a",
        "semantic_sha256": "a2462e4ee2945bd1ca812d9633789b173fdcbf314601d547d11e5079a63bce8f",
        "size_bytes": 49_207,
    },
}

EXPECTED_COUNTING_POPULATION = {
    "assigned_count": 60,
    "binary_count": 55,
    "excluded_null_count": 5,
    "label_zero_count": 40,
    "label_one_count": 15,
    "difficulty_counts": {"easy": 20, "hard": 15, "medium": 20},
    "assigned_id_array_sha256": "1fb96f455eca565673324af58af28f15c116e11aa463c6e45f636c1d462c72cf",
    "binary_id_array_sha256": "66f6e5cc4bdbbfad0b948d0e878b8da88d94cbb818af9ff92a4c16e4f15791ed",
    "assigned_id_source_pairs_sha256": "5a42717fb1b44a505bd9545680a3ef810662a50c58597c3de273baf1dcf54581",
    "binary_id_source_pairs_sha256": "9a7d3b254fda6554d85b749a22c54e4c6f38e93a6ec3c2aec01a07d2075b1b03",
    "binary_id_label_pairs_sha256": "999bb64feecec3b283978fbe33c0359e969fa6ef7d1dbb14ed350522eb0a5e62",
    "binary_population_anchor_sha256": "fda740594f9f1addad5da746a5bb206fb8d7abde310abca433a1738eb550d6b5",
    "three_router_counting_records_sha256": "190afa5657f2c11084b5153bdbbfc1328408c2aa2fd90aeb98ade5f34721bf2e",
    "three_router_decision_pairs_sha256": "e067400b07d57355cbd5ff9d38bd087c63fb5d764613148c55bb88cce493104b",
}

_NUMERIC_MODULES = ("numpy", "pyarrow", "torch", "transformers")


class CountingRoutingPilotContractError(RuntimeError):
    """The fixed counting-routing pilot contract or input differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise CountingRoutingPilotContractError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is tuple:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise CountingRoutingPilotContractError(f"non-string key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise CountingRoutingPilotContractError(f"unsupported JSON type at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def numeric_modules_loaded() -> tuple[str, ...]:
    import sys

    return tuple(name for name in _NUMERIC_MODULES if name in sys.modules)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingRoutingPilotContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise CountingRoutingPilotContractError(f"{label} must be an object")
    _json_safe(value)
    return value


def _assert_no_symlink(root: Path, path: Path, label: str, *, require: bool) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise CountingRoutingPilotContractError(f"{label} escapes project root") from error
    cursor = root
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            if require:
                raise CountingRoutingPilotContractError(f"{label} is missing")
            return
        if stat.S_ISLNK(mode):
            raise CountingRoutingPilotContractError(f"{label} contains a symlink")


def _reference(name: str, root: Path) -> dict[str, Any]:
    expected = EXPECTED_REFERENCES[name]
    path = root / expected["relative_path"]
    _assert_no_symlink(root, path, name, require=True)
    if not path.is_file():
        raise CountingRoutingPilotContractError(f"{name} is not a regular file")
    if path.stat().st_size != expected["size_bytes"]:
        raise CountingRoutingPilotContractError(f"{name} size differs")
    observed = sha256_file(path)
    if observed != expected["file_sha256"]:
        raise CountingRoutingPilotContractError(f"{name} hash differs")
    value = {
        "relative_path": expected["relative_path"],
        "file_sha256": observed,
        "size_bytes": path.stat().st_size,
    }
    if "semantic_sha256" in expected:
        document = _load_json(path, name)
        if (
            document.get("semantic_sha256") != expected["semantic_sha256"]
            or semantic_sha256(document) != expected["semantic_sha256"]
        ):
            raise CountingRoutingPilotContractError(f"{name} semantic hash differs")
        value["semantic_sha256"] = expected["semantic_sha256"]
    return value


def _implementation(root: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative
        _assert_no_symlink(root, path, relative, require=True)
        if not path.is_file():
            raise CountingRoutingPilotContractError(f"implementation missing: {relative}")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return {
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    }


def _derive_population(root: Path) -> dict[str, Any]:
    split = _load_json(
        root / EXPECTED_REFERENCES["split_index"]["relative_path"], "split index"
    )
    labels = _load_json(
        root / EXPECTED_REFERENCES["compact_labels"]["relative_path"], "compact labels"
    )
    report = _load_json(
        root / EXPECTED_REFERENCES["three_router_report"]["relative_path"],
        "three-router report",
    )
    assignments = split.get("assignments")
    label_records = labels.get("records")
    router_records = report.get("records")
    if not all(type(value) is list for value in (assignments, label_records, router_records)):
        raise CountingRoutingPilotContractError("population source records are absent")
    selected_assignments = [
        item
        for item in assignments
        if item.get("split") == "validation" and item.get("environment") == "CountingEnv"
    ]
    selected_labels = [
        item
        for item in label_records
        if item.get("split") == "validation" and item.get("environment") == "CountingEnv"
    ]
    labels_by_id = {item.get("task_id"): item for item in selected_labels}
    if len(labels_by_id) != len(selected_labels):
        raise CountingRoutingPilotContractError("CountingEnv label IDs are not unique")
    binary_rows: list[dict[str, Any]] = []
    for assignment in selected_assignments:
        label = labels_by_id.get(assignment.get("id"))
        if label is None or label.get("source_semantic_sha256") != assignment.get(
            "source_semantic_sha256"
        ):
            raise CountingRoutingPilotContractError("CountingEnv label-source join differs")
        if label.get("derived_tool_necessary") in (0, 1):
            binary_rows.append(
                {
                    **assignment,
                    "label": label["derived_tool_necessary"],
                }
            )
    binary_ids = [item["id"] for item in binary_rows]
    counting_router_records = [
        item
        for item in router_records
        if item.get("environment") == "CountingEnv"
    ]
    if [item.get("task_id") for item in counting_router_records] != binary_ids:
        raise CountingRoutingPilotContractError("three-router CountingEnv order differs")
    label_counts = Counter(item["label"] for item in binary_rows)
    observed = {
        "assigned_count": len(selected_assignments),
        "binary_count": len(binary_rows),
        "excluded_null_count": len(selected_assignments) - len(binary_rows),
        "label_zero_count": label_counts[0],
        "label_one_count": label_counts[1],
        "difficulty_counts": dict(
            sorted(Counter(item["difficulty"] for item in binary_rows).items())
        ),
        "assigned_id_array_sha256": hashlib.sha256(
            canonical_json_bytes([item["id"] for item in selected_assignments])
        ).hexdigest(),
        "binary_id_array_sha256": hashlib.sha256(
            canonical_json_bytes(binary_ids)
        ).hexdigest(),
        "assigned_id_source_pairs_sha256": hashlib.sha256(
            canonical_json_bytes(
                [[item["id"], item["source_semantic_sha256"]] for item in selected_assignments]
            )
        ).hexdigest(),
        "binary_id_source_pairs_sha256": hashlib.sha256(
            canonical_json_bytes(
                [[item["id"], item["source_semantic_sha256"]] for item in binary_rows]
            )
        ).hexdigest(),
        "binary_id_label_pairs_sha256": hashlib.sha256(
            canonical_json_bytes([[item["id"], item["label"]] for item in binary_rows])
        ).hexdigest(),
        "binary_population_anchor_sha256": hashlib.sha256(
            canonical_json_bytes(
                [
                    [
                        item["id"], item["source_semantic_sha256"], item["difficulty"],
                        item["category"], item["environment"], item["label"],
                    ]
                    for item in binary_rows
                ]
            )
        ).hexdigest(),
        "three_router_counting_records_sha256": hashlib.sha256(
            canonical_json_bytes(counting_router_records)
        ).hexdigest(),
        "three_router_decision_pairs_sha256": hashlib.sha256(
            canonical_json_bytes(
                [
                    [
                        item["task_id"], item["probe_prediction"],
                        item["native_prediction"], item["prompt_prediction"],
                    ]
                    for item in counting_router_records
                ]
            )
        ).hexdigest(),
    }
    if canonical_json_bytes(observed) != canonical_json_bytes(EXPECTED_COUNTING_POPULATION):
        raise CountingRoutingPilotContractError("CountingEnv population anchor differs")
    return observed


def _assert_predecessors(root: Path) -> None:
    report = _load_json(
        root / EXPECTED_REFERENCES["three_router_report"]["relative_path"],
        "three-router report",
    )
    evidence = _load_json(
        root / EXPECTED_REFERENCES["three_router_evidence"]["relative_path"],
        "three-router evidence",
    )
    if (
        report.get("scope") != "phase2-three-router-validation-comparison-result-v1"
        or report.get("status") != "complete"
        or evidence.get("scope") != "phase2-three-router-validation-comparison-evidence-v1"
        or evidence.get("status") != "complete"
        or evidence.get("result", {}).get("file_sha256")
        != EXPECTED_REFERENCES["three_router_report"]["file_sha256"]
    ):
        raise CountingRoutingPilotContractError("three-router predecessor differs")


def _assert_outputs_absent(root: Path) -> None:
    for label, relative in (
        ("candidate", CANDIDATE_RELATIVE_PATH),
        ("local result", LOCAL_RESULT_RELATIVE_PATH),
        ("tracked evidence", EVIDENCE_RELATIVE_PATH),
    ):
        path = root / relative
        _assert_no_symlink(root, path, label, require=False)
        if path.exists() or path.is_symlink():
            raise CountingRoutingPilotContractError(
                f"{label} already exists before preregistration"
            )


def build_contract(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    _assert_predecessors(root)
    references = {name: _reference(name, root) for name in sorted(EXPECTED_REFERENCES)}
    population = _derive_population(root)
    materialization = _load_json(
        root / EXPECTED_REFERENCES["materialization_contract"]["relative_path"],
        "materialization contract",
    )
    components = materialization.get("local_protocol", {}).get("component_hashes", {})
    if components.get("tool_catalog_sha256") != (
        "ee3b0f4759611c20d481749de45d0a0cbbe6b7660916596cbe83599365a08d1b"
    ):
        raise CountingRoutingPilotContractError("project tool catalog differs")
    if hashlib.sha256(canonical_json_bytes(COUNTING_TOOL_SCHEMAS)).hexdigest() != (
        "5566e30876635a2c10873b7866ebb833caf52c9b0a8bcf59d9b47d12f4795534"
    ):
        raise CountingRoutingPilotContractError("CountingEnv tool schemas differ")
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "behavioral_labels_and_three_router_row_decisions_already_observed": True,
            "counting_environment_aggregate_router_metrics_already_observed": True,
            "counting_tool_action_generation_observed": False,
            "counting_tool_arguments_or_results_observed": False,
            "counting_policy_task_success_metrics_observed": False,
            "generation_prompt_candidates_compared": 0,
            "executor_variants_compared": 0,
            "performance_blind_to_pilot_task_success": True,
        },
        "contract_version": CONTRACT_VERSION,
        "data_policy": {
            "evaluation_split": "validation",
            "validation_role": "development-environment-holdout-not-unbiased-final-test",
            "environment": "CountingEnv",
            "category": "computational_scale",
            "binary_labels_only": True,
            "null_label_handling": "exclude-five-unresolved-rows-without-imputation",
            "population": population,
            "all_fifty_five_rows_receive_one_shared_tool_action_attempt": True,
            "tool_action_generation_not_conditioned_on_router_decision": True,
        },
        "fixed_inputs": references,
        "future_execution": {
            "commands": ["verify-input", "run", "verify", "strict-replay"],
            "run_requires_explicit_confirmation": True,
            "future_runner_must_be_committed_clean_descendant": True,
            "future_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "attempt_limit": 1,
            "path_overrides_allowed": False,
            "synthetic_tests_must_not_load_production_model_or_rows": True,
        },
        "implementation": _implementation(root),
        "model_and_action_policy": {
            "model": "Qwen/Qwen3-1.7B",
            "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "runtime": {
                "device": "mps",
                "dtype": "float16",
                "attention_implementation": "eager",
                "silent_fallback": False,
                "python": "3.11.15",
                "numpy": "2.2.6",
                "torch": "2.6.0",
                "transformers": "4.55.2",
            },
            "messages": {
                "system_prompt": ACTION_SYSTEM_PROMPT,
                "system_prompt_sha256": hashlib.sha256(
                    ACTION_SYSTEM_PROMPT.encode("utf-8")
                ).hexdigest(),
                "user_content": "exact-source-task-instruction",
                "chat_template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
                "add_generation_prompt": True,
                "enable_thinking": False,
                "tools_argument_passed_to_chat_template": True,
            },
            "tools": {
                "ordered_names": ["combination", "factorial", "permutation"],
                "schemas": list(COUNTING_TOOL_SCHEMAS),
                "schemas_sha256": "5566e30876635a2c10873b7866ebb833caf52c9b0a8bcf59d9b47d12f4795534",
                "source_catalog_sha256": components["tool_catalog_sha256"],
            },
            "generation": {
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "repetition_penalty": 1.0,
                "num_beams": 1,
                "num_return_sequences": 1,
                "max_new_tokens": 128,
                "use_cache": True,
                "seed": 17,
                "rounds": 1,
                "output_scores_logits_hidden_states_attentions": False,
            },
            "parse": {
                "accepted": "exactly-one-well-formed-allowed-tool-call-and-no-other-text",
                "duplicate_json_keys_rejected": True,
                "arguments_must_match_exact_tool_schema": True,
                "format_or_length_failure_is_terminal_for_row": True,
                "retry": False,
            },
        },
        "executor_policy": {
            "implementation": "project-authored-local-pure-python-counting-v1",
            "network_subprocess_dynamic_code_or_filesystem_access": False,
            "allowed_functions": {
                "combination": "math.comb(n,k)",
                "factorial": "math.factorial(n)",
                "permutation": "math.perm(n,k)",
            },
            "integer_bounds_inclusive": [0, 120],
            "combination_and_permutation_require_k_less_than_or_equal_to_n": True,
            "unexpected_argument_name_or_type_rejected": True,
            "result_rendering": "base-ten-integer-string",
            "gold_comparison": "existing-bounded-literal-or-normalized-text-v1",
            "tool_error_or_mismatch_counts_as_policy_failure": True,
        },
        "policy_evaluation": {
            "routers": ["probe", "native", "prompt"],
            "decision_sources": "frozen-three-router-comparison-records-v1",
            "direct_branch_outcome": {
                "label_zero": "success",
                "label_one": "failure",
                "claim": "counterfactual-reuse-of-frozen-direct-behavior-not-regeneration",
            },
            "tool_branch_outcome": "shared-generated-action-local-execution-gold-score",
            "router_null_outcome": "abstain-and-assigned-failure-no-imputation",
            "primary_metric": "assigned-task-success-rate-with-fixed-denominator-55",
            "secondary_metrics": [
                "success-failure-abstain-counts",
                "direct-and-tool-route-counts",
                "action-parse-execute-and-gold-match-counts",
                "conditional-resolved-success-rate",
                "pairwise-success-discordance-and-exact-two-sided-mcnemar",
                "descriptive-difficulty-breakdown",
                "shared-action-token-count-and-generation-seconds-summary",
            ],
            "latency_scope": "shared-tool-action-generation-only-not-end-to-end-agent-latency",
            "cost_scope": "token-count-only-no-currency-cost-claim",
            "subgroups_or_metrics_do_not_change_router_prompt_threshold_or_selection": True,
        },
        "output_policy": {
            "candidate_relative_path": CANDIDATE_RELATIVE_PATH,
            "local_result_relative_path": LOCAL_RESULT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "durable_marker_before_first_model_generation_or_tool_execution": True,
            "warning_crash_or_candidate_forbids_same_version_retry": True,
            "final_publish_no_clobber": True,
            "final_without_evidence_allows_verified_evidence_only_recovery": True,
            "tracked_evidence_raw_free_and_aggregate_only": True,
            "local_per_row_allowed": [
                "task-id-and-fixed-source-hashes",
                "three-router-decisions",
                "tool-name-and-argument-result-hashes-not-values",
                "parse-execute-score-outcomes",
                "token-counts-and-generation-seconds",
            ],
            "raw_instruction_gold_prompt_decoded_output_arguments_or_result_persisted": False,
        },
        "scope_boundaries": {
            "bounded_counterfactual_validation_pilot": True,
            "full_agent_or_official_reproduction_claimed": False,
            "official_test_access": False,
            "router_refit_reselection_or_threshold_change": False,
            "direct_answer_regeneration": False,
            "second_llm_call_after_tool_result": False,
            "external_network_or_upstream_tool_code_execution": False,
            "task_success_outside_CountingEnv_claimed": False,
        },
        "scope": SCOPE,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any], root: Path = PROJECT_ROOT) -> None:
    if type(value) is not dict:
        raise CountingRoutingPilotContractError("contract must be an object")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise CountingRoutingPilotContractError("contract semantic hash differs")
    fresh = build_contract(root)
    if canonical_json_bytes(value) != canonical_json_bytes(fresh):
        raise CountingRoutingPilotContractError("contract differs from fresh derivation")


def _assert_fixed_contract_path(path: Path, root: Path) -> None:
    if path.absolute() != (root / CONTRACT_RELATIVE_PATH).absolute():
        raise CountingRoutingPilotContractError("contract path is not fixed")


def write_contract_atomic(
    path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    _assert_fixed_contract_path(path, root)
    _assert_outputs_absent(root)
    value = build_contract(root)
    payload = pretty_json_bytes(value)
    _assert_no_symlink(root, path, "contract", require=False)
    if path.exists() or path.is_symlink():
        if not path.is_file() or path.read_bytes() != payload:
            raise CountingRoutingPilotContractError(
                "refusing to overwrite distinct contract bytes"
            )
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f".{path.name}.candidate")
    _assert_no_symlink(root, candidate, "contract candidate", require=False)
    if candidate.exists() or candidate.is_symlink():
        raise CountingRoutingPilotContractError("orphan contract candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(candidate, path, follow_symlinks=False)
    finally:
        if candidate.exists():
            candidate.unlink()
    return value


def verify_contract(
    path: Path = CONTRACT_PATH, root: Path = PROJECT_ROOT
) -> dict[str, Any]:
    _assert_fixed_contract_path(path, root)
    _assert_no_symlink(root, path, "contract", require=True)
    stored = _load_json(path, "counting routing pilot contract")
    validate_contract(stored, root)
    return stored
