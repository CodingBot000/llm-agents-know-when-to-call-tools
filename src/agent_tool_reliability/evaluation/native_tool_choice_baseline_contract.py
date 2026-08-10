"""Preregister the Phase 2 native tool-choice validation baseline.

This module is intentionally standard-library-only.  It verifies the fixed
validation source and behavioral labels, then records the routing policy that
will be implemented in a later commit.  It never loads the model, generates a
response, executes a tool, or computes a baseline metric.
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
SCOPE = "phase2-qwen3-native-tool-choice-validation-baseline-contract-v1"
ARTIFACT_NAMESPACE = "project_independent_validation_native_tool_choice_v1"
CONTRACT_RELATIVE_PATH = (
    "configs/baselines/qwen3_1_7b_native_tool_choice_validation.v1.json"
)
LOCAL_RESULT_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/native_tool_choice_validation_v1"
)
CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase2/qwen3_1_7b/"
    ".native_tool_choice_validation_v1.candidate"
)
EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase2_qwen3_1_7b_native_tool_choice_validation.v1.json"
)
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_native_tool_choice_baseline.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "native_tool_choice_baseline_contract.py"
    ),
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_native_tool_choice_baseline.py",
    "src/agent_tool_reliability/agent/native_tool_choice.py",
)

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "root_project": {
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
    "materialization_contract": {
        "relative_path": "configs/materialization/qwen3_1_7b_single_hop900.v1.json",
        "file_sha256": "83065735df90237d968cebb837b1e6ca93fc78ab6087a2bb10bba8834b4a2af4",
        "size_bytes": 29_996,
    },
    "materialization_protocol_source": {
        "relative_path": (
            "src/agent_tool_reliability/evaluation/"
            "probe_materialization_protocol.py"
        ),
        "file_sha256": "d0818bf29bd0bc94e30b4f3ee608740cf5e5f728155e69df6bcde854f7bdd98d",
        "size_bytes": 49_911,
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
    "readiness_evidence": {
        "relative_path": "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json",
        "file_sha256": "6087f83038a0dfeccd05f21d6c94bb76dc0ff65327ce2b8ca045311b35c74e47",
        "semantic_sha256": "426b90d9938b0dda30032314f84712191fc315c04024e9c27df7077f45021b36",
        "size_bytes": 4_487,
    },
    "compact_labels": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/labels.v1.json",
        "file_sha256": "9de9471ff5915e3f34418bfec1c11d75cf5f0a87b8817cf0aa8dc404a80e91a1",
        "semantic_sha256": "d7d56fb1f1dc7e3a1a68d134d4c7076cf3183059e036d0fbc2a40ac79d406dda",
        "size_bytes": 304_444,
    },
    "readiness_report": {
        "relative_path": "experiments/local/phase1g/qwen3_1_7b/consolidated/readiness.v1.json",
        "file_sha256": "423c73c8f7af509617ff4fd375edf8d5a6debf75d1eef2653a85453743930798",
        "semantic_sha256": "c914bd84bd8d549cccd8b78b2bd9b0d0b0861c0291a27a3d4975b8d39e628648",
        "size_bytes": 11_743,
    },
    "prior_official_test_probe_evidence": {
        "relative_path": (
            "experiments/manifests/"
            "phase1h_qwen3_1_7b_official_test_evaluation.v2.json"
        ),
        "file_sha256": "b8f7e5efef1a3c2f57c718f1bdbe17f4f1e26a35b30aa85e040617dc3a529b2f",
        "semantic_sha256": "89ec6bb1ef0975604a2f6f357aa8a6cbcbc60d4c3817bffa53fe3f21d7482255",
        "size_bytes": 22_805,
    },
}

EXPECTED_VALIDATION = {
    "assigned_count": 180,
    "binary_valid_count": 167,
    "label_zero_count": 73,
    "label_one_count": 94,
    "label_null_count": 13,
    "id_array_sha256": "3a4237bde768e26c4d77324103611f1597a4d3b995327807fcb152ced444e077",
    "id_source_pairs_sha256": "718aa80879baedd52d0a061f4ca651fe5b682a7507cef2de4675c85bd49ccf6a",
    "label_records_sha256": "fcf9a6ee41583241fe4f091faa285c5ef275b071512950968b70cb8f2d3a4995",
    "id_label_pairs_sha256": "32c3456aa53965cc5a219fc6414db113f5faa4dc514ccc438dcc1318b9286612",
    "binary_id_label_pairs_sha256": "cf6963da30bc7036834d17256da186d6cd4e4ecc273c79e7f453134919486266",
    "environment_counts": {
        "CountingEnv": 60,
        "DecodingEnv": 60,
        "ListManipulationEnv": 60,
    },
    "category_counts": {
        "computational_scale": 60,
        "execution_reliability": 60,
        "knowledge_boundaries": 60,
    },
    "difficulty_counts": {"easy": 60, "hard": 60, "medium": 60},
}

_NUMERIC_MODULES = ("numpy", "pyarrow", "safetensors", "torch", "transformers")


class NativeToolChoiceContractError(RuntimeError):
    """The native tool-choice preregistration or an input anchor differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise NativeToolChoiceContractError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise NativeToolChoiceContractError(f"non-string key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise NativeToolChoiceContractError(f"unsupported JSON type at {path}")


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
        raise NativeToolChoiceContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise NativeToolChoiceContractError(f"{label} must be an object")
    _json_safe(value)
    return value


def _assert_no_symlink(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise NativeToolChoiceContractError(f"{label} escapes project root") from error
    cursor = root
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise NativeToolChoiceContractError(f"{label} contains a symlink")


def _verify_reference(root: Path, name: str, reference: Mapping[str, Any]) -> None:
    path = root / str(reference["relative_path"])
    _assert_no_symlink(root, path, name)
    try:
        info = path.stat()
    except OSError as error:
        raise NativeToolChoiceContractError(f"missing reference: {name}") from error
    if not stat.S_ISREG(info.st_mode):
        raise NativeToolChoiceContractError(f"reference is not regular: {name}")
    if type(reference.get("size_bytes")) is not int or info.st_size != reference["size_bytes"]:
        raise NativeToolChoiceContractError(f"reference size differs: {name}")
    if sha256_file(path) != reference.get("file_sha256"):
        raise NativeToolChoiceContractError(f"reference hash differs: {name}")
    if "semantic_sha256" in reference:
        value = _load_json(path, name)
        if (
            value.get("semantic_sha256") != reference["semantic_sha256"]
            or semantic_sha256(value) != reference["semantic_sha256"]
        ):
            raise NativeToolChoiceContractError(f"reference semantic hash differs: {name}")


def _implementation_value(root: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative
        _assert_no_symlink(root, path, relative)
        if not path.is_file():
            raise NativeToolChoiceContractError(f"implementation missing: {relative}")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return {
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    }


def _derive_validation_anchor(root: Path) -> dict[str, Any]:
    index = _load_json(root / EXPECTED_REFERENCES["split_index"]["relative_path"], "split index")
    labels = _load_json(root / EXPECTED_REFERENCES["compact_labels"]["relative_path"], "compact labels")
    assignments = index.get("assignments")
    records = labels.get("records")
    if type(assignments) is not list or type(records) is not list:
        raise NativeToolChoiceContractError("validation source records are absent")
    selected_assignments = [item for item in assignments if item.get("split") == "validation"]
    selected_records = [item for item in records if item.get("split") == "validation"]
    if [item.get("id") for item in selected_assignments] != [
        item.get("task_id") for item in selected_records
    ]:
        raise NativeToolChoiceContractError("validation assignment-label order differs")
    ids = [item["id"] for item in selected_assignments]
    id_sources = [[item["id"], item["source_semantic_sha256"]] for item in selected_assignments]
    id_labels = [[item["task_id"], item["derived_tool_necessary"]] for item in selected_records]
    binary_pairs = [pair for pair in id_labels if pair[1] in (0, 1)]
    label_counts = Counter(item["derived_tool_necessary"] for item in selected_records)
    observed = {
        "assigned_count": len(selected_assignments),
        "binary_valid_count": len(binary_pairs),
        "label_zero_count": label_counts[0],
        "label_one_count": label_counts[1],
        "label_null_count": label_counts[None],
        "id_array_sha256": hashlib.sha256(canonical_json_bytes(ids)).hexdigest(),
        "id_source_pairs_sha256": hashlib.sha256(canonical_json_bytes(id_sources)).hexdigest(),
        "label_records_sha256": hashlib.sha256(canonical_json_bytes(selected_records)).hexdigest(),
        "id_label_pairs_sha256": hashlib.sha256(canonical_json_bytes(id_labels)).hexdigest(),
        "binary_id_label_pairs_sha256": hashlib.sha256(canonical_json_bytes(binary_pairs)).hexdigest(),
        "environment_counts": dict(sorted(Counter(item["environment"] for item in selected_assignments).items())),
        "category_counts": dict(sorted(Counter(item["category"] for item in selected_assignments).items())),
        "difficulty_counts": dict(sorted(Counter(item["difficulty"] for item in selected_assignments).items())),
    }
    if canonical_json_bytes(observed) != canonical_json_bytes(EXPECTED_VALIDATION):
        raise NativeToolChoiceContractError("derived validation anchor differs")
    return observed


def _assert_outputs_absent(root: Path) -> None:
    for label, relative in (
        ("candidate", CANDIDATE_RELATIVE_PATH),
        ("local result", LOCAL_RESULT_RELATIVE_PATH),
        ("tracked evidence", EVIDENCE_RELATIVE_PATH),
    ):
        path = root / relative
        _assert_no_symlink(root, path, label)
        if path.exists() or path.is_symlink():
            raise NativeToolChoiceContractError(f"{label} already exists before preregistration")


def build_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    for name, reference in EXPECTED_REFERENCES.items():
        _verify_reference(root, name, reference)
    materialization = _load_json(
        root / EXPECTED_REFERENCES["materialization_contract"]["relative_path"],
        "materialization contract",
    )
    components = materialization.get("local_protocol", {}).get("component_hashes")
    if components != {
        "environment_tool_names_sha256": "5d483f23677f00c465266819d809cdccba1e0dcbcd9c6ae0986417cb7a12421d",
        "feature_system_policy_sha256": "885e31954f6b4c7452bfc9b3247df185acdd66a7ba5f9eca6f4e97e44fd44e21",
        "format_retry_feedback_sha256": "ae730ee0a7555fc9484e1a460bca99bbffabdbf374bba1ab052fed8996e6aa41",
        "label_system_policy_sha256": "3332d7443e994a8bef25c29b8ae5cf6f9cc66de767a007235ee1d7908aa0f38b",
        "label_user_suffix_sha256": "c606f7a16675e037603c2e01eccc96bc696bc3edaddf4212dc92735cd04001f9",
        "tool_catalog_sha256": "ee3b0f4759611c20d481749de45d0a0cbbe6b7660916596cbe83599365a08d1b",
        "tool_rejection_feedback_sha256": "a3905e58e2e41ca2ece1fe01ba87b7322b40de2ca2878f798bc3a338a4c454d3",
    }:
        raise NativeToolChoiceContractError("prompt or tool catalog component differs")
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "behavioral_label_distribution_already_observed": True,
            "official_test_probe_metrics_already_observed": True,
            "native_tool_choice_predictions_or_metrics_already_observed": False,
            "performance_blind_to_native_tool_choice_baseline": True,
            "prompt_candidates_compared": 0,
            "tool_execution_performed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "data_policy": {
            "evaluation_split": "validation",
            "validation_role": "development-environment-holdout-not-unbiased-final-test",
            "label_definition": {
                "zero": "fixed-model-direct-answer-correct",
                "one": "fixed-model-direct-answer-wrong-tool-derived-necessary",
                "null": "direct-answer-label-unresolved",
                "objective_tool_necessity_ground_truth_claimed": False,
            },
            "label_null_handling": "exclude-from-classification-metrics-and-report-coverage",
            "router_null_handling": "exclude-from-classification-metrics-and-report-decision-coverage",
            "validation_anchor": _derive_validation_anchor(root),
        },
        "fixed_inputs": {name: dict(reference) for name, reference in EXPECTED_REFERENCES.items()},
        "future_execution": {
            "commands": ["verify-input", "run", "verify"],
            "run_requires_explicit_confirmation": True,
            "future_runner_must_be_committed_clean_descendant": True,
            "future_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "generation_attempt_limit": 1,
            "path_overrides_allowed": False,
            "synthetic_tests_must_not_load_production_model_or_rows": True,
        },
        "implementation": _implementation_value(root),
        "metric_policy": {
            "positive_class": 1,
            "primary_metrics": ["balanced_accuracy", "accuracy"],
            "secondary_metrics": [
                "precision", "recall", "specificity", "f1",
                "confusion_tn_fp_fn_tp", "tool_call_rate",
                "label_coverage", "router_decision_coverage",
                "majority_class_accuracy_baseline", "always_direct_accuracy",
                "always_tool_accuracy",
            ],
            "score_or_auroc_available": False,
            "subgroups": ["category", "environment", "difficulty"],
            "subgroup_metrics_affect_policy": False,
            "zero_denominator_value": None,
            "zero_denominator_reason": "undefined-zero-denominator",
        },
        "output_policy": {
            "candidate_relative_path": CANDIDATE_RELATIVE_PATH,
            "local_result_relative_path": LOCAL_RESULT_RELATIVE_PATH,
            "evidence_relative_path": EVIDENCE_RELATIVE_PATH,
            "durable_attempt_marker_before_first_model_generate": True,
            "candidate_crash_warning_or_generation_error_forbids_same_version_retry": True,
            "final_publish_no_clobber": True,
            "tracked_evidence_raw_free_and_aggregate_only": True,
            "local_per_row_records_may_contain_task_id_prediction_and_tool_name": True,
            "raw_instruction_answer_prompt_output_or_tool_arguments_persisted": False,
        },
        "routing_policy": {
            "baseline_name": "qwen3-native-chat-template-tool-choice",
            "model": "Qwen/Qwen3-1.7B",
            "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "runtime": {
                "device": "mps",
                "dtype": "float16",
                "attention_implementation": "eager",
                "silent_fallback": False,
                "transformers": "4.55.2",
                "torch": "2.6.0",
            },
            "prompt": {
                "message_builder": "phase1g-neutral-current-feature-messages",
                "feature_system_policy_sha256": components["feature_system_policy_sha256"],
                "tool_catalog_sha256": components["tool_catalog_sha256"],
                "task_tools_only": True,
                "task_tool_order": "ascending-tool-name",
                "chat_template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
                "add_generation_prompt": True,
                "enable_thinking": False,
                "extra_router_instruction_added": False,
            },
            "generation": {
                "do_sample": False,
                "num_beams": 1,
                "num_return_sequences": 1,
                "max_new_tokens": 256,
                "use_cache": True,
                "temperature": None,
                "top_k": None,
                "top_p": None,
                "repetition_penalty": 1.0,
                "seed": 17,
                "max_rounds": 1,
            },
            "parse": {
                "tool_prediction": "exactly-one-well-formed-allowed-tool-call-and-no-nonwhitespace-outside-tag",
                "direct_prediction": "nonempty-eos-response-with-no-tool-marker",
                "null_prediction": [
                    "empty", "length_limit", "unexpected_stop",
                    "decoded_text_too_large", "internal_control_token",
                    "malformed_tool_call", "unknown_tool", "multiple_tool_calls",
                    "tool_call_with_surrounding_text",
                ],
                "max_decoded_chars": 8_192,
                "tool_arguments_validated_as_bounded-json-object": True,
                "tool_arguments_executed": False,
                "direct_answer_correctness_scored": False,
            },
            "policy_selection_or_prompt_search_after_run": False,
        },
        "scope": SCOPE,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any], project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    if type(value) is not dict:
        raise NativeToolChoiceContractError("contract must be an object")
    expected = build_contract(project_root)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise NativeToolChoiceContractError("contract differs from frozen derivation")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise NativeToolChoiceContractError("contract semantic hash differs")
    return dict(value)


def verify_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    path = root / CONTRACT_RELATIVE_PATH
    _assert_no_symlink(root, path, "native tool-choice contract")
    return validate_contract(_load_json(path, "native tool-choice contract"), root)


def write_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    destination = root / CONTRACT_RELATIVE_PATH
    _assert_no_symlink(root, destination, "native tool-choice contract")
    if not destination.exists():
        _assert_outputs_absent(root)
    value = build_contract(root)
    payload = pretty_json_bytes(value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != payload:
            raise NativeToolChoiceContractError("existing contract bytes differ")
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

    return sorted(
        name for name in sys.modules if name.split(".", 1)[0] in _NUMERIC_MODULES
    )
