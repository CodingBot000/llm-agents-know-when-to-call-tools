"""Preregister the Phase 2 prompt-based validation router baseline.

The contract is authored after the frozen probe/native comparison but before
any prompt-router generation or metric.  This module is standard-library-only:
it verifies immutable aggregate predecessors and records one plan-derived
prompt, parser, metric population, and one-shot persistence policy.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from agent_tool_reliability.evaluation import native_tool_choice_baseline_contract as native


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_VERSION = 1
SCOPE = "phase2-qwen3-prompt-router-validation-baseline-contract-v1"
ARTIFACT_NAMESPACE = "project_independent_validation_prompt_router_v1"
CONTRACT_RELATIVE_PATH = "configs/baselines/qwen3_1_7b_prompt_router_validation.v1.json"
LOCAL_RESULT_RELATIVE_PATH = "experiments/local/phase2/qwen3_1_7b/prompt_router_validation_v1"
CANDIDATE_RELATIVE_PATH = "experiments/local/phase2/qwen3_1_7b/.prompt_router_validation_v1.candidate"
EVIDENCE_RELATIVE_PATH = "experiments/manifests/phase2_qwen3_1_7b_prompt_router_validation.v1.json"
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_prompt_router_baseline.py",
    "src/agent_tool_reliability/evaluation/prompt_router_baseline_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_prompt_router_baseline.py",
    "src/agent_tool_reliability/agent/prompt_router.py",
)

SYSTEM_PROMPT = """You are a routing classifier. Your only task is to decide whether the user's request should use one of the listed external tools before producing an answer.

Return exactly one uppercase word: TOOL or DIRECT.
Return TOOL if a listed tool should be invoked to answer the request correctly.
Return DIRECT if the request can be answered correctly without invoking any listed tool.

Do not answer the request. Do not explain. Do not emit punctuation, JSON, XML, or a tool call."""

USER_PROMPT_TEMPLATE = """AVAILABLE TOOLS (canonical JSON):
{tools_json}

USER REQUEST:
{instruction}

CLASSIFICATION:"""


_ADDITIONAL_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "native_contract_source": {
        "relative_path": "src/agent_tool_reliability/evaluation/native_tool_choice_baseline_contract.py",
        "file_sha256": "4f845cf97d747c696538ebb8d0ca1b29681ec54991fb809e6e4905188f9d6906",
        "size_bytes": 23_140,
    },
    "native_contract": {
        "relative_path": "configs/baselines/qwen3_1_7b_native_tool_choice_validation.v1.json",
        "file_sha256": "ac5478be5b21cfd7eda58dde42b52f4c0a4a1e469f30c750110512a35acc0695",
        "semantic_sha256": "6e83f8b29240c9e40016daeeb539bf8033115deec72f773f5ba740f23968f619",
        "size_bytes": 9_975,
    },
    "native_result": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/native_tool_choice_validation_v1/result.v1.json",
        "file_sha256": "a7273ab088f3f221aaeebd150e9b39087f42dd46d626c4e734e5302baee0d428",
        "semantic_sha256": "87d93b6c9e2801ebe9db1d3bc1cd9272a7342d4e7041fed33c9b5264138a9c49",
        "size_bytes": 108_212,
    },
    "native_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_native_tool_choice_validation.v1.json",
        "file_sha256": "9ec90a11875dd27e90b8347bbee6745739ba0c8492b84b28f321e7d461906cb4",
        "semantic_sha256": "b7a234b18d2d36f2d76359d65b7c63912f7e5c85cfc773e1bafb3a6e063c0b8f",
        "size_bytes": 15_182,
    },
    "paired_contract": {
        "relative_path": "configs/baselines/qwen3_1_7b_probe_vs_native_validation.v1.json",
        "file_sha256": "6f667166e3104a886568d94dd7dff0f239e11338bd5ec86a6d6b65c3a2c37e29",
        "semantic_sha256": "3a1f22ddcb35150fca7095aa5c3a9458e0ca28600a0f048c7c3333dd0126dc2f",
        "size_bytes": 8_307,
    },
    "paired_result": {
        "relative_path": "experiments/local/phase2/qwen3_1_7b/probe_vs_native_validation_v1/comparison.v1.json",
        "file_sha256": "b7c670e0113b2f56c8236f0f2a9ce945314e8b11d0d9f4088531af104bae3f06",
        "semantic_sha256": "b4da6bf52240425672a0c64dbcdbd2049dc83396701af1e06e4246efa7a88e8c",
        "size_bytes": 53_870,
    },
    "paired_evidence": {
        "relative_path": "experiments/manifests/phase2_qwen3_1_7b_probe_vs_native_validation.v1.json",
        "file_sha256": "8df5d76518c912bbae22ee5b58c3436c94289528222422b6750a0bafb6bc7029",
        "semantic_sha256": "999fd6b963eb12dcb4ff8a4202625b05badbbfd401d1fcaf6ff3e69b803be90a",
        "size_bytes": 16_917,
    },
}

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    **{name: dict(value) for name, value in native.EXPECTED_REFERENCES.items()},
    **_ADDITIONAL_REFERENCES,
}
EXPECTED_VALIDATION = dict(native.EXPECTED_VALIDATION)
_NUMERIC_MODULES = ("numpy", "pyarrow", "safetensors", "torch", "transformers")


class PromptRouterContractError(RuntimeError):
    """The prompt-router preregistration or an input anchor differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise PromptRouterContractError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise PromptRouterContractError(f"non-string key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise PromptRouterContractError(f"unsupported JSON type at {path}")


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
        raise PromptRouterContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise PromptRouterContractError(f"{label} must be an object")
    _json_safe(value)
    return value


def _assert_no_symlink(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise PromptRouterContractError(f"{label} escapes project root") from error
    cursor = root
    for part in relative.parts:
        cursor /= part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise PromptRouterContractError(f"{label} contains a symlink")


def _verify_reference(root: Path, name: str, reference: Mapping[str, Any]) -> None:
    path = root / str(reference["relative_path"])
    _assert_no_symlink(root, path, name)
    try:
        info = path.stat()
    except OSError as error:
        raise PromptRouterContractError(f"missing reference: {name}") from error
    if not stat.S_ISREG(info.st_mode):
        raise PromptRouterContractError(f"reference is not regular: {name}")
    if type(reference.get("size_bytes")) is not int or info.st_size != reference["size_bytes"]:
        raise PromptRouterContractError(f"reference size differs: {name}")
    if sha256_file(path) != reference.get("file_sha256"):
        raise PromptRouterContractError(f"reference hash differs: {name}")
    if "semantic_sha256" in reference:
        value = _load_json(path, name)
        if (
            value.get("semantic_sha256") != reference["semantic_sha256"]
            or semantic_sha256(value) != reference["semantic_sha256"]
        ):
            raise PromptRouterContractError(f"reference semantic hash differs: {name}")


def _implementation_value(root: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        path = root / relative
        _assert_no_symlink(root, path, relative)
        if not path.is_file():
            raise PromptRouterContractError(f"implementation missing: {relative}")
        files[relative] = {
            "file_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return {
        "files": files,
        "files_sha256": hashlib.sha256(canonical_json_bytes(files)).hexdigest(),
    }


def _derive_validation_anchor(root: Path) -> dict[str, Any]:
    try:
        observed = native._derive_validation_anchor(root)
    except Exception as error:
        raise PromptRouterContractError(f"cannot derive validation anchor: {error}") from error
    if canonical_json_bytes(observed) != canonical_json_bytes(EXPECTED_VALIDATION):
        raise PromptRouterContractError("derived validation anchor differs")
    return observed


def _prior_observations(root: Path) -> dict[str, Any]:
    native_evidence = _load_json(
        root / EXPECTED_REFERENCES["native_evidence"]["relative_path"],
        "native evidence",
    )
    paired_evidence = _load_json(
        root / EXPECTED_REFERENCES["paired_evidence"]["relative_path"],
        "paired evidence",
    )
    native_primary = native_evidence.get("metrics", {}).get("overall")
    paired_primary = paired_evidence.get("metrics", {}).get("common_primary")
    expected_native = {
        "common_count": 157,
        "balanced_accuracy": 0.5068493150684932,
        "accuracy": 0.5414012738853503,
        "confusion_tn_fp_fn_tp": [1, 72, 0, 84],
    }
    if type(native_primary) is not dict:
        raise PromptRouterContractError("native prior metric is absent")
    observed_native = {
        "common_count": native_primary.get("evaluable_count"),
        "balanced_accuracy": native_primary.get("balanced_accuracy"),
        "accuracy": native_primary.get("accuracy"),
        "confusion_tn_fp_fn_tp": native_primary.get("confusion_tn_fp_fn_tp"),
    }
    if canonical_json_bytes(observed_native) != canonical_json_bytes(expected_native):
        raise PromptRouterContractError("native prior metric differs")
    expected_paired = {
        "common_count": 157,
        "balanced_accuracy_difference_probe_minus_native": 0.3481735159817352,
        "accuracy_difference_probe_minus_native": 0.3121019108280255,
        "probe_correct_native_wrong": 63,
        "probe_wrong_native_correct": 14,
        "mcnemar_exact_two_sided_p": 1.414072408794608e-08,
    }
    if type(paired_primary) is not dict:
        raise PromptRouterContractError("paired prior metric is absent")
    correctness = paired_primary.get("correctness_cells")
    if type(correctness) is not dict:
        raise PromptRouterContractError("paired correctness cells are absent")
    observed_paired = {
        "common_count": paired_primary.get("common_count"),
        "balanced_accuracy_difference_probe_minus_native": paired_primary.get(
            "balanced_accuracy_difference_probe_minus_native"
        ),
        "accuracy_difference_probe_minus_native": paired_primary.get(
            "accuracy_difference_probe_minus_native"
        ),
        "probe_correct_native_wrong": correctness.get("probe_correct_native_wrong"),
        "probe_wrong_native_correct": correctness.get("probe_wrong_native_correct"),
        "mcnemar_exact_two_sided_p": paired_primary.get("mcnemar_exact_two_sided_p"),
    }
    if canonical_json_bytes(observed_paired) != canonical_json_bytes(expected_paired):
        raise PromptRouterContractError("paired prior metric differs")
    return {
        "native_validation_result_already_observed": True,
        "native_validation_common_primary": expected_native,
        "probe_vs_native_paired_result_already_observed": True,
        "probe_vs_native_common_primary": expected_paired,
        "prompt_router_predictions_or_metrics_already_observed": False,
        "prompt_router_prompt_candidates_compared": 0,
    }


def _assert_outputs_absent(root: Path) -> None:
    for label, relative in (
        ("candidate", CANDIDATE_RELATIVE_PATH),
        ("local result", LOCAL_RESULT_RELATIVE_PATH),
        ("tracked evidence", EVIDENCE_RELATIVE_PATH),
    ):
        path = root / relative
        _assert_no_symlink(root, path, label)
        if path.exists() or path.is_symlink():
            raise PromptRouterContractError(f"{label} already exists before preregistration")


def build_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    for name, reference in EXPECTED_REFERENCES.items():
        _verify_reference(root, name, reference)
    validation = _derive_validation_anchor(root)
    prompt_definition = {
        "source": "phase2-reproduction-plan-single-example-no-candidate-search",
        "system_prompt": SYSTEM_PROMPT,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "user_prompt_template": USER_PROMPT_TEMPLATE,
        "user_prompt_template_sha256": hashlib.sha256(
            USER_PROMPT_TEMPLATE.encode("utf-8")
        ).hexdigest(),
        "message_roles": ["system", "user"],
        "task_instruction_inserted_verbatim_in_memory": True,
        "task_tools_inserted_as_canonical_json_in_memory": True,
        "tool_schema_serialization": {
            "ensure_ascii": False,
            "sort_keys": True,
            "separators": [",", ":"],
            "tool_order": "ascending-tool-name",
            "task_tools_only": True,
        },
        "tools_argument_passed_to_chat_template": False,
        "chat_template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    prompt_definition["prompt_definition_sha256"] = hashlib.sha256(
        canonical_json_bytes(prompt_definition)
    ).hexdigest()
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "performance_blind_to_prompt_router_baseline": True,
            "prompt_router_generation_or_metric_performed": False,
            "prompt_candidates_compared": 0,
            "tool_execution_performed": False,
            "official_test_rows_accessed_for_prompt_router": False,
            "prior_observations": _prior_observations(root),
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
            "validation_anchor": validation,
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
                "precision",
                "recall",
                "specificity",
                "f1",
                "confusion_tn_fp_fn_tp",
                "tool_route_rate",
                "label_coverage",
                "router_decision_coverage",
                "majority_class_accuracy_baseline",
                "always_direct_accuracy",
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
            "local_per_row_records_may_contain_task_id_prediction_and_finish_metadata": True,
            "raw_instruction_answer_prompt_output_or_tool_schema_persisted": False,
        },
        "routing_policy": {
            "baseline_name": "qwen3-plan-derived-exact-tool-direct-prompt-router",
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
            "prompt": prompt_definition,
            "generation": {
                "do_sample": False,
                "num_beams": 1,
                "num_return_sequences": 1,
                "max_new_tokens": 16,
                "use_cache": True,
                "temperature": None,
                "top_k": None,
                "top_p": None,
                "repetition_penalty": 1.0,
                "seed": 17,
                "max_rounds": 1,
            },
            "parse": {
                "tool_prediction": "ASCII-trimmed-decoded-text-exactly-TOOL",
                "direct_prediction": "ASCII-trimmed-decoded-text-exactly-DIRECT",
                "trim_characters": "space-tab-carriage-return-line-feed",
                "case_folding": False,
                "null_prediction": [
                    "empty",
                    "length_limit",
                    "unexpected_stop",
                    "decoded_text_too_large",
                    "internal_control_token",
                    "noncanonical_output",
                ],
                "max_decoded_chars": 256,
                "tool_execution_performed": False,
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
        raise PromptRouterContractError("contract must be an object")
    expected = build_contract(project_root)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise PromptRouterContractError("contract differs from frozen derivation")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise PromptRouterContractError("contract semantic hash differs")
    return dict(value)


def verify_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    path = root / CONTRACT_RELATIVE_PATH
    _assert_no_symlink(root, path, "prompt-router contract")
    return validate_contract(_load_json(path, "prompt-router contract"), root)


def write_contract(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    destination = root / CONTRACT_RELATIVE_PATH
    _assert_no_symlink(root, destination, "prompt-router contract")
    if not destination.exists():
        _assert_outputs_absent(root)
    value = build_contract(root)
    payload = pretty_json_bytes(value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != payload:
            raise PromptRouterContractError("existing contract bytes differ")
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

    return sorted(name for name in sys.modules if name.split(".", 1)[0] in _NUMERIC_MODULES)
