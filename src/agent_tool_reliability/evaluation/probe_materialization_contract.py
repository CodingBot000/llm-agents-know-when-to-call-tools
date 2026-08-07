"""Tracked, raw-free contract for full single-hop materialization."""

from __future__ import annotations

from collections import Counter
from importlib import metadata
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence
import os

from agent_tool_reliability.datasets.probe_materialization import (
    EXPECTED_FEATURE_SHAPE,
    ProbeMaterializationPlan,
)
from agent_tool_reliability.datasets.probe_split import (
    DIFFICULTY_ORDER,
    ENVIRONMENT_ID_INDEX,
    INDEPENDENT_ARTIFACT_NAMESPACE,
)
from agent_tool_reliability.evaluation.probe_materialization_protocol import (
    ENVIRONMENT_TOOL_NAMES,
    EXCLUDED_SCOPES,
    GENERATION_SEED,
    MAX_DECODED_CHARS,
    MAX_INITIAL_INPUT_TOKENS,
    MAX_LITERAL_CHARS,
    MAX_LITERAL_DEPTH,
    MAX_LITERAL_NODES,
    MAX_NEW_TOKENS,
    MAX_PROMPT_TOKENS_PER_ROUND,
    MAX_ROUNDS,
    PERSISTENCE_FLAGS,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    REFERENCE_CODE_COMMIT,
    REFERENCE_CODE_REPOSITORY,
    protocol_component_hashes,
)
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)
from agent_tool_reliability.models.qwen3_probe_materialization import (
    ProbeInputItem,
    ProbeInputPair,
    ProbeInputSummary,
)


CONTRACT_VERSION = 1
CONTRACT_SCOPE = "phase1g-qwen3-single-hop900-materialization-contract-v1"
EXPECTED_MODEL_REPOSITORY = "Qwen/Qwen3-1.7B"
EXPECTED_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXPECTED_DATASET_REPOSITORY = "cesun/When2Tool"
EXPECTED_DATASET_REVISION = "4a6d05f2ac8fc366c9fe5760c395ebe0f0320537"
EXPECTED_SHARD_COUNT = 45
EXPECTED_TASK_COUNT = 900
_SHA256 = re.compile(r"[0-9a-f]{64}")

EXPECTED_IMPLEMENTATION_PATHS = (
    "scripts/prepare_probe_materialization.py",
    "src/agent_tool_reliability/datasets/preparation.py",
    "src/agent_tool_reliability/datasets/probe_materialization.py",
    "src/agent_tool_reliability/datasets/probe_split.py",
    "src/agent_tool_reliability/datasets/when2tool.py",
    "src/agent_tool_reliability/evaluation/probe_materialization_contract.py",
    "src/agent_tool_reliability/evaluation/probe_materialization_protocol.py",
    "src/agent_tool_reliability/models/provenance.py",
    "src/agent_tool_reliability/models/qwen3.py",
    "src/agent_tool_reliability/models/qwen3_probe_materialization.py",
    "src/agent_tool_reliability/utils/runtime.py",
)

_FORBIDDEN_KEYS = {
    "answer",
    "candidate",
    "code",
    "corpus",
    "decoded_output",
    "generated_text",
    "generated_token_ids",
    "gold_answer",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "messages",
    "parameters",
    "prompt",
    "prompt_text",
    "rendered_prompt",
    "tool_arguments",
}


class ProbeMaterializationContractError(RuntimeError):
    """The tracked full-materialization contract is missing or stale."""


def capture_materialization_implementation(
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    """Hash the exact project files that define planning and runtime behavior."""

    if tuple(sorted(paths)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS)):
        raise ProbeMaterializationContractError(
            "materialization implementation path inventory differs"
        )
    files: dict[str, str] = {}
    for relative_path in EXPECTED_IMPLEMENTATION_PATHS:
        path = paths[relative_path]
        if not isinstance(path, Path) or not path.is_file():
            raise ProbeMaterializationContractError(
                f"materialization implementation file is missing: {relative_path}"
            )
        files[relative_path] = sha256_file(path)
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def assert_materialization_implementation_unchanged(
    paths: Mapping[str, Path],
    expected: Mapping[str, Any],
) -> None:
    actual = capture_materialization_implementation(paths)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationContractError(
            "materialization implementation changed during contract derivation"
        )


def select_preflight_task_ids(
    plan: ProbeMaterializationPlan,
    inputs: ProbeInputPair,
) -> tuple[int, ...]:
    """Select one label-blind stress row per environment (5 per difficulty)."""

    label_by_id = {item.task_id: item for item in inputs.label.selected}
    if set(label_by_id) != set(plan.task_ids):
        raise ProbeMaterializationContractError(
            "preflight selection requires all 900 label-tokenized rows"
        )
    selected: list[int] = []
    environments = tuple(ENVIRONMENT_ID_INDEX)
    for index, environment in enumerate(environments):
        difficulty = DIFFICULTY_ORDER[index % len(DIFFICULTY_ORDER)]
        candidates = [
            row
            for row in plan.rows
            if row.environment == environment and row.difficulty == difficulty
        ]
        if len(candidates) != 20:
            raise ProbeMaterializationContractError(
                f"preflight stratum differs: {environment}/{difficulty}"
            )
        chosen = min(
            candidates,
            key=lambda row: (-label_by_id[row.task_id].token_count, row.task_id),
        )
        selected.append(chosen.task_id)
    difficulties = Counter(
        next(row.difficulty for row in plan.rows if row.task_id == task_id)
        for task_id in selected
    )
    if difficulties != Counter({name: 5 for name in DIFFICULTY_ORDER}):
        raise ProbeMaterializationContractError(
            "preflight selection must contain five rows per difficulty"
        )
    return tuple(selected)


def build_probe_materialization_contract(
    *,
    plan: ProbeMaterializationPlan,
    inputs: ProbeInputPair,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    split_manifest_path: Path,
    split_index_path: Path,
    uv_lock_path: Path,
    implementation: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the complete metadata-only contract before model generation."""

    _validate_input_pair(plan, inputs)
    for path, label in (
        (model_manifest_path, "model manifest"),
        (dataset_manifest_path, "dataset manifest"),
        (split_manifest_path, "split manifest"),
        (split_index_path, "split index"),
        (uv_lock_path, "uv lock"),
    ):
        if not path.is_file():
            raise ProbeMaterializationContractError(f"{label} is missing: {path}")

    preflight_ids = select_preflight_task_ids(plan, inputs)
    label_by_id = {item.task_id: item for item in inputs.label.selected}
    feature_by_id = {item.task_id: item for item in inputs.feature.selected}
    tool_hashes = {
        environment: sha256_bytes(canonical_json_bytes(sorted(tool_names)))
        for environment, tool_names in sorted(ENVIRONMENT_TOOL_NAMES.items())
    }
    _validate_implementation(implementation)
    contract: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "scope": CONTRACT_SCOPE,
        "artifact_namespace": INDEPENDENT_ARTIFACT_NAMESPACE,
        "source": {
            "dataset_repository": EXPECTED_DATASET_REPOSITORY,
            "dataset_revision": EXPECTED_DATASET_REVISION,
            "source_split": "train",
            "row_count": EXPECTED_TASK_COUNT,
            "source_rows_sha256": plan.source_rows_sha256,
            "assignment_sha256": plan.assignment_sha256,
            "materialization_plan_sha256": plan.plan_sha256,
            "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
            "split_manifest_sha256": sha256_file(split_manifest_path),
            "split_index_sha256": sha256_file(split_index_path),
            "official_test_rows_accessed": False,
        },
        "model": {
            "repository": EXPECTED_MODEL_REPOSITORY,
            "revision": EXPECTED_MODEL_REVISION,
            "model_manifest_sha256": sha256_file(model_manifest_path),
            "attention_implementation": "eager",
            "runtime_device_policy": "mps-float16-required-for-recorded-full-run",
            "cpu_float32_supported_for-network-free-tests-only": True,
            "silent_mps_fallback": False,
        },
        "reference_behavior": {
            "repository": REFERENCE_CODE_REPOSITORY,
            "revision": REFERENCE_CODE_COMMIT,
            "source_code_or_prompt_copied": False,
            "source_equivalent_claimed": False,
            "known_prompt_backend_and_scaler_confounds_in_reference": True,
        },
        "implementation": {
            "files": dict(implementation["files"]),
            "files_sha256": implementation["files_sha256"],
        },
        "local_protocol": {
            "name": PROTOCOL_NAME,
            "version": PROTOCOL_VERSION,
            "component_hashes": protocol_component_hashes(),
            "environment_count": len(ENVIRONMENT_TOOL_NAMES),
            "tool_count": len(
                {name for names in ENVIRONMENT_TOOL_NAMES.values() for name in names}
            ),
            "environment_tool_name_hashes": tool_hashes,
            "tool_execution": False,
            "input_rendering": {
                "add_generation_prompt": True,
                "enable_thinking": False,
                "task_tool_order": "ascending-tool-name",
                "truncation": False,
            },
            "label": {
                "mode": "greedy-behavioral-direct-answer",
                "label_zero": "one_boxed_answer_matches_gold",
                "label_one": "one_boxed_answer_does_not_match_gold",
                "label_null": "terminal_outcome_cannot_be_scored",
                "backend_or_process_error": "abort-without-label",
                "answer_comparator": "bounded-literal-or-normalized-text-v1",
                "max_initial_input_tokens": MAX_INITIAL_INPUT_TOKENS,
                "max_prompt_tokens_per_round": MAX_PROMPT_TOKENS_PER_ROUND,
                "max_new_tokens": MAX_NEW_TOKENS,
                "max_rounds": MAX_ROUNDS,
                "max_decoded_chars": MAX_DECODED_CHARS,
                "literal_limits": {
                    "max_chars": MAX_LITERAL_CHARS,
                    "max_nodes": MAX_LITERAL_NODES,
                    "max_depth": MAX_LITERAL_DEPTH,
                },
                "seed": GENERATION_SEED,
                "seed_effect": "reset-and-recorded; greedy decoding does not sample",
                "reasoning_outside_final_box_allowed": True,
                "generation_parameters": {
                    "do_sample": False,
                    "temperature": None,
                    "top_p": None,
                    "top_k": None,
                    "repetition_penalty": 1.0,
                    "num_beams": 1,
                    "num_return_sequences": 1,
                    "use_cache": True,
                    "output_scores": False,
                    "output_logits": False,
                    "output_hidden_states": False,
                    "output_attentions": False,
                    "return_dict_in_generate": True,
                    "eos_token_ids": [151645, 151643],
                    "pad_token_id": 151643,
                    "logits_to_keep": 1,
                },
                "decode": {
                    "skip_special_tokens": False,
                    "clean_up_tokenization_spaces": False,
                    "terminal_eos_token_removed_before_decode": True,
                    "remaining_internal_control_token": "format_failure",
                },
                "retryable_actions": ["tool_call", "format_failure", "ambiguous"],
                "terminal_null_actions": [
                    "length_limit",
                    "unexpected_stop",
                    "decoded_text_too_large",
                    "retry_exhausted",
                ],
            },
            "feature": {
                "prompt_mode": "neutral-current",
                "model_component": "base-Qwen3Model",
                "position": "last-input-token-at-negative-index-one",
                "layers": "embedding-plus-all-28-transformer-layers",
                "shape_per_row": list(EXPECTED_FEATURE_SHAPE),
                "stored_dtype": "float32",
                "runtime_dtype": "float16-on-mps",
                "logits_cache_attentions_generation": False,
            },
        },
        "tokenization": {
            "label": _tokenization_summary_value(inputs.label),
            "feature": _tokenization_summary_value(inputs.feature),
            "per_row_metadata_persisted": False,
            "raw_token_arrays_persisted": False,
        },
        "sharding": {
            "strategy": "environment-by-difficulty-v1",
            "shard_count": len(plan.shards),
            "rows_per_shard": 20,
            "shards": [
                {
                    key: value
                    for key, value in shard.to_json_value().items()
                    if key != "task_ids"
                }
                for shard in plan.shards
            ],
            "per_row_inventory_persisted": False,
            "resume_policy": (
                "verify-complete-shard-against-current-contract-or-fail; "
                "never-merge-stale-or-partial-candidates"
            ),
            "multi_file_transaction_claimed": False,
        },
        "preflight": {
            "selection_algorithm": (
                "environment-order-round-robin-difficulty-then-longest-label-input-"
                "tie-smallest-id-v1"
            ),
            "task_ids": list(preflight_ids),
            "task_count": len(preflight_ids),
            "difficulty_counts": {name: 5 for name in DIFFICULTY_ORDER},
            "label_input_sha256": sha256_bytes(
                canonical_json_bytes(
                    [label_by_id[task_id].to_dict() for task_id in preflight_ids]
                )
            ),
            "feature_input_sha256": sha256_bytes(
                canonical_json_bytes(
                    [feature_by_id[task_id].to_dict() for task_id in preflight_ids]
                )
            ),
            "required_before_full_run": True,
            "success_means": (
                "15 infrastructure-complete label and feature rows; labels may be "
                "0, 1, or null; no fallback, OOM, backend error, or tool execution"
            ),
        },
        "readiness_policy": {
            "all_900_label_observations_required_including_null": True,
            "all_900_feature_rows_required": True,
            "label_feature_source_split_ids_must_match_exactly": True,
            "feature_shape": list(EXPECTED_FEATURE_SHAPE),
            "feature_rows_must_be_finite_and_nonzero": True,
            "null_preserves_assignment_and_is_excluded_from_binary_fit": True,
            "null_backfill_or_reassignment": False,
            "coverage_reported_by_split_environment_and_difficulty": True,
            "both_binary_classes_required_in_train_and_validation": True,
            "development_smoke_used_for_fit_selection_or_metrics": False,
            "minimum_binary_coverage_threshold": None,
            "minimum_threshold_reason": (
                "the preregistered Phase 1-F contract requires coverage reporting "
                "and both classes but did not predeclare an arbitrary percentage"
            ),
            "manual_readiness_override": False,
        },
        "persistence": dict(PERSISTENCE_FLAGS),
        "excluded_scopes": list(EXCLUDED_SCOPES),
        "toolchain": {
            "python_compatibility": "==3.11.*",
            "torch": metadata.version("torch"),
            "transformers": metadata.version("transformers"),
            "safetensors": metadata.version("safetensors"),
            "uv_lock_sha256": sha256_file(uv_lock_path),
        },
    }
    validate_probe_materialization_contract_safety(contract)
    return contract


def validate_probe_materialization_contract_safety(value: Mapping[str, Any]) -> None:
    """Reject raw source/model content and require the fixed top-level contract."""

    expected_top = {
        "artifact_namespace",
        "contract_version",
        "excluded_scopes",
        "implementation",
        "local_protocol",
        "model",
        "persistence",
        "preflight",
        "readiness_policy",
        "reference_behavior",
        "scope",
        "sharding",
        "source",
        "tokenization",
        "toolchain",
    }
    if not isinstance(value, Mapping) or set(value) != expected_top:
        raise ProbeMaterializationContractError(
            "materialization contract top-level schema differs"
        )

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            overlap = _FORBIDDEN_KEYS & set(item)
            if overlap:
                raise ProbeMaterializationContractError(
                    f"materialization contract contains forbidden keys: {sorted(overlap)}"
                )
            for key, nested in item.items():
                if not isinstance(key, str):
                    raise ProbeMaterializationContractError(
                        "materialization contract keys must be text"
                    )
                walk(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                walk(nested)
        elif isinstance(item, float) and not math.isfinite(item):
            raise ProbeMaterializationContractError(
                "materialization contract contains a non-finite number"
            )

    import math

    walk(value)
    if (
        type(value.get("contract_version")) is not int
        or value.get("contract_version") != CONTRACT_VERSION
        or value.get("scope") != CONTRACT_SCOPE
    ):
        raise ProbeMaterializationContractError(
            "materialization contract identity differs"
        )
    source = value.get("source")
    if not isinstance(source, Mapping) or source.get("official_test_rows_accessed") is not False:
        raise ProbeMaterializationContractError("official test access boundary differs")
    persistence = value.get("persistence")
    if canonical_json_bytes(persistence) != canonical_json_bytes(PERSISTENCE_FLAGS):
        raise ProbeMaterializationContractError("persistence flags differ")
    _validate_implementation(value.get("implementation"))


def assert_probe_materialization_contract_matches(
    path: Path,
    actual: Mapping[str, Any],
) -> None:
    if not path.is_file():
        raise ProbeMaterializationContractError(
            f"tracked materialization contract is missing: {path}"
        )
    try:
        expected = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise ProbeMaterializationContractError(
            f"tracked materialization contract is invalid: {error}"
        ) from error
    validate_probe_materialization_contract_safety(expected)
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeMaterializationContractError(
            "tracked materialization contract differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def write_probe_materialization_contract_atomic(
    path: Path,
    value: Mapping[str, Any],
) -> None:
    """Validate a candidate before atomically replacing the tracked contract."""

    validate_probe_materialization_contract_safety(value)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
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
        assert_probe_materialization_contract_matches(candidate, value)
        os.replace(candidate, path)
        candidate = None
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def _validate_input_pair(
    plan: ProbeMaterializationPlan,
    inputs: ProbeInputPair,
) -> None:
    if type(inputs) is not ProbeInputPair:
        raise ProbeMaterializationContractError("tokenization pair type differs")
    expected_ids = plan.task_ids
    row_by_id = {row.task_id: row for row in plan.rows}
    for name, summary in (("label", inputs.label), ("feature", inputs.feature)):
        if type(summary) is not ProbeInputSummary:
            raise ProbeMaterializationContractError(
                f"{name} tokenization summary type differs"
            )
        ids = tuple(item.task_id for item in summary.selected)
        counts: list[int] = []
        for item in summary.selected:
            if type(item) is not ProbeInputItem:
                raise ProbeMaterializationContractError(
                    f"{name} tokenization item type differs"
                )
            if (
                type(item.task_id) is not int
                or item.task_id not in row_by_id
                or item.source_semantic_sha256
                != row_by_id[item.task_id].source_semantic_sha256
                or type(item.token_count) is not int
                or item.token_count <= 0
                or type(item.last_token_index) is not int
                or item.last_token_index != item.token_count - 1
                or type(item.last_token_id) is not int
                or item.last_token_id < 0
                or type(item.input_ids_sha256) is not str
                or _SHA256.fullmatch(item.input_ids_sha256) is None
            ):
                raise ProbeMaterializationContractError(
                    f"{name} tokenization item contract differs"
                )
            counts.append(item.token_count)
        recomputed_aggregate = sha256_bytes(
            canonical_json_bytes([item.to_dict() for item in summary.selected])
        )
        if (
            summary.kind != name
            or ids != expected_ids
            or len(ids) != EXPECTED_TASK_COUNT
            or type(summary.total_tokens) is not int
            or summary.total_tokens != sum(counts)
            or type(summary.min_tokens) is not int
            or summary.min_tokens != min(counts)
            or type(summary.max_tokens) is not int
            or summary.max_tokens != max(counts)
            or summary.max_tokens > MAX_INITIAL_INPUT_TOKENS
            or type(summary.aggregate_sha256) is not str
            or summary.aggregate_sha256 != recomputed_aggregate
        ):
            raise ProbeMaterializationContractError(
                f"{name} tokenization contract differs"
            )


def _tokenization_summary_value(summary: ProbeInputSummary) -> dict[str, Any]:
    return {
        "aggregate_sha256": summary.aggregate_sha256,
        "kind": summary.kind,
        "max_tokens": summary.max_tokens,
        "min_tokens": summary.min_tokens,
        "row_count": len(summary.selected),
        "total_tokens": summary.total_tokens,
    }


def _validate_implementation(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != {"files", "files_sha256"}:
        raise ProbeMaterializationContractError(
            "materialization implementation schema differs"
        )
    files = value.get("files")
    if (
        not isinstance(files, Mapping)
        or tuple(sorted(files)) != tuple(sorted(EXPECTED_IMPLEMENTATION_PATHS))
        or any(
            not isinstance(path, str)
            or type(digest) is not str
            or _SHA256.fullmatch(digest) is None
            for path, digest in files.items()
        )
        or value.get("files_sha256")
        != sha256_bytes(canonical_json_bytes(files))
    ):
        raise ProbeMaterializationContractError(
            "materialization implementation hashes differ"
        )
