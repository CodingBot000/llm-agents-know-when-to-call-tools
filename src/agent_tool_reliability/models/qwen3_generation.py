"""Fixed Qwen3 generation adapter for the Phase 1-D label smoke."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.evaluation.label_protocol import (
    EMPTY_TOKEN_IDS_SHA256,
    EXCLUDED_SCOPES,
    FORMAT_RETRY_FEEDBACK,
    GENERATION_SEED,
    MAX_DECODED_CHARS,
    MAX_INITIAL_INPUT_TOKENS,
    MAX_NEW_TOKENS,
    MAX_PROMPT_TOKENS_PER_ROUND,
    MAX_ROUNDS,
    PERSISTENCE_FLAGS,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    REFERENCE_CODE_COMMIT,
    SYSTEM_POLICY,
    TOOL_REJECTION_FEEDBACK,
    USER_POLICY_SUFFIX,
    GeneratedRound,
    LabelArtifactError,
    LabelGenerationError,
    LabelObservation,
    LabelProtocolError,
    RoundObservation,
    build_initial_messages,
    observe_task,
    project_tool_schemas,
    prompt_component_hashes,
    require_exact_keys,
    summarize_observations,
    validate_persisted_report_safety,
)
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    VerifiedModelSnapshot,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection


EXPECTED_SELECTED_IDS = (
    11001,
    11002,
    11003,
    11004,
    12001,
    12002,
    12003,
    12004,
    13001,
    13002,
    13003,
    13004,
)
EXPECTED_MODEL_REPO = "Qwen/Qwen3-1.7B"
EXPECTED_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
EXPECTED_PARAMETER_COUNT = 1_720_574_976
EXPECTED_MODEL_CLASS = "Qwen3ForCausalLM"
EXPECTED_EOS_TOKEN_IDS = (151645, 151643)
EXPECTED_PAD_TOKEN_ID = 151643
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _canonical_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/int numeric coercion."""

    return canonical_json_bytes(left) == canonical_json_bytes(right)


class LabelInputError(LabelProtocolError):
    """The fixed tokenizer input contract changed."""


class LabelProtocolMismatchError(LabelProtocolError):
    """The tracked label protocol differs from freshly derived metadata."""


@dataclass(frozen=True, slots=True)
class LabelInputSummary:
    task_id: int
    source_semantic_sha256: str
    token_count: int
    input_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LabelTokenizationSummary:
    selected: tuple[LabelInputSummary, ...]
    aggregate_sha256: str
    total_tokens: int
    min_tokens: int
    max_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [item.to_dict() for item in self.selected],
            "aggregate_sha256": self.aggregate_sha256,
            "total_tokens": self.total_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True, slots=True)
class LabelModelRuntimeSummary:
    model_class: str
    runtime_parameter_count: int
    input_output_embeddings_tied: bool
    model_memory_footprint_bytes: int
    parameter_devices: tuple[str, ...]
    floating_parameter_dtypes: tuple[str, ...]
    loading_info_counts: Mapping[str, int]
    attention_implementation: str = "eager"
    cache_requested: bool = True
    output_scores_requested: bool = False
    output_logits_requested: bool = False
    output_hidden_states_requested: bool = False
    output_attentions_requested: bool = False
    silent_device_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["parameter_devices"] = list(self.parameter_devices)
        value["floating_parameter_dtypes"] = list(
            self.floating_parameter_dtypes
        )
        return value


@dataclass(frozen=True, slots=True)
class LabelGenerationRun:
    observations: tuple[LabelObservation, ...]
    model_runtime: LabelModelRuntimeSummary


def tokenize_label_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
) -> LabelTokenizationSummary:
    """Render all initial tool-visible no-tool prompts without persisting text."""

    ordered = tuple(sorted(tasks, key=lambda task: task.id))
    ids = tuple(task.id for task in ordered)
    if ids != EXPECTED_SELECTED_IDS:
        raise LabelInputError(
            f"label input IDs differ: expected={EXPECTED_SELECTED_IDS}, observed={ids}"
        )

    summaries: list[LabelInputSummary] = []
    for task in ordered:
        try:
            encoded = tokenizer.apply_chat_template(
                build_initial_messages(task),
                tools=project_tool_schemas(),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        except Exception as error:
            raise LabelInputError(
                f"label tokenization failed for task {task.id}: {type(error).__name__}"
            ) from None
        input_ids, attention_mask = _extract_flat_token_lists(encoded, task.id)
        if len(input_ids) != len(attention_mask):
            raise LabelInputError(
                f"task {task.id} input IDs and attention mask differ in length"
            )
        if not (1 <= len(input_ids) <= MAX_INITIAL_INPUT_TOKENS):
            raise LabelInputError(
                f"task {task.id} initial prompt has {len(input_ids)} tokens; "
                f"cap={MAX_INITIAL_INPUT_TOKENS}"
            )
        summaries.append(
            LabelInputSummary(
                task_id=task.id,
                source_semantic_sha256=task_sha256(task),
                token_count=len(input_ids),
                input_ids_sha256=sha256_bytes(canonical_json_bytes(input_ids)),
            )
        )

    selected = tuple(summaries)
    values = [item.to_dict() for item in selected]
    counts = [item.token_count for item in selected]
    return LabelTokenizationSummary(
        selected=selected,
        aggregate_sha256=sha256_bytes(canonical_json_bytes(values)),
        total_tokens=sum(counts),
        min_tokens=min(counts),
        max_tokens=max(counts),
    )


def build_label_protocol_config(
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    dataset_manifest: Mapping[str, Any],
    tokenization: LabelTokenizationSummary,
) -> dict[str, Any]:
    """Build the tracked local-vs-reference behavior contract."""

    rows = _dataset_row_contracts(dataset_manifest)
    ids = [item.task_id for item in tokenization.selected]
    if ids != list(EXPECTED_SELECTED_IDS) or ids != list(rows):
        raise LabelProtocolMismatchError(
            f"dataset/tokenization IDs differ: dataset={list(rows)}, tokens={ids}"
        )
    for item in tokenization.selected:
        if item.source_semantic_sha256 != rows[item.task_id][1]:
            raise LabelProtocolMismatchError(
                f"task {item.task_id} tokenization/source semantic hash differs"
            )

    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_name": PROTOCOL_NAME,
        "model_contract": {
            "manifest_relative_path": "models/manifests/qwen3_1_7b.v1.json",
            "manifest_sha256": sha256_file(model_manifest_path),
            "repo_id": EXPECTED_MODEL_REPO,
            "revision": EXPECTED_MODEL_REVISION,
        },
        "dataset_contract": {
            "manifest_relative_path": (
                "data/manifests/when2tool_calculator_train_12.v1.json"
            ),
            "manifest_sha256": sha256_file(dataset_manifest_path),
            "semantic_rows_sha256": dataset_manifest["selection"][
                "semantic_rows_sha256"
            ],
            "selected_ids": list(EXPECTED_SELECTED_IDS),
        },
        "predecessor_contract": {
            "phase1c_protocol_relative_path": (
                "configs/models/qwen3_1_7b_phase1c.v1.json"
            ),
            "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
        },
        "reference_behavior": {
            "repository": "Trustworthy-ML-Lab/when2tool",
            "commit": REFERENCE_CODE_COMMIT,
            "label_prompt_mode_requested": "hard_no_tool",
            "label_prompt_mode_effective": "no_tool",
            "tool_schemas_visible": True,
            "tool_calls_rejected_before_execution": True,
            "backend": "vllm-0.8.5",
            "runtime_dtype": "bfloat16",
            "tensor_parallel_size": 4,
            "enable_thinking": False,
            "max_rounds": 12,
            "max_new_tokens_per_round": 2048,
            "max_model_len": 32768,
            "require_reasoning": False,
            "tool_format": "xml",
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "repetition_penalty": 1.0,
                "explicit_generation_seed": False,
                "values_source": "fixed-local-qwen-generation-config",
            },
            "post_hoc_parser": "lenient-box-and-json-like-reference-parser",
            "finish_reason_used_for_state_progression": False,
            "binary_mapping": "0_if_no_tool_correct_else_1",
            "terminal_non_correct_collapsed_into_positive": True,
            "backend_exception_mapping": "abort_or_missing_label",
            "official_runner_model_revision_pinned": False,
            "source_result_claimed_by_local_run": False,
        },
        "local_behavior": {
            "backend": "transformers-4.55.2",
            "batch_size": 1,
            "device_policy": "mps-float16-or-cpu-float32",
            "checkpoint_dtype": "bfloat16",
            "attention_implementation": "eager",
            "initial_message_roles": ["system", "user"],
            "tool_schemas_visible": True,
            "tool_execution": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "truncation": False,
            "max_initial_input_tokens": MAX_INITIAL_INPUT_TOKENS,
            "max_prompt_tokens_per_round": MAX_PROMPT_TOKENS_PER_ROUND,
            "max_rounds": MAX_ROUNDS,
            "generation": {
                "seed_reset_per_task": GENERATION_SEED,
                "seed_affects_greedy_sampling": False,
                "do_sample": False,
                "num_beams": 1,
                "num_return_sequences": 1,
                "max_new_tokens": MAX_NEW_TOKENS,
                "logits_to_keep": 1,
                "use_cache": True,
                "output_scores": False,
                "output_logits": False,
                "output_hidden_states": False,
                "output_attentions": False,
                "return_dict_in_generate": True,
                "eos_token_ids": list(EXPECTED_EOS_TOKEN_IDS),
                "pad_token_id": EXPECTED_PAD_TOKEN_ID,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "repetition_penalty": 1.0,
            },
            "parser": {
                "final_grammar": "single-balanced-boxed-finite-decimal-v1",
                "tool_grammar": "strict-json-name-and-arguments-v1",
                "max_decoded_chars": MAX_DECODED_CHARS,
                "tool_format_or_ambiguous_action": (
                    "retry_while_round_budget_remains_then_unresolved"
                ),
                "length_limit": "terminal_unresolved_without_retry",
                "unexpected_non_eos_stop": "terminal_unresolved",
                "valid_numeric_final": "terminal_without_retry",
            },
            "decode": {
                "terminal_eos_removed_before_decode": True,
                "skip_special_tokens": False,
                "clean_up_tokenization_spaces": False,
            },
            "reasoning_policy": {
                "reasoning_outside_final_box_allowed": True,
                "reference_no_reasoning_detector_reproduced": False,
            },
            "decision": {
                "correct_numeric_final": 0,
                "wrong_numeric_final": 1,
                "terminal_format_or_round_failure": None,
                "generation_or_infrastructure_error": "abort_run_without_report",
            },
            "silent_device_fallback": False,
        },
        "project_authored_components": {
            "reference_source_code_copied": False,
            "source_equivalent_to_reference": False,
            "hashes": prompt_component_hashes(),
        },
        "initial_tokenization": tokenization.to_dict(),
        "persistence": dict(PERSISTENCE_FLAGS),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }


def assert_label_protocol_matches(
    path: Path,
    actual: Mapping[str, Any],
) -> None:
    if not path.is_file():
        raise LabelProtocolMismatchError(f"label protocol config is missing: {path}")
    try:
        expected = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise LabelProtocolMismatchError(
            f"label protocol config is invalid: {error}"
        ) from error
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise LabelProtocolMismatchError(
            "tracked label protocol differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def run_qwen_label_generation(
    *,
    verified: VerifiedModelSnapshot,
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    source_semantic_hashes: Mapping[int, str],
    selection: RuntimeSelection,
    expected_parameter_count: int | None = EXPECTED_PARAMETER_COUNT,
    model_loader: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> LabelGenerationRun:
    """Load once, generate sequentially, and keep only metadata observations."""

    if torch_module is None:
        import torch as torch_module
    if model_loader is None:
        from transformers import AutoModelForCausalLM

        model_loader = AutoModelForCausalLM.from_pretrained
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if selection.device == "mps" and fallback not in (None, "", "0"):
        raise LabelGenerationError(
            "PYTORCH_ENABLE_MPS_FALLBACK must be unset or 0 for label generation"
        )

    ordered = tuple(sorted(tasks, key=lambda task: task.id))
    ids = tuple(task.id for task in ordered)
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(type(task_id) is not int for task_id in ids)
        or any(task_id not in EXPECTED_SELECTED_IDS for task_id in ids)
    ):
        raise LabelGenerationError(f"unsupported generation task IDs: {ids}")
    if set(ids) != set(source_semantic_hashes):
        raise LabelGenerationError(
            "generation task IDs and source semantic hashes differ"
        )
    if any(
        type(task_id) is not int
        or not isinstance(value, str)
        or _SHA256.fullmatch(value) is None
        for task_id, value in source_semantic_hashes.items()
    ):
        raise LabelGenerationError("source semantic hash mapping is invalid")
    for task in ordered:
        observed_hash = task_sha256(task)
        expected_hash = source_semantic_hashes[task.id]
        if observed_hash != expected_hash:
            raise LabelGenerationError(
                f"task {task.id} semantic hash differs from the source manifest"
            )

    dtype = getattr(torch_module, selection.dtype)
    loaded = None
    model = None
    loading_info = None
    input_weight = None
    output_weight = None
    generate_round = None
    try:
        try:
            loaded = model_loader(
                str(verified.snapshot_path),
                local_files_only=True,
                token=False,
                trust_remote_code=False,
                use_safetensors=True,
                weights_only=True,
                torch_dtype=dtype,
                attn_implementation="eager",
                output_loading_info=True,
            )
        except Exception as error:
            raise LabelGenerationError(
                f"verified model load failed: {type(error).__name__}"
            ) from None
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise LabelGenerationError("model loader did not return loading information")
        model, loading_info = loaded
        loaded = None
        loading_counts = _validate_loading_info(loading_info)
        model.eval()
        model.to(selection.device)
        _synchronize(torch_module, selection)

        model_class = type(model).__name__
        if model_class != EXPECTED_MODEL_CLASS:
            raise LabelGenerationError(
                f"model class mismatch: expected={EXPECTED_MODEL_CLASS}, "
                f"observed={model_class}"
            )
        parameter_count = int(model.num_parameters())
        if (
            expected_parameter_count is not None
            and parameter_count != expected_parameter_count
        ):
            raise LabelGenerationError(
                "runtime parameter count mismatch: "
                f"expected={expected_parameter_count}, observed={parameter_count}"
            )
        devices, dtypes = _model_placement(model)
        if devices != (selection.device,) or dtypes != (selection.dtype,):
            raise LabelGenerationError(
                f"model placement mismatch: devices={devices}, dtypes={dtypes}"
            )
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        tied = input_weight is output_weight
        if not tied:
            raise LabelGenerationError("input and output embeddings are not tied")

        def generate_round(
            messages: Sequence[Mapping[str, str]],
            tools: Sequence[Mapping[str, Any]],
            task_id: int,
            round_index: int,
        ) -> GeneratedRound:
            return _generate_round(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                tools=tools,
                task_id=task_id,
                round_index=round_index,
                selection=selection,
                torch_module=torch_module,
            )

        observations: list[LabelObservation] = []
        for task in ordered:
            _seed_task(torch_module, selection)
            observations.append(
                observe_task(
                    task,
                    source_semantic_sha256=source_semantic_hashes[task.id],
                    generate_round=generate_round,
                )
            )

        runtime_summary = LabelModelRuntimeSummary(
            model_class=model_class,
            runtime_parameter_count=parameter_count,
            input_output_embeddings_tied=tied,
            model_memory_footprint_bytes=int(model.get_memory_footprint()),
            parameter_devices=devices,
            floating_parameter_dtypes=dtypes,
            loading_info_counts=loading_counts,
        )
        return LabelGenerationRun(
            observations=tuple(observations),
            model_runtime=runtime_summary,
        )
    finally:
        # The nested callback closes over the model.  Drop it before clearing
        # model aliases so that the MPS allocator can release the full storage.
        generate_round = None
        output_weight = None
        input_weight = None
        loading_info = None
        loaded = None
        model = None
        gc.collect()
        if selection.device == "mps" and hasattr(torch_module, "mps"):
            _synchronize(torch_module, selection)
            torch_module.mps.empty_cache()
            _synchronize(torch_module, selection)


def build_label_report(
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    dataset_manifest: Mapping[str, Any],
    tokenization: LabelTokenizationSummary,
    selection: RuntimeSelection,
    run: LabelGenerationRun,
) -> dict[str, Any]:
    observations = tuple(sorted(run.observations, key=lambda item: item.task_id))
    run_ids = [item.task_id for item in observations]
    source_ids = list(_dataset_row_contracts(dataset_manifest))
    report = {
        "report_version": 1,
        "status": "success",
        "scope": (
            "phase1d-local-behavioral-no-tool-labels"
            if run_ids == source_ids
            else "phase1d-local-behavioral-no-tool-label-subset"
        ),
        "model": {
            "repo_id": EXPECTED_MODEL_REPO,
            "revision": EXPECTED_MODEL_REVISION,
            "manifest_sha256": sha256_file(model_manifest_path),
        },
        "dataset": {
            "manifest_sha256": sha256_file(dataset_manifest_path),
            "semantic_rows_sha256": dataset_manifest["selection"][
                "semantic_rows_sha256"
            ],
            "source_selected_ids": source_ids,
            "run_ids": run_ids,
        },
        "protocol": {
            "name": PROTOCOL_NAME,
            "config_sha256": sha256_file(label_protocol_path),
            "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
            "initial_tokenization_sha256": tokenization.aggregate_sha256,
        },
        "runtime": selection.to_dict(),
        "model_runtime": run.model_runtime.to_dict(),
        "observations": [item.to_dict() for item in observations],
        "summary": summarize_observations(observations),
        "persistence": dict(PERSISTENCE_FLAGS),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }
    validate_persisted_report_safety(report)
    return report


def verify_label_report(
    path: Path,
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    expected_run_ids: Sequence[int] = EXPECTED_SELECTED_IDS,
) -> Mapping[str, Any]:
    """Strictly verify a fixed-source full or explicit subset report."""

    expected_ids = tuple(expected_run_ids)
    if (
        not expected_ids
        or len(expected_ids) != len(set(expected_ids))
        or tuple(sorted(expected_ids)) != expected_ids
        or any(type(task_id) is not int for task_id in expected_ids)
        or any(task_id not in EXPECTED_SELECTED_IDS for task_id in expected_ids)
    ):
        raise LabelArtifactError(f"invalid expected report IDs: {expected_ids}")

    if not path.is_file():
        raise LabelArtifactError(f"label report is missing: {path}")
    report = load_strict_json(path)
    if not isinstance(report, dict):
        raise LabelArtifactError("label report must be a JSON object")
    validate_persisted_report_safety(report)
    require_exact_keys(
        report,
        {
            "report_version",
            "status",
            "scope",
            "model",
            "dataset",
            "protocol",
            "runtime",
            "model_runtime",
            "observations",
            "summary",
            "persistence",
            "excluded_scopes",
        },
        "label report",
    )
    expected_header = {
        "report_version": 1,
        "status": "success",
        "scope": (
            "phase1d-local-behavioral-no-tool-labels"
            if expected_ids == EXPECTED_SELECTED_IDS
            else "phase1d-local-behavioral-no-tool-label-subset"
        ),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }
    if not _canonical_equal(
        {key: report.get(key) for key in expected_header}, expected_header
    ):
        raise LabelArtifactError("label report header differs")

    protocol_config = load_strict_json(label_protocol_path)
    dataset_manifest = load_strict_json(dataset_manifest_path)
    if not isinstance(protocol_config, dict) or not isinstance(dataset_manifest, dict):
        raise LabelArtifactError("tracked protocol and dataset manifest must be objects")
    rows = _dataset_row_contracts(dataset_manifest)

    require_exact_keys(
        report.get("model"),
        {"repo_id", "revision", "manifest_sha256"},
        "report.model",
    )
    expected_model = {
        "repo_id": EXPECTED_MODEL_REPO,
        "revision": EXPECTED_MODEL_REVISION,
        "manifest_sha256": sha256_file(model_manifest_path),
    }
    if not _canonical_equal(report["model"], expected_model):
        raise LabelArtifactError("label report model contract differs")

    require_exact_keys(
        report.get("dataset"),
        {
            "manifest_sha256",
            "semantic_rows_sha256",
            "source_selected_ids",
            "run_ids",
        },
        "report.dataset",
    )
    expected_dataset = {
        "manifest_sha256": sha256_file(dataset_manifest_path),
        "semantic_rows_sha256": dataset_manifest["selection"][
            "semantic_rows_sha256"
        ],
        "source_selected_ids": list(EXPECTED_SELECTED_IDS),
        "run_ids": list(expected_ids),
    }
    if not _canonical_equal(report["dataset"], expected_dataset):
        raise LabelArtifactError("label report dataset contract differs")

    initial_contract = protocol_config.get("initial_tokenization")
    if not isinstance(initial_contract, Mapping):
        raise LabelArtifactError("label protocol lacks initial tokenization")
    require_exact_keys(
        report.get("protocol"),
        {
            "name",
            "config_sha256",
            "phase1c_protocol_sha256",
            "initial_tokenization_sha256",
        },
        "report.protocol",
    )
    expected_protocol = {
        "name": PROTOCOL_NAME,
        "config_sha256": sha256_file(label_protocol_path),
        "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
        "initial_tokenization_sha256": initial_contract.get("aggregate_sha256"),
    }
    if not _canonical_equal(report["protocol"], expected_protocol):
        raise LabelArtifactError("label report protocol contract differs")

    runtime = report.get("runtime")
    _validate_runtime(runtime)
    _validate_model_runtime(report.get("model_runtime"), runtime)

    initial_by_id = {
        item["task_id"]: item
        for item in initial_contract.get("selected", [])
        if isinstance(item, Mapping)
    }
    raw_observations = report.get("observations")
    if not isinstance(raw_observations, list):
        raise LabelArtifactError("report observations must be an array")
    observations = tuple(
        _decode_observation(value, rows=rows, initial_by_id=initial_by_id)
        for value in raw_observations
    )
    if tuple(item.task_id for item in observations) != expected_ids:
        raise LabelArtifactError("report observation IDs/order differ")
    expected_summary = summarize_observations(observations)
    if not _canonical_equal(report.get("summary"), expected_summary):
        raise LabelArtifactError("label report summary differs from observations")
    return report


def source_semantic_hashes(
    dataset_manifest: Mapping[str, Any],
    task_ids: Sequence[int],
) -> dict[int, str]:
    rows = _dataset_row_contracts(dataset_manifest)
    requested = tuple(task_ids)
    if (
        len(requested) != len(set(requested))
        or any(type(item) is not int for item in requested)
        or any(item not in rows for item in requested)
    ):
        raise LabelProtocolMismatchError(f"invalid requested label IDs: {requested}")
    return {task_id: rows[task_id][1] for task_id in requested}


def _generate_round(
    *,
    model: Any,
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[Mapping[str, Any]],
    task_id: int,
    round_index: int,
    selection: RuntimeSelection,
    torch_module: Any,
) -> GeneratedRound:
    encoded = None
    input_ids = None
    attention_mask = None
    generated = None
    sequences = None
    suffix = None
    try:
        try:
            encoded = tokenizer.apply_chat_template(
                list(messages),
                tools=list(tools),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception as error:
            raise LabelGenerationError(
                f"task {task_id} round {round_index} rendering failed: "
                f"{type(error).__name__}"
            ) from None
        if not isinstance(encoded, Mapping):
            raise LabelGenerationError("tokenizer tensor output must be a mapping")
        input_ids = encoded.get("input_ids")
        attention_mask = encoded.get("attention_mask")
        if input_ids is None or attention_mask is None:
            raise LabelGenerationError("tokenizer tensor output lacks required tensors")
        if input_ids.ndim != 2 or tuple(input_ids.shape) != tuple(attention_mask.shape):
            raise LabelGenerationError("generation input tensor shapes differ")
        if (
            input_ids.dtype != torch_module.long
            or attention_mask.dtype != torch_module.long
        ):
            raise LabelGenerationError(
                "generation input IDs and attention mask must be int64 tensors"
            )
        if input_ids.shape[0] != 1:
            raise LabelGenerationError("generation batch size must be one")
        input_count = int(input_ids.shape[1])
        if not (1 <= input_count <= MAX_PROMPT_TOKENS_PER_ROUND):
            raise LabelGenerationError(
                f"task {task_id} round {round_index} context exceeds cap"
            )
        input_values = input_ids[0].tolist()
        attention_values = attention_mask[0].tolist()
        if any(type(value) is not int for value in input_values):
            raise LabelGenerationError("generation input IDs must be integers")
        if any(type(value) is not int or value != 1 for value in attention_values):
            raise LabelGenerationError(
                "generation attention mask must contain only ones"
            )
        input_hash = sha256_bytes(canonical_json_bytes(input_values))
        input_ids = input_ids.to(selection.device)
        attention_mask = attention_mask.to(selection.device)

        try:
            with torch_module.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    num_beams=1,
                    num_return_sequences=1,
                    max_new_tokens=MAX_NEW_TOKENS,
                    use_cache=True,
                    output_scores=False,
                    output_logits=False,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict_in_generate=True,
                    eos_token_id=list(EXPECTED_EOS_TOKEN_IDS),
                    pad_token_id=EXPECTED_PAD_TOKEN_ID,
                    logits_to_keep=1,
                )
            _synchronize(torch_module, selection)
        except Exception as error:
            raise LabelGenerationError(
                f"task {task_id} round {round_index} generation failed: "
                f"{type(error).__name__}"
            ) from None
        sequences = getattr(generated, "sequences", None)
        if sequences is None or sequences.ndim != 2 or sequences.shape[0] != 1:
            raise LabelGenerationError("generation output lacks one sequence")
        if int(sequences.shape[1]) < input_count or not bool(
            torch_module.equal(sequences[0, :input_count], input_ids[0])
        ):
            raise LabelGenerationError("generation output does not preserve the input prefix")
        suffix = sequences[0, input_count:]
        suffix_values = [int(value) for value in suffix.tolist()]
        generated_count = len(suffix_values)
        if generated_count > MAX_NEW_TOKENS:
            raise LabelGenerationError("generation exceeded the fixed token limit")
        if not suffix_values:
            finish_reason = "empty"
        elif suffix_values[-1] in EXPECTED_EOS_TOKEN_IDS:
            finish_reason = "eos"
        elif generated_count >= MAX_NEW_TOKENS:
            finish_reason = "length_limit"
        else:
            finish_reason = "stopped"
        decode_values = (
            suffix_values[:-1]
            if finish_reason == "eos"
            else suffix_values
        )
        try:
            decoded = tokenizer.decode(
                decode_values,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except Exception as error:
            raise LabelGenerationError(
                f"task {task_id} round {round_index} decode failed: "
                f"{type(error).__name__}"
            ) from None

        return GeneratedRound(
            decoded_text=decoded,
            input_token_count=input_count,
            input_ids_sha256=input_hash,
            generated_token_count=generated_count,
            generated_token_ids_sha256=sha256_bytes(
                canonical_json_bytes(suffix_values)
            ),
            finish_reason=finish_reason,
            cache_returned=getattr(generated, "past_key_values", None) is not None,
            scores_returned=getattr(generated, "scores", None) is not None,
            logits_returned=getattr(generated, "logits", None) is not None,
            hidden_states_returned=(
                getattr(generated, "hidden_states", None) is not None
            ),
            attentions_returned=getattr(generated, "attentions", None) is not None,
        )
    finally:
        suffix = None
        sequences = None
        generated = None
        attention_mask = None
        input_ids = None
        encoded = None


def _dataset_row_contracts(
    dataset_manifest: Mapping[str, Any],
) -> dict[int, tuple[str, str]]:
    try:
        selection = dataset_manifest["selection"]
        selected_ids = selection["selected_ids"]
        selected_rows = selection["selected_rows"]
    except (KeyError, TypeError) as error:
        raise LabelProtocolMismatchError("dataset selection contract is missing") from error
    if (
        not _canonical_equal(selected_ids, list(EXPECTED_SELECTED_IDS))
        or not isinstance(selected_rows, list)
    ):
        raise LabelProtocolMismatchError("dataset selected IDs differ")
    rows: dict[int, tuple[str, str]] = {}
    for value in selected_rows:
        if not isinstance(value, Mapping) or set(value) != {
            "id",
            "difficulty",
            "semantic_sha256",
        }:
            raise LabelProtocolMismatchError("dataset selected-row contract differs")
        task_id = value["id"]
        difficulty = value["difficulty"]
        semantic_hash = value["semantic_sha256"]
        if (
            type(task_id) is not int
            or difficulty not in {"easy", "medium", "hard"}
            or not isinstance(semantic_hash, str)
            or _SHA256.fullmatch(semantic_hash) is None
            or task_id in rows
        ):
            raise LabelProtocolMismatchError("invalid dataset selected-row metadata")
        rows[task_id] = (difficulty, semantic_hash)
    if list(rows) != list(EXPECTED_SELECTED_IDS):
        raise LabelProtocolMismatchError("dataset selected-row order differs")
    return rows


def _extract_flat_token_lists(
    encoded: Mapping[str, Any], task_id: int
) -> tuple[list[int], list[int]]:
    if not isinstance(encoded, Mapping):
        raise LabelInputError(f"task {task_id} tokenizer output must be a mapping")
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        not isinstance(input_ids, list)
        or not isinstance(attention_mask, list)
        or not all(type(item) is int for item in input_ids)
        or not all(type(item) is int for item in attention_mask)
    ):
        raise LabelInputError(f"task {task_id} tokenizer output is not flat integer lists")
    if any(item != 1 for item in attention_mask):
        raise LabelInputError(f"task {task_id} attention mask must contain only ones")
    return list(input_ids), list(attention_mask)


def _validate_loading_info(loading_info: Any) -> dict[str, int]:
    if not isinstance(loading_info, Mapping):
        raise LabelGenerationError("loading information must be an object")
    keys = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    counts: dict[str, int] = {}
    for key in keys:
        value = loading_info.get(key)
        if not isinstance(value, list):
            raise LabelGenerationError(f"loading information {key} must be an array")
        counts[key] = len(value)
    if any(counts.values()):
        raise LabelGenerationError(f"model loading information is not empty: {counts}")
    return {key: counts[key] for key in sorted(counts)}


def _model_placement(model: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    devices = tuple(sorted({parameter.device.type for parameter in model.parameters()}))
    dtypes = tuple(
        sorted(
            {
                str(parameter.dtype).removeprefix("torch.")
                for parameter in model.parameters()
                if parameter.is_floating_point()
            }
        )
    )
    return devices, dtypes


def _seed_task(torch_module: Any, selection: RuntimeSelection) -> None:
    torch_module.manual_seed(GENERATION_SEED)
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        torch_module.mps.manual_seed(GENERATION_SEED)


def _synchronize(torch_module: Any, selection: RuntimeSelection) -> None:
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        torch_module.mps.synchronize()


def _validate_runtime(value: Any) -> None:
    require_exact_keys(value, {"device", "dtype", "reason"}, "report.runtime")
    if value["device"] == "mps":
        if (value["dtype"], value["reason"]) != ("float16", "mps_available"):
            raise LabelArtifactError("MPS runtime contract differs")
    elif value["device"] == "cpu":
        if value["dtype"] != "float32" or value["reason"] not in {
            "mps_backend_absent",
            "mps_not_built",
            "mps_not_available",
            "mps_capabilities_inconsistent",
        }:
            raise LabelArtifactError("CPU runtime contract differs")
    else:
        raise LabelArtifactError("unsupported label report device")


def _validate_model_runtime(value: Any, runtime: Mapping[str, Any]) -> None:
    expected_keys = {
        "model_class",
        "runtime_parameter_count",
        "input_output_embeddings_tied",
        "model_memory_footprint_bytes",
        "parameter_devices",
        "floating_parameter_dtypes",
        "loading_info_counts",
        "attention_implementation",
        "cache_requested",
        "output_scores_requested",
        "output_logits_requested",
        "output_hidden_states_requested",
        "output_attentions_requested",
        "silent_device_fallback",
    }
    require_exact_keys(value, expected_keys, "report.model_runtime")
    bytes_per_parameter = 2 if runtime["dtype"] == "float16" else 4
    expected = {
        "model_class": EXPECTED_MODEL_CLASS,
        "runtime_parameter_count": EXPECTED_PARAMETER_COUNT,
        "input_output_embeddings_tied": True,
        "model_memory_footprint_bytes": EXPECTED_PARAMETER_COUNT
        * bytes_per_parameter
        + 256,
        "parameter_devices": [runtime["device"]],
        "floating_parameter_dtypes": [runtime["dtype"]],
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "attention_implementation": "eager",
        "cache_requested": True,
        "output_scores_requested": False,
        "output_logits_requested": False,
        "output_hidden_states_requested": False,
        "output_attentions_requested": False,
        "silent_device_fallback": False,
    }
    if not _canonical_equal(value, expected):
        raise LabelArtifactError("label report model runtime differs")


def _decode_observation(
    value: Any,
    *,
    rows: Mapping[int, tuple[str, str]],
    initial_by_id: Mapping[int, Mapping[str, Any]],
) -> LabelObservation:
    require_exact_keys(
        value,
        {
            "task_id",
            "difficulty",
            "source_semantic_sha256",
            "status",
            "derived_tool_necessary",
            "terminal_reason",
            "rounds",
            "rejected_tool_call_attempts",
            "format_failures",
            "ambiguous_actions",
            "terminal_failures",
            "executed_tool_calls",
        },
        "observation",
    )
    task_id = value["task_id"]
    if type(task_id) is not int or task_id not in rows:
        raise LabelArtifactError(f"unexpected observation task ID: {task_id}")
    if (
        not isinstance(value["difficulty"], str)
        or not isinstance(value["source_semantic_sha256"], str)
        or (value["difficulty"], value["source_semantic_sha256"])
        != rows[task_id]
    ):
        raise LabelArtifactError(f"task {task_id} source metadata differs")
    rounds_value = value["rounds"]
    if not isinstance(rounds_value, list) or not (1 <= len(rounds_value) <= MAX_ROUNDS):
        raise LabelArtifactError(f"task {task_id} round count differs")
    rounds: list[RoundObservation] = []
    for index, round_value in enumerate(rounds_value, start=1):
        require_exact_keys(
            round_value,
            {
                "round_index",
                "input_token_count",
                "input_ids_sha256",
                "generated_token_count",
                "generated_token_ids_sha256",
                "finish_reason",
                "parse_kind",
                "reason_code",
                "cache_returned",
                "scores_returned",
                "logits_returned",
                "hidden_states_returned",
                "attentions_returned",
            },
            f"task {task_id} round",
        )
        if type(round_value["round_index"]) is not int or round_value["round_index"] != index:
            raise LabelArtifactError(f"task {task_id} round indices differ")
        if type(round_value["input_token_count"]) is not int or not (
            1
            <= round_value["input_token_count"]
            <= MAX_PROMPT_TOKENS_PER_ROUND
        ):
            raise LabelArtifactError(f"task {task_id} input token count differs")
        if (
            not isinstance(round_value["input_ids_sha256"], str)
            or _SHA256.fullmatch(round_value["input_ids_sha256"]) is None
        ):
            raise LabelArtifactError(f"task {task_id} input hash is invalid")
        if type(round_value["generated_token_count"]) is not int or not (
            0 <= round_value["generated_token_count"] <= MAX_NEW_TOKENS
        ):
            raise LabelArtifactError(f"task {task_id} output token count differs")
        if (
            not isinstance(round_value["generated_token_ids_sha256"], str)
            or _SHA256.fullmatch(round_value["generated_token_ids_sha256"])
            is None
        ):
            raise LabelArtifactError(f"task {task_id} output token hash is invalid")
        if not isinstance(round_value["finish_reason"], str) or round_value[
            "finish_reason"
        ] not in {
            "eos",
            "stopped",
            "empty",
            "length_limit",
        }:
            raise LabelArtifactError(f"task {task_id} finish reason differs")
        if not isinstance(round_value["parse_kind"], str) or round_value[
            "parse_kind"
        ] not in {
            "final",
            "tool_call",
            "format_failure",
            "ambiguous",
            "failure",
        }:
            raise LabelArtifactError(f"task {task_id} parse kind differs")
        if not isinstance(round_value["reason_code"], str):
            raise LabelArtifactError(f"task {task_id} parse reason type differs")
        allowed_reason_codes = {
            "final": {"valid_numeric_box"},
            "tool_call": {"valid_rejected_tool_call"},
            "format_failure": {
                "malformed_tool_call",
                "unclosed_box",
                "missing_box",
                "non_numeric_box",
                "invalid_decimal",
                "non_finite_decimal",
                "unexpected_control_token",
            },
            "ambiguous": {
                "tool_and_final_both_present",
                "multiple_boxed_values",
            },
            "failure": {
                "length_limit",
                "decoded_text_too_large",
                "unexpected_stop",
            },
        }
        if round_value["reason_code"] not in allowed_reason_codes[
            round_value["parse_kind"]
        ]:
            raise LabelArtifactError(f"task {task_id} parse reason differs")
        if round_value["finish_reason"] == "length_limit":
            if (
                round_value["generated_token_count"] != MAX_NEW_TOKENS
                or round_value["parse_kind"] != "failure"
                or round_value["reason_code"] != "length_limit"
            ):
                raise LabelArtifactError(f"task {task_id} length-limit evidence differs")
        elif round_value["finish_reason"] == "stopped":
            if (
                round_value["generated_token_count"] >= MAX_NEW_TOKENS
                or round_value["parse_kind"] != "failure"
                or round_value["reason_code"] != "unexpected_stop"
            ):
                raise LabelArtifactError(f"task {task_id} stopped evidence differs")
        elif round_value["finish_reason"] == "empty":
            if (
                round_value["generated_token_count"] != 0
                or round_value["generated_token_ids_sha256"]
                != EMPTY_TOKEN_IDS_SHA256
                or round_value["parse_kind"] != "format_failure"
                or round_value["reason_code"] != "missing_box"
            ):
                raise LabelArtifactError(f"task {task_id} empty generation differs")
        elif round_value["generated_token_count"] == 0:
            raise LabelArtifactError(f"task {task_id} non-empty finish has zero tokens")
        for flag in (
            "cache_returned",
            "scores_returned",
            "logits_returned",
            "hidden_states_returned",
            "attentions_returned",
        ):
            if type(round_value[flag]) is not bool:
                raise LabelArtifactError(f"task {task_id} {flag} differs")
        if (
            round_value["scores_returned"]
            or round_value["logits_returned"]
            or round_value["hidden_states_returned"]
            or round_value["attentions_returned"]
        ):
            raise LabelArtifactError(f"task {task_id} returned excluded tensors")
        if not round_value["cache_returned"]:
            raise LabelArtifactError(f"task {task_id} did not return the requested cache")
        if index == 1:
            expected_initial = initial_by_id.get(task_id)
            if not isinstance(expected_initial, Mapping) or (
                round_value["input_token_count"],
                round_value["input_ids_sha256"],
                value["source_semantic_sha256"],
            ) != (
                expected_initial.get("token_count"),
                expected_initial.get("input_ids_sha256"),
                expected_initial.get("source_semantic_sha256"),
            ):
                raise LabelArtifactError(f"task {task_id} initial token contract differs")
        rounds.append(RoundObservation(**round_value))

    for non_terminal in rounds[:-1]:
        if non_terminal.parse_kind not in {
            "tool_call",
            "format_failure",
            "ambiguous",
        }:
            raise LabelArtifactError(
                f"task {task_id} has an impossible non-terminal transition"
            )

    status = value["status"]
    label = value["derived_tool_necessary"]
    terminal = value["terminal_reason"]
    if not isinstance(status, str) or not isinstance(terminal, str):
        raise LabelArtifactError(f"task {task_id} decision types differ")
    if status == "correct":
        if (
            type(label) is not int
            or label != 0
            or terminal != "exact_match"
            or rounds[-1].parse_kind != "final"
        ):
            raise LabelArtifactError(f"task {task_id} correct decision differs")
    elif status == "wrong_value":
        if (
            type(label) is not int
            or label != 1
            or terminal != "numeric_mismatch"
            or rounds[-1].parse_kind != "final"
        ):
            raise LabelArtifactError(f"task {task_id} wrong decision differs")
    elif status == "unresolved":
        expected_terminal = (
            "tool_attempt_round_limit"
            if rounds[-1].parse_kind == "tool_call"
            else rounds[-1].reason_code
        )
        if (
            label is not None
            or rounds[-1].parse_kind == "final"
            or terminal != expected_terminal
        ):
            raise LabelArtifactError(f"task {task_id} unresolved decision differs")
        if (
            rounds[-1].parse_kind
            in {"tool_call", "format_failure", "ambiguous"}
            and len(rounds) != MAX_ROUNDS
        ):
            raise LabelArtifactError(
                f"task {task_id} stopped before exhausting its retry budget"
            )
    else:
        raise LabelArtifactError(f"task {task_id} status differs")

    rejected = value["rejected_tool_call_attempts"]
    formats = value["format_failures"]
    ambiguous = value["ambiguous_actions"]
    terminal_failures = value["terminal_failures"]
    counts = (rejected, formats, ambiguous, terminal_failures)
    if any(type(item) is not int or item < 0 for item in counts):
        raise LabelArtifactError(f"task {task_id} event counts differ")
    if rejected != sum(item.parse_kind == "tool_call" for item in rounds):
        raise LabelArtifactError(f"task {task_id} rejected-tool count differs")
    if formats != sum(item.parse_kind == "format_failure" for item in rounds):
        raise LabelArtifactError(f"task {task_id} format-failure count differs")
    if ambiguous != sum(item.parse_kind == "ambiguous" for item in rounds):
        raise LabelArtifactError(f"task {task_id} ambiguous-action count differs")
    if terminal_failures != sum(item.parse_kind == "failure" for item in rounds):
        raise LabelArtifactError(f"task {task_id} terminal-failure count differs")
    if type(value["executed_tool_calls"]) is not int or value["executed_tool_calls"] != 0:
        raise LabelArtifactError(f"task {task_id} executed a tool")

    return LabelObservation(
        task_id=task_id,
        difficulty=value["difficulty"],
        source_semantic_sha256=value["source_semantic_sha256"],
        status=status,
        derived_tool_necessary=label,
        terminal_reason=terminal,
        rounds=tuple(rounds),
        rejected_tool_call_attempts=rejected,
        format_failures=formats,
        ambiguous_actions=ambiguous,
        terminal_failures=terminal_failures,
        executed_tool_calls=0,
    )
