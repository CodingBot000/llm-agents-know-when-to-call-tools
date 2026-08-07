"""Qwen3 runtime primitives for sharded probe-data materialization.

This module is intentionally separate from the evidence-bound Phase 1-D and
Phase 1-E implementations.  It performs no artifact I/O: callers own shard
checkpointing, provenance manifests, and final assembly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import os
import re
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.evaluation import probe_materialization_protocol as protocol
from agent_tool_reliability.models.provenance import (
    VerifiedModelSnapshot,
    canonical_json_bytes,
    sha256_bytes,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection


EXPECTED_MODEL_CLASS = "Qwen3ForCausalLM"
EXPECTED_BASE_MODEL_CLASS = "Qwen3Model"
EXPECTED_PARAMETER_COUNT = 1_720_574_976
EXPECTED_LAYER_COUNT = 29
EXPECTED_HIDDEN_SIZE = 2_048
EXPECTED_VOCAB_SIZE = 151_936
EXPECTED_EOS_TOKEN_IDS = (151645, 151643)
EXPECTED_PAD_TOKEN_ID = 151643

# Keep the runtime and state machine on one public protocol contract.  These
# caps never truncate; exceeding either prompt cap is a hard failure.
MAX_INITIAL_INPUT_TOKENS = protocol.MAX_INITIAL_INPUT_TOKENS
MAX_PROMPT_TOKENS_PER_ROUND = protocol.MAX_PROMPT_TOKENS_PER_ROUND
MAX_NEW_TOKENS = protocol.MAX_NEW_TOKENS
MAX_ROUNDS = protocol.MAX_ROUNDS

_SHA256 = re.compile(r"[0-9a-f]{64}")


class ProbeMaterializationRuntimeError(RuntimeError):
    """A tokenizer, model, or runtime invariant failed."""


class ProbeMaterializationInputError(ProbeMaterializationRuntimeError):
    """A label or feature prompt differs from the frozen input contract."""


class ProbeMaterializationGenerationError(
    ProbeMaterializationRuntimeError,
    protocol.ProbeMaterializationGenerationError,
):
    """Label generation failed and must not be converted to a label."""


class ProbeMaterializationFeatureError(ProbeMaterializationRuntimeError):
    """Last-input hidden-state extraction failed."""


@dataclass(frozen=True, slots=True)
class ProbeInputItem:
    task_id: int
    source_semantic_sha256: str
    token_count: int
    last_token_index: int
    last_token_id: int
    input_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProbeInputSummary:
    kind: str
    selected: tuple[ProbeInputItem, ...]
    aggregate_sha256: str
    total_tokens: int
    min_tokens: int
    max_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "selected": [item.to_dict() for item in self.selected],
            "aggregate_sha256": self.aggregate_sha256,
            "total_tokens": self.total_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True, slots=True)
class ProbeInputPair:
    label: ProbeInputSummary
    feature: ProbeInputSummary

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label.to_dict(), "feature": self.feature.to_dict()}


@dataclass(frozen=True, slots=True)
class ProbeTaskRuntime:
    task_id: int
    elapsed_seconds: float
    input_tokens: int
    generated_tokens: int
    rounds: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProbeModelRuntime:
    model_class: str
    base_model_class: str | None
    runtime_parameter_count: int
    input_output_embeddings_tied: bool
    model_memory_footprint_bytes: int
    parameter_devices: tuple[str, ...]
    floating_parameter_dtypes: tuple[str, ...]
    loading_info_counts: Mapping[str, int]
    checkpoint_load_seconds: float
    device_transfer_seconds: float
    attention_implementation: str = "eager"
    silent_device_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["parameter_devices"] = list(self.parameter_devices)
        value["floating_parameter_dtypes"] = list(
            self.floating_parameter_dtypes
        )
        return value


@dataclass(frozen=True, slots=True)
class ProbeLabelGenerationRun:
    observations: tuple[Any, ...]
    task_runtime: tuple[ProbeTaskRuntime, ...]
    model_runtime: ProbeModelRuntime


@dataclass(frozen=True, slots=True)
class ProbeHiddenObservation:
    task_id: int
    environment: str
    difficulty: str
    source_semantic_sha256: str
    input_token_count: int
    last_token_index: int
    last_token_id: int
    input_ids_sha256: str
    feature_shape: tuple[int, int]
    feature_values_sha256: str
    all_finite: bool
    any_nonzero: bool

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["feature_shape"] = list(self.feature_shape)
        return value


@dataclass(frozen=True, slots=True)
class ProbeHiddenExtractionRun:
    hidden_states: Any
    task_ids: Any
    input_token_counts: Any
    layer_indices: Any
    observations: tuple[ProbeHiddenObservation, ...]
    task_runtime: tuple[ProbeTaskRuntime, ...]
    model_runtime: ProbeModelRuntime


def tokenize_probe_label_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
) -> ProbeInputSummary:
    """Tokenize arbitrary validated tasks under the no-tool label prompt."""

    return _tokenize_inputs(tokenizer, tasks, kind="label")


def tokenize_probe_feature_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
) -> ProbeInputSummary:
    """Tokenize arbitrary validated tasks under the neutral feature prompt."""

    return _tokenize_inputs(tokenizer, tasks, kind="feature")


def tokenize_probe_materialization_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
) -> ProbeInputPair:
    """Derive independent label and feature token contracts for the same rows."""

    ordered = _ordered_tasks(tasks)
    return ProbeInputPair(
        label=_tokenize_inputs(tokenizer, ordered, kind="label"),
        feature=_tokenize_inputs(tokenizer, ordered, kind="feature"),
    )


def run_qwen_probe_label_generation(
    *,
    verified: VerifiedModelSnapshot,
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    source_semantic_hashes: Mapping[int, str],
    tokenization: ProbeInputSummary,
    selection: RuntimeSelection,
    expected_parameter_count: int | None = EXPECTED_PARAMETER_COUNT,
    model_loader: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> ProbeLabelGenerationRun:
    """Load Qwen3 once and create behavioral labels for one supplied shard."""

    if torch_module is None:
        import torch as torch_module
    if model_loader is None:
        from transformers import AutoModelForCausalLM

        model_loader = AutoModelForCausalLM.from_pretrained
    _require_no_mps_fallback(selection)
    ordered = _validate_run_inputs(
        tokenizer=tokenizer,
        tasks=tasks,
        source_semantic_hashes=source_semantic_hashes,
        tokenization=tokenization,
        kind="label",
    )
    _validate_initial_tensor_inputs(
        tokenizer=tokenizer,
        tasks=ordered,
        tokenization=tokenization,
        kind="label",
        torch_module=torch_module,
    )

    dtype = getattr(torch_module, selection.dtype, None)
    if dtype is None:
        raise ProbeMaterializationGenerationError(
            f"runtime dtype is unavailable: {selection.dtype}"
        )
    loaded = None
    model = None
    loading_info = None
    input_weight = None
    output_weight = None
    generate_round = None
    try:
        model, loading_info, load_seconds = _load_model(
            verified=verified,
            dtype=dtype,
            model_loader=model_loader,
            error_type=ProbeMaterializationGenerationError,
        )
        loaded = model
        loading_counts = _validate_loading_info(
            loading_info, ProbeMaterializationGenerationError
        )
        transfer_started = perf_counter()
        transfer_error = None
        try:
            model.eval()
            model.to(selection.device)
            _synchronize(torch_module, selection)
        except Exception as error:
            # Raise after leaving the handler.  Otherwise Python keeps the
            # original backend traceback (and its model references) as the
            # new exception's suppressed __context__.
            transfer_error = type(error).__name__
        if transfer_error is not None:
            raise ProbeMaterializationGenerationError(
                f"model device transfer failed: {transfer_error}"
            ) from None
        transfer_seconds = perf_counter() - transfer_started
        runtime, input_weight, output_weight = _validate_model_runtime(
            model=model,
            selection=selection,
            expected_parameter_count=expected_parameter_count,
            expected_model_class=EXPECTED_MODEL_CLASS,
            expected_base_model_class=None,
            loading_counts=loading_counts,
            load_seconds=load_seconds,
            transfer_seconds=transfer_seconds,
            error_type=ProbeMaterializationGenerationError,
        )
        token_by_id = {item.task_id: item for item in tokenization.selected}
        active_expected: ProbeInputItem | None = None

        def generate_round(
            messages: Sequence[Mapping[str, str]],
            tools: Sequence[Mapping[str, Any]],
            task_id: int,
            round_index: int,
        ) -> Any:
            expected = active_expected if round_index == 1 else None
            return _generate_round(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                tools=tools,
                task_id=task_id,
                round_index=round_index,
                expected_input=expected,
                selection=selection,
                torch_module=torch_module,
            )

        observations: list[Any] = []
        task_runtime: list[ProbeTaskRuntime] = []
        for task in ordered:
            active_expected = token_by_id[task.id]
            _seed_task(torch_module, selection)
            started = perf_counter()
            try:
                observation = protocol.observe_task(
                    task,
                    source_semantic_sha256=source_semantic_hashes[task.id],
                    generate_round=generate_round,
                )
            except ProbeMaterializationRuntimeError:
                raise
            except Exception as error:
                raise ProbeMaterializationGenerationError(
                    f"task {task.id} label state machine failed: "
                    f"{type(error).__name__}"
                ) from None
            elapsed = perf_counter() - started
            rounds = tuple(getattr(observation, "rounds", ()))
            observations.append(observation)
            task_runtime.append(
                ProbeTaskRuntime(
                    task_id=task.id,
                    elapsed_seconds=round(elapsed, 6),
                    input_tokens=sum(
                        int(getattr(item, "input_token_count")) for item in rounds
                    ),
                    generated_tokens=sum(
                        int(getattr(item, "generated_token_count")) for item in rounds
                    ),
                    rounds=len(rounds),
                )
            )
        active_expected = None
        return ProbeLabelGenerationRun(
            observations=tuple(observations),
            task_runtime=tuple(task_runtime),
            model_runtime=runtime,
        )
    finally:
        generate_round = None
        output_weight = None
        input_weight = None
        loading_info = None
        loaded = None
        model = None
        _strict_cleanup(torch_module, selection)


def run_qwen_probe_hidden_extraction(
    *,
    verified: VerifiedModelSnapshot,
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    source_semantic_hashes: Mapping[int, str],
    tokenization: ProbeInputSummary,
    selection: RuntimeSelection,
    expected_parameter_count: int | None = EXPECTED_PARAMETER_COUNT,
    expected_layer_count: int = EXPECTED_LAYER_COUNT,
    expected_hidden_size: int = EXPECTED_HIDDEN_SIZE,
    expected_vocab_size: int = EXPECTED_VOCAB_SIZE,
    model_loader: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> ProbeHiddenExtractionRun:
    """Load Qwen3 once and retain all-layer last-input states for a shard."""

    if torch_module is None:
        import torch as torch_module
    if model_loader is None:
        from transformers import AutoModelForCausalLM

        model_loader = AutoModelForCausalLM.from_pretrained
    _require_no_mps_fallback(selection)
    ordered = _validate_run_inputs(
        tokenizer=tokenizer,
        tasks=tasks,
        source_semantic_hashes=source_semantic_hashes,
        tokenization=tokenization,
        kind="feature",
    )
    _validate_initial_tensor_inputs(
        tokenizer=tokenizer,
        tasks=ordered,
        tokenization=tokenization,
        kind="feature",
        torch_module=torch_module,
    )
    dtype = getattr(torch_module, selection.dtype, None)
    if dtype is None:
        raise ProbeMaterializationFeatureError(
            f"runtime dtype is unavailable: {selection.dtype}"
        )

    loaded = None
    model = None
    base_model = None
    loading_info = None
    input_weight = None
    output_weight = None
    rows: list[Any] = []
    try:
        model, loading_info, load_seconds = _load_model(
            verified=verified,
            dtype=dtype,
            model_loader=model_loader,
            error_type=ProbeMaterializationFeatureError,
        )
        loaded = model
        loading_counts = _validate_loading_info(
            loading_info, ProbeMaterializationFeatureError
        )
        transfer_started = perf_counter()
        transfer_error = None
        try:
            model.eval()
            model.to(selection.device)
            _synchronize(torch_module, selection)
        except Exception as error:
            transfer_error = type(error).__name__
        if transfer_error is not None:
            raise ProbeMaterializationFeatureError(
                f"model device transfer failed: {transfer_error}"
            ) from None
        transfer_seconds = perf_counter() - transfer_started
        runtime, input_weight, output_weight = _validate_model_runtime(
            model=model,
            selection=selection,
            expected_parameter_count=expected_parameter_count,
            expected_model_class=EXPECTED_MODEL_CLASS,
            expected_base_model_class=EXPECTED_BASE_MODEL_CLASS,
            loading_counts=loading_counts,
            load_seconds=load_seconds,
            transfer_seconds=transfer_seconds,
            error_type=ProbeMaterializationFeatureError,
        )
        base_model = getattr(model, "model", None)
        config = getattr(model, "config", None)
        observed_config = (
            int(getattr(config, "num_hidden_layers", -1)),
            int(getattr(config, "hidden_size", -1)),
            int(getattr(config, "vocab_size", -1)),
        )
        expected_config = (
            expected_layer_count - 1,
            expected_hidden_size,
            expected_vocab_size,
        )
        if observed_config != expected_config:
            raise ProbeMaterializationFeatureError(
                f"model config differs: expected={expected_config}, "
                f"observed={observed_config}"
            )

        token_by_id = {item.task_id: item for item in tokenization.selected}
        observations: list[ProbeHiddenObservation] = []
        task_runtime: list[ProbeTaskRuntime] = []
        for task in ordered:
            started = perf_counter()
            row = _extract_hidden_row(
                base_model=base_model,
                tokenizer=tokenizer,
                task=task,
                expected_input=token_by_id[task.id],
                selection=selection,
                expected_layer_count=expected_layer_count,
                expected_hidden_size=expected_hidden_size,
                torch_module=torch_module,
            )
            elapsed = perf_counter() - started
            rows.append(row)
            observations.append(
                ProbeHiddenObservation(
                    task_id=task.id,
                    environment=task.env_name,
                    difficulty=task.difficulty,
                    source_semantic_sha256=source_semantic_hashes[task.id],
                    input_token_count=token_by_id[task.id].token_count,
                    last_token_index=token_by_id[task.id].last_token_index,
                    last_token_id=token_by_id[task.id].last_token_id,
                    input_ids_sha256=token_by_id[task.id].input_ids_sha256,
                    feature_shape=(expected_layer_count, expected_hidden_size),
                    feature_values_sha256=_hidden_row_sha256(row),
                    all_finite=bool(torch_module.isfinite(row).all().item()),
                    any_nonzero=bool(torch_module.count_nonzero(row).item()),
                )
            )
            task_runtime.append(
                ProbeTaskRuntime(
                    task_id=task.id,
                    elapsed_seconds=round(elapsed, 6),
                    input_tokens=token_by_id[task.id].token_count,
                    generated_tokens=0,
                    rounds=0,
                )
            )
        hidden_states = torch_module.stack(rows, dim=0).contiguous()
        task_ids = torch_module.tensor(
            [task.id for task in ordered], dtype=torch_module.int64
        )
        input_counts = torch_module.tensor(
            [token_by_id[task.id].token_count for task in ordered],
            dtype=torch_module.int64,
        )
        layer_indices = torch_module.arange(
            expected_layer_count, dtype=torch_module.int64
        )
        return ProbeHiddenExtractionRun(
            hidden_states=hidden_states,
            task_ids=task_ids,
            input_token_counts=input_counts,
            layer_indices=layer_indices,
            observations=tuple(observations),
            task_runtime=tuple(task_runtime),
            model_runtime=runtime,
        )
    finally:
        output_weight = None
        input_weight = None
        loading_info = None
        loaded = None
        base_model = None
        model = None
        _strict_cleanup(torch_module, selection)


def _ordered_tasks(tasks: Sequence[When2ToolTask]) -> tuple[When2ToolTask, ...]:
    ordered = tuple(sorted(tasks, key=lambda item: item.id))
    ids = tuple(task.id for task in ordered)
    if (
        not ordered
        or any(not isinstance(task, When2ToolTask) for task in ordered)
        or any(type(task_id) is not int for task_id in ids)
        or len(ids) != len(set(ids))
    ):
        raise ProbeMaterializationInputError(
            "materialization tasks require unique exact integer IDs"
        )
    for task in ordered:
        try:
            protocol.validate_materialization_task(task)
        except Exception as error:
            raise ProbeMaterializationInputError(
                f"task {task.id} violates the materialization protocol: "
                f"{type(error).__name__}"
            ) from None
    return ordered


def _tokenize_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    *,
    kind: str,
) -> ProbeInputSummary:
    ordered = _ordered_tasks(tasks)
    if kind not in {"label", "feature"}:
        raise ProbeMaterializationInputError(f"unsupported input kind: {kind}")
    builder = (
        protocol.build_label_messages
        if kind == "label"
        else protocol.build_feature_messages
    )
    selected: list[ProbeInputItem] = []
    for task in ordered:
        try:
            encoded = tokenizer.apply_chat_template(
                builder(task),
                tools=protocol.task_tool_schemas(task),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        except Exception as error:
            raise ProbeMaterializationInputError(
                f"task {task.id} {kind} tokenization failed: "
                f"{type(error).__name__}"
            ) from None
        input_ids, attention_mask = _flat_token_lists(encoded, task.id)
        if len(input_ids) > MAX_INITIAL_INPUT_TOKENS:
            raise ProbeMaterializationInputError(
                f"task {task.id} {kind} input has {len(input_ids)} tokens; "
                f"cap={MAX_INITIAL_INPUT_TOKENS}"
            )
        selected.append(
            ProbeInputItem(
                task_id=task.id,
                source_semantic_sha256=task_sha256(task),
                token_count=len(input_ids),
                last_token_index=len(input_ids) - 1,
                last_token_id=input_ids[-1],
                input_ids_sha256=sha256_bytes(canonical_json_bytes(input_ids)),
            )
        )
    result = tuple(selected)
    counts = [item.token_count for item in result]
    aggregate = sha256_bytes(
        canonical_json_bytes([item.to_dict() for item in result])
    )
    return ProbeInputSummary(
        kind=kind,
        selected=result,
        aggregate_sha256=aggregate,
        total_tokens=sum(counts),
        min_tokens=min(counts),
        max_tokens=max(counts),
    )


def _validate_run_inputs(
    *,
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    source_semantic_hashes: Mapping[int, str],
    tokenization: ProbeInputSummary,
    kind: str,
) -> tuple[When2ToolTask, ...]:
    ordered = _ordered_tasks(tasks)
    ids = tuple(task.id for task in ordered)
    if set(ids) != set(source_semantic_hashes) or any(
        type(task_id) is not int
        or not isinstance(value, str)
        or _SHA256.fullmatch(value) is None
        for task_id, value in source_semantic_hashes.items()
    ):
        raise ProbeMaterializationInputError(
            "task IDs and source semantic hashes differ"
        )
    for task in ordered:
        if task_sha256(task) != source_semantic_hashes[task.id]:
            raise ProbeMaterializationInputError(
                f"task {task.id} source semantic hash differs"
            )
    fresh = _tokenize_inputs(tokenizer, ordered, kind=kind)
    if canonical_json_bytes(fresh.to_dict()) != canonical_json_bytes(
        tokenization.to_dict()
    ):
        raise ProbeMaterializationInputError(
            f"{kind} tokenization differs from the supplied contract"
        )
    return ordered


def _flat_token_lists(
    encoded: Any, task_id: int
) -> tuple[list[int], list[int]]:
    if not isinstance(encoded, Mapping):
        raise ProbeMaterializationInputError(
            f"task {task_id} tokenizer output must be an object"
        )
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        not isinstance(input_ids, list)
        or not isinstance(attention_mask, list)
        or not input_ids
        or len(input_ids) != len(attention_mask)
        or any(type(value) is not int for value in input_ids)
        or any(type(value) is not int or value != 1 for value in attention_mask)
    ):
        raise ProbeMaterializationInputError(
            f"task {task_id} requires flat integer IDs and an all-one mask"
        )
    return list(input_ids), list(attention_mask)


def _validate_initial_tensor_inputs(
    *,
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    tokenization: ProbeInputSummary,
    kind: str,
    torch_module: Any,
) -> None:
    """Fail on list/tensor tokenizer drift before any model bytes are loaded."""

    expected_by_id = {item.task_id: item for item in tokenization.selected}
    for task in tasks:
        input_ids = None
        attention_mask = None
        try:
            input_ids, attention_mask, _ = _render_tensor_input(
                tokenizer=tokenizer,
                task=task,
                kind=kind,
                expected_input=expected_by_id[task.id],
                torch_module=torch_module,
            )
        finally:
            attention_mask = None
            input_ids = None


def _render_tensor_input(
    *,
    tokenizer: Any,
    task: When2ToolTask,
    kind: str,
    expected_input: ProbeInputItem | None,
    torch_module: Any,
) -> tuple[Any, Any, list[int]]:
    builder = (
        protocol.build_label_messages
        if kind == "label"
        else protocol.build_feature_messages
    )
    try:
        encoded = tokenizer.apply_chat_template(
            builder(task),
            tools=protocol.task_tool_schemas(task),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
    except Exception as error:
        raise ProbeMaterializationInputError(
            f"task {task.id} tensor tokenization failed: {type(error).__name__}"
        ) from None
    return _validate_tensor_encoding(
        encoded=encoded,
        task_id=task.id,
        expected_input=expected_input,
        torch_module=torch_module,
    )


def _validate_tensor_encoding(
    *,
    encoded: Any,
    task_id: int,
    expected_input: ProbeInputItem | None,
    torch_module: Any,
) -> tuple[Any, Any, list[int]]:
    if not isinstance(encoded, Mapping):
        raise ProbeMaterializationInputError("tensor tokenizer output must be an object")
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        input_ids is None
        or attention_mask is None
        or input_ids.ndim != 2
        or tuple(input_ids.shape) != tuple(attention_mask.shape)
        or int(input_ids.shape[0]) != 1
        or input_ids.dtype != torch_module.long
        or attention_mask.dtype != torch_module.long
    ):
        raise ProbeMaterializationInputError("tokenizer tensor contract differs")
    input_values = input_ids[0].tolist()
    mask_values = attention_mask[0].tolist()
    if (
        not input_values
        or any(type(value) is not int for value in input_values)
        or any(type(value) is not int or value != 1 for value in mask_values)
    ):
        raise ProbeMaterializationInputError(
            "tensor input requires integer IDs and an all-one mask"
        )
    if len(input_values) > MAX_PROMPT_TOKENS_PER_ROUND:
        raise ProbeMaterializationInputError(
            f"task {task_id} prompt exceeds cap={MAX_PROMPT_TOKENS_PER_ROUND}"
        )
    if expected_input is not None:
        observed = {
            "token_count": len(input_values),
            "last_token_index": len(input_values) - 1,
            "last_token_id": input_values[-1],
            "input_ids_sha256": sha256_bytes(canonical_json_bytes(input_values)),
        }
        expected = {
            "token_count": expected_input.token_count,
            "last_token_index": expected_input.last_token_index,
            "last_token_id": expected_input.last_token_id,
            "input_ids_sha256": expected_input.input_ids_sha256,
        }
        if canonical_json_bytes(observed) != canonical_json_bytes(expected):
            raise ProbeMaterializationInputError(
                f"task {task_id} tensor tokenization differs"
            )
    return input_ids, attention_mask, input_values


def _generate_round(
    *,
    model: Any,
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    tools: Sequence[Mapping[str, Any]],
    task_id: int,
    round_index: int,
    expected_input: ProbeInputItem | None,
    selection: RuntimeSelection,
    torch_module: Any,
) -> Any:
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
            raise ProbeMaterializationGenerationError(
                f"task {task_id} round {round_index} rendering failed: "
                f"{type(error).__name__}"
            ) from None
        input_ids, attention_mask, input_values = _validate_tensor_encoding(
            encoded=encoded,
            task_id=task_id,
            expected_input=expected_input,
            torch_module=torch_module,
        )
        input_count = len(input_values)
        input_hash = sha256_bytes(canonical_json_bytes(input_values))
        input_ids = input_ids.to(selection.device)
        attention_mask = attention_mask.to(selection.device)
        generation_started = perf_counter()
        generation_error = None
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
            generation_error = type(error).__name__
        if generation_error is not None:
            raise ProbeMaterializationGenerationError(
                f"task {task_id} round {round_index} generation failed: "
                f"{generation_error}"
            ) from None
        generation_seconds = perf_counter() - generation_started
        sequences = getattr(generated, "sequences", None)
        if (
            sequences is None
            or sequences.ndim != 2
            or int(sequences.shape[0]) != 1
            or int(sequences.shape[1]) < input_count
            or not bool(torch_module.equal(sequences[0, :input_count], input_ids[0]))
        ):
            raise ProbeMaterializationGenerationError(
                "generation output does not preserve one input prefix"
            )
        suffix = sequences[0, input_count:]
        suffix_values = [int(value) for value in suffix.tolist()]
        generated_count = len(suffix_values)
        if generated_count > MAX_NEW_TOKENS:
            raise ProbeMaterializationGenerationError(
                "generation exceeded the fixed token limit"
            )
        if not suffix_values:
            finish_reason = "empty"
        elif suffix_values[-1] in EXPECTED_EOS_TOKEN_IDS:
            finish_reason = "eos"
        elif generated_count >= MAX_NEW_TOKENS:
            finish_reason = "length_limit"
        else:
            finish_reason = "stopped"
        decode_values = suffix_values[:-1] if finish_reason == "eos" else suffix_values
        try:
            decoded = tokenizer.decode(
                decode_values,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except Exception as error:
            raise ProbeMaterializationGenerationError(
                f"task {task_id} round {round_index} decode failed: "
                f"{type(error).__name__}"
            ) from None
        try:
            generated_round_type = protocol.GeneratedRound
            return generated_round_type(
                decoded_text=decoded,
                input_token_count=input_count,
                input_ids_sha256=input_hash,
                generated_token_count=generated_count,
                generated_token_ids_sha256=sha256_bytes(
                    canonical_json_bytes(suffix_values)
                ),
                finish_reason=finish_reason,
                generation_seconds=round(generation_seconds, 6),
                cache_returned=getattr(generated, "past_key_values", None) is not None,
                scores_returned=getattr(generated, "scores", None) is not None,
                logits_returned=getattr(generated, "logits", None) is not None,
                hidden_states_returned=(
                    getattr(generated, "hidden_states", None) is not None
                ),
                attentions_returned=getattr(generated, "attentions", None) is not None,
            )
        except AttributeError:
            raise ProbeMaterializationGenerationError(
                "materialization protocol lacks GeneratedRound"
            ) from None
    finally:
        suffix = None
        sequences = None
        generated = None
        attention_mask = None
        input_ids = None
        encoded = None
        # This helper's traceback may outlive the run after a backend failure.
        # Clearing the argument prevents that traceback from retaining Qwen3.
        model = None


def _extract_hidden_row(
    *,
    base_model: Any,
    tokenizer: Any,
    task: When2ToolTask,
    expected_input: ProbeInputItem,
    selection: RuntimeSelection,
    expected_layer_count: int,
    expected_hidden_size: int,
    torch_module: Any,
) -> Any:
    input_ids = None
    attention_mask = None
    outputs = None
    hidden_states = None
    last_hidden_state = None
    selected = None
    state = None
    cpu_row = None
    try:
        input_ids, attention_mask, input_values = _render_tensor_input(
            tokenizer=tokenizer,
            task=task,
            kind="feature",
            expected_input=expected_input,
            torch_module=torch_module,
        )
        input_ids = input_ids.to(selection.device)
        attention_mask = attention_mask.to(selection.device)
        forward_error = None
        try:
            with torch_module.inference_mode():
                outputs = base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=True,
                    output_attentions=False,
                    return_dict=True,
                )
            _synchronize(torch_module, selection)
        except Exception as error:
            forward_error = type(error).__name__
        if forward_error is not None:
            raise ProbeMaterializationFeatureError(
                f"task {task.id} base-transformer forward failed: "
                f"{forward_error}"
            ) from None
        output_keys = set(outputs.keys()) if hasattr(outputs, "keys") else set()
        if output_keys != {"last_hidden_state", "hidden_states"}:
            raise ProbeMaterializationFeatureError(
                f"base-transformer output keys differ: {sorted(output_keys)}"
            )
        if (
            getattr(outputs, "logits", None) is not None
            or getattr(outputs, "past_key_values", None) is not None
            or getattr(outputs, "attentions", None) is not None
        ):
            raise ProbeMaterializationFeatureError(
                "base-transformer returned excluded logits, cache, or attentions"
            )
        hidden_states = getattr(outputs, "hidden_states", None)
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if (
            not isinstance(hidden_states, tuple)
            or len(hidden_states) != expected_layer_count
            or last_hidden_state is None
        ):
            raise ProbeMaterializationFeatureError(
                "base-transformer hidden-state tuple differs"
            )
        expected_shape = (1, len(input_values), expected_hidden_size)
        for layer_index, state in enumerate(hidden_states):
            if tuple(int(value) for value in state.shape) != expected_shape:
                raise ProbeMaterializationFeatureError(
                    f"hidden layer {layer_index} shape differs"
                )
            if (
                state.device.type != selection.device
                or str(state.dtype).removeprefix("torch.") != selection.dtype
            ):
                raise ProbeMaterializationFeatureError(
                    f"hidden layer {layer_index} placement differs"
                )
        if not torch_module.equal(hidden_states[-1], last_hidden_state):
            raise ProbeMaterializationFeatureError(
                "final hidden tuple entry differs from last_hidden_state"
            )
        selected = torch_module.stack(
            [state[0, expected_input.last_token_index, :] for state in hidden_states],
            dim=0,
        )
        cpu_row = selected.to(device="cpu", dtype=torch_module.float32).contiguous()
        if tuple(cpu_row.shape) != (expected_layer_count, expected_hidden_size):
            raise ProbeMaterializationFeatureError("stored hidden row shape differs")
        if not bool(torch_module.isfinite(cpu_row).all().item()):
            raise ProbeMaterializationFeatureError(
                f"task {task.id} hidden row contains non-finite values"
            )
        if not bool(torch_module.count_nonzero(cpu_row).item()):
            raise ProbeMaterializationFeatureError(
                f"task {task.id} hidden row is all zero"
            )
        return cpu_row
    finally:
        cpu_row = None
        selected = None
        state = None
        last_hidden_state = None
        hidden_states = None
        outputs = None
        attention_mask = None
        input_ids = None
        # As above, escaping tracebacks must not pin the full base model.
        base_model = None
        if selection.device == "mps" and hasattr(torch_module, "mps"):
            _synchronize(torch_module, selection)
            torch_module.mps.empty_cache()
            _synchronize(torch_module, selection)


def _load_model(
    *,
    verified: VerifiedModelSnapshot,
    dtype: Any,
    model_loader: Callable[..., Any],
    error_type: type[ProbeMaterializationRuntimeError],
) -> tuple[Any, Any, float]:
    started = perf_counter()
    load_error = None
    loaded = None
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
        load_error = type(error).__name__
    if load_error is not None:
        raise error_type(f"verified model load failed: {load_error}") from None
    elapsed = perf_counter() - started
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        # A malformed loader can still return a container holding the model.
        # Clear it before raising so the failure traceback cannot pin weights.
        loaded = None
        raise error_type("model loader did not return loading information")
    model, loading_info = loaded
    loaded = None
    return model, loading_info, elapsed


def _validate_model_runtime(
    *,
    model: Any,
    selection: RuntimeSelection,
    expected_parameter_count: int | None,
    expected_model_class: str,
    expected_base_model_class: str | None,
    loading_counts: Mapping[str, int],
    load_seconds: float,
    transfer_seconds: float,
    error_type: type[ProbeMaterializationRuntimeError],
) -> tuple[ProbeModelRuntime, Any, Any]:
    base_model = None
    input_weight = None
    output_weight = None
    try:
        model_class = type(model).__name__
        if model_class != expected_model_class:
            raise error_type(
                f"model class differs: expected={expected_model_class}, "
                f"observed={model_class}"
            )
        base_model = getattr(model, "model", None)
        base_class = type(base_model).__name__ if base_model is not None else None
        if (
            expected_base_model_class is not None
            and base_class != expected_base_model_class
        ):
            raise error_type(
                f"base model class differs: expected={expected_base_model_class}, "
                f"observed={base_class}"
            )
        parameter_count = int(model.num_parameters())
        if (
            expected_parameter_count is not None
            and parameter_count != expected_parameter_count
        ):
            raise error_type(
                "runtime parameter count differs: "
                f"expected={expected_parameter_count}, observed={parameter_count}"
            )
        devices, dtypes = _model_placement(model)
        if devices != (selection.device,) or dtypes != (selection.dtype,):
            raise error_type(
                f"model placement differs: devices={devices}, dtypes={dtypes}"
            )
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        tied = input_weight is output_weight
        if bool(getattr(model.config, "tie_word_embeddings", False)) and not tied:
            raise error_type("input and output embeddings are not tied")
        return (
            ProbeModelRuntime(
                model_class=model_class,
                base_model_class=base_class if expected_base_model_class else None,
                runtime_parameter_count=parameter_count,
                input_output_embeddings_tied=tied,
                model_memory_footprint_bytes=int(model.get_memory_footprint()),
                parameter_devices=devices,
                floating_parameter_dtypes=dtypes,
                loading_info_counts=dict(loading_counts),
                checkpoint_load_seconds=round(load_seconds, 6),
                device_transfer_seconds=round(transfer_seconds, 6),
            ),
            input_weight,
            output_weight,
        )
    finally:
        output_weight = None
        input_weight = None
        base_model = None
        model = None


def _validate_loading_info(
    loading_info: Any,
    error_type: type[ProbeMaterializationRuntimeError],
) -> dict[str, int]:
    if not isinstance(loading_info, Mapping):
        raise error_type("loading information must be an object")
    counts: dict[str, int] = {}
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        value = loading_info.get(key)
        if not isinstance(value, list):
            raise error_type(f"loading information {key} must be an array")
        counts[key] = len(value)
    if any(counts.values()):
        raise error_type(f"model loading information is not empty: {counts}")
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


def _hidden_row_sha256(row: Any) -> str:
    contiguous = row.detach().to(device="cpu").contiguous()
    return sha256_bytes(contiguous.numpy().tobytes(order="C"))


def _require_no_mps_fallback(selection: RuntimeSelection) -> None:
    if (selection.device, selection.dtype) not in {
        ("mps", "float16"),
        ("cpu", "float32"),
    }:
        raise ProbeMaterializationRuntimeError(
            "materialization runtime must be MPS/float16 or test-only CPU/float32"
        )
    if selection.device == "mps" and os.environ.get(
        "PYTORCH_ENABLE_MPS_FALLBACK"
    ) not in (None, "", "0"):
        raise ProbeMaterializationRuntimeError(
            "PYTORCH_ENABLE_MPS_FALLBACK must be unset or 0"
        )


def _seed_task(torch_module: Any, selection: RuntimeSelection) -> None:
    seed = int(getattr(protocol, "GENERATION_SEED", 17))
    torch_module.manual_seed(seed)
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        torch_module.mps.manual_seed(seed)


def _synchronize(torch_module: Any, selection: RuntimeSelection) -> None:
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        torch_module.mps.synchronize()


def _strict_cleanup(torch_module: Any, selection: RuntimeSelection) -> None:
    gc.collect()
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        _synchronize(torch_module, selection)
        torch_module.mps.empty_cache()
        _synchronize(torch_module, selection)
