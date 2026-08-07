"""Tokenizer and one-forward engineering smoke for the pinned Qwen3 model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    VerifiedModelSnapshot,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection


PROTOCOL_VERSION = 1
PROTOCOL_NAME = "phase1c-user-only-no-tools-v1"
MAX_INPUT_TOKENS = 128
FORWARD_TASK_ID = 11001
CHAT_TEMPLATE_SHA256 = (
    "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
)
EXCLUDED_SCOPES = (
    "generation",
    "tool_or_no_tool_labels",
    "hidden_state_extraction",
    "quality_metrics",
    "performance_benchmarking",
)
PERSISTENCE_FLAGS = {
    "prompt_text_persisted": False,
    "token_id_arrays_persisted": False,
    "logits_persisted": False,
    "decoded_output_persisted": False,
}


class ModelSmokeError(RuntimeError):
    """Base error for tokenizer, protocol, and forward smoke validation."""


class TokenizerSmokeError(ModelSmokeError):
    """The tokenizer or rendered inputs violate the Phase 1-C contract."""


class ProtocolMismatchError(ModelSmokeError):
    """The tracked input protocol differs from freshly derived values."""


class ForwardSmokeError(ModelSmokeError):
    """The full-model forward did not satisfy the structural smoke checks."""


@dataclass(frozen=True, slots=True)
class InputProtocol:
    name: str = PROTOCOL_NAME
    system_message: bool = False
    tools: bool = False
    add_generation_prompt: bool = True
    enable_thinking: bool = False
    truncation: bool = False
    max_input_tokens: int = MAX_INPUT_TOKENS

    def to_dict(self) -> dict[str, bool | int | str]:
        return asdict(self)


DEFAULT_INPUT_PROTOCOL = InputProtocol()


@dataclass(frozen=True, slots=True)
class TokenizedInputSummary:
    task_id: int
    token_count: int
    input_ids_sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TokenizerSmokeSummary:
    tokenizer_runtime_class: str
    is_fast: bool
    base_vocab_size: int
    total_tokenizer_size: int
    chat_template_sha256: str
    selected: tuple[TokenizedInputSummary, ...]
    aggregate_sha256: str
    total_tokens: int
    min_tokens: int
    max_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer_runtime_class": self.tokenizer_runtime_class,
            "is_fast": self.is_fast,
            "base_vocab_size": self.base_vocab_size,
            "total_tokenizer_size": self.total_tokenizer_size,
            "chat_template_sha256": self.chat_template_sha256,
            "selected": [item.to_dict() for item in self.selected],
            "aggregate_sha256": self.aggregate_sha256,
            "total_tokens": self.total_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True, slots=True)
class ForwardSmokeSummary:
    task_id: int
    input_shape: tuple[int, int]
    logits_shape: tuple[int, int, int]
    logits_device: str
    logits_dtype: str
    last_token_logits_finite: bool
    hidden_states_requested: bool
    hidden_states_returned: bool
    cache_requested: bool
    cache_returned: bool
    generation_performed: bool
    attention_implementation: str
    logits_to_keep: int
    model_class: str
    runtime_parameter_count: int
    input_output_embeddings_tied: bool
    model_memory_footprint_bytes: int
    parameter_devices: tuple[str, ...]
    floating_parameter_dtypes: tuple[str, ...]
    checkpoint_load_seconds: float
    device_transfer_seconds: float
    forward_seconds: float
    mps_memory_before_load: Mapping[str, int | None]
    mps_memory_after_device_transfer: Mapping[str, int | None]
    mps_memory_after_forward: Mapping[str, int | None]
    loading_info_counts: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["input_shape"] = list(self.input_shape)
        value["logits_shape"] = list(self.logits_shape)
        value["parameter_devices"] = list(self.parameter_devices)
        value["floating_parameter_dtypes"] = list(
            self.floating_parameter_dtypes
        )
        return value


def load_verified_tokenizer(
    verified: VerifiedModelSnapshot,
    *,
    tokenizer_loader: Callable[..., Any] | None = None,
) -> Any:
    """Load only from the already verified local snapshot."""

    if tokenizer_loader is None:
        from transformers import AutoTokenizer

        tokenizer_loader = AutoTokenizer.from_pretrained
    try:
        tokenizer = tokenizer_loader(
            str(verified.snapshot_path),
            local_files_only=True,
            token=False,
            trust_remote_code=False,
            use_fast=True,
        )
    except Exception as error:
        raise TokenizerSmokeError(
            f"failed to load tokenizer from verified snapshot: {error}"
        ) from error

    template = getattr(tokenizer, "chat_template", None)
    observed = {
        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "vocab_size": getattr(tokenizer, "vocab_size", None),
        "total_size": len(tokenizer),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "chat_template_sha256": (
            sha256_bytes(template.encode("utf-8"))
            if isinstance(template, str)
            else None
        ),
    }
    expected = {
        "is_fast": True,
        "vocab_size": 151643,
        "total_size": 151669,
        "bos_token_id": None,
        "eos_token_id": 151645,
        "pad_token_id": 151643,
        "chat_template_sha256": CHAT_TEMPLATE_SHA256,
    }
    if observed != expected:
        raise TokenizerSmokeError(
            f"runtime tokenizer contract mismatch: expected={expected}, observed={observed}"
        )
    return tokenizer


def tokenize_selected_tasks(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    *,
    protocol: InputProtocol = DEFAULT_INPUT_PROTOCOL,
) -> TokenizerSmokeSummary:
    """Render user-only inputs without persisting prompts or token ID arrays."""

    _validate_input_protocol(protocol)
    ordered = tuple(sorted(tasks, key=lambda task: task.id))
    ids = [task.id for task in ordered]
    if len(ordered) != 12 or len(set(ids)) != 12:
        raise TokenizerSmokeError(
            f"expected 12 unique selected tasks, observed IDs={ids}"
        )

    summaries: list[TokenizedInputSummary] = []
    for task in ordered:
        try:
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": task.instruction}],
                tokenize=True,
                add_generation_prompt=protocol.add_generation_prompt,
                enable_thinking=protocol.enable_thinking,
                return_dict=True,
            )
        except Exception as error:
            raise TokenizerSmokeError(
                f"chat-template tokenization failed for task {task.id}: {error}"
            ) from error
        input_ids, _ = _extract_flat_token_lists(encoded, task.id)
        if len(input_ids) > protocol.max_input_tokens:
            raise TokenizerSmokeError(
                f"task {task.id} has {len(input_ids)} tokens, exceeding the "
                f"non-truncating cap {protocol.max_input_tokens}"
            )
        summaries.append(
            TokenizedInputSummary(
                task_id=task.id,
                token_count=len(input_ids),
                input_ids_sha256=sha256_bytes(canonical_json_bytes(input_ids)),
            )
        )

    selected = tuple(summaries)
    selected_values = [item.to_dict() for item in selected]
    counts = [item.token_count for item in selected]
    template = getattr(tokenizer, "chat_template", "")
    return TokenizerSmokeSummary(
        tokenizer_runtime_class=type(tokenizer).__name__,
        is_fast=bool(getattr(tokenizer, "is_fast", False)),
        base_vocab_size=int(getattr(tokenizer, "vocab_size")),
        total_tokenizer_size=len(tokenizer),
        chat_template_sha256=sha256_bytes(template.encode("utf-8")),
        selected=selected,
        aggregate_sha256=sha256_bytes(canonical_json_bytes(selected_values)),
        total_tokens=sum(counts),
        min_tokens=min(counts),
        max_tokens=max(counts),
    )


def build_protocol_config(
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    model_revision: str,
    dataset_manifest: Mapping[str, Any],
    tokenization: TokenizerSmokeSummary,
    protocol: InputProtocol = DEFAULT_INPUT_PROTOCOL,
) -> dict[str, Any]:
    """Build the tracked bridge between model, dataset, and tokenizer inputs."""

    _validate_input_protocol(protocol)
    dataset_selection = dataset_manifest.get("selection")
    if not isinstance(dataset_selection, dict):
        raise ProtocolMismatchError("dataset manifest has no selection object")
    dataset_ids = dataset_selection.get("selected_ids")
    token_ids = [item.task_id for item in tokenization.selected]
    if dataset_ids != token_ids:
        raise ProtocolMismatchError(
            f"dataset/tokenizer selected IDs differ: dataset={dataset_ids}, tokens={token_ids}"
        )
    semantic_hash = dataset_selection.get("semantic_rows_sha256")
    if not isinstance(semantic_hash, str):
        raise ProtocolMismatchError("dataset semantic selection hash is missing")

    return {
        "protocol_version": PROTOCOL_VERSION,
        "model_contract": {
            "manifest_relative_path": "models/manifests/qwen3_1_7b.v1.json",
            "manifest_sha256": sha256_file(model_manifest_path),
            "repo_id": "Qwen/Qwen3-1.7B",
            "revision": model_revision,
        },
        "dataset_contract": {
            "manifest_relative_path": (
                "data/manifests/when2tool_calculator_train_12.v1.json"
            ),
            "manifest_sha256": sha256_file(dataset_manifest_path),
            "semantic_rows_sha256": semantic_hash,
            "selected_ids": dataset_ids,
        },
        "input_protocol": protocol.to_dict(),
        "tokenization": tokenization.to_dict(),
        "forward": {
            "task_id": FORWARD_TASK_ID,
            "batch_size": 1,
            "attention_implementation": "eager",
            "use_cache": False,
            "output_hidden_states": False,
            "logits_to_keep": 1,
            "generation": False,
            "expected_logits_shape": [1, 1, 151936],
            "checkpoint_dtype": "bfloat16",
            "mps_runtime_dtype": "float16",
            "cpu_runtime_dtype": "float32",
            "silent_device_fallback": False,
        },
        "persistence": {
            **PERSISTENCE_FLAGS,
            "task_ids_counts_and_hashes_only": True,
        },
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }


def assert_protocol_config_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    if not path.is_file():
        raise ProtocolMismatchError(f"tracked protocol config is missing: {path}")
    try:
        expected = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise ProtocolMismatchError(
            f"tracked protocol config is invalid: {error}"
        ) from error
    if expected != actual:
        raise ProtocolMismatchError(
            "tracked protocol config differs: "
            f"expected_digest={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual_digest={sha256_bytes(canonical_json_bytes(actual))}"
        )


def run_forward_smoke(
    *,
    verified: VerifiedModelSnapshot,
    tokenizer: Any,
    task: When2ToolTask,
    selection: RuntimeSelection,
    max_input_tokens: int = MAX_INPUT_TOKENS,
    expected_vocab_size: int = 151936,
    expected_parameter_count: int | None = 1_720_574_976,
    model_loader: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> ForwardSmokeSummary:
    """Run one full causal-LM forward without generation or hidden states."""

    if torch_module is None:
        import torch as torch_module
    if model_loader is None:
        from transformers import AutoModelForCausalLM

        model_loader = AutoModelForCausalLM.from_pretrained
    if task.id != FORWARD_TASK_ID and expected_vocab_size == 151936:
        raise ForwardSmokeError(
            f"production forward task must be {FORWARD_TASK_ID}, observed={task.id}"
        )
    fallback_setting = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if selection.device == "mps" and fallback_setting not in (None, "", "0"):
        raise ForwardSmokeError(
            "PYTORCH_ENABLE_MPS_FALLBACK must be unset or 0 for the MPS smoke"
        )

    dtype = getattr(torch_module, selection.dtype)
    model = None
    loaded = None
    loading_info = None
    outputs = None
    encoded = None
    input_ids = None
    attention_mask = None
    input_weight = None
    output_weight = None
    logits = None
    last_logits = None
    memory_before = _mps_memory_snapshot(torch_module, selection)
    load_started = time.perf_counter()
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
            raise ForwardSmokeError(
                f"failed to load the verified model snapshot: {error}"
            ) from error
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise ForwardSmokeError("model loader did not return loading information")
        model, loading_info = loaded
        loaded = None
        checkpoint_load_seconds = time.perf_counter() - load_started
        loading_counts = _validate_loading_info(loading_info)

        model.eval()
        transfer_started = time.perf_counter()
        model.to(selection.device)
        _synchronize(torch_module, selection)
        device_transfer_seconds = time.perf_counter() - transfer_started
        memory_after_transfer = _mps_memory_snapshot(torch_module, selection)
        parameter_devices, parameter_dtypes = _validate_model_placement(
            model,
            selection=selection,
        )
        model_vocab = int(getattr(model.config, "vocab_size", -1))
        if model_vocab != expected_vocab_size:
            raise ForwardSmokeError(
                f"model vocab mismatch: expected={expected_vocab_size}, observed={model_vocab}"
            )
        parameter_count = int(model.num_parameters())
        if (
            expected_parameter_count is not None
            and parameter_count != expected_parameter_count
        ):
            raise ForwardSmokeError(
                "runtime parameter count mismatch: "
                f"expected={expected_parameter_count}, observed={parameter_count}"
            )
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        embeddings_tied = input_weight is output_weight
        if bool(getattr(model.config, "tie_word_embeddings", False)) and not embeddings_tied:
            raise ForwardSmokeError("input and output embedding parameters are not tied")

        try:
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": task.instruction}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception as error:
            raise ForwardSmokeError(
                f"failed to build forward input for task {task.id}: {error}"
            ) from error
        if "input_ids" not in encoded or "attention_mask" not in encoded:
            raise ForwardSmokeError("forward tokenizer output lacks required tensors")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if tuple(input_ids.shape) != tuple(attention_mask.shape):
            raise ForwardSmokeError("input IDs and attention mask shapes differ")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ForwardSmokeError(
                f"forward input must be batch 1, observed={tuple(input_ids.shape)}"
            )
        if input_ids.shape[1] > max_input_tokens:
            raise ForwardSmokeError(
                f"forward input exceeds cap {max_input_tokens}: {input_ids.shape[1]}"
            )
        input_ids = input_ids.to(selection.device)
        attention_mask = attention_mask.to(selection.device)

        forward_started = time.perf_counter()
        with torch_module.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
                logits_to_keep=1,
            )
        _synchronize(torch_module, selection)
        forward_seconds = time.perf_counter() - forward_started
        memory_after_forward = _mps_memory_snapshot(torch_module, selection)

        logits = outputs.logits
        expected_shape = (1, 1, expected_vocab_size)
        observed_shape = tuple(int(value) for value in logits.shape)
        if observed_shape != expected_shape:
            raise ForwardSmokeError(
                f"logits shape mismatch: expected={expected_shape}, observed={observed_shape}"
            )
        last_logits = logits[0, -1].to(device="cpu", dtype=torch_module.float32)
        finite = bool(torch_module.isfinite(last_logits).all().item())
        if not finite:
            raise ForwardSmokeError("last-token logits contain non-finite values")
        hidden_returned = getattr(outputs, "hidden_states", None) is not None
        cache_returned = getattr(outputs, "past_key_values", None) is not None
        if hidden_returned or cache_returned:
            raise ForwardSmokeError(
                f"excluded tensors were returned: hidden={hidden_returned}, cache={cache_returned}"
            )

        summary = ForwardSmokeSummary(
            task_id=task.id,
            input_shape=(int(input_ids.shape[0]), int(input_ids.shape[1])),
            logits_shape=observed_shape,
            logits_device=str(logits.device),
            logits_dtype=str(logits.dtype).removeprefix("torch."),
            last_token_logits_finite=finite,
            hidden_states_requested=False,
            hidden_states_returned=hidden_returned,
            cache_requested=False,
            cache_returned=cache_returned,
            generation_performed=False,
            attention_implementation="eager",
            logits_to_keep=1,
            model_class=type(model).__name__,
            runtime_parameter_count=parameter_count,
            input_output_embeddings_tied=embeddings_tied,
            model_memory_footprint_bytes=int(model.get_memory_footprint()),
            parameter_devices=parameter_devices,
            floating_parameter_dtypes=parameter_dtypes,
            checkpoint_load_seconds=round(checkpoint_load_seconds, 6),
            device_transfer_seconds=round(device_transfer_seconds, 6),
            forward_seconds=round(forward_seconds, 6),
            mps_memory_before_load=memory_before,
            mps_memory_after_device_transfer=memory_after_transfer,
            mps_memory_after_forward=memory_after_forward,
            loading_info_counts=loading_counts,
        )
        return summary
    finally:
        # A loaded tuple, a parameter view, or a logits/input tensor is enough
        # to keep the full MPS storage alive. Drop every tensor-bearing local
        # before asking the allocator to release its cache.
        last_logits = None
        logits = None
        output_weight = None
        input_weight = None
        attention_mask = None
        input_ids = None
        outputs = None
        encoded = None
        loading_info = None
        loaded = None
        model = None
        gc.collect()
        if selection.device == "mps" and hasattr(torch_module, "mps"):
            _synchronize(torch_module, selection)
            torch_module.mps.empty_cache()
            _synchronize(torch_module, selection)


def build_forward_report(
    *,
    model_revision: str,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    protocol_config_path: Path,
    tokenization: TokenizerSmokeSummary,
    selection: RuntimeSelection,
    forward: ForwardSmokeSummary,
) -> dict[str, Any]:
    report = {
        "report_version": 1,
        "status": "success",
        "scope": "phase1c-full-model-single-forward",
        "model": {
            "repo_id": "Qwen/Qwen3-1.7B",
            "revision": model_revision,
            "manifest_sha256": sha256_file(model_manifest_path),
        },
        "dataset": {
            "manifest_sha256": sha256_file(dataset_manifest_path),
            "selected_ids": [item.task_id for item in tokenization.selected],
        },
        "protocol": {
            "config_sha256": sha256_file(protocol_config_path),
            "tokenization_aggregate_sha256": tokenization.aggregate_sha256,
            "input_count": len(tokenization.selected),
            "total_tokens": tokenization.total_tokens,
            "min_tokens": tokenization.min_tokens,
            "max_tokens": tokenization.max_tokens,
        },
        "runtime": selection.to_dict(),
        "forward": forward.to_dict(),
        "persistence": dict(PERSISTENCE_FLAGS),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }
    validate_report_safety(report)
    return report


def validate_report_safety(report: Mapping[str, Any]) -> None:
    forbidden_keys = {
        "instruction",
        "prompt",
        "prompt_text",
        "rendered_prompt",
        "messages",
        "input_ids",
        "token_ids",
        "generated_ids",
        "logits",
        "decoded_output",
        "decoded_output_text",
        "output_text",
        "generated_text",
    }

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            overlap = forbidden_keys & set(value)
            if overlap:
                raise ModelSmokeError(
                    f"local report contains forbidden persisted fields: {sorted(overlap)}"
                )
            for nested in value.values():
                walk(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                walk(nested)

    walk(report)
    persistence = report.get("persistence")
    if not isinstance(persistence, Mapping) or dict(persistence) != PERSISTENCE_FLAGS:
        raise ModelSmokeError(
            f"report persistence flags differ: expected={PERSISTENCE_FLAGS}, "
            f"observed={persistence}"
        )


def verify_forward_report(
    path: Path,
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    protocol_config_path: Path,
) -> Mapping[str, Any]:
    if not path.is_file():
        raise ModelSmokeError(f"forward report is missing: {path}")
    report = load_strict_json(path)
    if not isinstance(report, dict):
        raise ModelSmokeError("forward report must be a JSON object")
    validate_report_safety(report)
    _require_exact_keys(
        report,
        {
            "report_version",
            "status",
            "scope",
            "model",
            "dataset",
            "protocol",
            "runtime",
            "forward",
            "persistence",
            "excluded_scopes",
        },
        "forward report",
    )
    expected_header = {
        "report_version": 1,
        "status": "success",
        "scope": "phase1c-full-model-single-forward",
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }
    observed_header = {key: report.get(key) for key in expected_header}
    if observed_header != expected_header:
        raise ModelSmokeError(
            f"forward report header differs: expected={expected_header}, "
            f"observed={observed_header}"
        )

    protocol_config = load_strict_json(protocol_config_path)
    if not isinstance(protocol_config, dict):
        raise ModelSmokeError("protocol config must be a JSON object")
    try:
        model_contract = protocol_config["model_contract"]
        dataset_contract = protocol_config["dataset_contract"]
        tokenization_contract = protocol_config["tokenization"]
        forward_contract = protocol_config["forward"]
    except KeyError as error:
        raise ModelSmokeError(f"protocol config is missing {error.args[0]}") from error
    for label, contract in (
        ("model", model_contract),
        ("dataset", dataset_contract),
        ("tokenization", tokenization_contract),
        ("forward", forward_contract),
    ):
        if not isinstance(contract, Mapping):
            raise ModelSmokeError(f"protocol {label} contract must be an object")

    _require_exact_keys(
        report.get("model"),
        {"repo_id", "revision", "manifest_sha256"},
        "model",
    )
    _require_exact_keys(
        report.get("dataset"),
        {"manifest_sha256", "selected_ids"},
        "dataset",
    )
    _require_exact_keys(
        report.get("protocol"),
        {
            "config_sha256",
            "tokenization_aggregate_sha256",
            "input_count",
            "total_tokens",
            "min_tokens",
            "max_tokens",
        },
        "protocol",
    )

    expected_hashes = {
        "model": sha256_file(model_manifest_path),
        "dataset": sha256_file(dataset_manifest_path),
        "protocol": sha256_file(protocol_config_path),
    }
    observed_hashes = {
        "model": report.get("model", {}).get("manifest_sha256"),
        "dataset": report.get("dataset", {}).get("manifest_sha256"),
        "protocol": report.get("protocol", {}).get("config_sha256"),
    }
    if observed_hashes != expected_hashes:
        raise ModelSmokeError(
            f"forward report contract hashes differ: expected={expected_hashes}, "
            f"observed={observed_hashes}"
        )

    expected_model = {
        "repo_id": model_contract.get("repo_id"),
        "revision": model_contract.get("revision"),
        "manifest_sha256": expected_hashes["model"],
    }
    expected_dataset = {
        "manifest_sha256": expected_hashes["dataset"],
        "selected_ids": dataset_contract.get("selected_ids"),
    }
    expected_protocol = {
        "config_sha256": expected_hashes["protocol"],
        "tokenization_aggregate_sha256": tokenization_contract.get(
            "aggregate_sha256"
        ),
        "input_count": len(tokenization_contract.get("selected", [])),
        "total_tokens": tokenization_contract.get("total_tokens"),
        "min_tokens": tokenization_contract.get("min_tokens"),
        "max_tokens": tokenization_contract.get("max_tokens"),
    }
    for label, observed, expected in (
        ("model", report.get("model"), expected_model),
        ("dataset", report.get("dataset"), expected_dataset),
        ("protocol", report.get("protocol"), expected_protocol),
    ):
        if observed != expected:
            raise ModelSmokeError(
                f"forward report {label} contract differs: "
                f"expected={expected}, observed={observed}"
            )

    runtime = report.get("runtime")
    _require_exact_keys(runtime, {"device", "dtype", "reason"}, "runtime")
    device = runtime["device"]
    dtype = runtime["dtype"]
    reason = runtime["reason"]
    if device == "mps":
        expected_runtime = ("float16", "mps_available")
        if (dtype, reason) != expected_runtime:
            raise ModelSmokeError(
                f"MPS runtime contract differs: expected={expected_runtime}, "
                f"observed={(dtype, reason)}"
            )
    elif device == "cpu":
        allowed_reasons = {
            "mps_backend_absent",
            "mps_not_built",
            "mps_not_available",
            "mps_capabilities_inconsistent",
        }
        if dtype != "float32" or reason not in allowed_reasons:
            raise ModelSmokeError(
                f"CPU runtime contract differs: dtype={dtype}, reason={reason}"
            )
    else:
        raise ModelSmokeError(f"unsupported report device: {device}")

    forward = report.get("forward")
    _require_exact_keys(
        forward,
        {
            "task_id",
            "input_shape",
            "logits_shape",
            "logits_device",
            "logits_dtype",
            "last_token_logits_finite",
            "hidden_states_requested",
            "hidden_states_returned",
            "cache_requested",
            "cache_returned",
            "generation_performed",
            "attention_implementation",
            "logits_to_keep",
            "model_class",
            "runtime_parameter_count",
            "input_output_embeddings_tied",
            "model_memory_footprint_bytes",
            "parameter_devices",
            "floating_parameter_dtypes",
            "checkpoint_load_seconds",
            "device_transfer_seconds",
            "forward_seconds",
            "mps_memory_before_load",
            "mps_memory_after_device_transfer",
            "mps_memory_after_forward",
            "loading_info_counts",
        },
        "forward",
    )
    task_id = forward_contract.get("task_id")
    selected = tokenization_contract.get("selected", [])
    matching_tokens = [
        item.get("token_count")
        for item in selected
        if isinstance(item, Mapping) and item.get("task_id") == task_id
    ]
    if len(matching_tokens) != 1:
        raise ModelSmokeError(
            f"protocol has no unique token count for forward task {task_id}"
        )
    expected_forward_values = {
        "task_id": task_id,
        "input_shape": [1, matching_tokens[0]],
        "logits_shape": forward_contract.get("expected_logits_shape"),
        "logits_dtype": dtype,
        "last_token_logits_finite": True,
        "hidden_states_requested": False,
        "hidden_states_returned": False,
        "cache_requested": False,
        "cache_returned": False,
        "generation_performed": False,
        "attention_implementation": forward_contract.get(
            "attention_implementation"
        ),
        "logits_to_keep": forward_contract.get("logits_to_keep"),
        "model_class": "Qwen3ForCausalLM",
        "runtime_parameter_count": 1_720_574_976,
        "input_output_embeddings_tied": True,
        "parameter_devices": [device],
        "floating_parameter_dtypes": [dtype],
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
    }
    observed_forward_values = {
        key: forward.get(key) for key in expected_forward_values
    }
    if observed_forward_values != expected_forward_values:
        raise ModelSmokeError(
            "forward report structural values differ: "
            f"expected={expected_forward_values}, observed={observed_forward_values}"
        )
    logits_device = forward.get("logits_device")
    if not isinstance(logits_device, str) or not logits_device.startswith(device):
        raise ModelSmokeError(
            f"logits device differs from runtime: runtime={device}, logits={logits_device}"
        )
    footprint = forward.get("model_memory_footprint_bytes")
    bytes_per_parameter = 2 if dtype == "float16" else 4
    expected_footprint = (
        expected_forward_values["runtime_parameter_count"] * bytes_per_parameter
        + 256
    )
    if footprint != expected_footprint:
        raise ModelSmokeError(
            f"model memory footprint differs: expected={expected_footprint}, "
            f"observed={footprint}"
        )
    for timing_key in (
        "checkpoint_load_seconds",
        "device_transfer_seconds",
        "forward_seconds",
    ):
        timing = forward.get(timing_key)
        if (
            isinstance(timing, bool)
            or not isinstance(timing, (int, float))
            or not math.isfinite(timing)
            or timing < 0
        ):
            raise ModelSmokeError(f"invalid forward timing {timing_key}: {timing}")
    for memory_key in (
        "mps_memory_before_load",
        "mps_memory_after_device_transfer",
        "mps_memory_after_forward",
    ):
        _validate_memory_report(forward.get(memory_key), device, memory_key)
    return report


def _require_exact_keys(
    value: Any, expected_keys: set[str], label: str
) -> None:
    if not isinstance(value, Mapping):
        raise ModelSmokeError(f"{label} must be an object")
    observed_keys = set(value)
    if observed_keys != expected_keys:
        raise ModelSmokeError(
            f"{label} keys differ: expected={sorted(expected_keys)}, "
            f"observed={sorted(observed_keys)}"
        )


def _validate_memory_report(value: Any, device: str, label: str) -> None:
    keys = {
        "current_allocated_bytes",
        "driver_allocated_bytes",
        "recommended_max_bytes",
    }
    _require_exact_keys(value, keys, label)
    observed = [value[key] for key in sorted(keys)]
    if device == "cpu":
        if any(item is not None for item in observed):
            raise ModelSmokeError(f"CPU report has MPS memory values in {label}")
        return
    if any(type(item) is not int or item < 0 for item in observed):
        raise ModelSmokeError(f"invalid MPS memory values in {label}: {value}")


def select_forward_task(tasks: Sequence[When2ToolTask]) -> When2ToolTask:
    matches = [task for task in tasks if task.id == FORWARD_TASK_ID]
    if len(matches) != 1:
        raise ForwardSmokeError(
            f"expected exactly one forward task {FORWARD_TASK_ID}, observed={len(matches)}"
        )
    return matches[0]


def _validate_input_protocol(protocol: InputProtocol) -> None:
    if protocol != DEFAULT_INPUT_PROTOCOL:
        raise TokenizerSmokeError(
            f"Phase 1-C input protocol is fixed: {protocol.to_dict()}"
        )


def _extract_flat_token_lists(
    encoded: Mapping[str, Any], task_id: int
) -> tuple[list[int], list[int]]:
    if not isinstance(encoded, Mapping):
        raise TokenizerSmokeError(
            f"task {task_id} tokenizer output must be a mapping"
        )
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        not isinstance(input_ids, list)
        or not isinstance(attention_mask, list)
        or not all(type(value) is int for value in input_ids)
        or not all(type(value) is int for value in attention_mask)
    ):
        raise TokenizerSmokeError(
            f"task {task_id} tokenizer output must contain flat integer lists"
        )
    if not input_ids or len(input_ids) != len(attention_mask):
        raise TokenizerSmokeError(
            f"task {task_id} token IDs and attention mask have invalid lengths"
        )
    if any(value != 1 for value in attention_mask):
        raise TokenizerSmokeError(
            f"task {task_id} unexpected padding in a single unpadded input"
        )
    return input_ids, attention_mask


def _validate_loading_info(loading_info: Mapping[str, Any]) -> dict[str, int]:
    if not isinstance(loading_info, Mapping):
        raise ForwardSmokeError("model loading info must be a mapping")
    keys = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    counts: dict[str, int] = {}
    for key in keys:
        value = loading_info.get(key, [])
        if not isinstance(value, list):
            raise ForwardSmokeError(f"loading info {key} is not a list")
        counts[key] = len(value)
        if value:
            raise ForwardSmokeError(f"model loading info {key} is not empty: {value[:5]}")
    return counts


def _validate_model_placement(
    model: Any, *, selection: RuntimeSelection
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    parameters = list(model.parameters())
    if not parameters:
        raise ForwardSmokeError("loaded model has no parameters")
    if any(parameter.device.type == "meta" for parameter in parameters):
        raise ForwardSmokeError("loaded model still contains meta parameters")
    devices = tuple(sorted({parameter.device.type for parameter in parameters}))
    if devices != (selection.device,):
        raise ForwardSmokeError(
            f"parameter devices differ: expected={(selection.device,)}, observed={devices}"
        )
    floating_dtypes = tuple(
        sorted(
            {
                str(parameter.dtype).removeprefix("torch.")
                for parameter in parameters
                if parameter.is_floating_point()
            }
        )
    )
    if floating_dtypes != (selection.dtype,):
        raise ForwardSmokeError(
            f"floating parameter dtypes differ: expected={(selection.dtype,)}, "
            f"observed={floating_dtypes}"
        )
    return devices, floating_dtypes


def _mps_memory_snapshot(
    torch_module: Any, selection: RuntimeSelection
) -> dict[str, int | None]:
    if selection.device != "mps" or not hasattr(torch_module, "mps"):
        return {
            "current_allocated_bytes": None,
            "driver_allocated_bytes": None,
            "recommended_max_bytes": None,
        }
    values: dict[str, int | None] = {}
    for key, method_name in (
        ("current_allocated_bytes", "current_allocated_memory"),
        ("driver_allocated_bytes", "driver_allocated_memory"),
        ("recommended_max_bytes", "recommended_max_memory"),
    ):
        method = getattr(torch_module.mps, method_name, None)
        values[key] = int(method()) if callable(method) else None
    return values


def _synchronize(torch_module: Any, selection: RuntimeSelection) -> None:
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        synchronize = getattr(torch_module.mps, "synchronize", None)
        if callable(synchronize):
            synchronize()
