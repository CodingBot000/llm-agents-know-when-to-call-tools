"""Verified Qwen3 last-input-token hidden-state extraction for Phase 1-E."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping, Sequence

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.evaluation.feature_protocol import (
    EXCLUDED_SCOPES,
    MAX_INPUT_TOKENS,
    PERSISTENCE_FLAGS,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    REFERENCE_CODE_COMMIT,
    build_feature_messages,
    feature_prompt_component_hashes,
    validate_feature_json_safety,
)
from agent_tool_reliability.evaluation.label_protocol import (
    project_tool_schemas,
    require_exact_keys,
)
from agent_tool_reliability.models.provenance import (
    ModelSourceIntegrityError,
    VerifiedModelSnapshot,
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
)
from agent_tool_reliability.models.qwen3_generation import (
    EXPECTED_MODEL_REPO,
    EXPECTED_MODEL_REVISION,
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SELECTED_IDS,
    verify_label_report,
)
from agent_tool_reliability.utils.runtime import (
    RuntimeSelection,
    choose_runtime,
)


EXPECTED_MODEL_CLASS = "Qwen3ForCausalLM"
EXPECTED_BASE_MODEL_CLASS = "Qwen3Model"
EXPECTED_LAYER_COUNT = 29
EXPECTED_HIDDEN_SIZE = 2_048
EXPECTED_VOCAB_SIZE = 151_936
EXPECTED_ARTIFACT_KEYS = (
    "hidden_states",
    "input_token_counts",
    "layer_indices",
    "task_ids",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
PHASE1D_IMPLEMENTATION_PATHS = (
    "scripts/generate_qwen3_labels.py",
    "src/agent_tool_reliability/datasets/preparation.py",
    "src/agent_tool_reliability/datasets/when2tool.py",
    "src/agent_tool_reliability/evaluation/label_protocol.py",
    "src/agent_tool_reliability/models/provenance.py",
    "src/agent_tool_reliability/models/qwen3.py",
    "src/agent_tool_reliability/models/qwen3_generation.py",
    "src/agent_tool_reliability/utils/runtime.py",
)
PHASE1D_VERIFICATION_BOUNDARY = {
    "numeric_correctness_recomputed_on_verify": False,
    "raw_output_persisted": False,
    "raw_output_reparsed": False,
    "report_bytes_anchored": True,
    "second_round_prompt_lineage_recomputed_on_verify": False,
    "structural_report_revalidation": True,
    "threat_model": "accidental-or-post-anchor-report-drift",
}


class HiddenStateError(RuntimeError):
    """Base error for Phase 1-E feature extraction and artifacts."""


class FeatureInputError(HiddenStateError):
    """A neutral/current tokenizer input violates the fixed contract."""


class FeatureProtocolMismatchError(HiddenStateError):
    """The tracked feature protocol differs from freshly derived values."""


class HiddenStateExtractionError(HiddenStateError):
    """Model loading or hidden-state extraction failed safely."""


class HiddenStateArtifactError(HiddenStateError):
    """A Safetensors, report, or evidence artifact violates its contract."""


@dataclass(frozen=True, slots=True)
class FeatureInputSummary:
    task_id: int
    source_semantic_sha256: str
    token_count: int
    last_token_index: int
    last_token_id: int
    input_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FeatureTokenizationSummary:
    selected: tuple[FeatureInputSummary, ...]
    aggregate_sha256: str
    total_tokens: int
    min_tokens: int
    max_tokens: int
    terminal_token_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [item.to_dict() for item in self.selected],
            "aggregate_sha256": self.aggregate_sha256,
            "total_tokens": self.total_tokens,
            "min_tokens": self.min_tokens,
            "max_tokens": self.max_tokens,
            "terminal_token_ids": list(self.terminal_token_ids),
        }


@dataclass(frozen=True, slots=True)
class LabelJoinItem:
    task_id: int
    difficulty: str
    source_semantic_sha256: str
    derived_tool_necessary: int | None
    status: str
    terminal_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LabelJoinSummary:
    selected: tuple[LabelJoinItem, ...]
    binary_valid_count: int
    unresolved_count: int
    label_zero_count: int
    label_one_count: int
    probe_training_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": [item.to_dict() for item in self.selected],
            "binary_valid_count": self.binary_valid_count,
            "unresolved_count": self.unresolved_count,
            "label_zero_count": self.label_zero_count,
            "label_one_count": self.label_one_count,
            "probe_training_allowed": self.probe_training_allowed,
        }


@dataclass(frozen=True, slots=True)
class HiddenStateObservation:
    task_id: int
    difficulty: str
    source_semantic_sha256: str
    derived_tool_necessary: int | None
    label_status: str
    terminal_reason: str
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
class HiddenModelRuntimeSummary:
    model_class: str
    base_model_class: str
    runtime_parameter_count: int
    input_output_embeddings_tied: bool
    model_memory_footprint_bytes: int
    parameter_devices: tuple[str, ...]
    floating_parameter_dtypes: tuple[str, ...]
    loading_info_counts: Mapping[str, int]
    attention_implementation: str = "eager"
    base_transformer_forward: bool = True
    output_hidden_states_requested: bool = True
    output_attentions_requested: bool = False
    cache_requested: bool = False
    logits_computed: bool = False
    generation_performed: bool = False
    silent_device_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["parameter_devices"] = list(self.parameter_devices)
        value["floating_parameter_dtypes"] = list(
            self.floating_parameter_dtypes
        )
        return value


@dataclass(frozen=True, slots=True)
class HiddenStateExtractionRun:
    hidden_states: Any
    task_ids: Any
    input_token_counts: Any
    layer_indices: Any
    observations: tuple[HiddenStateObservation, ...]
    model_runtime: HiddenModelRuntimeSummary


@dataclass(frozen=True, slots=True)
class HiddenArtifactSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    hidden_payload_sha256: str
    hidden_payload_size_bytes: int
    hidden_shape: tuple[int, int, int]
    task_ids: tuple[int, ...]
    input_token_counts: tuple[int, ...]
    layer_indices: tuple[int, ...]
    row_sha256: tuple[str, ...]
    all_finite: bool
    all_rows_nonzero: bool

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["hidden_shape"] = list(self.hidden_shape)
        value["task_ids"] = list(self.task_ids)
        value["input_token_counts"] = list(self.input_token_counts)
        value["layer_indices"] = list(self.layer_indices)
        value["row_sha256"] = list(self.row_sha256)
        return value


def _canonical_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python bool/int numeric coercion."""

    return canonical_json_bytes(left) == canonical_json_bytes(right)


def tokenize_feature_inputs(
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
) -> FeatureTokenizationSummary:
    """Tokenize all 12 neutral/current inputs without persisting raw text."""

    ordered = tuple(sorted(tasks, key=lambda task: task.id))
    ids = tuple(task.id for task in ordered)
    if ids != EXPECTED_SELECTED_IDS or any(type(task.id) is not int for task in ordered):
        raise FeatureInputError(
            f"feature input IDs differ: expected={EXPECTED_SELECTED_IDS}, observed={ids}"
        )

    selected: list[FeatureInputSummary] = []
    tools = project_tool_schemas()
    for task in ordered:
        try:
            encoded = tokenizer.apply_chat_template(
                build_feature_messages(task),
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )
        except Exception as error:
            raise FeatureInputError(
                f"feature tokenization failed for task {task.id}: "
                f"{type(error).__name__}"
            ) from None
        input_ids, attention_mask = _extract_flat_token_lists(encoded, task.id)
        if not (1 <= len(input_ids) <= MAX_INPUT_TOKENS):
            raise FeatureInputError(
                f"task {task.id} feature input has {len(input_ids)} tokens; "
                f"cap={MAX_INPUT_TOKENS}"
            )
        selected.append(
            FeatureInputSummary(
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
    terminal_ids = tuple(sorted({item.last_token_id for item in result}))
    return FeatureTokenizationSummary(
        selected=result,
        aggregate_sha256=sha256_bytes(
            canonical_json_bytes([item.to_dict() for item in result])
        ),
        total_tokens=sum(counts),
        min_tokens=min(counts),
        max_tokens=max(counts),
        terminal_token_ids=terminal_ids,
    )


def load_verified_label_join(
    *,
    label_report_path: Path,
    label_evidence_path: Path,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    project_root: Path,
) -> LabelJoinSummary:
    """Verify Phase 1-D structural evidence before joining labels by ID."""

    report = verify_label_report(
        label_report_path,
        model_manifest_path=model_manifest_path,
        dataset_manifest_path=dataset_manifest_path,
        phase1c_protocol_path=phase1c_protocol_path,
        label_protocol_path=label_protocol_path,
        expected_run_ids=EXPECTED_SELECTED_IDS,
    )
    _verify_phase1d_evidence(
        evidence_path=label_evidence_path,
        report_path=label_report_path,
        report=report,
        model_manifest_path=model_manifest_path,
        dataset_manifest_path=dataset_manifest_path,
        phase1c_protocol_path=phase1c_protocol_path,
        label_protocol_path=label_protocol_path,
        project_root=project_root,
    )

    raw = report.get("observations")
    if not isinstance(raw, list):
        raise HiddenStateArtifactError("Phase 1-D observations must be an array")
    selected: list[LabelJoinItem] = []
    for expected_id, item in zip(EXPECTED_SELECTED_IDS, raw, strict=True):
        if not isinstance(item, Mapping) or item.get("task_id") != expected_id:
            raise HiddenStateArtifactError("Phase 1-D label ID/order differs")
        label = item.get("derived_tool_necessary")
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise HiddenStateArtifactError(
                f"task {expected_id} label must be exact 0, 1, or null"
            )
        difficulty = item.get("difficulty")
        source_hash = item.get("source_semantic_sha256")
        status = item.get("status")
        terminal_reason = item.get("terminal_reason")
        if (
            difficulty not in ("easy", "medium", "hard")
            or not isinstance(source_hash, str)
            or _SHA256.fullmatch(source_hash) is None
            or not isinstance(status, str)
            or not isinstance(terminal_reason, str)
        ):
            raise HiddenStateArtifactError(
                f"task {expected_id} label metadata differs"
            )
        selected.append(
            LabelJoinItem(
                task_id=expected_id,
                difficulty=difficulty,
                source_semantic_sha256=source_hash,
                derived_tool_necessary=label,
                status=status,
                terminal_reason=terminal_reason,
            )
        )

    labels = [item.derived_tool_necessary for item in selected]
    zero = sum(value == 0 for value in labels)
    one = sum(value == 1 for value in labels)
    unresolved = sum(value is None for value in labels)
    summary = LabelJoinSummary(
        selected=tuple(selected),
        binary_valid_count=zero + one,
        unresolved_count=unresolved,
        label_zero_count=zero,
        label_one_count=one,
        probe_training_allowed=False,
    )
    if (zero, one, unresolved) != (6, 5, 1):
        raise HiddenStateArtifactError(
            f"Phase 1-D label counts differ: zero={zero}, one={one}, null={unresolved}"
        )
    return summary


def build_feature_protocol_config(
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    phase1d_protocol_path: Path,
    phase1d_report_path: Path,
    phase1d_evidence_path: Path,
    dataset_manifest: Mapping[str, Any],
    tokenization: FeatureTokenizationSummary,
    labels: LabelJoinSummary,
) -> dict[str, Any]:
    """Build the tracked reference/local feature extraction contract."""

    ids = [item.task_id for item in tokenization.selected]
    label_ids = [item.task_id for item in labels.selected]
    dataset_ids = dataset_manifest.get("selection", {}).get("selected_ids")
    if ids != list(EXPECTED_SELECTED_IDS) or label_ids != ids or dataset_ids != ids:
        raise FeatureProtocolMismatchError(
            "dataset, feature input, and label IDs must match exactly"
        )
    label_by_id = {item.task_id: item for item in labels.selected}
    for item in tokenization.selected:
        if item.source_semantic_sha256 != label_by_id[item.task_id].source_semantic_sha256:
            raise FeatureProtocolMismatchError(
                f"task {item.task_id} feature/label source hash differs"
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
            "selected_ids": ids,
        },
        "predecessor_contracts": {
            "phase1c_protocol_relative_path": (
                "configs/models/qwen3_1_7b_phase1c.v1.json"
            ),
            "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
            "phase1d_protocol_relative_path": (
                "configs/labels/qwen3_1_7b_calculator12_local_no_tool.v1.json"
            ),
            "phase1d_protocol_sha256": sha256_file(phase1d_protocol_path),
            "phase1d_report_relative_path": (
                "experiments/local/phase1d/qwen3_1_7b/"
                "calculator12_label_report.v1.json"
            ),
            "phase1d_report_sha256": sha256_file(phase1d_report_path),
            "phase1d_evidence_relative_path": (
                "experiments/manifests/phase1d_qwen3_1_7b_calculator12.v1.json"
            ),
            "phase1d_evidence_sha256": sha256_file(phase1d_evidence_path),
        },
        "reference_behavior": {
            "repository": "Trustworthy-ML-Lab/when2tool",
            "commit": REFERENCE_CODE_COMMIT,
            "prompt_mode": "current",
            "require_reasoning": False,
            "tool_schemas_visible": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "backend": "hugging-face-transformers",
            "compute_dtype": "bfloat16",
            "device_placement": "device_map-auto",
            "causal_lm_forward": True,
            "use_cache_explicitly_disabled": False,
            "attention_mask_forwarded": False,
            "position": "last-input-token-at-negative-index-one",
            "layers": "embedding-plus-all-transformer-layers",
            "storage_dtype": "float32",
            "storage_format": "torch-save-pt",
            "missing_label_behavior": "skip-with-index-alignment-risk",
            "source_result_claimed_by_local_run": False,
        },
        "local_behavior": {
            "project_authored_prompt": True,
            "source_equivalent_to_reference_prompt": False,
            "project_authored_tool_schemas": True,
            "source_equivalent_to_reference_tool_schemas": False,
            "reference_source_code_or_prompt_copied": False,
            "prompt_mode": "current-tool-choice",
            "user_policy_suffix_added": False,
            "output_format_instruction_added": False,
            "prompt_difference_is_intentional_for_non_generation_forward": True,
            "require_reasoning": False,
            "tool_schemas_visible": True,
            "tool_execution": False,
            "message_roles": ["system", "user"],
            "add_generation_prompt": True,
            "enable_thinking": False,
            "direct_chat_template_tokenization": True,
            "batch_size": 1,
            "truncation": False,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "attention_mask": "int64-all-ones",
            "backend": "transformers-4.55.2",
            "final_artifact_runtime": "darwin-arm64-mps-float16",
            "synthetic_test_runtime": "cpu-float32",
            "attention_implementation": "eager",
            "base_transformer_forward": True,
            "causal_lm_head_bypassed": True,
            "logits_computed": False,
            "use_cache": False,
            "output_hidden_states": True,
            "output_attentions": False,
            "generation": False,
            "silent_device_fallback": False,
        },
        "prompt_components": feature_prompt_component_hashes(),
        "tokenization": tokenization.to_dict(),
        "label_join": {
            **labels.to_dict(),
            "unresolved_encoding": {
                "json": None,
                "tensor_sentinel_used": False,
            },
            "join_key": "task_id",
            "exact_order_required": True,
        },
        "feature": {
            "position": "last-attended-input-token",
            "position_index": "token-count-minus-one",
            "last_token_is_generated": False,
            "layer_count": EXPECTED_LAYER_COUNT,
            "hidden_size": EXPECTED_HIDDEN_SIZE,
            "per_task_shape": [EXPECTED_LAYER_COUNT, EXPECTED_HIDDEN_SIZE],
            "full_shape": [
                len(EXPECTED_SELECTED_IDS),
                EXPECTED_LAYER_COUNT,
                EXPECTED_HIDDEN_SIZE,
            ],
            "layer_axis": {
                "0": "token-embedding-output",
                "1-27": "intermediate-decoder-layer-outputs",
                "28": "final-decoder-output-after-final-rmsnorm",
            },
            "runtime_dtype": "float16",
            "storage_device": "cpu",
            "storage_dtype": "float32",
            "storage_format": "safetensors",
            "safetensors_header_metadata_allowed": False,
            "artifact_tensor_keys": list(EXPECTED_ARTIFACT_KEYS),
            "hidden_payload_elements": (
                len(EXPECTED_SELECTED_IDS)
                * EXPECTED_LAYER_COUNT
                * EXPECTED_HIDDEN_SIZE
            ),
            "hidden_payload_size_bytes": (
                len(EXPECTED_SELECTED_IDS)
                * EXPECTED_LAYER_COUNT
                * EXPECTED_HIDDEN_SIZE
                * 4
            ),
            "flattened_width_not_materialized": (
                EXPECTED_LAYER_COUNT * EXPECTED_HIDDEN_SIZE
            ),
            "normalization_applied": False,
            "probe_training_allowed": False,
        },
        "persistence": dict(PERSISTENCE_FLAGS),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }


def assert_feature_protocol_matches(
    path: Path,
    actual: Mapping[str, Any],
) -> None:
    if not path.is_file():
        raise FeatureProtocolMismatchError(
            f"tracked feature protocol is missing: {path}"
        )
    try:
        expected = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise FeatureProtocolMismatchError(
            f"tracked feature protocol is invalid: {error}"
        ) from error
    if not _canonical_equal(expected, actual):
        raise FeatureProtocolMismatchError(
            "tracked feature protocol differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def _verify_phase1d_evidence(
    *,
    evidence_path: Path,
    report_path: Path,
    report: Mapping[str, Any],
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    project_root: Path,
) -> None:
    if not evidence_path.is_file():
        raise HiddenStateArtifactError(
            f"Phase 1-D evidence is missing: {evidence_path}"
        )
    evidence = load_strict_json(evidence_path)
    require_exact_keys(
        evidence,
        {
            "evidence_version",
            "scope",
            "report",
            "contracts",
            "implementation",
            "runtime",
            "summary",
            "verification_boundary",
        },
        "Phase 1-D evidence",
    )
    if evidence.get("evidence_version") != 1 or evidence.get("scope") != (
        "phase1d-local-behavioral-no-tool-labels"
    ):
        raise HiddenStateArtifactError("Phase 1-D evidence header differs")
    require_exact_keys(
        evidence.get("report"), {"relative_path", "sha256"}, "Phase 1-D report anchor"
    )
    expected_report = {
        "relative_path": (
            "experiments/local/phase1d/qwen3_1_7b/"
            "calculator12_label_report.v1.json"
        ),
        "sha256": sha256_file(report_path),
    }
    if not _canonical_equal(evidence["report"], expected_report):
        raise HiddenStateArtifactError("Phase 1-D report anchor differs")
    expected_contracts = {
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
        "label_protocol_sha256": sha256_file(label_protocol_path),
        "initial_tokenization_sha256": report["protocol"][
            "initial_tokenization_sha256"
        ],
    }
    if not _canonical_equal(evidence.get("contracts"), expected_contracts):
        raise HiddenStateArtifactError("Phase 1-D evidence contracts differ")
    if not _canonical_equal(evidence.get("summary"), report.get("summary")):
        raise HiddenStateArtifactError("Phase 1-D evidence summary differs")

    implementation = evidence.get("implementation")
    require_exact_keys(
        implementation,
        {"files_sha256", "uv_lock_sha256"},
        "Phase 1-D implementation anchor",
    )
    files = implementation["files_sha256"]
    if not isinstance(files, Mapping) or tuple(sorted(files)) != tuple(
        sorted(PHASE1D_IMPLEMENTATION_PATHS)
    ):
        raise HiddenStateArtifactError("Phase 1-D implementation files are missing")
    for relative_path, expected_hash in files.items():
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or Path(relative_path).is_absolute()
            or ".." in Path(relative_path).parts
            or not isinstance(expected_hash, str)
            or _SHA256.fullmatch(expected_hash) is None
        ):
            raise HiddenStateArtifactError(
                "Phase 1-D implementation path/hash is invalid"
            )
        implementation_path = project_root / relative_path
        if not implementation_path.is_file() or sha256_file(implementation_path) != expected_hash:
            raise HiddenStateArtifactError(
                f"Phase 1-D implementation drift: {relative_path}"
            )
    uv_lock = project_root / "uv.lock"
    if sha256_file(uv_lock) != implementation["uv_lock_sha256"]:
        raise HiddenStateArtifactError("Phase 1-D uv.lock anchor differs")
    if not _canonical_equal(
        evidence.get("verification_boundary"), PHASE1D_VERIFICATION_BOUNDARY
    ):
        raise HiddenStateArtifactError("Phase 1-D verification boundary differs")
    _validate_phase1d_recorded_runtime(
        evidence.get("runtime"), report_runtime=report.get("runtime")
    )


def _validate_phase1d_recorded_runtime(
    value: Any, *, report_runtime: Any
) -> None:
    require_exact_keys(
        value,
        {"python", "platform", "packages", "torch", "selection"},
        "Phase 1-D evidence runtime",
    )
    require_exact_keys(
        value["python"],
        {"version", "target", "matches_target"},
        "Phase 1-D runtime.python",
    )
    require_exact_keys(
        value["platform"],
        {"system", "machine"},
        "Phase 1-D runtime.platform",
    )
    require_exact_keys(
        value["packages"],
        {"numpy", "safetensors", "torch", "transformers"},
        "Phase 1-D runtime.packages",
    )
    require_exact_keys(
        value["torch"],
        {
            "version",
            "mps_backend_present",
            "mps_built",
            "mps_available",
            "cuda_available",
            "deterministic_algorithms_enabled",
        },
        "Phase 1-D runtime.torch",
    )
    expected_static = {
        "python": {
            "version": "3.11.15",
            "target": "3.11",
            "matches_target": True,
        },
        "platform": {"system": "Darwin", "machine": "arm64"},
        "packages": {
            "numpy": "2.2.6",
            "safetensors": "0.5.3",
            "torch": "2.6.0",
            "transformers": "4.55.2",
        },
        "selection": report_runtime,
    }
    observed_static = {
        "python": value["python"],
        "platform": value["platform"],
        "packages": value["packages"],
        "selection": value["selection"],
    }
    if not _canonical_equal(observed_static, expected_static):
        raise HiddenStateArtifactError("Phase 1-D recorded runtime differs")
    torch = value["torch"]
    if torch["version"] != "2.6.0" or any(
        type(torch[name]) is not bool
        for name in (
            "mps_backend_present",
            "mps_built",
            "mps_available",
            "cuda_available",
            "deterministic_algorithms_enabled",
        )
    ):
        raise HiddenStateArtifactError("Phase 1-D torch runtime facts differ")
    derived = choose_runtime(
        mps_backend_present=torch["mps_backend_present"],
        mps_built=torch["mps_built"],
        mps_available=torch["mps_available"],
    ).to_dict()
    if not _canonical_equal(derived, value["selection"]):
        raise HiddenStateArtifactError("Phase 1-D runtime selection differs")


def _extract_flat_token_lists(
    encoded: Mapping[str, Any], task_id: int
) -> tuple[list[int], list[int]]:
    if not isinstance(encoded, Mapping):
        raise FeatureInputError(f"task {task_id} tokenizer output must be an object")
    input_ids = encoded.get("input_ids")
    attention_mask = encoded.get("attention_mask")
    if (
        not isinstance(input_ids, list)
        or not isinstance(attention_mask, list)
        or not input_ids
        or len(input_ids) != len(attention_mask)
        or any(type(value) is not int for value in input_ids)
        or any(type(value) is not int for value in attention_mask)
        or any(value != 1 for value in attention_mask)
    ):
        raise FeatureInputError(
            f"task {task_id} requires flat integer IDs and an all-one mask"
        )
    return input_ids, attention_mask


def run_qwen_hidden_state_extraction(
    *,
    verified: VerifiedModelSnapshot,
    tokenizer: Any,
    tasks: Sequence[When2ToolTask],
    source_semantic_hashes: Mapping[int, str],
    tokenization: FeatureTokenizationSummary,
    labels: LabelJoinSummary,
    selection: RuntimeSelection,
    expected_parameter_count: int | None = EXPECTED_PARAMETER_COUNT,
    expected_layer_count: int = EXPECTED_LAYER_COUNT,
    expected_hidden_size: int = EXPECTED_HIDDEN_SIZE,
    expected_vocab_size: int = EXPECTED_VOCAB_SIZE,
    model_loader: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> HiddenStateExtractionRun:
    """Load once and retain only every layer's last input-token state."""

    if torch_module is None:
        import torch as torch_module
    if model_loader is None:
        from transformers import AutoModelForCausalLM

        model_loader = AutoModelForCausalLM.from_pretrained
    if selection.device == "mps" and os.environ.get(
        "PYTORCH_ENABLE_MPS_FALLBACK"
    ) not in (None, "", "0"):
        raise HiddenStateExtractionError(
            "PYTORCH_ENABLE_MPS_FALLBACK must be unset or 0"
        )

    ordered = tuple(sorted(tasks, key=lambda task: task.id))
    ids = tuple(task.id for task in ordered)
    if (
        not ids
        or len(ids) != len(set(ids))
        or tuple(sorted(ids)) != ids
        or any(type(task_id) is not int for task_id in ids)
        or any(task_id not in EXPECTED_SELECTED_IDS for task_id in ids)
    ):
        raise HiddenStateExtractionError(f"unsupported feature task IDs: {ids}")
    if set(ids) != set(source_semantic_hashes):
        raise HiddenStateExtractionError(
            "feature task IDs and source semantic hashes differ"
        )
    if any(
        type(task_id) is not int
        or not isinstance(value, str)
        or _SHA256.fullmatch(value) is None
        for task_id, value in source_semantic_hashes.items()
    ):
        raise HiddenStateExtractionError("source semantic hash mapping is invalid")

    token_by_id = {item.task_id: item for item in tokenization.selected}
    label_by_id = {item.task_id: item for item in labels.selected}
    if set(token_by_id) != set(EXPECTED_SELECTED_IDS) or set(label_by_id) != set(
        EXPECTED_SELECTED_IDS
    ):
        raise HiddenStateExtractionError(
            "feature tokenization and label joins must retain all 12 source IDs"
        )
    for task in ordered:
        source_hash = source_semantic_hashes[task.id]
        if (
            task_sha256(task) != source_hash
            or token_by_id[task.id].source_semantic_sha256 != source_hash
            or label_by_id[task.id].source_semantic_sha256 != source_hash
        ):
            raise HiddenStateExtractionError(
                f"task {task.id} semantic hash differs from fixed contracts"
            )

    dtype = getattr(torch_module, selection.dtype, None)
    if dtype is None:
        raise HiddenStateExtractionError(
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
            raise HiddenStateExtractionError(
                f"verified model load failed: {type(error).__name__}"
            ) from None
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise HiddenStateExtractionError(
                "model loader did not return loading information"
            )
        model, loading_info = loaded
        loaded = None
        loading_counts = _validate_loading_info(loading_info)
        model.eval()
        model.to(selection.device)
        _synchronize(torch_module, selection)

        model_class = type(model).__name__
        base_model = getattr(model, "model", None)
        base_model_class = type(base_model).__name__
        if model_class != EXPECTED_MODEL_CLASS:
            raise HiddenStateExtractionError(
                f"model class differs: {model_class}"
            )
        if base_model is None or base_model_class != EXPECTED_BASE_MODEL_CLASS:
            raise HiddenStateExtractionError(
                f"base model class differs: {base_model_class}"
            )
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
            raise HiddenStateExtractionError(
                f"model config differs: expected={expected_config}, "
                f"observed={observed_config}"
            )
        parameter_count = int(model.num_parameters())
        if (
            expected_parameter_count is not None
            and parameter_count != expected_parameter_count
        ):
            raise HiddenStateExtractionError(
                "runtime parameter count differs: "
                f"expected={expected_parameter_count}, observed={parameter_count}"
            )
        devices, dtypes = _model_placement(model)
        if devices != (selection.device,) or dtypes != (selection.dtype,):
            raise HiddenStateExtractionError(
                f"model placement differs: devices={devices}, dtypes={dtypes}"
            )
        input_weight = model.get_input_embeddings().weight
        output_weight = model.get_output_embeddings().weight
        tied = input_weight is output_weight
        if bool(getattr(config, "tie_word_embeddings", False)) and not tied:
            raise HiddenStateExtractionError(
                "input and output embeddings are not tied"
            )

        observations: list[HiddenStateObservation] = []
        for task in ordered:
            row = _extract_task_hidden_row(
                model=model,
                base_model=base_model,
                tokenizer=tokenizer,
                task=task,
                expected_input=token_by_id[task.id],
                selection=selection,
                expected_layer_count=expected_layer_count,
                expected_hidden_size=expected_hidden_size,
                torch_module=torch_module,
            )
            rows.append(row)
            label = label_by_id[task.id]
            observations.append(
                HiddenStateObservation(
                    task_id=task.id,
                    difficulty=label.difficulty,
                    source_semantic_sha256=source_semantic_hashes[task.id],
                    derived_tool_necessary=label.derived_tool_necessary,
                    label_status=label.status,
                    terminal_reason=label.terminal_reason,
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

        hidden_states = torch_module.stack(rows, dim=0).contiguous()
        task_ids = torch_module.tensor(ids, dtype=torch_module.int64)
        input_token_counts = torch_module.tensor(
            [token_by_id[task_id].token_count for task_id in ids],
            dtype=torch_module.int64,
        )
        layer_indices = torch_module.arange(
            expected_layer_count, dtype=torch_module.int64
        )
        runtime = HiddenModelRuntimeSummary(
            model_class=model_class,
            base_model_class=base_model_class,
            runtime_parameter_count=parameter_count,
            input_output_embeddings_tied=tied,
            model_memory_footprint_bytes=int(model.get_memory_footprint()),
            parameter_devices=devices,
            floating_parameter_dtypes=dtypes,
            loading_info_counts=loading_counts,
        )
        return HiddenStateExtractionRun(
            hidden_states=hidden_states,
            task_ids=task_ids,
            input_token_counts=input_token_counts,
            layer_indices=layer_indices,
            observations=tuple(observations),
            model_runtime=runtime,
        )
    finally:
        output_weight = None
        input_weight = None
        loading_info = None
        loaded = None
        base_model = None
        model = None
        gc.collect()
        if selection.device == "mps" and hasattr(torch_module, "mps"):
            _synchronize(torch_module, selection)
            torch_module.mps.empty_cache()
            _synchronize(torch_module, selection)


def _extract_task_hidden_row(
    *,
    model: Any,
    base_model: Any,
    tokenizer: Any,
    task: When2ToolTask,
    expected_input: FeatureInputSummary,
    selection: RuntimeSelection,
    expected_layer_count: int,
    expected_hidden_size: int,
    torch_module: Any,
) -> Any:
    """Run one base-transformer forward in an inner cleanup boundary."""

    encoded = None
    input_ids = None
    attention_mask = None
    outputs = None
    hidden_states = None
    last_hidden_state = None
    selected = None
    cpu_row = None
    try:
        try:
            encoded = tokenizer.apply_chat_template(
                build_feature_messages(task),
                tools=project_tool_schemas(),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception as error:
            raise HiddenStateExtractionError(
                f"task {task.id} tensor tokenization failed: "
                f"{type(error).__name__}"
            ) from None
        if not isinstance(encoded, Mapping):
            raise HiddenStateExtractionError("tokenizer tensor output must be an object")
        input_ids = encoded.get("input_ids")
        attention_mask = encoded.get("attention_mask")
        if input_ids is None or attention_mask is None:
            raise HiddenStateExtractionError(
                "tokenizer tensor output lacks input IDs or attention mask"
            )
        if (
            input_ids.ndim != 2
            or tuple(input_ids.shape) != tuple(attention_mask.shape)
            or int(input_ids.shape[0]) != 1
            or input_ids.dtype != torch_module.long
            or attention_mask.dtype != torch_module.long
        ):
            raise HiddenStateExtractionError("feature input tensor contract differs")
        input_values = input_ids[0].tolist()
        attention_values = attention_mask[0].tolist()
        if any(type(value) is not int for value in input_values) or any(
            type(value) is not int or value != 1 for value in attention_values
        ):
            raise HiddenStateExtractionError(
                "feature input requires integer IDs and an all-one mask"
            )
        observed_input = {
            "token_count": len(input_values),
            "last_token_index": len(input_values) - 1,
            "last_token_id": input_values[-1] if input_values else None,
            "input_ids_sha256": sha256_bytes(canonical_json_bytes(input_values)),
        }
        expected_values = {
            "token_count": expected_input.token_count,
            "last_token_index": expected_input.last_token_index,
            "last_token_id": expected_input.last_token_id,
            "input_ids_sha256": expected_input.input_ids_sha256,
        }
        if not input_values or not _canonical_equal(observed_input, expected_values):
            raise HiddenStateExtractionError(
                f"task {task.id} tensor tokenization differs from protocol"
            )
        input_ids = input_ids.to(selection.device)
        attention_mask = attention_mask.to(selection.device)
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
            raise HiddenStateExtractionError(
                f"task {task.id} base-transformer forward failed: "
                f"{type(error).__name__}"
            ) from None
        output_keys = set(outputs.keys()) if hasattr(outputs, "keys") else set()
        if output_keys != {"last_hidden_state", "hidden_states"}:
            raise HiddenStateExtractionError(
                f"base-transformer output keys differ: {sorted(output_keys)}"
            )
        if getattr(outputs, "logits", None) is not None:
            raise HiddenStateExtractionError("base-transformer unexpectedly returned logits")
        if getattr(outputs, "past_key_values", None) is not None:
            raise HiddenStateExtractionError("base-transformer unexpectedly returned cache")
        if getattr(outputs, "attentions", None) is not None:
            raise HiddenStateExtractionError(
                "base-transformer unexpectedly returned attentions"
            )
        hidden_states = getattr(outputs, "hidden_states", None)
        last_hidden_state = getattr(outputs, "last_hidden_state", None)
        if (
            not isinstance(hidden_states, tuple)
            or len(hidden_states) != expected_layer_count
            or last_hidden_state is None
        ):
            raise HiddenStateExtractionError(
                "base-transformer hidden-state tuple differs"
            )
        expected_shape = (1, len(input_values), expected_hidden_size)
        for layer_index, state in enumerate(hidden_states):
            if tuple(int(value) for value in state.shape) != expected_shape:
                raise HiddenStateExtractionError(
                    f"hidden layer {layer_index} shape differs"
                )
            if (
                state.device.type != selection.device
                or str(state.dtype).removeprefix("torch.") != selection.dtype
            ):
                raise HiddenStateExtractionError(
                    f"hidden layer {layer_index} placement differs"
                )
        if not torch_module.equal(hidden_states[-1], last_hidden_state):
            raise HiddenStateExtractionError(
                "final hidden tuple entry differs from last_hidden_state"
            )
        selected = torch_module.stack(
            [state[0, expected_input.last_token_index, :] for state in hidden_states],
            dim=0,
        )
        cpu_row = selected.to(
            device="cpu", dtype=torch_module.float32
        ).contiguous()
        if tuple(cpu_row.shape) != (expected_layer_count, expected_hidden_size):
            raise HiddenStateExtractionError("stored hidden row shape differs")
        if not bool(torch_module.isfinite(cpu_row).all().item()):
            raise HiddenStateExtractionError(
                f"task {task.id} hidden row contains non-finite values"
            )
        if not bool(torch_module.count_nonzero(cpu_row).item()):
            raise HiddenStateExtractionError(f"task {task.id} hidden row is all zero")
        return cpu_row
    finally:
        selected = None
        last_hidden_state = None
        hidden_states = None
        outputs = None
        attention_mask = None
        input_ids = None
        encoded = None
        if selection.device == "mps" and hasattr(torch_module, "mps"):
            _synchronize(torch_module, selection)
            torch_module.mps.empty_cache()
            _synchronize(torch_module, selection)


def _validate_loading_info(loading_info: Any) -> dict[str, int]:
    if not isinstance(loading_info, Mapping):
        raise HiddenStateExtractionError("loading information must be an object")
    counts: dict[str, int] = {}
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        value = loading_info.get(key)
        if not isinstance(value, list):
            raise HiddenStateExtractionError(
                f"loading information {key} must be an array"
            )
        counts[key] = len(value)
    if any(counts.values()):
        raise HiddenStateExtractionError(
            f"model loading information is not empty: {counts}"
        )
    return {key: counts[key] for key in sorted(counts)}


def _model_placement(model: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    devices = tuple(
        sorted({parameter.device.type for parameter in model.parameters()})
    )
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


def _synchronize(torch_module: Any, selection: RuntimeSelection) -> None:
    if selection.device == "mps" and hasattr(torch_module, "mps"):
        torch_module.mps.synchronize()


def _tensor_payload_bytes(tensor: Any, *, dtype: str) -> bytes:
    import numpy as np

    array = tensor.detach().to(device="cpu").contiguous().numpy()
    if dtype == "float32":
        normalized = np.asarray(array, dtype="<f4", order="C")
    elif dtype == "int64":
        normalized = np.asarray(array, dtype="<i8", order="C")
    else:
        raise HiddenStateArtifactError(f"unsupported canonical tensor dtype: {dtype}")
    return normalized.tobytes(order="C")


def _hidden_row_sha256(row: Any) -> str:
    shape = [int(value) for value in row.shape]
    header = {
        "dtype": "float32-little-endian",
        "shape": shape,
        "layout": "c-contiguous",
    }
    return sha256_bytes(
        canonical_json_bytes(header)
        + b"\0"
        + _tensor_payload_bytes(row, dtype="float32")
    )


def _artifact_semantic_sha256(tensors: Mapping[str, Any]) -> str:
    records: list[dict[str, Any]] = []
    for name in sorted(tensors):
        tensor = tensors[name]
        dtype = (
            "float32"
            if str(tensor.dtype).removeprefix("torch.") == "float32"
            else "int64"
            if str(tensor.dtype).removeprefix("torch.") == "int64"
            else "unsupported"
        )
        payload = _tensor_payload_bytes(tensor, dtype=dtype)
        records.append(
            {
                "name": name,
                "dtype": f"{dtype}-little-endian",
                "shape": [int(value) for value in tensor.shape],
                "payload_sha256": sha256_bytes(payload),
                "payload_size_bytes": len(payload),
            }
        )
    return sha256_bytes(canonical_json_bytes(records))


def verify_hidden_state_artifact(
    path: Path,
    *,
    expected_task_ids: Sequence[int],
    expected_input_token_counts: Sequence[int],
    expected_layer_count: int = EXPECTED_LAYER_COUNT,
    expected_hidden_size: int = EXPECTED_HIDDEN_SIZE,
) -> HiddenArtifactSummary:
    """Verify Safetensors header, all tensor bytes, ordering, and finiteness."""

    expected_ids = tuple(expected_task_ids)
    expected_counts = tuple(expected_input_token_counts)
    if (
        not expected_ids
        or len(expected_ids) != len(set(expected_ids))
        or tuple(sorted(expected_ids)) != expected_ids
        or any(type(value) is not int for value in expected_ids)
        or len(expected_counts) != len(expected_ids)
        or any(
            type(value) is not int or not (1 <= value <= MAX_INPUT_TOKENS)
            for value in expected_counts
        )
    ):
        raise HiddenStateArtifactError("expected artifact IDs/counts are invalid")
    if not path.is_file():
        raise HiddenStateArtifactError(f"hidden-state artifact is missing: {path}")
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as source:
            keys = tuple(sorted(source.keys()))
            metadata = source.metadata()
            if keys != tuple(sorted(EXPECTED_ARTIFACT_KEYS)):
                raise HiddenStateArtifactError(
                    f"hidden-state tensor keys differ: {keys}"
                )
            if metadata is not None:
                raise HiddenStateArtifactError(
                    "hidden-state Safetensors metadata must be empty"
                )
            tensors = {name: source.get_tensor(name) for name in keys}
    except HiddenStateArtifactError:
        raise
    except Exception as error:
        raise HiddenStateArtifactError(
            f"hidden-state Safetensors is invalid: {type(error).__name__}"
        ) from None

    hidden = tensors["hidden_states"]
    task_ids_tensor = tensors["task_ids"]
    counts_tensor = tensors["input_token_counts"]
    layers_tensor = tensors["layer_indices"]
    if str(hidden.dtype).removeprefix("torch.") != "float32":
        raise HiddenStateArtifactError("hidden_states must use float32")
    for name, tensor in (
        ("task_ids", task_ids_tensor),
        ("input_token_counts", counts_tensor),
        ("layer_indices", layers_tensor),
    ):
        if str(tensor.dtype).removeprefix("torch.") != "int64":
            raise HiddenStateArtifactError(f"{name} must use int64")
    expected_shape = (
        len(expected_ids),
        expected_layer_count,
        expected_hidden_size,
    )
    if tuple(int(value) for value in hidden.shape) != expected_shape:
        raise HiddenStateArtifactError(
            f"hidden_states shape differs: {tuple(hidden.shape)}"
        )
    if tuple(task_ids_tensor.shape) != (len(expected_ids),):
        raise HiddenStateArtifactError("task_ids shape differs")
    if tuple(counts_tensor.shape) != (len(expected_ids),):
        raise HiddenStateArtifactError("input_token_counts shape differs")
    if tuple(layers_tensor.shape) != (expected_layer_count,):
        raise HiddenStateArtifactError("layer_indices shape differs")
    task_ids = tuple(int(value) for value in task_ids_tensor.tolist())
    counts = tuple(int(value) for value in counts_tensor.tolist())
    layers = tuple(int(value) for value in layers_tensor.tolist())
    if task_ids != expected_ids:
        raise HiddenStateArtifactError("artifact task ID/order differs")
    if counts != expected_counts:
        raise HiddenStateArtifactError("artifact input token counts differ")
    if layers != tuple(range(expected_layer_count)):
        raise HiddenStateArtifactError("artifact layer indices differ")
    import torch

    finite = bool(torch.isfinite(hidden).all().item())
    if not finite:
        raise HiddenStateArtifactError("artifact hidden states are non-finite")
    row_nonzero = tuple(
        bool(torch.count_nonzero(hidden[index]).item())
        for index in range(len(expected_ids))
    )
    if not all(row_nonzero):
        raise HiddenStateArtifactError("artifact contains an all-zero feature row")

    hidden_payload = _tensor_payload_bytes(hidden, dtype="float32")
    row_hashes = tuple(_hidden_row_sha256(hidden[index]) for index in range(len(expected_ids)))
    size_bytes = path.stat().st_size
    if size_bytes <= len(hidden_payload):
        raise HiddenStateArtifactError("Safetensors file is smaller than its payload")
    return HiddenArtifactSummary(
        file_sha256=sha256_file(path),
        size_bytes=size_bytes,
        semantic_sha256=_artifact_semantic_sha256(tensors),
        hidden_payload_sha256=sha256_bytes(hidden_payload),
        hidden_payload_size_bytes=len(hidden_payload),
        hidden_shape=expected_shape,
        task_ids=task_ids,
        input_token_counts=counts,
        layer_indices=layers,
        row_sha256=row_hashes,
        all_finite=finite,
        all_rows_nonzero=all(row_nonzero),
    )


def write_hidden_state_artifact_atomic(
    path: Path,
    run: HiddenStateExtractionRun,
    *,
    expected_layer_count: int = EXPECTED_LAYER_COUNT,
    expected_hidden_size: int = EXPECTED_HIDDEN_SIZE,
) -> HiddenArtifactSummary:
    """Verify a Safetensors candidate before replacing an existing artifact."""

    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    candidate: Path | None = None
    expected_ids = tuple(int(value) for value in run.task_ids.tolist())
    expected_counts = tuple(int(value) for value in run.input_token_counts.tolist())
    tensors = {
        "hidden_states": run.hidden_states.detach().to("cpu").contiguous(),
        "input_token_counts": run.input_token_counts.detach().to("cpu").contiguous(),
        "layer_indices": run.layer_indices.detach().to("cpu").contiguous(),
        "task_ids": run.task_ids.detach().to("cpu").contiguous(),
    }
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".candidate.safetensors",
            delete=False,
        ) as temporary:
            candidate = Path(temporary.name)
        save_file(tensors, str(candidate))
        summary = verify_hidden_state_artifact(
            candidate,
            expected_task_ids=expected_ids,
            expected_input_token_counts=expected_counts,
            expected_layer_count=expected_layer_count,
            expected_hidden_size=expected_hidden_size,
        )
        os.replace(candidate, path)
        candidate = None
        return summary
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def ensure_local_output_path(path: Path, *, local_root: Path) -> Path:
    """Reject output overrides that escape the ignored local artifact tree."""

    resolved = path.expanduser().resolve()
    root = local_root.expanduser().resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise HiddenStateArtifactError(
            f"output path escapes the local artifact tree: {path}"
        ) from error
    if not relative.parts:
        raise HiddenStateArtifactError("output path cannot be the local root")
    return resolved


def project_relative_path(path: Path, *, project_root: Path) -> str:
    resolved = path.expanduser().resolve()
    root = project_root.expanduser().resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise HiddenStateArtifactError(
            f"path is outside the project root: {path}"
        ) from error
    if not relative.parts:
        raise HiddenStateArtifactError("project-relative artifact path is empty")
    return relative.as_posix()


def build_hidden_state_report(
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    phase1d_protocol_path: Path,
    phase1d_report_path: Path,
    phase1d_evidence_path: Path,
    feature_protocol_path: Path,
    dataset_manifest: Mapping[str, Any],
    tokenization: FeatureTokenizationSummary,
    labels: LabelJoinSummary,
    selection: RuntimeSelection,
    run: HiddenStateExtractionRun,
    artifact_path: Path,
    artifact: HiddenArtifactSummary,
    project_root: Path,
) -> dict[str, Any]:
    """Build a raw-free local report that is bound to verified tensor bytes."""

    observations = tuple(sorted(run.observations, key=lambda item: item.task_id))
    run_ids = tuple(item.task_id for item in observations)
    if run_ids != artifact.task_ids:
        raise HiddenStateArtifactError("run observations and artifact IDs differ")
    token_by_id = {item.task_id: item for item in tokenization.selected}
    label_by_id = {item.task_id: item for item in labels.selected}
    row_by_id = {
        item["id"]: item
        for item in dataset_manifest.get("selection", {}).get("selected_rows", [])
        if isinstance(item, Mapping) and type(item.get("id")) is int
    }
    if set(token_by_id) != set(EXPECTED_SELECTED_IDS) or set(label_by_id) != set(
        EXPECTED_SELECTED_IDS
    ) or set(row_by_id) != set(EXPECTED_SELECTED_IDS):
        raise HiddenStateArtifactError("full source contracts are incomplete")
    for index, observation in enumerate(observations):
        expected = token_by_id[observation.task_id]
        label = label_by_id[observation.task_id]
        if (
            observation.source_semantic_sha256
            != row_by_id[observation.task_id]["semantic_sha256"]
            or observation.source_semantic_sha256
            != expected.source_semantic_sha256
            or observation.source_semantic_sha256
            != label.source_semantic_sha256
            or observation.feature_values_sha256 != artifact.row_sha256[index]
        ):
            raise HiddenStateArtifactError(
                f"task {observation.task_id} report join differs"
            )
    full = run_ids == EXPECTED_SELECTED_IDS
    report = {
        "report_version": 1,
        "status": "success",
        "scope": (
            "phase1e-local-current-hidden-states"
            if full
            else "phase1e-local-current-hidden-state-subset"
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
            "source_selected_ids": list(EXPECTED_SELECTED_IDS),
            "run_ids": list(run_ids),
        },
        "predecessors": {
            "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
            "phase1d_protocol_sha256": sha256_file(phase1d_protocol_path),
            "phase1d_report_sha256": sha256_file(phase1d_report_path),
            "phase1d_evidence_sha256": sha256_file(phase1d_evidence_path),
        },
        "protocol": {
            "name": PROTOCOL_NAME,
            "config_sha256": sha256_file(feature_protocol_path),
            "tokenization_aggregate_sha256": tokenization.aggregate_sha256,
        },
        "runtime": selection.to_dict(),
        "model_runtime": run.model_runtime.to_dict(),
        "artifact": {
            "relative_path": project_relative_path(
                artifact_path, project_root=project_root
            ),
            **artifact.to_dict(),
        },
        "observations": [item.to_dict() for item in observations],
        "summary": _summarize_hidden_observations(observations, artifact),
        "persistence": dict(PERSISTENCE_FLAGS),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }
    validate_feature_json_safety(report)
    return report


def verify_hidden_state_report(
    path: Path,
    *,
    artifact_path: Path,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    phase1d_protocol_path: Path,
    phase1d_report_path: Path,
    phase1d_evidence_path: Path,
    feature_protocol_path: Path,
    expected_run_ids: Sequence[int],
    project_root: Path,
) -> Mapping[str, Any]:
    """Strictly revalidate report structure and every stored tensor digest."""

    expected_ids = tuple(expected_run_ids)
    if (
        not expected_ids
        or len(expected_ids) != len(set(expected_ids))
        or tuple(sorted(expected_ids)) != expected_ids
        or any(type(task_id) is not int for task_id in expected_ids)
        or any(task_id not in EXPECTED_SELECTED_IDS for task_id in expected_ids)
    ):
        raise HiddenStateArtifactError(f"invalid expected feature IDs: {expected_ids}")
    if not path.is_file():
        raise HiddenStateArtifactError(f"hidden-state report is missing: {path}")
    report = load_strict_json(path)
    if not isinstance(report, Mapping):
        raise HiddenStateArtifactError("hidden-state report must be an object")
    validate_feature_json_safety(report)
    require_exact_keys(
        report,
        {
            "report_version",
            "status",
            "scope",
            "model",
            "dataset",
            "predecessors",
            "protocol",
            "runtime",
            "model_runtime",
            "artifact",
            "observations",
            "summary",
            "persistence",
            "excluded_scopes",
        },
        "hidden-state report",
    )
    expected_header = {
        "report_version": 1,
        "status": "success",
        "scope": (
            "phase1e-local-current-hidden-states"
            if expected_ids == EXPECTED_SELECTED_IDS
            else "phase1e-local-current-hidden-state-subset"
        ),
        "excluded_scopes": list(EXCLUDED_SCOPES),
    }
    if not _canonical_equal(
        {key: report.get(key) for key in expected_header}, expected_header
    ):
        raise HiddenStateArtifactError("hidden-state report header differs")

    feature_protocol = load_strict_json(feature_protocol_path)
    dataset_manifest = load_strict_json(dataset_manifest_path)
    if not isinstance(feature_protocol, Mapping) or not isinstance(
        dataset_manifest, Mapping
    ):
        raise HiddenStateArtifactError("feature protocol or dataset manifest is invalid")
    token_contract = feature_protocol.get("tokenization")
    label_contract = feature_protocol.get("label_join")
    if not isinstance(token_contract, Mapping) or not isinstance(
        label_contract, Mapping
    ):
        raise HiddenStateArtifactError("feature protocol joins are missing")
    token_values = token_contract.get("selected")
    label_values = label_contract.get("selected")
    if not isinstance(token_values, list) or not isinstance(label_values, list):
        raise HiddenStateArtifactError("feature protocol selected metadata differs")
    token_by_id = _strict_object_by_task_id(token_values, "tokenization")
    label_by_id = _strict_object_by_task_id(label_values, "label join")
    if tuple(token_by_id) != EXPECTED_SELECTED_IDS or tuple(label_by_id) != (
        EXPECTED_SELECTED_IDS
    ):
        raise HiddenStateArtifactError("feature protocol source ID order differs")

    expected_counts = tuple(
        _exact_int(token_by_id[task_id].get("token_count"), "token count")
        for task_id in expected_ids
    )
    artifact_summary = verify_hidden_state_artifact(
        artifact_path,
        expected_task_ids=expected_ids,
        expected_input_token_counts=expected_counts,
    )
    expected_model = {
        "repo_id": EXPECTED_MODEL_REPO,
        "revision": EXPECTED_MODEL_REVISION,
        "manifest_sha256": sha256_file(model_manifest_path),
    }
    expected_dataset = {
        "manifest_sha256": sha256_file(dataset_manifest_path),
        "semantic_rows_sha256": dataset_manifest["selection"][
            "semantic_rows_sha256"
        ],
        "source_selected_ids": list(EXPECTED_SELECTED_IDS),
        "run_ids": list(expected_ids),
    }
    expected_predecessors = {
        "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
        "phase1d_protocol_sha256": sha256_file(phase1d_protocol_path),
        "phase1d_report_sha256": sha256_file(phase1d_report_path),
        "phase1d_evidence_sha256": sha256_file(phase1d_evidence_path),
    }
    expected_protocol = {
        "name": PROTOCOL_NAME,
        "config_sha256": sha256_file(feature_protocol_path),
        "tokenization_aggregate_sha256": token_contract.get("aggregate_sha256"),
    }
    for label, observed, expected in (
        ("model", report.get("model"), expected_model),
        ("dataset", report.get("dataset"), expected_dataset),
        ("predecessors", report.get("predecessors"), expected_predecessors),
        ("protocol", report.get("protocol"), expected_protocol),
    ):
        if not _canonical_equal(observed, expected):
            raise HiddenStateArtifactError(f"hidden-state report {label} differs")

    runtime = report.get("runtime")
    _validate_selection(runtime, full=expected_ids == EXPECTED_SELECTED_IDS)
    _validate_hidden_model_runtime(report.get("model_runtime"), runtime)
    expected_artifact = {
        "relative_path": project_relative_path(
            artifact_path, project_root=project_root
        ),
        **artifact_summary.to_dict(),
    }
    if not _canonical_equal(report.get("artifact"), expected_artifact):
        raise HiddenStateArtifactError("hidden-state report artifact anchor differs")

    raw_observations = report.get("observations")
    if not isinstance(raw_observations, list) or len(raw_observations) != len(
        expected_ids
    ):
        raise HiddenStateArtifactError("hidden-state observations differ in length")
    expected_observations: list[dict[str, Any]] = []
    for index, task_id in enumerate(expected_ids):
        token = token_by_id[task_id]
        label = label_by_id[task_id]
        expected = {
            "task_id": task_id,
            "difficulty": label.get("difficulty"),
            "source_semantic_sha256": token.get("source_semantic_sha256"),
            "derived_tool_necessary": label.get("derived_tool_necessary"),
            "label_status": label.get("status"),
            "terminal_reason": label.get("terminal_reason"),
            "input_token_count": token.get("token_count"),
            "last_token_index": token.get("last_token_index"),
            "last_token_id": token.get("last_token_id"),
            "input_ids_sha256": token.get("input_ids_sha256"),
            "feature_shape": [EXPECTED_LAYER_COUNT, EXPECTED_HIDDEN_SIZE],
            "feature_values_sha256": artifact_summary.row_sha256[index],
            "all_finite": True,
            "any_nonzero": True,
        }
        if not _canonical_equal(raw_observations[index], expected):
            raise HiddenStateArtifactError(
                f"task {task_id} hidden-state observation differs"
            )
        expected_observations.append(expected)
    expected_summary = _summarize_observation_dicts(
        expected_observations, artifact_summary
    )
    if not _canonical_equal(report.get("summary"), expected_summary):
        raise HiddenStateArtifactError("hidden-state report summary differs")
    return report


def _strict_object_by_task_id(
    values: Sequence[Any], label: str
) -> dict[int, Mapping[str, Any]]:
    result: dict[int, Mapping[str, Any]] = {}
    for value in values:
        if not isinstance(value, Mapping):
            raise HiddenStateArtifactError(f"{label} entry must be an object")
        task_id = value.get("task_id")
        if type(task_id) is not int or task_id in result:
            raise HiddenStateArtifactError(f"{label} task ID differs")
        result[task_id] = value
    return result


def _exact_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise HiddenStateArtifactError(f"{label} must be an exact integer")
    return value


def _summarize_hidden_observations(
    observations: Sequence[HiddenStateObservation],
    artifact: HiddenArtifactSummary,
) -> dict[str, Any]:
    return _summarize_observation_dicts(
        [item.to_dict() for item in observations], artifact
    )


def _summarize_observation_dicts(
    observations: Sequence[Mapping[str, Any]],
    artifact: HiddenArtifactSummary,
) -> dict[str, Any]:
    labels = [item.get("derived_tool_necessary") for item in observations]
    zero = sum(value == 0 for value in labels)
    one = sum(value == 1 for value in labels)
    unresolved = sum(value is None for value in labels)
    return {
        "task_count": len(observations),
        "hidden_shape": list(artifact.hidden_shape),
        "hidden_payload_size_bytes": artifact.hidden_payload_size_bytes,
        "all_finite": artifact.all_finite,
        "all_rows_nonzero": artifact.all_rows_nonzero,
        "label_counts": {
            "tool_not_needed_0": zero,
            "tool_needed_1": one,
            "unresolved_null": unresolved,
        },
        "binary_valid_count": zero + one,
        "probe_eligible": False,
        "flattening_or_normalization_applied": False,
        "observations_sha256": sha256_bytes(
            canonical_json_bytes(list(observations))
        ),
    }


def _validate_selection(value: Any, *, full: bool) -> None:
    require_exact_keys(value, {"device", "dtype", "reason"}, "feature runtime")
    if value["device"] == "mps":
        if (value["dtype"], value["reason"]) != (
            "float16",
            "mps_available",
        ):
            raise HiddenStateArtifactError("MPS feature runtime differs")
    elif value["device"] == "cpu":
        if full or value["dtype"] != "float32" or value["reason"] not in {
            "mps_backend_absent",
            "mps_not_built",
            "mps_not_available",
            "mps_capabilities_inconsistent",
        }:
            raise HiddenStateArtifactError("CPU feature runtime differs")
    else:
        raise HiddenStateArtifactError("unsupported feature runtime device")


def _validate_hidden_model_runtime(value: Any, runtime: Mapping[str, Any]) -> None:
    expected_keys = {
        "model_class",
        "base_model_class",
        "runtime_parameter_count",
        "input_output_embeddings_tied",
        "model_memory_footprint_bytes",
        "parameter_devices",
        "floating_parameter_dtypes",
        "loading_info_counts",
        "attention_implementation",
        "base_transformer_forward",
        "output_hidden_states_requested",
        "output_attentions_requested",
        "cache_requested",
        "logits_computed",
        "generation_performed",
        "silent_device_fallback",
    }
    require_exact_keys(value, expected_keys, "feature model runtime")
    bytes_per_parameter = 2 if runtime["dtype"] == "float16" else 4
    expected = {
        "model_class": EXPECTED_MODEL_CLASS,
        "base_model_class": EXPECTED_BASE_MODEL_CLASS,
        "runtime_parameter_count": EXPECTED_PARAMETER_COUNT,
        "input_output_embeddings_tied": True,
        "model_memory_footprint_bytes": (
            EXPECTED_PARAMETER_COUNT * bytes_per_parameter + 256
        ),
        "parameter_devices": [runtime["device"]],
        "floating_parameter_dtypes": [runtime["dtype"]],
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "attention_implementation": "eager",
        "base_transformer_forward": True,
        "output_hidden_states_requested": True,
        "output_attentions_requested": False,
        "cache_requested": False,
        "logits_computed": False,
        "generation_performed": False,
        "silent_device_fallback": False,
    }
    if not _canonical_equal(value, expected):
        raise HiddenStateArtifactError("feature model runtime contract differs")


def build_hidden_state_evidence(
    *,
    artifact_path: Path,
    artifact: HiddenArtifactSummary,
    report_path: Path,
    verified_report: Mapping[str, Any],
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    phase1d_protocol_path: Path,
    phase1d_report_path: Path,
    phase1d_evidence_path: Path,
    feature_protocol_path: Path,
    implementation_paths: Mapping[str, Path],
    uv_lock_path: Path,
    recorded_contracts: Mapping[str, str],
    recorded_implementation_files_sha256: Mapping[str, str],
    recorded_uv_lock_sha256: str,
    recorded_runtime: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Anchor the local tensor/report bytes and generation-time environment."""

    current_contracts = {
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
        "phase1d_protocol_sha256": sha256_file(phase1d_protocol_path),
        "phase1d_report_sha256": sha256_file(phase1d_report_path),
        "phase1d_evidence_sha256": sha256_file(phase1d_evidence_path),
        "feature_protocol_sha256": sha256_file(feature_protocol_path),
        "feature_tokenization_sha256": verified_report["protocol"][
            "tokenization_aggregate_sha256"
        ],
    }
    current_implementation = {
        relative: sha256_file(source_path)
        for relative, source_path in sorted(implementation_paths.items())
    }
    if not _canonical_equal(recorded_contracts, current_contracts):
        raise HiddenStateArtifactError(
            "feature contracts changed during model extraction"
        )
    if not _canonical_equal(
        recorded_implementation_files_sha256, current_implementation
    ):
        raise HiddenStateArtifactError(
            "feature implementation changed during model extraction"
        )
    if (
        not isinstance(recorded_uv_lock_sha256, str)
        or _SHA256.fullmatch(recorded_uv_lock_sha256) is None
        or recorded_uv_lock_sha256 != sha256_file(uv_lock_path)
    ):
        raise HiddenStateArtifactError("uv.lock changed during model extraction")

    return {
        "evidence_version": 1,
        "scope": "phase1e-local-current-hidden-states",
        "artifact": {
            "relative_path": project_relative_path(
                artifact_path, project_root=project_root
            ),
            "sha256": artifact.file_sha256,
            "size_bytes": artifact.size_bytes,
            "semantic_sha256": artifact.semantic_sha256,
        },
        "report": {
            "relative_path": project_relative_path(
                report_path, project_root=project_root
            ),
            "sha256": sha256_file(report_path),
        },
        "contracts": dict(recorded_contracts),
        "implementation": {
            "files_sha256": dict(recorded_implementation_files_sha256),
            "uv_lock_sha256": recorded_uv_lock_sha256,
        },
        "runtime": dict(recorded_runtime),
        "summary": verified_report["summary"],
        "verification_boundary": {
            "artifact_bytes_rehashed": True,
            "artifact_tensor_schema_revalidated": True,
            "report_structure_revalidated": True,
            "model_forward_reexecuted_on_verify": False,
            "hidden_values_recomputed_from_model_on_verify": False,
            "raw_tasks_or_prompts_persisted": False,
            "hidden_value_arrays_persisted_in_json": False,
            "cross_run_numeric_hash_reproducibility_claimed": False,
            "threat_model": "accidental-or-post-anchor-artifact-drift",
        },
    }


def verify_hidden_state_evidence(
    evidence_path: Path,
    *,
    artifact_path: Path,
    artifact: HiddenArtifactSummary,
    report_path: Path,
    verified_report: Mapping[str, Any],
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    phase1d_protocol_path: Path,
    phase1d_report_path: Path,
    phase1d_evidence_path: Path,
    feature_protocol_path: Path,
    implementation_paths: Mapping[str, Path],
    uv_lock_path: Path,
    project_root: Path,
) -> None:
    if not evidence_path.is_file():
        raise HiddenStateArtifactError(
            f"hidden-state evidence is missing: {evidence_path}"
        )
    evidence = load_strict_json(evidence_path)
    require_exact_keys(
        evidence,
        {
            "evidence_version",
            "scope",
            "artifact",
            "report",
            "contracts",
            "implementation",
            "runtime",
            "summary",
            "verification_boundary",
        },
        "hidden-state evidence",
    )
    require_exact_keys(
        evidence.get("contracts"),
        {
            "model_manifest_sha256",
            "dataset_manifest_sha256",
            "phase1c_protocol_sha256",
            "phase1d_protocol_sha256",
            "phase1d_report_sha256",
            "phase1d_evidence_sha256",
            "feature_protocol_sha256",
            "feature_tokenization_sha256",
        },
        "hidden-state evidence contracts",
    )
    require_exact_keys(
        evidence.get("implementation"),
        {"files_sha256", "uv_lock_sha256"},
        "hidden-state evidence implementation",
    )
    _validate_recorded_runtime(
        evidence.get("runtime"), verified_report=verified_report
    )
    expected = build_hidden_state_evidence(
        artifact_path=artifact_path,
        artifact=artifact,
        report_path=report_path,
        verified_report=verified_report,
        model_manifest_path=model_manifest_path,
        dataset_manifest_path=dataset_manifest_path,
        phase1c_protocol_path=phase1c_protocol_path,
        phase1d_protocol_path=phase1d_protocol_path,
        phase1d_report_path=phase1d_report_path,
        phase1d_evidence_path=phase1d_evidence_path,
        feature_protocol_path=feature_protocol_path,
        implementation_paths=implementation_paths,
        uv_lock_path=uv_lock_path,
        recorded_contracts=evidence["contracts"],
        recorded_implementation_files_sha256=evidence["implementation"][
            "files_sha256"
        ],
        recorded_uv_lock_sha256=evidence["implementation"][
            "uv_lock_sha256"
        ],
        recorded_runtime=evidence["runtime"],
        project_root=project_root,
    )
    if not _canonical_equal(evidence, expected):
        raise HiddenStateArtifactError(
            "hidden-state evidence differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"observed={sha256_bytes(canonical_json_bytes(evidence))}"
        )


def _validate_recorded_runtime(
    value: Any, *, verified_report: Mapping[str, Any]
) -> None:
    require_exact_keys(
        value,
        {"python", "platform", "packages", "torch", "selection"},
        "feature evidence runtime",
    )
    require_exact_keys(
        value["python"],
        {"version", "target", "matches_target"},
        "feature evidence runtime.python",
    )
    require_exact_keys(
        value["platform"],
        {"system", "machine"},
        "feature evidence runtime.platform",
    )
    require_exact_keys(
        value["packages"],
        {"numpy", "safetensors", "torch", "transformers"},
        "feature evidence runtime.packages",
    )
    require_exact_keys(
        value["torch"],
        {
            "version",
            "mps_backend_present",
            "mps_built",
            "mps_available",
            "cuda_available",
            "deterministic_algorithms_enabled",
        },
        "feature evidence runtime.torch",
    )
    expected_static = {
        "python": {
            "version": "3.11.15",
            "target": "3.11",
            "matches_target": True,
        },
        "platform": {"system": "Darwin", "machine": "arm64"},
        "packages": {
            "numpy": "2.2.6",
            "safetensors": "0.5.3",
            "torch": "2.6.0",
            "transformers": "4.55.2",
        },
        "selection": verified_report["runtime"],
    }
    observed_static = {
        "python": value["python"],
        "platform": value["platform"],
        "packages": value["packages"],
        "selection": value["selection"],
    }
    if not _canonical_equal(observed_static, expected_static):
        raise HiddenStateArtifactError("feature evidence runtime differs")
    torch = value["torch"]
    if torch["version"] != "2.6.0" or any(
        type(torch[name]) is not bool
        for name in (
            "mps_backend_present",
            "mps_built",
            "mps_available",
            "cuda_available",
            "deterministic_algorithms_enabled",
        )
    ):
        raise HiddenStateArtifactError("feature evidence torch facts differ")
    selection = choose_runtime(
        mps_backend_present=torch["mps_backend_present"],
        mps_built=torch["mps_built"],
        mps_available=torch["mps_available"],
    ).to_dict()
    if not _canonical_equal(selection, value["selection"]) or selection != {
        "device": "mps",
        "dtype": "float16",
        "reason": "mps_available",
    }:
        raise HiddenStateArtifactError("feature evidence MPS selection differs")


def write_verified_json_atomic(
    path: Path,
    value: Mapping[str, Any],
    *,
    verifier: Callable[[Path], Any],
) -> None:
    """Validate a JSON candidate before replacing an earlier valid file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".candidate.json",
            delete=False,
        ) as temporary:
            candidate = Path(temporary.name)
        write_json_atomic(candidate, dict(value))
        verifier(candidate)
        os.replace(candidate, path)
        candidate = None
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
