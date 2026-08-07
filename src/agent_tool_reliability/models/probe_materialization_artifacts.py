"""Strict local shard artifacts for Phase 1-G probe materialization.

The runtime module deliberately keeps model execution in memory.  This module
is the only persistence boundary for one 20-row materialization shard: a
metadata-only label JSON report, an empty-metadata Safetensors feature file,
and a separate raw-free feature JSON report.

All writers create and verify a same-directory candidate, fsync it, and only
then atomically replace the destination.  Resume checks are fail-closed:
missing outputs may run, a fully verified output may be skipped, and partial,
corrupt, or stale outputs require explicit operator intervention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any, Literal, Mapping, Sequence

from agent_tool_reliability.datasets.probe_materialization import (
    EXPECTED_FEATURE_SHAPE,
    EXPECTED_ROWS_PER_SHARD,
    ProbeMaterializationPlan,
    ProbeMaterializationShard,
    compute_probe_materialization_readiness,
)
from agent_tool_reliability.evaluation import probe_materialization_protocol as protocol
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)
from agent_tool_reliability.models.qwen3_probe_materialization import (
    EXPECTED_BASE_MODEL_CLASS,
    EXPECTED_MODEL_CLASS,
    EXPECTED_PARAMETER_COUNT,
    MAX_INITIAL_INPUT_TOKENS,
    ProbeHiddenExtractionRun,
    ProbeInputSummary,
    ProbeLabelGenerationRun,
    ProbeModelRuntime,
    ProbeTaskRuntime,
)


ARTIFACT_VERSION = 1
LABEL_SHARD_SCOPE = "phase1g-label-shard-metadata-v1"
FEATURE_SHARD_SCOPE = "phase1g-feature-shard-metadata-v1"
PREFLIGHT_REPORT_SCOPE = "phase1g-preflight-report-metadata-v1"
PREFLIGHT_EVIDENCE_SCOPE = "phase1g-preflight-tracked-evidence-v1"
PHASE1G_LOCAL_RELATIVE_ROOT = Path("experiments/local/phase1g")
PREFLIGHT_EVIDENCE_RELATIVE_ROOT = Path("experiments/manifests")
PREFLIGHT_EVIDENCE_RELATIVE_PATH = Path(
    "experiments/manifests/phase1g_qwen3_1_7b_preflight.v1.json"
)
EXPECTED_MODEL_MEMORY_FOOTPRINT_BYTES = 3_441_150_208
EXPECTED_EXECUTION_ANCHOR_PATHS = (
    "scripts/materialize_probe_dataset.py",
    "scripts/prepare_probe_materialization.py",
    "src/agent_tool_reliability/datasets/preparation.py",
    "src/agent_tool_reliability/datasets/probe_materialization.py",
    "src/agent_tool_reliability/datasets/probe_split.py",
    "src/agent_tool_reliability/datasets/when2tool.py",
    "src/agent_tool_reliability/evaluation/probe_materialization_contract.py",
    "src/agent_tool_reliability/evaluation/probe_materialization_protocol.py",
    "src/agent_tool_reliability/models/probe_materialization_artifacts.py",
    "src/agent_tool_reliability/models/provenance.py",
    "src/agent_tool_reliability/models/qwen3.py",
    "src/agent_tool_reliability/models/qwen3_probe_materialization.py",
    "src/agent_tool_reliability/utils/runtime.py",
)
EXPECTED_FEATURE_TENSOR_KEYS = frozenset(
    {"hidden_states", "input_token_counts", "layer_indices", "task_ids"}
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_LABEL_TOP_LEVEL_KEYS = {
    "artifact_version",
    "contract",
    "execution_anchors",
    "inputs",
    "observations",
    "persistence",
    "runtime",
    "scope",
    "semantic_sha256",
    "shard",
    "status",
    "summary",
    "validation_boundary",
}
_FEATURE_TOP_LEVEL_KEYS = _LABEL_TOP_LEVEL_KEYS | {"artifact"}
_PREFLIGHT_LABEL_TOP_LEVEL_KEYS = (
    _LABEL_TOP_LEVEL_KEYS - {"shard"}
) | {"preflight"}
_PREFLIGHT_FEATURE_TOP_LEVEL_KEYS = _PREFLIGHT_LABEL_TOP_LEVEL_KEYS | {
    "artifact"
}
_PREFLIGHT_CONTRACT_KEYS = {
    "difficulty_counts",
    "feature_input_sha256",
    "label_input_sha256",
    "required_before_full_run",
    "selection_algorithm",
    "success_means",
    "task_count",
    "task_ids",
}
_PREFLIGHT_EVIDENCE_KEYS = {
    "contract",
    "evidence_version",
    "execution_anchors",
    "local_artifacts",
    "persistence",
    "preflight",
    "runtime_identity",
    "scope",
    "semantic_sha256",
    "status",
    "validation_boundary",
}
_CONTRACT_KEYS = {
    "assignment_sha256",
    "materialization_contract_sha256",
    "plan_sha256",
    "source_rows_sha256",
}
_EXECUTION_ANCHOR_KEYS = {
    "contract_sha256",
    "files",
    "files_sha256",
    "uv_lock_sha256",
}
_LABEL_VALIDATION_BOUNDARY = {
    "label_semantic_truth_replayed": False,
    "reason": (
        "candidate and gold answer values are intentionally not persisted; "
        "correct-versus-wrong is accepted from the in-memory scorer while all "
        "raw-free structural state-machine invariants are replayed"
    ),
    "structural_state_machine_replayed": True,
    "round_one_input_replayed_from_current_tokenization": True,
    "retry_prompt_lineage_replayed": False,
}
_FEATURE_VALIDATION_BOUNDARY = {
    "current_tokenization_metadata_replayed": True,
    "model_forward_activation_semantic_truth_replayed": False,
    "reason": (
        "raw prompts and full model-forward activations are intentionally not "
        "persisted; stored tensor bytes, shape, dtype, row hashes, finiteness, "
        "nonzero status, and current input metadata are replayed"
    ),
    "stored_tensor_bytes_replayed": True,
}
_LABEL_OBSERVATION_KEYS = {
    "ambiguous_actions",
    "category",
    "derived_tool_necessary",
    "difficulty",
    "environment",
    "executed_tool_calls",
    "format_failures",
    "rejected_tool_call_attempts",
    "rounds",
    "source_semantic_sha256",
    "split",
    "status",
    "task_id",
    "terminal_failures",
    "terminal_reason",
}
_ROUND_KEYS = {
    "attentions_returned",
    "cache_returned",
    "finish_reason",
    "generated_token_count",
    "generated_token_ids_sha256",
    "generation_seconds",
    "hidden_states_returned",
    "input_ids_sha256",
    "input_token_count",
    "logits_returned",
    "parse_kind",
    "reason_code",
    "round_index",
    "scores_returned",
}
_FEATURE_OBSERVATION_KEYS = {
    "all_finite",
    "any_nonzero",
    "category",
    "difficulty",
    "environment",
    "feature_shape",
    "feature_values_sha256",
    "input_ids_sha256",
    "input_token_count",
    "last_token_id",
    "last_token_index",
    "source_semantic_sha256",
    "split",
    "task_id",
}
_TASK_RUNTIME_KEYS = {
    "elapsed_seconds",
    "generated_tokens",
    "input_tokens",
    "rounds",
    "task_id",
}
_INPUT_SUMMARY_KEYS = {
    "aggregate_sha256",
    "kind",
    "max_tokens",
    "min_tokens",
    "selected",
    "total_tokens",
}
_INPUT_ITEM_KEYS = {
    "input_ids_sha256",
    "last_token_id",
    "last_token_index",
    "source_semantic_sha256",
    "task_id",
    "token_count",
}
_MODEL_RUNTIME_KEYS = {
    "attention_implementation",
    "base_model_class",
    "checkpoint_load_seconds",
    "device_transfer_seconds",
    "floating_parameter_dtypes",
    "input_output_embeddings_tied",
    "loading_info_counts",
    "model_class",
    "model_memory_footprint_bytes",
    "parameter_devices",
    "runtime_parameter_count",
    "silent_device_fallback",
}
_LOADING_INFO_KEYS = {
    "error_msgs",
    "mismatched_keys",
    "missing_keys",
    "unexpected_keys",
}
_LABEL_SUMMARY_KEYS = {
    "label_one_count",
    "label_zero_count",
    "row_count",
    "unresolved_null_count",
}
_FEATURE_SUMMARY_KEYS = {"all_finite", "all_rows_nonzero", "row_count"}
_ARTIFACT_REPORT_KEYS = {
    "all_finite",
    "all_rows_nonzero",
    "file_sha256",
    "hidden_payload_sha256",
    "hidden_payload_size_bytes",
    "hidden_shape",
    "input_token_counts",
    "layer_indices",
    "relative_path",
    "row_sha256",
    "semantic_sha256",
    "size_bytes",
    "task_ids",
}
_FORBIDDEN_PERSISTED_KEYS = frozenset(
    {
        "answer",
        "candidate_text",
        "decoded_output",
        "decoded_outputs",
        "decoded_text",
        "generated_token_ids",
        "gold_answer",
        "gold_answers",
        "hidden_states",
        "input_ids",
        "input_token_ids",
        "logits",
        "message_transcript",
        "message_transcripts",
        "messages",
        "output",
        "outputs",
        "prompt",
        "prompts",
        "rendered_prompt",
        "rendered_prompts",
        "token_arrays",
        "tool_arguments",
    }
)
_STATUS_BY_LABEL = {0: "correct", 1: "wrong_value", None: "unresolved"}
_PARSE_REASONS = {
    "ambiguous": {"tool_and_final_answer"},
    "final": {"single_box"},
    "format_failure": {
        "empty_box",
        "empty_response",
        "internal_control_token",
        "invalid_tool_arguments",
        "malformed_box",
        "malformed_tool_call",
        "missing_box",
        "multiple_boxes",
        "unknown_tool_name",
    },
    "terminal_failure": {
        "decoded_text_too_large",
        "length_limit",
        "unexpected_stop",
    },
    "tool_call": {"valid_disabled_tool_call"},
}
_RETRYABLE_PARSE_KINDS = {"ambiguous", "format_failure", "tool_call"}


class ProbeMaterializationArtifactError(RuntimeError):
    """A shard artifact violates the fixed persistence contract."""


class ProbeMaterializationStaleArtifactError(ProbeMaterializationArtifactError):
    """An existing output is partial, corrupt, or bound to stale inputs."""


@dataclass(frozen=True, slots=True)
class ProbeShardArtifactPaths:
    """Three resolved, collision-free output paths for one shard."""

    label_report: Path
    feature_tensors: Path
    feature_report: Path


@dataclass(frozen=True, slots=True)
class ProbePreflightArtifactPaths:
    """Resolved three-file local preflight and tracked evidence paths."""

    label_report: Path
    feature_tensors: Path
    feature_report: Path
    tracked_evidence: Path


@dataclass(frozen=True, slots=True)
class LabelShardArtifactSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    task_ids: tuple[int, ...]
    label_zero_count: int
    label_one_count: int
    unresolved_null_count: int


@dataclass(frozen=True, slots=True)
class FeatureShardArtifactSummary:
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

    def to_json_value(self) -> dict[str, Any]:
        value = asdict(self)
        value["hidden_shape"] = list(self.hidden_shape)
        value["task_ids"] = list(self.task_ids)
        value["input_token_counts"] = list(self.input_token_counts)
        value["layer_indices"] = list(self.layer_indices)
        value["row_sha256"] = list(self.row_sha256)
        return value


@dataclass(frozen=True, slots=True)
class FeatureShardReportSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    artifact: FeatureShardArtifactSummary


@dataclass(frozen=True, slots=True)
class ProbePreflightEvidenceSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    task_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ProbeShardResumeDecision:
    """Only ``run`` for wholly absent output or ``skip`` for verified output."""

    action: Literal["run", "skip"]
    artifact_kind: Literal["label", "feature", "preflight"]
    reason: str
    semantic_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class _PreflightGroup:
    rows: tuple[Any, ...]
    contract: Mapping[str, Any]

    @property
    def task_ids(self) -> tuple[int, ...]:
        return tuple(row.task_id for row in self.rows)

    def to_json_value(self) -> dict[str, Any]:
        return dict(self.contract)


def capture_probe_execution_anchors(
    *, project_root: Path, materialization_contract_path: Path
) -> dict[str, Any]:
    """Hash the exact code/lock/contract inventory that may create artifacts."""

    project = Path(project_root).expanduser()
    contract = Path(materialization_contract_path).expanduser().resolve()
    if not contract.is_file():
        raise ProbeMaterializationArtifactError(
            f"materialization contract is missing: {contract}"
        )
    files: dict[str, str] = {}
    for relative in EXPECTED_EXECUTION_ANCHOR_PATHS:
        path = _resolved_project_file(project, relative)
        files[relative] = sha256_file(path)
    uv_lock = _resolved_project_file(project, "uv.lock")
    return {
        "contract_sha256": sha256_file(contract),
        "files": files,
        "files_sha256": sha256_bytes(_canonical(files)),
        "uv_lock_sha256": sha256_file(uv_lock),
    }


def resolve_phase1g_output_paths(
    *,
    label_report: Path,
    feature_tensors: Path,
    feature_report: Path,
    project_root: Path,
) -> ProbeShardArtifactPaths:
    """Resolve all outputs below the ignored Phase 1-G tree and reject aliases."""

    resolved = _resolve_local_paths(
        (label_report, feature_tensors, feature_report), project_root=project_root
    )
    if label_report.suffix != ".json" or feature_report.suffix != ".json":
        raise ProbeMaterializationArtifactError("shard reports must use .json")
    if feature_tensors.suffix != ".safetensors":
        raise ProbeMaterializationArtifactError(
            "feature tensors must use .safetensors"
        )
    return ProbeShardArtifactPaths(*resolved)


def resolve_preflight_artifact_paths(
    *,
    label_report: Path,
    feature_tensors: Path,
    feature_report: Path,
    tracked_evidence: Path,
    project_root: Path,
) -> ProbePreflightArtifactPaths:
    """Resolve exact15 local outputs and tracked evidence without aliases."""

    local = resolve_phase1g_output_paths(
        label_report=label_report,
        feature_tensors=feature_tensors,
        feature_report=feature_report,
        project_root=project_root,
    )
    evidence = _resolve_evidence_path(
        tracked_evidence, project_root=project_root
    )
    if evidence.suffix != ".json":
        raise ProbeMaterializationArtifactError(
            "preflight tracked evidence must use .json"
        )
    return ProbePreflightArtifactPaths(
        label_report=local.label_report,
        feature_tensors=local.feature_tensors,
        feature_report=local.feature_report,
        tracked_evidence=evidence,
    )


def build_label_shard_report(
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    run: ProbeLabelGenerationRun,
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Build one strict raw-free label report from an in-memory runtime result."""

    current = _require_current_shard(plan, shard)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(label_inputs, current.rows, kind="label")
    observations, runtime = _serialize_label_run(current, run, inputs=inputs)
    labels = [item["derived_tool_necessary"] for item in observations]
    value: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "contract": _contract_value(plan, materialization_contract_path),
        "execution_anchors": anchors,
        "inputs": inputs,
        "observations": observations,
        "persistence": dict(protocol.PERSISTENCE_FLAGS),
        "runtime": runtime,
        "scope": LABEL_SHARD_SCOPE,
        "shard": current.to_json_value(),
        "status": "complete",
        "summary": {
            "label_one_count": sum(item == 1 for item in labels),
            "label_zero_count": sum(item == 0 for item in labels),
            "row_count": len(labels),
            "unresolved_null_count": sum(item is None for item in labels),
        },
        "validation_boundary": dict(_LABEL_VALIDATION_BOUNDARY),
    }
    value["semantic_sha256"] = _report_semantic_sha256(value)
    _validate_label_report_value(
        value,
        plan=plan,
        shard=current,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        label_inputs=label_inputs,
        project_root=project_root,
    )
    return value


def verify_label_shard_report(
    path: Path,
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> LabelShardArtifactSummary:
    """Strictly verify a metadata-only label shard against current inputs."""

    resolved = _resolve_local_paths((path,), project_root=project_root)[0]
    if resolved.suffix != ".json":
        raise ProbeMaterializationArtifactError("label report must use .json")
    if not resolved.is_file():
        raise ProbeMaterializationArtifactError(
            f"label shard report is missing: {resolved}"
        )
    value = _load_json(resolved, label="label shard report")
    current = _require_current_shard(plan, shard)
    zero, one, unresolved, semantic = _validate_label_report_value(
        value,
        plan=plan,
        shard=current,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        label_inputs=label_inputs,
        project_root=project_root,
    )
    size = resolved.stat().st_size
    if size <= 0:
        raise ProbeMaterializationArtifactError("label shard report is empty")
    return LabelShardArtifactSummary(
        file_sha256=sha256_file(resolved),
        size_bytes=size,
        semantic_sha256=semantic,
        task_ids=current.task_ids,
        label_zero_count=zero,
        label_one_count=one,
        unresolved_null_count=unresolved,
    )


def write_label_shard_report_atomic(
    path: Path,
    value: Mapping[str, Any],
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> LabelShardArtifactSummary:
    """Fsync and verify a JSON candidate before atomically replacing a label shard."""

    resolved = _prepare_output_path(path, project_root=project_root, suffix=".json")

    def verifier(candidate: Path) -> Any:
        return verify_label_shard_report(
            candidate,
            plan=plan,
            shard=shard,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            label_inputs=label_inputs,
            project_root=project_root,
        )

    _write_json_candidate_atomic(resolved, value, verifier=verifier)
    return verifier(resolved)


def build_preflight_label_report(
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    run: ProbeLabelGenerationRun,
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Build the exact15 label half of the isolated preflight scope."""

    group = _require_preflight_group(plan, preflight_contract)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(label_inputs, group.rows, kind="label")
    if inputs["aggregate_sha256"] != group.contract["label_input_sha256"]:
        raise ProbeMaterializationArtifactError(
            "preflight label input aggregate differs from tracked contract"
        )
    observations, runtime = _serialize_label_run(group, run, inputs=inputs)
    labels = [item["derived_tool_necessary"] for item in observations]
    value: dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "contract": _contract_value(plan, materialization_contract_path),
        "execution_anchors": anchors,
        "inputs": inputs,
        "observations": observations,
        "persistence": dict(protocol.PERSISTENCE_FLAGS),
        "preflight": group.to_json_value(),
        "runtime": runtime,
        "scope": PREFLIGHT_REPORT_SCOPE + ":label",
        "status": "complete",
        "summary": {
            "label_one_count": sum(item == 1 for item in labels),
            "label_zero_count": sum(item == 0 for item in labels),
            "row_count": len(labels),
            "unresolved_null_count": sum(item is None for item in labels),
        },
        "validation_boundary": dict(_LABEL_VALIDATION_BOUNDARY),
    }
    value["semantic_sha256"] = _report_semantic_sha256(value)
    _validate_preflight_label_value(
        value,
        plan=plan,
        preflight_contract=preflight_contract,
        label_inputs=label_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        project_root=project_root,
    )
    return value


def verify_preflight_label_report(
    path: Path,
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> LabelShardArtifactSummary:
    """Verify an exact15 label report without accepting a 20-row shard."""

    resolved = _resolve_local_paths((path,), project_root=project_root)[0]
    if resolved.suffix != ".json" or not resolved.is_file():
        raise ProbeMaterializationArtifactError(
            f"preflight label report is missing or misnamed: {resolved}"
        )
    value = _load_json(resolved, label="preflight label report")
    zero, one, unresolved, semantic, group = _validate_preflight_label_value(
        value,
        plan=plan,
        preflight_contract=preflight_contract,
        label_inputs=label_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )
    size = resolved.stat().st_size
    if size <= 0:
        raise ProbeMaterializationArtifactError("preflight label report is empty")
    return LabelShardArtifactSummary(
        file_sha256=sha256_file(resolved),
        size_bytes=size,
        semantic_sha256=semantic,
        task_ids=group.task_ids,
        label_zero_count=zero,
        label_one_count=one,
        unresolved_null_count=unresolved,
    )


def write_preflight_label_report_atomic(
    path: Path,
    value: Mapping[str, Any],
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> LabelShardArtifactSummary:
    """Candidate-verify/fsync/replace the exact15 label preflight report."""

    resolved = _prepare_output_path(path, project_root=project_root, suffix=".json")

    def verifier(candidate: Path) -> Any:
        return verify_preflight_label_report(
            candidate,
            plan=plan,
            preflight_contract=preflight_contract,
            label_inputs=label_inputs,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            project_root=project_root,
        )

    _write_json_candidate_atomic(resolved, value, verifier=verifier)
    return verifier(resolved)


def verify_feature_shard_artifact(
    path: Path,
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardArtifactSummary:
    """Verify empty metadata, every tensor byte, context, shape, and finiteness."""

    resolved = _resolve_local_paths((path,), project_root=project_root)[0]
    if resolved.suffix != ".safetensors":
        raise ProbeMaterializationArtifactError(
            "feature artifact must use .safetensors"
        )
    current = _require_current_shard(plan, shard)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(feature_inputs, current.rows, kind="feature")
    expected_counts = tuple(item["token_count"] for item in inputs["selected"])
    if not resolved.is_file():
        raise ProbeMaterializationArtifactError(
            f"feature shard artifact is missing: {resolved}"
        )
    try:
        from safetensors import safe_open

        with safe_open(str(resolved), framework="pt", device="cpu") as source:
            keys = frozenset(source.keys())
            if keys != EXPECTED_FEATURE_TENSOR_KEYS:
                raise ProbeMaterializationArtifactError(
                    f"feature tensor keys differ: {sorted(keys)}"
                )
            if source.metadata() is not None:
                raise ProbeMaterializationArtifactError(
                    "feature Safetensors metadata must be empty"
                )
            tensors = {name: source.get_tensor(name) for name in sorted(keys)}
    except ProbeMaterializationArtifactError:
        raise
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"feature Safetensors is invalid: {type(error).__name__}"
        ) from None

    hidden = tensors["hidden_states"]
    task_ids_tensor = tensors["task_ids"]
    counts_tensor = tensors["input_token_counts"]
    layers_tensor = tensors["layer_indices"]
    if _dtype_name(hidden) != "float32":
        raise ProbeMaterializationArtifactError("hidden_states must use float32")
    for name, tensor in (
        ("task_ids", task_ids_tensor),
        ("input_token_counts", counts_tensor),
        ("layer_indices", layers_tensor),
    ):
        if _dtype_name(tensor) != "int64":
            raise ProbeMaterializationArtifactError(f"{name} must use int64")

    expected_shape = (
        EXPECTED_ROWS_PER_SHARD,
        EXPECTED_FEATURE_SHAPE[0],
        EXPECTED_FEATURE_SHAPE[1],
    )
    if _shape(hidden) != expected_shape:
        raise ProbeMaterializationArtifactError(
            f"hidden_states shape differs: {_shape(hidden)}"
        )
    if _shape(task_ids_tensor) != (EXPECTED_ROWS_PER_SHARD,):
        raise ProbeMaterializationArtifactError("task_ids shape differs")
    if _shape(counts_tensor) != (EXPECTED_ROWS_PER_SHARD,):
        raise ProbeMaterializationArtifactError(
            "input_token_counts shape differs"
        )
    if _shape(layers_tensor) != (EXPECTED_FEATURE_SHAPE[0],):
        raise ProbeMaterializationArtifactError("layer_indices shape differs")

    task_ids = tuple(int(item) for item in task_ids_tensor.tolist())
    counts = tuple(int(item) for item in counts_tensor.tolist())
    layers = tuple(int(item) for item in layers_tensor.tolist())
    if task_ids != current.task_ids:
        raise ProbeMaterializationArtifactError("feature task ID/order differs")
    if counts != expected_counts:
        raise ProbeMaterializationArtifactError(
            "feature input token counts differ"
        )
    if layers != tuple(range(EXPECTED_FEATURE_SHAPE[0])):
        raise ProbeMaterializationArtifactError("feature layer indices differ")

    import torch

    finite = bool(torch.isfinite(hidden).all().item())
    if not finite:
        raise ProbeMaterializationArtifactError(
            "feature hidden states contain non-finite values"
        )
    row_nonzero = tuple(
        bool(torch.count_nonzero(hidden[index]).item())
        for index in range(EXPECTED_ROWS_PER_SHARD)
    )
    if not all(row_nonzero):
        raise ProbeMaterializationArtifactError(
            "feature artifact contains an all-zero row"
        )

    hidden_payload = _tensor_payload_bytes(hidden, dtype="float32")
    row_hashes = tuple(
        sha256_bytes(_tensor_payload_bytes(hidden[index], dtype="float32"))
        for index in range(EXPECTED_ROWS_PER_SHARD)
    )
    size = resolved.stat().st_size
    if size <= len(hidden_payload):
        raise ProbeMaterializationArtifactError(
            "Safetensors file is smaller than its hidden-state payload"
        )
    semantic = _feature_artifact_semantic_sha256(
        tensors,
        contract=_contract_value(plan, materialization_contract_path),
        execution_anchors=anchors,
        inputs=inputs,
        group_kind="shard",
        group_value=current.to_json_value(),
    )
    return FeatureShardArtifactSummary(
        file_sha256=sha256_file(resolved),
        size_bytes=size,
        semantic_sha256=semantic,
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


def verify_preflight_feature_artifact(
    path: Path,
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardArtifactSummary:
    """Verify exact15 preflight tensors under a scope distinct from full shards."""

    resolved = _resolve_local_paths((path,), project_root=project_root)[0]
    if resolved.suffix != ".safetensors" or not resolved.is_file():
        raise ProbeMaterializationArtifactError(
            f"preflight feature artifact is missing or misnamed: {resolved}"
        )
    group = _require_preflight_group(plan, preflight_contract)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(feature_inputs, group.rows, kind="feature")
    if inputs["aggregate_sha256"] != group.contract["feature_input_sha256"]:
        raise ProbeMaterializationArtifactError(
            "preflight feature input aggregate differs from tracked contract"
        )
    expected_counts = tuple(item["token_count"] for item in inputs["selected"])
    try:
        from safetensors import safe_open

        with safe_open(str(resolved), framework="pt", device="cpu") as source:
            keys = frozenset(source.keys())
            if keys != EXPECTED_FEATURE_TENSOR_KEYS:
                raise ProbeMaterializationArtifactError(
                    f"preflight feature tensor keys differ: {sorted(keys)}"
                )
            if source.metadata() is not None:
                raise ProbeMaterializationArtifactError(
                    "preflight Safetensors metadata must be empty"
                )
            tensors = {name: source.get_tensor(name) for name in sorted(keys)}
    except ProbeMaterializationArtifactError:
        raise
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"preflight Safetensors is invalid: {type(error).__name__}"
        ) from None
    hidden = tensors["hidden_states"]
    task_ids_tensor = tensors["task_ids"]
    counts_tensor = tensors["input_token_counts"]
    layers_tensor = tensors["layer_indices"]
    if _dtype_name(hidden) != "float32":
        raise ProbeMaterializationArtifactError("hidden_states must use float32")
    for name, tensor in (
        ("task_ids", task_ids_tensor),
        ("input_token_counts", counts_tensor),
        ("layer_indices", layers_tensor),
    ):
        if _dtype_name(tensor) != "int64":
            raise ProbeMaterializationArtifactError(f"{name} must use int64")
    expected_count = 15
    expected_shape = (
        expected_count,
        EXPECTED_FEATURE_SHAPE[0],
        EXPECTED_FEATURE_SHAPE[1],
    )
    if _shape(hidden) != expected_shape:
        raise ProbeMaterializationArtifactError(
            f"preflight hidden_states shape differs: {_shape(hidden)}"
        )
    if _shape(task_ids_tensor) != (expected_count,):
        raise ProbeMaterializationArtifactError("preflight task_ids shape differs")
    if _shape(counts_tensor) != (expected_count,):
        raise ProbeMaterializationArtifactError(
            "preflight input_token_counts shape differs"
        )
    if _shape(layers_tensor) != (EXPECTED_FEATURE_SHAPE[0],):
        raise ProbeMaterializationArtifactError(
            "preflight layer_indices shape differs"
        )
    task_ids = tuple(int(item) for item in task_ids_tensor.tolist())
    counts = tuple(int(item) for item in counts_tensor.tolist())
    layers = tuple(int(item) for item in layers_tensor.tolist())
    if task_ids != group.task_ids:
        raise ProbeMaterializationArtifactError(
            "preflight feature task ID/order differs"
        )
    if counts != expected_counts:
        raise ProbeMaterializationArtifactError(
            "preflight feature input token counts differ"
        )
    if layers != tuple(range(EXPECTED_FEATURE_SHAPE[0])):
        raise ProbeMaterializationArtifactError(
            "preflight feature layer indices differ"
        )
    import torch

    finite = bool(torch.isfinite(hidden).all().item())
    if not finite:
        raise ProbeMaterializationArtifactError(
            "preflight hidden states contain non-finite values"
        )
    row_nonzero = tuple(
        bool(torch.count_nonzero(hidden[index]).item())
        for index in range(expected_count)
    )
    if not all(row_nonzero):
        raise ProbeMaterializationArtifactError(
            "preflight feature artifact contains an all-zero row"
        )
    hidden_payload = _tensor_payload_bytes(hidden, dtype="float32")
    row_hashes = tuple(
        sha256_bytes(_tensor_payload_bytes(hidden[index], dtype="float32"))
        for index in range(expected_count)
    )
    size = resolved.stat().st_size
    if size <= len(hidden_payload):
        raise ProbeMaterializationArtifactError(
            "preflight Safetensors is smaller than its hidden payload"
        )
    semantic = _feature_artifact_semantic_sha256(
        tensors,
        contract=_contract_value(plan, materialization_contract_path),
        execution_anchors=anchors,
        inputs=inputs,
        group_kind="preflight",
        group_value=group.to_json_value(),
    )
    return FeatureShardArtifactSummary(
        file_sha256=sha256_file(resolved),
        size_bytes=size,
        semantic_sha256=semantic,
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


def write_preflight_feature_artifact_atomic(
    path: Path,
    run: ProbeHiddenExtractionRun,
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardArtifactSummary:
    """Candidate-verify/fsync/replace the exact15 preflight tensors."""

    from safetensors.torch import save_file

    resolved = _prepare_output_path(
        path, project_root=project_root, suffix=".safetensors"
    )
    group = _require_preflight_group(plan, preflight_contract)
    inputs = _validated_input_summary(feature_inputs, group.rows, kind="feature")
    observations, _, _ = _serialize_feature_run(group, run, inputs=inputs)
    tensors = {
        "hidden_states": run.hidden_states.detach().to("cpu").contiguous(),
        "input_token_counts": run.input_token_counts.detach().to("cpu").contiguous(),
        "layer_indices": run.layer_indices.detach().to("cpu").contiguous(),
        "task_ids": run.task_ids.detach().to("cpu").contiguous(),
    }
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=resolved.parent,
            prefix=f".{resolved.name}.",
            suffix=".candidate.safetensors",
            delete=False,
        ) as temporary:
            candidate = Path(temporary.name)
        save_file(tensors, str(candidate))
        _fsync_file(candidate)
        candidate_summary = verify_preflight_feature_artifact(
            candidate,
            plan=plan,
            preflight_contract=preflight_contract,
            feature_inputs=feature_inputs,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            project_root=project_root,
        )
        _require_feature_observation_hashes(observations, candidate_summary)
        os.replace(candidate, resolved)
        candidate = None
        _fsync_directory(resolved.parent)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
    return verify_preflight_feature_artifact(
        resolved,
        plan=plan,
        preflight_contract=preflight_contract,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )


def write_feature_shard_artifact_atomic(
    path: Path,
    run: ProbeHiddenExtractionRun,
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardArtifactSummary:
    """Fsync and verify a Safetensors candidate before atomic replacement."""

    from safetensors.torch import save_file

    resolved = _prepare_output_path(
        path, project_root=project_root, suffix=".safetensors"
    )
    current = _require_current_shard(plan, shard)
    inputs = _validated_input_summary(feature_inputs, current.rows, kind="feature")
    observations, _, _ = _serialize_feature_run(current, run, inputs=inputs)
    tensors = {
        "hidden_states": run.hidden_states.detach().to("cpu").contiguous(),
        "input_token_counts": run.input_token_counts.detach()
        .to("cpu")
        .contiguous(),
        "layer_indices": run.layer_indices.detach().to("cpu").contiguous(),
        "task_ids": run.task_ids.detach().to("cpu").contiguous(),
    }
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=resolved.parent,
            prefix=f".{resolved.name}.",
            suffix=".candidate.safetensors",
            delete=False,
        ) as temporary:
            candidate = Path(temporary.name)
        save_file(tensors, str(candidate))
        _fsync_file(candidate)
        candidate_summary = verify_feature_shard_artifact(
            candidate,
            plan=plan,
            shard=current,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            feature_inputs=feature_inputs,
            project_root=project_root,
        )
        _require_feature_observation_hashes(observations, candidate_summary)
        os.replace(candidate, resolved)
        candidate = None
        _fsync_directory(resolved.parent)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
    return verify_feature_shard_artifact(
        resolved,
        plan=plan,
        shard=current,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        feature_inputs=feature_inputs,
        project_root=project_root,
    )


def build_feature_shard_report(
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    run: ProbeHiddenExtractionRun,
    feature_inputs: ProbeInputSummary,
    feature_artifact_path: Path,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Build a raw-free JSON report bound to every feature tensor and context."""

    current = _require_current_shard(plan, shard)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    resolved_artifact = _resolve_local_paths(
        (feature_artifact_path,), project_root=project_root
    )[0]
    inputs = _validated_input_summary(feature_inputs, current.rows, kind="feature")
    observations, runtime, counts = _serialize_feature_run(
        current, run, inputs=inputs
    )
    artifact = verify_feature_shard_artifact(
        resolved_artifact,
        plan=plan,
        shard=current,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        feature_inputs=feature_inputs,
        project_root=project_root,
    )
    _require_feature_observation_hashes(observations, artifact)
    artifact_value = artifact.to_json_value()
    artifact_value["relative_path"] = _project_relative_path(
        resolved_artifact, project_root=project_root
    )
    value: dict[str, Any] = {
        "artifact": artifact_value,
        "artifact_version": ARTIFACT_VERSION,
        "contract": _contract_value(plan, materialization_contract_path),
        "execution_anchors": anchors,
        "inputs": inputs,
        "observations": observations,
        "persistence": dict(protocol.PERSISTENCE_FLAGS),
        "runtime": runtime,
        "scope": FEATURE_SHARD_SCOPE,
        "shard": current.to_json_value(),
        "status": "complete",
        "summary": {
            "all_finite": artifact.all_finite,
            "all_rows_nonzero": artifact.all_rows_nonzero,
            "row_count": len(current.rows),
        },
        "validation_boundary": dict(_FEATURE_VALIDATION_BOUNDARY),
    }
    value["semantic_sha256"] = _report_semantic_sha256(value)
    _validate_feature_report_value(
        value,
        artifact_path=resolved_artifact,
        plan=plan,
        shard=current,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        feature_inputs=feature_inputs,
        project_root=project_root,
    )
    return value


def verify_feature_shard_report(
    report_path: Path,
    *,
    feature_artifact_path: Path,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardReportSummary:
    """Verify a feature report and the exact Safetensors file it names."""

    report, artifact_path = _resolve_local_paths(
        (report_path, feature_artifact_path), project_root=project_root
    )
    if report.suffix != ".json":
        raise ProbeMaterializationArtifactError("feature report must use .json")
    if artifact_path.suffix != ".safetensors":
        raise ProbeMaterializationArtifactError(
            "feature artifact must use .safetensors"
        )
    if not report.is_file():
        raise ProbeMaterializationArtifactError(
            f"feature shard report is missing: {report}"
        )
    value = _load_json(report, label="feature shard report")
    current = _require_current_shard(plan, shard)
    semantic, artifact = _validate_feature_report_value(
        value,
        artifact_path=artifact_path,
        plan=plan,
        shard=current,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        feature_inputs=feature_inputs,
        project_root=project_root,
    )
    size = report.stat().st_size
    if size <= 0:
        raise ProbeMaterializationArtifactError("feature shard report is empty")
    return FeatureShardReportSummary(
        file_sha256=sha256_file(report),
        size_bytes=size,
        semantic_sha256=semantic,
        artifact=artifact,
    )


def write_feature_shard_report_atomic(
    report_path: Path,
    value: Mapping[str, Any],
    *,
    feature_artifact_path: Path,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardReportSummary:
    """Fsync and verify a feature JSON candidate before atomic replacement."""

    report, artifact = _resolve_local_paths(
        (report_path, feature_artifact_path), project_root=project_root
    )
    if report.suffix != ".json" or artifact.suffix != ".safetensors":
        raise ProbeMaterializationArtifactError("feature output suffix differs")
    report = _prepare_output_path(
        report, project_root=project_root, suffix=".json"
    )

    def verifier(candidate: Path) -> Any:
        return verify_feature_shard_report(
            candidate,
            feature_artifact_path=artifact,
            plan=plan,
            shard=shard,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            feature_inputs=feature_inputs,
            project_root=project_root,
        )

    _write_json_candidate_atomic(report, value, verifier=verifier)
    return verifier(report)


def build_preflight_feature_report(
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    run: ProbeHiddenExtractionRun,
    feature_inputs: ProbeInputSummary,
    feature_artifact_path: Path,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Build the raw-free exact15 feature report bound to preflight tensors."""

    group = _require_preflight_group(plan, preflight_contract)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(feature_inputs, group.rows, kind="feature")
    if inputs["aggregate_sha256"] != group.contract["feature_input_sha256"]:
        raise ProbeMaterializationArtifactError(
            "preflight feature input aggregate differs from tracked contract"
        )
    observations, runtime, _ = _serialize_feature_run(group, run, inputs=inputs)
    artifact_path = _resolve_local_paths(
        (feature_artifact_path,), project_root=project_root
    )[0]
    artifact = verify_preflight_feature_artifact(
        artifact_path,
        plan=plan,
        preflight_contract=preflight_contract,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        project_root=project_root,
    )
    _require_feature_observation_hashes(observations, artifact)
    artifact_value = artifact.to_json_value()
    artifact_value["relative_path"] = _project_relative_path(
        artifact_path, project_root=project_root
    )
    value: dict[str, Any] = {
        "artifact": artifact_value,
        "artifact_version": ARTIFACT_VERSION,
        "contract": _contract_value(plan, materialization_contract_path),
        "execution_anchors": anchors,
        "inputs": inputs,
        "observations": observations,
        "persistence": dict(protocol.PERSISTENCE_FLAGS),
        "preflight": group.to_json_value(),
        "runtime": runtime,
        "scope": PREFLIGHT_REPORT_SCOPE + ":feature",
        "status": "complete",
        "summary": {
            "all_finite": True,
            "all_rows_nonzero": True,
            "row_count": 15,
        },
        "validation_boundary": dict(_FEATURE_VALIDATION_BOUNDARY),
    }
    value["semantic_sha256"] = _report_semantic_sha256(value)
    _validate_preflight_feature_value(
        value,
        artifact_path=artifact_path,
        plan=plan,
        preflight_contract=preflight_contract,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        project_root=project_root,
    )
    return value


def verify_preflight_feature_report(
    report_path: Path,
    *,
    feature_artifact_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardReportSummary:
    """Verify exact15 feature JSON and the exact tensors it names."""

    report, artifact = _resolve_local_paths(
        (report_path, feature_artifact_path), project_root=project_root
    )
    if report.suffix != ".json" or not report.is_file():
        raise ProbeMaterializationArtifactError(
            f"preflight feature report is missing or misnamed: {report}"
        )
    value = _load_json(report, label="preflight feature report")
    semantic, artifact_summary = _validate_preflight_feature_value(
        value,
        artifact_path=artifact,
        plan=plan,
        preflight_contract=preflight_contract,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )
    size = report.stat().st_size
    if size <= 0:
        raise ProbeMaterializationArtifactError("preflight feature report is empty")
    return FeatureShardReportSummary(
        file_sha256=sha256_file(report),
        size_bytes=size,
        semantic_sha256=semantic,
        artifact=artifact_summary,
    )


def write_preflight_feature_report_atomic(
    report_path: Path,
    value: Mapping[str, Any],
    *,
    feature_artifact_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> FeatureShardReportSummary:
    """Candidate-verify/fsync/replace the exact15 feature preflight report."""

    report, artifact = _resolve_local_paths(
        (report_path, feature_artifact_path), project_root=project_root
    )
    report = _prepare_output_path(report, project_root=project_root, suffix=".json")

    def verifier(candidate: Path) -> Any:
        return verify_preflight_feature_report(
            candidate,
            feature_artifact_path=artifact,
            plan=plan,
            preflight_contract=preflight_contract,
            feature_inputs=feature_inputs,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            project_root=project_root,
        )

    _write_json_candidate_atomic(report, value, verifier=verifier)
    return verifier(report)


def build_preflight_evidence(
    *,
    label_report_path: Path,
    feature_artifact_path: Path,
    feature_report_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Bind all three verified exact15 files into tracked raw-free evidence."""

    local_paths = _resolve_local_paths(
        (label_report_path, feature_artifact_path, feature_report_path),
        project_root=project_root,
    )
    label_summary = verify_preflight_label_report(
        local_paths[0],
        plan=plan,
        preflight_contract=preflight_contract,
        label_inputs=label_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )
    feature_report_summary = verify_preflight_feature_report(
        local_paths[2],
        feature_artifact_path=local_paths[1],
        plan=plan,
        preflight_contract=preflight_contract,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )
    label_value = _load_json(local_paths[0], label="preflight label report")
    feature_value = _load_json(local_paths[2], label="preflight feature report")
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    group = _require_preflight_group(plan, preflight_contract)
    value: dict[str, Any] = {
        "contract": _contract_value(plan, materialization_contract_path),
        "evidence_version": ARTIFACT_VERSION,
        "execution_anchors": anchors,
        "local_artifacts": {
            "feature_report": _report_evidence_item(
                local_paths[2], feature_report_summary, project_root=project_root
            ),
            "feature_tensors": _report_evidence_item(
                local_paths[1],
                feature_report_summary.artifact,
                project_root=project_root,
            ),
            "label_report": _report_evidence_item(
                local_paths[0], label_summary, project_root=project_root
            ),
        },
        "persistence": dict(protocol.PERSISTENCE_FLAGS),
        "preflight": group.to_json_value(),
        "runtime_identity": {
            "feature": feature_value["runtime"]["model"],
            "label": label_value["runtime"]["model"],
        },
        "scope": PREFLIGHT_EVIDENCE_SCOPE,
        "status": "verified_complete",
        "validation_boundary": {
            "feature": dict(_FEATURE_VALIDATION_BOUNDARY),
            "label": dict(_LABEL_VALIDATION_BOUNDARY),
        },
    }
    value["semantic_sha256"] = _report_semantic_sha256(value)
    return value


def verify_preflight_evidence(
    evidence_path: Path,
    *,
    label_report_path: Path,
    feature_artifact_path: Path,
    feature_report_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> ProbePreflightEvidenceSummary:
    """Rebuild and compare tracked evidence against all current local bytes."""

    evidence = _resolve_evidence_path(evidence_path, project_root=project_root)
    return _verify_preflight_evidence_file(
        evidence,
        label_report_path=label_report_path,
        feature_artifact_path=feature_artifact_path,
        feature_report_path=feature_report_path,
        plan=plan,
        preflight_contract=preflight_contract,
        label_inputs=label_inputs,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )


def _verify_preflight_evidence_file(
    evidence: Path,
    *,
    label_report_path: Path,
    feature_artifact_path: Path,
    feature_report_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> ProbePreflightEvidenceSummary:
    """Verify an already-contained final path or same-directory candidate."""

    if evidence.suffix != ".json" or not evidence.is_file():
        raise ProbeMaterializationArtifactError(
            f"preflight evidence is missing or misnamed: {evidence}"
        )
    observed = _load_json(evidence, label="preflight evidence")
    _exact_mapping(observed, _PREFLIGHT_EVIDENCE_KEYS, "preflight evidence")
    _reject_sensitive_keys(observed)
    expected = build_preflight_evidence(
        label_report_path=label_report_path,
        feature_artifact_path=feature_artifact_path,
        feature_report_path=feature_report_path,
        plan=plan,
        preflight_contract=preflight_contract,
        label_inputs=label_inputs,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        project_root=project_root,
    )
    _require_canonical_equal(observed, expected, "preflight tracked evidence")
    semantic = _sha256(
        observed["semantic_sha256"], "preflight evidence semantic SHA-256"
    )
    if semantic != _report_semantic_sha256(observed):
        raise ProbeMaterializationArtifactError(
            "preflight evidence semantic hash differs"
        )
    size = evidence.stat().st_size
    if size <= 0:
        raise ProbeMaterializationArtifactError("preflight evidence is empty")
    group = _require_preflight_group(plan, preflight_contract)
    return ProbePreflightEvidenceSummary(
        file_sha256=sha256_file(evidence),
        size_bytes=size,
        semantic_sha256=semantic,
        task_ids=group.task_ids,
    )


def write_preflight_evidence_atomic(
    evidence_path: Path,
    value: Mapping[str, Any],
    *,
    label_report_path: Path,
    feature_artifact_path: Path,
    feature_report_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> ProbePreflightEvidenceSummary:
    """Candidate-verify/fsync/replace tracked evidence for all preflight files."""

    evidence = _prepare_evidence_path(evidence_path, project_root=project_root)

    def verifier(candidate: Path) -> Any:
        resolved_candidate = candidate.expanduser().resolve()
        if resolved_candidate != evidence and (
            resolved_candidate.parent != evidence.parent
            or not resolved_candidate.name.startswith(f".{evidence.name}.")
            or not resolved_candidate.name.endswith(".candidate.json")
        ):
            raise ProbeMaterializationArtifactError(
                "preflight evidence candidate path differs"
            )
        return _verify_preflight_evidence_file(
            resolved_candidate,
            label_report_path=label_report_path,
            feature_artifact_path=feature_artifact_path,
            feature_report_path=feature_report_path,
            plan=plan,
            preflight_contract=preflight_contract,
            label_inputs=label_inputs,
            feature_inputs=feature_inputs,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            project_root=project_root,
        )

    if evidence.exists():
        try:
            verifier(evidence)
        except Exception as error:
            raise ProbeMaterializationStaleArtifactError(
                "refusing to replace an existing unrelated or stale tracked "
                f"preflight evidence file: {evidence}: {error}"
            ) from error
    _write_json_candidate_atomic(evidence, value, verifier=verifier)
    return verifier(evidence)


def check_preflight_resume(
    *,
    label_report_path: Path,
    feature_artifact_path: Path,
    feature_report_path: Path,
    evidence_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> ProbeShardResumeDecision:
    """Only a wholly absent preflight may run; partial/stale output fails."""

    local = _resolve_local_paths(
        (label_report_path, feature_artifact_path, feature_report_path),
        project_root=project_root,
    )
    evidence = _resolve_evidence_path(evidence_path, project_root=project_root)
    all_paths = (*local, evidence)
    _reject_orphan_candidates(all_paths)
    exists = tuple(path.exists() for path in all_paths)
    try:
        group = _require_preflight_group(plan, preflight_contract)
        _validated_execution_anchors(
            execution_anchors,
            materialization_contract_path=materialization_contract_path,
            project_root=project_root,
        )
        label_value = _validated_input_summary(
            label_inputs, group.rows, kind="label"
        )
        feature_value = _validated_input_summary(
            feature_inputs, group.rows, kind="feature"
        )
        if (
            label_value["aggregate_sha256"]
            != group.contract["label_input_sha256"]
            or feature_value["aggregate_sha256"]
            != group.contract["feature_input_sha256"]
        ):
            raise ProbeMaterializationArtifactError(
                "preflight resume inputs differ from the tracked contract"
            )
    except Exception as error:
        if any(exists):
            raise ProbeMaterializationStaleArtifactError(
                f"existing preflight context is stale or invalid: {error}"
            ) from error
        raise
    if not any(exists):
        return ProbeShardResumeDecision(
            action="run",
            artifact_kind="preflight",
            reason="preflight outputs are wholly absent",
        )
    if not all(exists):
        raise ProbeMaterializationStaleArtifactError(
            "preflight is partial; all three local files and evidence must coexist"
        )
    try:
        summary = verify_preflight_evidence(
            evidence,
            label_report_path=local[0],
            feature_artifact_path=local[1],
            feature_report_path=local[2],
            plan=plan,
            preflight_contract=preflight_contract,
            label_inputs=label_inputs,
            feature_inputs=feature_inputs,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            project_root=project_root,
        )
    except Exception as error:
        raise ProbeMaterializationStaleArtifactError(
            f"existing preflight is stale or invalid: {error}"
        ) from error
    return ProbeShardResumeDecision(
        action="skip",
        artifact_kind="preflight",
        reason="preflight local artifacts and tracked evidence are current",
        semantic_sha256=summary.semantic_sha256,
    )


def check_label_shard_resume(
    path: Path,
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> ProbeShardResumeDecision:
    """Return run only when absent; verified complete may skip; stale must fail."""

    resolved = _resolve_local_paths((path,), project_root=project_root)[0]
    _reject_orphan_candidates((resolved,))
    exists = resolved.exists()
    try:
        current = _require_current_shard(plan, shard)
        _validated_execution_anchors(
            execution_anchors,
            materialization_contract_path=materialization_contract_path,
            project_root=project_root,
        )
        _validated_input_summary(label_inputs, current.rows, kind="label")
    except Exception as error:
        if exists:
            raise ProbeMaterializationStaleArtifactError(
                f"existing label shard context is stale or invalid: {error}"
            ) from error
        raise
    if not exists:
        return ProbeShardResumeDecision(
            action="run",
            artifact_kind="label",
            reason="label shard is wholly absent",
        )
    try:
        summary = verify_label_shard_report(
            resolved,
            plan=plan,
            shard=shard,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            label_inputs=label_inputs,
            project_root=project_root,
        )
    except Exception as error:
        raise ProbeMaterializationStaleArtifactError(
            f"existing label shard is stale or invalid: {error}"
        ) from error
    return ProbeShardResumeDecision(
        action="skip",
        artifact_kind="label",
        reason="label shard is complete and current",
        semantic_sha256=summary.semantic_sha256,
    )


def check_feature_shard_resume(
    *,
    feature_artifact_path: Path,
    feature_report_path: Path,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> ProbeShardResumeDecision:
    """Reject partial/stale feature pairs; only absent runs or verified skips."""

    artifact, report = _resolve_local_paths(
        (feature_artifact_path, feature_report_path), project_root=project_root
    )
    _reject_orphan_candidates((artifact, report))
    artifact_exists = artifact.exists()
    report_exists = report.exists()
    try:
        current = _require_current_shard(plan, shard)
        _validated_execution_anchors(
            execution_anchors,
            materialization_contract_path=materialization_contract_path,
            project_root=project_root,
        )
        _validated_input_summary(feature_inputs, current.rows, kind="feature")
    except Exception as error:
        if artifact_exists or report_exists:
            raise ProbeMaterializationStaleArtifactError(
                f"existing feature shard context is stale or invalid: {error}"
            ) from error
        raise
    if not artifact_exists and not report_exists:
        return ProbeShardResumeDecision(
            action="run",
            artifact_kind="feature",
            reason="feature shard pair is wholly absent",
        )
    if artifact_exists != report_exists:
        raise ProbeMaterializationStaleArtifactError(
            "feature shard is partial; tensor and report must both be absent or valid"
        )
    try:
        summary = verify_feature_shard_report(
            report,
            feature_artifact_path=artifact,
            plan=plan,
            shard=shard,
            materialization_contract_path=materialization_contract_path,
            execution_anchors=execution_anchors,
            feature_inputs=feature_inputs,
            project_root=project_root,
        )
    except Exception as error:
        raise ProbeMaterializationStaleArtifactError(
            f"existing feature shard is stale or invalid: {error}"
        ) from error
    return ProbeShardResumeDecision(
        action="skip",
        artifact_kind="feature",
        reason="feature shard pair is complete and current",
        semantic_sha256=summary.semantic_sha256,
    )


def load_verified_label_readiness_records(
    path: Path,
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> tuple[dict[str, Any], ...]:
    """Return only the strict generic label fields consumed by readiness."""

    verify_label_shard_report(
        path,
        plan=plan,
        shard=shard,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        label_inputs=label_inputs,
        project_root=project_root,
    )
    value = _load_json(Path(path).expanduser().resolve(), label="label shard report")
    return tuple(
        {
            "category": item["category"],
            "derived_tool_necessary": item["derived_tool_necessary"],
            "difficulty": item["difficulty"],
            "environment": item["environment"],
            "source_semantic_sha256": item["source_semantic_sha256"],
            "split": item["split"],
            "status": item["status"],
            "task_id": item["task_id"],
        }
        for item in value["observations"]
    )


def load_verified_feature_readiness_records(
    report_path: Path,
    *,
    feature_artifact_path: Path,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> tuple[dict[str, Any], ...]:
    """Return only the strict generic feature fields consumed by readiness."""

    verify_feature_shard_report(
        report_path,
        feature_artifact_path=feature_artifact_path,
        plan=plan,
        shard=shard,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=execution_anchors,
        feature_inputs=feature_inputs,
        project_root=project_root,
    )
    value = _load_json(
        Path(report_path).expanduser().resolve(), label="feature shard report"
    )
    return tuple(
        {
            "all_finite": item["all_finite"],
            "any_nonzero": item["any_nonzero"],
            "category": item["category"],
            "difficulty": item["difficulty"],
            "environment": item["environment"],
            "feature_shape": list(item["feature_shape"]),
            "feature_values_sha256": item["feature_values_sha256"],
            "source_semantic_sha256": item["source_semantic_sha256"],
            "split": item["split"],
            "task_id": item["task_id"],
        }
        for item in value["observations"]
    )


def _resolve_local_paths(
    paths: Sequence[Path], *, project_root: Path
) -> tuple[Path, ...]:
    project_lexical = _absolute_lexical(Path(project_root).expanduser())
    if project_lexical.is_symlink():
        raise ProbeMaterializationArtifactError("project root cannot be a symlink")
    gitignore = _resolved_project_file(project_lexical, ".gitignore")
    if "/experiments/local/" not in gitignore.read_text(encoding="utf-8").splitlines():
        raise ProbeMaterializationArtifactError(
            "experiments/local is not fixed as an ignored output root"
        )
    _reject_existing_symlinks(project_lexical, PHASE1G_LOCAL_RELATIVE_ROOT.parts)
    project = project_lexical.resolve()
    local_lexical = project_lexical / PHASE1G_LOCAL_RELATIVE_ROOT
    local_root = local_lexical.resolve()
    try:
        local_root.relative_to(project)
    except ValueError as error:
        raise ProbeMaterializationArtifactError(
            "Phase 1-G local root resolves outside the project"
        ) from error
    resolved: list[Path] = []
    for raw in paths:
        if not isinstance(raw, Path):
            raise ProbeMaterializationArtifactError("output path must be pathlib.Path")
        lexical = _absolute_lexical(raw.expanduser())
        try:
            lexical_relative = lexical.relative_to(local_lexical)
        except ValueError:
            try:
                lexical_relative = lexical.relative_to(local_root)
            except ValueError as error:
                raise ProbeMaterializationArtifactError(
                    f"output path escapes experiments/local/phase1g: {raw}"
                ) from error
        if not lexical_relative.parts:
            raise ProbeMaterializationArtifactError(
                "output path cannot be the Phase 1-G local root"
            )
        _reject_existing_symlinks(local_lexical, lexical_relative.parts)
        current = lexical.resolve()
        try:
            relative = current.relative_to(local_root)
        except ValueError as error:
            raise ProbeMaterializationArtifactError(
                f"output path escapes experiments/local/phase1g: {raw}"
            ) from error
        if not relative.parts:
            raise ProbeMaterializationArtifactError(
                "output path cannot be the Phase 1-G local root"
            )
        resolved.append(current)
    if len(resolved) != len(set(resolved)):
        raise ProbeMaterializationArtifactError(
            "output paths collide after symlink-aware resolution"
        )
    return tuple(resolved)


def _resolve_evidence_path(path: Path, *, project_root: Path) -> Path:
    if not isinstance(path, Path):
        raise ProbeMaterializationArtifactError(
            "tracked evidence path must be pathlib.Path"
        )
    project_lexical = _absolute_lexical(project_root.expanduser())
    if project_lexical.is_symlink():
        raise ProbeMaterializationArtifactError("project root cannot be a symlink")
    _reject_existing_symlinks(
        project_lexical, PREFLIGHT_EVIDENCE_RELATIVE_ROOT.parts
    )
    evidence_root_lexical = project_lexical / PREFLIGHT_EVIDENCE_RELATIVE_ROOT
    evidence_root_resolved = evidence_root_lexical.resolve()
    lexical = _absolute_lexical(path.expanduser())
    expected_lexical = project_lexical / PREFLIGHT_EVIDENCE_RELATIVE_PATH
    expected_resolved = expected_lexical.resolve()
    if lexical not in (expected_lexical, expected_resolved):
        raise ProbeMaterializationArtifactError(
            "preflight evidence path must equal the fixed tracked destination: "
            f"{PREFLIGHT_EVIDENCE_RELATIVE_PATH.as_posix()}"
        )
    try:
        relative = lexical.relative_to(evidence_root_lexical)
    except ValueError:
        try:
            relative = lexical.relative_to(evidence_root_resolved)
        except ValueError as error:
            raise ProbeMaterializationArtifactError(
                "preflight evidence escapes experiments/manifests"
            ) from error
    if not relative.parts:
        raise ProbeMaterializationArtifactError(
            "tracked evidence path cannot be the evidence root"
        )
    _reject_existing_symlinks(evidence_root_lexical, relative.parts)
    resolved = lexical.resolve()
    root = evidence_root_resolved
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ProbeMaterializationArtifactError(
            "preflight evidence resolves outside experiments/manifests"
        ) from error
    return resolved


def _absolute_lexical(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _reject_existing_symlinks(base: Path, parts: Sequence[str]) -> None:
    current = base
    if current.is_symlink():
        raise ProbeMaterializationArtifactError(
            f"symlink path component is forbidden: {current}"
        )
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ProbeMaterializationArtifactError(
                f"symlink path component is forbidden: {current}"
            )


def _resolved_project_file(project_root: Path, relative: str) -> Path:
    project = _absolute_lexical(project_root.expanduser())
    if project.is_symlink():
        raise ProbeMaterializationArtifactError("project root cannot be a symlink")
    parts = Path(relative).parts
    if (
        not parts
        or Path(relative).is_absolute()
        or ".." in parts
        or Path(relative).as_posix() != relative
    ):
        raise ProbeMaterializationArtifactError(
            f"execution anchor path is not canonical: {relative}"
        )
    _reject_existing_symlinks(project, parts)
    path = (project / relative).resolve()
    try:
        path.relative_to(project.resolve())
    except ValueError as error:
        raise ProbeMaterializationArtifactError(
            f"execution anchor escapes project: {relative}"
        ) from error
    if not path.is_file():
        raise ProbeMaterializationArtifactError(
            f"execution anchor file is missing: {relative}"
        )
    return path


def _prepare_output_path(
    path: Path, *, project_root: Path, suffix: str
) -> Path:
    resolved = _resolve_local_paths((path,), project_root=project_root)[0]
    if resolved.suffix != suffix:
        raise ProbeMaterializationArtifactError(
            f"output must use {suffix}: {resolved}"
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    checked = _resolve_local_paths((resolved,), project_root=project_root)[0]
    if checked != resolved:
        raise ProbeMaterializationArtifactError(
            "output path changed while preparing its parent"
        )
    return resolved


def _prepare_evidence_path(path: Path, *, project_root: Path) -> Path:
    resolved = _resolve_evidence_path(path, project_root=project_root)
    if resolved.suffix != ".json":
        raise ProbeMaterializationArtifactError(
            "preflight evidence must use .json"
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    checked = _resolve_evidence_path(resolved, project_root=project_root)
    if checked != resolved:
        raise ProbeMaterializationArtifactError(
            "evidence path changed while preparing its parent"
        )
    return resolved


def _reject_orphan_candidates(paths: Sequence[Path]) -> None:
    for path in paths:
        if not path.parent.is_dir():
            continue
        candidates = tuple(path.parent.glob(f".{path.name}.*.candidate.*"))
        if candidates:
            raise ProbeMaterializationStaleArtifactError(
                f"orphan candidate requires explicit inspection: {candidates[0]}"
            )


def _project_relative_path(path: Path, *, project_root: Path) -> str:
    resolved = path.expanduser().resolve()
    project = project_root.expanduser().resolve()
    try:
        relative = resolved.relative_to(project)
    except ValueError as error:
        raise ProbeMaterializationArtifactError(
            f"artifact is outside the project root: {path}"
        ) from error
    if not relative.parts:
        raise ProbeMaterializationArtifactError("artifact relative path is empty")
    return relative.as_posix()


def _report_evidence_item(
    path: Path, summary: Any, *, project_root: Path
) -> dict[str, Any]:
    return {
        "file_sha256": _sha256(summary.file_sha256, "artifact file SHA-256"),
        "relative_path": _project_relative_path(path, project_root=project_root),
        "semantic_sha256": _sha256(
            summary.semantic_sha256, "artifact semantic SHA-256"
        ),
        "size_bytes": _positive_int(summary.size_bytes, "artifact size"),
    }


def _require_current_shard(
    plan: ProbeMaterializationPlan, shard: ProbeMaterializationShard
) -> ProbeMaterializationShard:
    try:
        compute_probe_materialization_readiness(plan, (), ())
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"materialization plan is invalid: {error}"
        ) from error
    if not isinstance(shard, ProbeMaterializationShard):
        raise ProbeMaterializationArtifactError(
            "shard must be a ProbeMaterializationShard"
        )
    matches = [item for item in plan.shards if item.shard_id == shard.shard_id]
    if len(matches) != 1 or _canonical(matches[0].to_json_value()) != _canonical(
        shard.to_json_value()
    ):
        raise ProbeMaterializationArtifactError(
            "shard does not exactly match the current plan"
        )
    return matches[0]


def _require_preflight_group(
    plan: ProbeMaterializationPlan, preflight_contract: Mapping[str, Any]
) -> _PreflightGroup:
    try:
        compute_probe_materialization_readiness(plan, (), ())
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"materialization plan is invalid: {error}"
        ) from error
    contract = _exact_mapping(
        preflight_contract, _PREFLIGHT_CONTRACT_KEYS, "preflight contract"
    )
    _sha256(contract["label_input_sha256"], "preflight label input SHA-256")
    _sha256(contract["feature_input_sha256"], "preflight feature input SHA-256")
    _require_constant(
        contract["required_before_full_run"], True, "preflight required flag"
    )
    _nonempty_string(contract["selection_algorithm"], "preflight selection algorithm")
    _nonempty_string(contract["success_means"], "preflight success meaning")
    _require_constant(contract["task_count"], 15, "preflight task count")
    ids = _sequence(contract["task_ids"], "preflight task IDs")
    if (
        len(ids) != 15
        or any(type(item) is not int for item in ids)
        or len(set(ids)) != 15
    ):
        raise ProbeMaterializationArtifactError(
            "preflight requires 15 unique exact integer IDs"
        )
    rows_by_id = {row.task_id: row for row in plan.rows}
    try:
        rows = tuple(rows_by_id[task_id] for task_id in ids)
    except KeyError as error:
        raise ProbeMaterializationArtifactError(
            f"preflight task is outside the current plan: {error.args[0]}"
        ) from None
    environment_counts: dict[str, int] = {}
    difficulty_counts: dict[str, int] = {}
    for row in rows:
        environment_counts[row.environment] = environment_counts.get(row.environment, 0) + 1
        difficulty_counts[row.difficulty] = difficulty_counts.get(row.difficulty, 0) + 1
    if len(environment_counts) != 15 or set(environment_counts.values()) != {1}:
        raise ProbeMaterializationArtifactError(
            "preflight must contain one row per environment"
        )
    _require_canonical_equal(
        contract["difficulty_counts"],
        {"easy": 5, "hard": 5, "medium": 5},
        "preflight difficulty counts",
    )
    if difficulty_counts != {"easy": 5, "hard": 5, "medium": 5}:
        raise ProbeMaterializationArtifactError(
            "preflight row difficulty distribution differs"
        )
    return _PreflightGroup(rows=rows, contract=dict(contract))


def _contract_value(
    plan: ProbeMaterializationPlan, materialization_contract_path: Path
) -> dict[str, Any]:
    path = Path(materialization_contract_path).expanduser().resolve()
    if not path.is_file():
        raise ProbeMaterializationArtifactError(
            f"materialization contract is missing: {path}"
        )
    return {
        "assignment_sha256": plan.assignment_sha256,
        "materialization_contract_sha256": sha256_file(path),
        "plan_sha256": plan.plan_sha256,
        "source_rows_sha256": plan.source_rows_sha256,
    }


def _validated_execution_anchors(
    value: Mapping[str, Any],
    *,
    materialization_contract_path: Path,
    project_root: Path,
) -> dict[str, Any]:
    anchors = _exact_mapping(
        value, _EXECUTION_ANCHOR_KEYS, "execution anchors"
    )
    files = _exact_mapping(
        anchors["files"], set(EXPECTED_EXECUTION_ANCHOR_PATHS), "execution files"
    )
    for relative in EXPECTED_EXECUTION_ANCHOR_PATHS:
        _sha256(files[relative], f"execution file hash {relative}")
    _sha256(anchors["contract_sha256"], "execution contract SHA-256")
    _sha256(anchors["files_sha256"], "execution files SHA-256")
    _sha256(anchors["uv_lock_sha256"], "uv.lock SHA-256")
    if anchors["files_sha256"] != sha256_bytes(_canonical(dict(files))):
        raise ProbeMaterializationArtifactError(
            "execution file aggregate SHA-256 differs"
        )
    current = capture_probe_execution_anchors(
        project_root=project_root,
        materialization_contract_path=materialization_contract_path,
    )
    _require_canonical_equal(anchors, current, "current execution anchors")
    return current


def _validated_input_summary(
    value: ProbeInputSummary,
    rows: Sequence[Any],
    *,
    kind: Literal["label", "feature"],
) -> dict[str, Any]:
    if not isinstance(value, ProbeInputSummary):
        raise ProbeMaterializationArtifactError(
            f"{kind} inputs must be ProbeInputSummary"
        )
    summary = _exact_mapping(value.to_dict(), _INPUT_SUMMARY_KEYS, f"{kind} inputs")
    _require_constant(summary["kind"], kind, f"{kind} input kind")
    selected = _sequence(summary["selected"], f"{kind} selected inputs")
    if len(selected) != len(rows):
        raise ProbeMaterializationArtifactError(f"{kind} input count differs")
    normalized: list[dict[str, Any]] = []
    counts: list[int] = []
    for row, raw in zip(rows, selected, strict=True):
        item = _exact_mapping(raw, _INPUT_ITEM_KEYS, f"{kind} input item")
        if _exact_int(item["task_id"], "input task ID") != row.task_id:
            raise ProbeMaterializationArtifactError(
                f"{kind} input task ID/order differs"
            )
        if _sha256(
            item["source_semantic_sha256"], "input source SHA-256"
        ) != row.source_semantic_sha256:
            raise ProbeMaterializationArtifactError(
                f"{kind} input source hash differs"
            )
        count = _positive_int(item["token_count"], "input token count")
        if count > MAX_INITIAL_INPUT_TOKENS:
            raise ProbeMaterializationArtifactError(
                f"{kind} input token cap exceeded"
            )
        if _exact_int(item["last_token_index"], "input last token index") != count - 1:
            raise ProbeMaterializationArtifactError(
                f"{kind} input last token index differs"
            )
        _nonnegative_int(item["last_token_id"], "input last token ID")
        _sha256(item["input_ids_sha256"], "input IDs SHA-256")
        normalized.append(dict(item))
        counts.append(count)
    expected = {
        "aggregate_sha256": sha256_bytes(_canonical(normalized)),
        "kind": kind,
        "max_tokens": max(counts),
        "min_tokens": min(counts),
        "selected": normalized,
        "total_tokens": sum(counts),
    }
    _require_canonical_equal(summary, expected, f"{kind} input summary")
    return expected


def _serialize_label_run(
    shard: Any,
    run: ProbeLabelGenerationRun,
    *,
    inputs: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(run, ProbeLabelGenerationRun):
        raise ProbeMaterializationArtifactError(
            "label run must be ProbeLabelGenerationRun"
        )
    if len(run.observations) != len(shard.rows):
        raise ProbeMaterializationArtifactError("label observation count differs")
    observations: list[dict[str, Any]] = []
    for row, observation in zip(shard.rows, run.observations, strict=True):
        if not isinstance(observation, protocol.LabelObservation):
            raise ProbeMaterializationArtifactError(
                f"task {row.task_id} label observation type differs"
            )
        value = observation.to_dict()
        value["category"] = row.category
        value["split"] = row.split
        observations.append(value)
    runtime = _serialize_runtime(
        run.task_runtime, run.model_runtime, runtime_kind="label"
    )
    _validate_label_observations(
        observations, shard, runtime["tasks"], inputs=inputs
    )
    return observations, runtime


def _serialize_feature_run(
    shard: Any,
    run: ProbeHiddenExtractionRun,
    *,
    inputs: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[int, ...]]:
    if not isinstance(run, ProbeHiddenExtractionRun):
        raise ProbeMaterializationArtifactError(
            "feature run must be ProbeHiddenExtractionRun"
        )
    if len(run.observations) != len(shard.rows):
        raise ProbeMaterializationArtifactError("feature observation count differs")
    observations: list[dict[str, Any]] = []
    for row, observation in zip(shard.rows, run.observations, strict=True):
        value = observation.to_dict()
        value["category"] = row.category
        value["split"] = row.split
        observations.append(value)
    runtime = _serialize_runtime(
        run.task_runtime, run.model_runtime, runtime_kind="feature"
    )
    counts = _validate_feature_observations(
        observations, shard, runtime["tasks"], inputs=inputs
    )
    _validate_run_tensors(run, shard, counts)
    return observations, runtime, counts


def _serialize_runtime(
    task_runtime: Sequence[ProbeTaskRuntime],
    model_runtime: ProbeModelRuntime,
    *,
    runtime_kind: Literal["label", "feature"],
) -> dict[str, Any]:
    if not isinstance(model_runtime, ProbeModelRuntime):
        raise ProbeMaterializationArtifactError("model runtime type differs")
    if not isinstance(task_runtime, tuple) or any(
        not isinstance(item, ProbeTaskRuntime) for item in task_runtime
    ):
        raise ProbeMaterializationArtifactError("task runtime type differs")
    value = {
        "model": model_runtime.to_dict(),
        "tasks": [item.to_dict() for item in task_runtime],
    }
    _validate_model_runtime(value["model"], runtime_kind=runtime_kind)
    return value


def _validate_label_report_value(
    value: Any,
    *,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    project_root: Path,
) -> tuple[int, int, int, str]:
    report = _exact_mapping(value, _LABEL_TOP_LEVEL_KEYS, "label report")
    _reject_sensitive_keys(report)
    _require_constant(report["artifact_version"], ARTIFACT_VERSION, "artifact version")
    _require_constant(report["scope"], LABEL_SHARD_SCOPE, "label scope")
    _require_constant(report["status"], "complete", "label status")
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    _require_canonical_equal(
        report["execution_anchors"], anchors, "label execution anchors"
    )
    inputs = _validated_input_summary(label_inputs, shard.rows, kind="label")
    _require_canonical_equal(report["inputs"], inputs, "label inputs")
    _require_canonical_equal(
        report["contract"],
        _contract_value(plan, materialization_contract_path),
        "label contract",
    )
    _require_canonical_equal(report["shard"], shard.to_json_value(), "label shard")
    _require_canonical_equal(
        report["persistence"], dict(protocol.PERSISTENCE_FLAGS), "persistence flags"
    )
    _require_canonical_equal(
        report["validation_boundary"],
        _LABEL_VALIDATION_BOUNDARY,
        "label validation boundary",
    )
    runtime = _validate_runtime(report["runtime"], shard, runtime_kind="label")
    observations = _sequence(report["observations"], "label observations")
    zero, one, unresolved = _validate_label_observations(
        observations, shard, runtime["tasks"], inputs=inputs
    )
    summary = _exact_mapping(
        report["summary"], _LABEL_SUMMARY_KEYS, "label summary"
    )
    _require_canonical_equal(
        summary,
        {
            "label_one_count": one,
            "label_zero_count": zero,
            "row_count": len(shard.rows),
            "unresolved_null_count": unresolved,
        },
        "label summary",
    )
    semantic = _sha256(report["semantic_sha256"], "label semantic SHA-256")
    if semantic != _report_semantic_sha256(report):
        raise ProbeMaterializationArtifactError("label report semantic hash differs")
    return zero, one, unresolved, semantic


def _validate_preflight_label_value(
    value: Any,
    *,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    label_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> tuple[int, int, int, str, _PreflightGroup]:
    report = _exact_mapping(
        value, _PREFLIGHT_LABEL_TOP_LEVEL_KEYS, "preflight label report"
    )
    _reject_sensitive_keys(report)
    group = _require_preflight_group(plan, preflight_contract)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(label_inputs, group.rows, kind="label")
    if inputs["aggregate_sha256"] != group.contract["label_input_sha256"]:
        raise ProbeMaterializationArtifactError(
            "preflight label input aggregate differs"
        )
    _require_constant(report["artifact_version"], ARTIFACT_VERSION, "artifact version")
    _require_constant(
        report["scope"], PREFLIGHT_REPORT_SCOPE + ":label", "preflight label scope"
    )
    _require_constant(report["status"], "complete", "preflight label status")
    _require_canonical_equal(
        report["contract"],
        _contract_value(plan, materialization_contract_path),
        "preflight label contract",
    )
    _require_canonical_equal(
        report["execution_anchors"], anchors, "preflight label execution anchors"
    )
    _require_canonical_equal(report["inputs"], inputs, "preflight label inputs")
    _require_canonical_equal(
        report["preflight"], group.to_json_value(), "preflight identity"
    )
    _require_canonical_equal(
        report["persistence"], dict(protocol.PERSISTENCE_FLAGS), "persistence flags"
    )
    _require_canonical_equal(
        report["validation_boundary"],
        _LABEL_VALIDATION_BOUNDARY,
        "preflight label validation boundary",
    )
    runtime = _validate_runtime(report["runtime"], group, runtime_kind="label")
    observations = _sequence(report["observations"], "preflight label observations")
    zero, one, unresolved = _validate_label_observations(
        observations, group, runtime["tasks"], inputs=inputs
    )
    _require_canonical_equal(
        report["summary"],
        {
            "label_one_count": one,
            "label_zero_count": zero,
            "row_count": 15,
            "unresolved_null_count": unresolved,
        },
        "preflight label summary",
    )
    semantic = _sha256(report["semantic_sha256"], "preflight label semantic SHA-256")
    if semantic != _report_semantic_sha256(report):
        raise ProbeMaterializationArtifactError(
            "preflight label semantic hash differs"
        )
    return zero, one, unresolved, semantic, group


def _validate_feature_report_value(
    value: Any,
    *,
    artifact_path: Path,
    plan: ProbeMaterializationPlan,
    shard: ProbeMaterializationShard,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    feature_inputs: ProbeInputSummary,
    project_root: Path,
) -> tuple[str, FeatureShardArtifactSummary]:
    report = _exact_mapping(value, _FEATURE_TOP_LEVEL_KEYS, "feature report")
    _reject_sensitive_keys(report)
    _require_constant(report["artifact_version"], ARTIFACT_VERSION, "artifact version")
    _require_constant(report["scope"], FEATURE_SHARD_SCOPE, "feature scope")
    _require_constant(report["status"], "complete", "feature status")
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    _require_canonical_equal(
        report["execution_anchors"], anchors, "feature execution anchors"
    )
    inputs = _validated_input_summary(feature_inputs, shard.rows, kind="feature")
    _require_canonical_equal(report["inputs"], inputs, "feature inputs")
    _require_canonical_equal(
        report["contract"],
        _contract_value(plan, materialization_contract_path),
        "feature contract",
    )
    _require_canonical_equal(report["shard"], shard.to_json_value(), "feature shard")
    _require_canonical_equal(
        report["persistence"], dict(protocol.PERSISTENCE_FLAGS), "persistence flags"
    )
    _require_canonical_equal(
        report["validation_boundary"],
        _FEATURE_VALIDATION_BOUNDARY,
        "feature validation boundary",
    )
    runtime = _validate_runtime(report["runtime"], shard, runtime_kind="feature")
    observations = _sequence(report["observations"], "feature observations")
    counts = _validate_feature_observations(
        observations, shard, runtime["tasks"], inputs=inputs
    )
    artifact = verify_feature_shard_artifact(
        artifact_path,
        plan=plan,
        shard=shard,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        feature_inputs=feature_inputs,
        project_root=project_root,
    )
    _require_feature_observation_hashes(observations, artifact)
    expected_artifact = artifact.to_json_value()
    expected_artifact["relative_path"] = _project_relative_path(
        artifact_path, project_root=project_root
    )
    artifact_value = _exact_mapping(
        report["artifact"], _ARTIFACT_REPORT_KEYS, "feature artifact summary"
    )
    _require_canonical_equal(
        artifact_value, expected_artifact, "feature artifact summary"
    )
    summary = _exact_mapping(
        report["summary"], _FEATURE_SUMMARY_KEYS, "feature summary"
    )
    _require_canonical_equal(
        summary,
        {
            "all_finite": True,
            "all_rows_nonzero": True,
            "row_count": len(shard.rows),
        },
        "feature summary",
    )
    semantic = _sha256(report["semantic_sha256"], "feature semantic SHA-256")
    if semantic != _report_semantic_sha256(report):
        raise ProbeMaterializationArtifactError("feature report semantic hash differs")
    return semantic, artifact


def _validate_preflight_feature_value(
    value: Any,
    *,
    artifact_path: Path,
    plan: ProbeMaterializationPlan,
    preflight_contract: Mapping[str, Any],
    feature_inputs: ProbeInputSummary,
    materialization_contract_path: Path,
    execution_anchors: Mapping[str, Any],
    project_root: Path,
) -> tuple[str, FeatureShardArtifactSummary]:
    report = _exact_mapping(
        value, _PREFLIGHT_FEATURE_TOP_LEVEL_KEYS, "preflight feature report"
    )
    _reject_sensitive_keys(report)
    group = _require_preflight_group(plan, preflight_contract)
    anchors = _validated_execution_anchors(
        execution_anchors,
        materialization_contract_path=materialization_contract_path,
        project_root=project_root,
    )
    inputs = _validated_input_summary(feature_inputs, group.rows, kind="feature")
    if inputs["aggregate_sha256"] != group.contract["feature_input_sha256"]:
        raise ProbeMaterializationArtifactError(
            "preflight feature input aggregate differs"
        )
    _require_constant(report["artifact_version"], ARTIFACT_VERSION, "artifact version")
    _require_constant(
        report["scope"],
        PREFLIGHT_REPORT_SCOPE + ":feature",
        "preflight feature scope",
    )
    _require_constant(report["status"], "complete", "preflight feature status")
    _require_canonical_equal(
        report["contract"],
        _contract_value(plan, materialization_contract_path),
        "preflight feature contract",
    )
    _require_canonical_equal(
        report["execution_anchors"],
        anchors,
        "preflight feature execution anchors",
    )
    _require_canonical_equal(report["inputs"], inputs, "preflight feature inputs")
    _require_canonical_equal(
        report["preflight"], group.to_json_value(), "preflight identity"
    )
    _require_canonical_equal(
        report["persistence"], dict(protocol.PERSISTENCE_FLAGS), "persistence flags"
    )
    _require_canonical_equal(
        report["validation_boundary"],
        _FEATURE_VALIDATION_BOUNDARY,
        "preflight feature validation boundary",
    )
    runtime = _validate_runtime(report["runtime"], group, runtime_kind="feature")
    observations = _sequence(report["observations"], "preflight feature observations")
    _validate_feature_observations(
        observations, group, runtime["tasks"], inputs=inputs
    )
    artifact = verify_preflight_feature_artifact(
        artifact_path,
        plan=plan,
        preflight_contract=preflight_contract,
        feature_inputs=feature_inputs,
        materialization_contract_path=materialization_contract_path,
        execution_anchors=anchors,
        project_root=project_root,
    )
    _require_feature_observation_hashes(observations, artifact)
    expected_artifact = artifact.to_json_value()
    expected_artifact["relative_path"] = _project_relative_path(
        artifact_path, project_root=project_root
    )
    artifact_value = _exact_mapping(
        report["artifact"], _ARTIFACT_REPORT_KEYS, "preflight artifact summary"
    )
    _require_canonical_equal(
        artifact_value, expected_artifact, "preflight artifact summary"
    )
    _require_canonical_equal(
        report["summary"],
        {"all_finite": True, "all_rows_nonzero": True, "row_count": 15},
        "preflight feature summary",
    )
    semantic = _sha256(
        report["semantic_sha256"], "preflight feature semantic SHA-256"
    )
    if semantic != _report_semantic_sha256(report):
        raise ProbeMaterializationArtifactError(
            "preflight feature semantic hash differs"
        )
    return semantic, artifact


def _validate_runtime(
    value: Any,
    shard: Any,
    *,
    runtime_kind: Literal["label", "feature"],
) -> dict[str, Any]:
    runtime = _exact_mapping(value, {"model", "tasks"}, "runtime")
    _validate_model_runtime(runtime["model"], runtime_kind=runtime_kind)
    tasks = _sequence(runtime["tasks"], "task runtime")
    if len(tasks) != len(shard.rows):
        raise ProbeMaterializationArtifactError("task runtime count differs")
    for row, item in zip(shard.rows, tasks, strict=True):
        current = _exact_mapping(item, _TASK_RUNTIME_KEYS, "task runtime item")
        if _exact_int(current["task_id"], "runtime task ID") != row.task_id:
            raise ProbeMaterializationArtifactError("runtime task ID/order differs")
        _nonnegative_float(current["elapsed_seconds"], "elapsed_seconds")
        for key in ("input_tokens", "generated_tokens", "rounds"):
            _nonnegative_int(current[key], f"runtime {key}")
    return {"model": runtime["model"], "tasks": tasks}


def _validate_model_runtime(
    value: Any, *, runtime_kind: Literal["label", "feature"]
) -> None:
    runtime = _exact_mapping(value, _MODEL_RUNTIME_KEYS, "model runtime")
    _require_constant(runtime["model_class"], EXPECTED_MODEL_CLASS, "model class")
    _require_constant(
        runtime["base_model_class"],
        None if runtime_kind == "label" else EXPECTED_BASE_MODEL_CLASS,
        "base model class",
    )
    _require_constant(
        runtime["runtime_parameter_count"],
        EXPECTED_PARAMETER_COUNT,
        "runtime parameter count",
    )
    _require_constant(
        runtime["input_output_embeddings_tied"], True, "embeddings tied"
    )
    _require_constant(
        runtime["model_memory_footprint_bytes"],
        EXPECTED_MODEL_MEMORY_FOOTPRINT_BYTES,
        "model memory footprint",
    )
    _require_canonical_equal(
        runtime["parameter_devices"], ["mps"], "model parameter devices"
    )
    _require_canonical_equal(
        runtime["floating_parameter_dtypes"],
        ["float16"],
        "model floating parameter dtypes",
    )
    loading = _exact_mapping(
        runtime["loading_info_counts"], _LOADING_INFO_KEYS, "loading info counts"
    )
    if any(_nonnegative_int(loading[key], key) != 0 for key in sorted(loading)):
        raise ProbeMaterializationArtifactError("model loading info is non-empty")
    _nonnegative_float(runtime["checkpoint_load_seconds"], "checkpoint seconds")
    _nonnegative_float(runtime["device_transfer_seconds"], "transfer seconds")
    _require_constant(
        runtime["attention_implementation"], "eager", "attention implementation"
    )
    if _exact_bool(runtime["silent_device_fallback"], "silent fallback"):
        raise ProbeMaterializationArtifactError("silent device fallback is forbidden")


def _validate_label_observations(
    observations: Sequence[Any],
    shard: Any,
    task_runtime: Sequence[Any],
    *,
    inputs: Mapping[str, Any],
) -> tuple[int, int, int]:
    if len(observations) != len(shard.rows):
        raise ProbeMaterializationArtifactError("label observation count differs")
    labels: list[int | None] = []
    selected_inputs = _sequence(inputs["selected"], "label selected inputs")
    for row, raw, task_time, selected_input in zip(
        shard.rows, observations, task_runtime, selected_inputs, strict=True
    ):
        item = _exact_mapping(raw, _LABEL_OBSERVATION_KEYS, "label observation")
        _validate_row_join(item, row)
        label = item["derived_tool_necessary"]
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise ProbeMaterializationArtifactError(
                "derived label must be exact 0, 1, or null"
            )
        if item["status"] != _STATUS_BY_LABEL[label]:
            raise ProbeMaterializationArtifactError("label status/value differs")
        _nonempty_string(item["terminal_reason"], "terminal reason")
        rounds = _sequence(item["rounds"], "label rounds")
        if not (1 <= len(rounds) <= protocol.MAX_ROUNDS):
            raise ProbeMaterializationArtifactError("label round count differs")
        parsed_counts = {
            "tool_call": 0,
            "format_failure": 0,
            "ambiguous": 0,
            "terminal_failure": 0,
        }
        total_input = 0
        total_generated = 0
        parsed_rounds: list[tuple[str, str]] = []
        for expected_index, raw_round in enumerate(rounds, start=1):
            current = _exact_mapping(raw_round, _ROUND_KEYS, "round observation")
            if _exact_int(current["round_index"], "round index") != expected_index:
                raise ProbeMaterializationArtifactError("round index/order differs")
            input_count = _positive_int(
                current["input_token_count"], "round input token count"
            )
            input_cap = (
                protocol.MAX_INITIAL_INPUT_TOKENS
                if expected_index == 1
                else protocol.MAX_PROMPT_TOKENS_PER_ROUND
            )
            if input_count > input_cap:
                raise ProbeMaterializationArtifactError("round input token cap exceeded")
            generated = _nonnegative_int(
                current["generated_token_count"], "generated token count"
            )
            if generated > protocol.MAX_NEW_TOKENS:
                raise ProbeMaterializationArtifactError("generated token cap exceeded")
            _sha256(current["input_ids_sha256"], "input IDs SHA-256")
            if expected_index == 1 and (
                input_count != selected_input["token_count"]
                or current["input_ids_sha256"]
                != selected_input["input_ids_sha256"]
            ):
                raise ProbeMaterializationArtifactError(
                    "label round-one input differs from current tokenization"
                )
            _sha256(
                current["generated_token_ids_sha256"],
                "generated token IDs SHA-256",
            )
            finish_reason = _nonempty_string(
                current["finish_reason"], "finish reason"
            )
            if finish_reason not in {"empty", "eos", "length_limit", "stopped"}:
                raise ProbeMaterializationArtifactError("finish reason differs")
            generated_hash = _sha256(
                current["generated_token_ids_sha256"],
                "generated token IDs SHA-256",
            )
            if finish_reason == "empty" and (
                generated != 0
                or generated_hash != protocol.EMPTY_TOKEN_IDS_SHA256
            ):
                raise ProbeMaterializationArtifactError(
                    "empty generation count/hash differs"
                )
            if finish_reason == "length_limit" and generated != protocol.MAX_NEW_TOKENS:
                raise ProbeMaterializationArtifactError(
                    "length-limit generation count differs"
                )
            if finish_reason == "stopped" and generated >= protocol.MAX_NEW_TOKENS:
                raise ProbeMaterializationArtifactError(
                    "stopped generation count differs"
                )
            if finish_reason == "eos" and generated < 1:
                raise ProbeMaterializationArtifactError(
                    "EOS generation must contain a token"
                )
            _nonnegative_float(current["generation_seconds"], "generation seconds")
            parse_kind = _nonempty_string(current["parse_kind"], "parse kind")
            if parse_kind not in _PARSE_REASONS:
                raise ProbeMaterializationArtifactError("parse kind differs")
            reason_code = _nonempty_string(current["reason_code"], "reason code")
            if reason_code not in _PARSE_REASONS[parse_kind]:
                raise ProbeMaterializationArtifactError(
                    "parse kind/reason code differs"
                )
            finish_parse = {
                "empty": ("format_failure", "empty_response"),
                "length_limit": ("terminal_failure", "length_limit"),
                "stopped": ("terminal_failure", "unexpected_stop"),
            }
            if finish_reason in finish_parse and (
                parse_kind,
                reason_code,
            ) != finish_parse[finish_reason]:
                raise ProbeMaterializationArtifactError(
                    "finish reason/parse result differs"
                )
            if finish_reason == "eos" and reason_code in {
                "empty_response",
                "length_limit",
                "unexpected_stop",
            }:
                raise ProbeMaterializationArtifactError(
                    "EOS parse reason is impossible"
                )
            if not _exact_bool(current["cache_returned"], "cache_returned"):
                raise ProbeMaterializationArtifactError(
                    "generation cache_returned must be true"
                )
            for flag in (
                "scores_returned",
                "logits_returned",
                "hidden_states_returned",
                "attentions_returned",
            ):
                if _exact_bool(current[flag], flag):
                    raise ProbeMaterializationArtifactError(
                        f"unexpected runtime payload flag: {flag}"
                    )
            if parse_kind in parsed_counts:
                parsed_counts[parse_kind] += 1
            parsed_rounds.append((parse_kind, reason_code))
            total_input += input_count
            total_generated += generated
        if any(
            parse_kind not in _RETRYABLE_PARSE_KINDS
            for parse_kind, _ in parsed_rounds[:-1]
        ):
            raise ProbeMaterializationArtifactError(
                "final or terminal round cannot be followed by another round"
            )
        last_kind, last_reason = parsed_rounds[-1]
        if label in (0, 1):
            if last_kind != "final" or last_reason != "single_box":
                raise ProbeMaterializationArtifactError(
                    "binary label requires a final parsed response"
                )
            allowed_terminal_reasons = (
                {"exact_normalized_match"}
                if label == 0
                else {"candidate_size_invalid", "normalized_mismatch"}
            )
            if item["terminal_reason"] not in allowed_terminal_reasons:
                raise ProbeMaterializationArtifactError(
                    "binary label terminal reason differs"
                )
        elif last_kind == "terminal_failure":
            if item["terminal_reason"] != last_reason:
                raise ProbeMaterializationArtifactError(
                    "terminal failure reason differs"
                )
        elif (
            len(rounds) == protocol.MAX_ROUNDS
            and last_kind in _RETRYABLE_PARSE_KINDS
        ):
            if item["terminal_reason"] != "retry_exhausted":
                raise ProbeMaterializationArtifactError(
                    "retry exhaustion terminal reason differs"
                )
        else:
            raise ProbeMaterializationArtifactError(
                "unresolved label state is impossible"
            )
        expected_counters = {
            "ambiguous_actions": parsed_counts["ambiguous"],
            "executed_tool_calls": 0,
            "format_failures": parsed_counts["format_failure"],
            "rejected_tool_call_attempts": parsed_counts["tool_call"],
            "terminal_failures": parsed_counts["terminal_failure"],
        }
        for key, expected in expected_counters.items():
            if _nonnegative_int(item[key], key) != expected:
                raise ProbeMaterializationArtifactError(
                    f"label counter differs: {key}"
                )
        runtime = _exact_mapping(task_time, _TASK_RUNTIME_KEYS, "task runtime item")
        if (
            runtime["task_id"] != row.task_id
            or runtime["input_tokens"] != total_input
            or runtime["generated_tokens"] != total_generated
            or runtime["rounds"] != len(rounds)
        ):
            raise ProbeMaterializationArtifactError(
                "label observation/runtime totals differ"
            )
        labels.append(label)
    return (
        sum(value == 0 for value in labels),
        sum(value == 1 for value in labels),
        sum(value is None for value in labels),
    )


def _validate_feature_observations(
    observations: Sequence[Any],
    shard: Any,
    task_runtime: Sequence[Any],
    *,
    inputs: Mapping[str, Any],
) -> tuple[int, ...]:
    if len(observations) != len(shard.rows):
        raise ProbeMaterializationArtifactError("feature observation count differs")
    counts: list[int] = []
    selected_inputs = _sequence(inputs["selected"], "feature selected inputs")
    for row, raw, task_time, selected_input in zip(
        shard.rows, observations, task_runtime, selected_inputs, strict=True
    ):
        item = _exact_mapping(raw, _FEATURE_OBSERVATION_KEYS, "feature observation")
        _validate_row_join(item, row)
        count = _positive_int(item["input_token_count"], "feature input tokens")
        if count > MAX_INITIAL_INPUT_TOKENS:
            raise ProbeMaterializationArtifactError("feature input token cap exceeded")
        if _exact_int(item["last_token_index"], "last token index") != count - 1:
            raise ProbeMaterializationArtifactError("last token index differs")
        _nonnegative_int(item["last_token_id"], "last token ID")
        _sha256(item["input_ids_sha256"], "feature input IDs SHA-256")
        expected_input = {
            "input_ids_sha256": selected_input["input_ids_sha256"],
            "input_token_count": selected_input["token_count"],
            "last_token_id": selected_input["last_token_id"],
            "last_token_index": selected_input["last_token_index"],
        }
        observed_input = {key: item[key] for key in expected_input}
        _require_canonical_equal(
            observed_input,
            expected_input,
            "feature observation/current tokenization",
        )
        feature_shape = _sequence(item["feature_shape"], "feature row shape")
        if (
            any(type(value) is not int for value in feature_shape)
            or list(feature_shape) != list(EXPECTED_FEATURE_SHAPE)
        ):
            raise ProbeMaterializationArtifactError("feature row shape differs")
        _sha256(item["feature_values_sha256"], "feature values SHA-256")
        if not _exact_bool(item["all_finite"], "all_finite"):
            raise ProbeMaterializationArtifactError("feature row is non-finite")
        if not _exact_bool(item["any_nonzero"], "any_nonzero"):
            raise ProbeMaterializationArtifactError("feature row is all-zero")
        runtime = _exact_mapping(task_time, _TASK_RUNTIME_KEYS, "task runtime item")
        if (
            runtime["task_id"] != row.task_id
            or runtime["input_tokens"] != count
            or runtime["generated_tokens"] != 0
            or runtime["rounds"] != 0
        ):
            raise ProbeMaterializationArtifactError(
                "feature observation/runtime totals differ"
            )
        counts.append(count)
    return tuple(counts)


def _validate_row_join(item: Mapping[str, Any], row: Any) -> None:
    expected = {
        "category": row.category,
        "difficulty": row.difficulty,
        "environment": row.environment,
        "source_semantic_sha256": row.source_semantic_sha256,
        "split": row.split,
        "task_id": row.task_id,
    }
    observed = {key: item[key] for key in expected}
    _require_canonical_equal(observed, expected, f"task {row.task_id} row join")


def _validate_run_tensors(
    run: ProbeHiddenExtractionRun,
    shard: Any,
    counts: tuple[int, ...],
) -> None:
    tensors = {
        "hidden_states": run.hidden_states,
        "input_token_counts": run.input_token_counts,
        "layer_indices": run.layer_indices,
        "task_ids": run.task_ids,
    }
    expected_count = len(shard.rows)
    expected_shape = (
        expected_count,
        EXPECTED_FEATURE_SHAPE[0],
        EXPECTED_FEATURE_SHAPE[1],
    )
    if _dtype_name(tensors["hidden_states"]) != "float32" or _shape(
        tensors["hidden_states"]
    ) != expected_shape:
        raise ProbeMaterializationArtifactError(
            "in-memory hidden_states dtype/shape differs"
        )
    for name in ("input_token_counts", "layer_indices", "task_ids"):
        if _dtype_name(tensors[name]) != "int64":
            raise ProbeMaterializationArtifactError(
                f"in-memory {name} must use int64"
            )
    if _shape(tensors["task_ids"]) != (expected_count,):
        raise ProbeMaterializationArtifactError("in-memory task_ids shape differs")
    if _shape(tensors["input_token_counts"]) != (expected_count,):
        raise ProbeMaterializationArtifactError(
            "in-memory input_token_counts shape differs"
        )
    if _shape(tensors["layer_indices"]) != (EXPECTED_FEATURE_SHAPE[0],):
        raise ProbeMaterializationArtifactError(
            "in-memory layer_indices shape differs"
        )
    if tuple(int(item) for item in tensors["task_ids"].tolist()) != shard.task_ids:
        raise ProbeMaterializationArtifactError("in-memory task ID/order differs")
    if tuple(int(item) for item in tensors["input_token_counts"].tolist()) != counts:
        raise ProbeMaterializationArtifactError(
            "in-memory input token counts differ"
        )
    if tuple(int(item) for item in tensors["layer_indices"].tolist()) != tuple(
        range(EXPECTED_FEATURE_SHAPE[0])
    ):
        raise ProbeMaterializationArtifactError(
            "in-memory layer indices differ"
        )


def _require_feature_observation_hashes(
    observations: Sequence[Mapping[str, Any]],
    artifact: FeatureShardArtifactSummary,
) -> None:
    observed = tuple(item["feature_values_sha256"] for item in observations)
    if observed != artifact.row_sha256:
        raise ProbeMaterializationArtifactError(
            "feature observation hashes differ from tensor row bytes"
        )


def _feature_artifact_semantic_sha256(
    tensors: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
    execution_anchors: Mapping[str, Any],
    inputs: Mapping[str, Any],
    group_kind: Literal["shard", "preflight"],
    group_value: Mapping[str, Any],
) -> str:
    records: list[dict[str, Any]] = []
    for name in sorted(tensors):
        tensor = tensors[name]
        dtype = _dtype_name(tensor)
        payload = _tensor_payload_bytes(tensor, dtype=dtype)
        records.append(
            {
                "dtype": f"{dtype}-little-endian",
                "name": name,
                "payload_sha256": sha256_bytes(payload),
                "payload_size_bytes": len(payload),
                "shape": list(_shape(tensor)),
            }
        )
    payload = {
        "artifact_version": ARTIFACT_VERSION,
        "contract": dict(contract),
        "execution_anchors": dict(execution_anchors),
        "inputs": dict(inputs),
        "tensors": records,
    }
    payload[group_kind] = dict(group_value)
    return sha256_bytes(_canonical(payload))


def _tensor_payload_bytes(tensor: Any, *, dtype: str) -> bytes:
    import numpy as np

    try:
        array = tensor.detach().to(device="cpu").contiguous().numpy()
        if dtype == "float32":
            normalized = np.asarray(array, dtype="<f4", order="C")
        elif dtype == "int64":
            normalized = np.asarray(array, dtype="<i8", order="C")
        else:
            raise ProbeMaterializationArtifactError(
                f"unsupported tensor dtype: {dtype}"
            )
        return normalized.tobytes(order="C")
    except ProbeMaterializationArtifactError:
        raise
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"tensor payload conversion failed: {type(error).__name__}"
        ) from None


def _dtype_name(tensor: Any) -> str:
    try:
        return str(tensor.dtype).removeprefix("torch.")
    except Exception as error:
        raise ProbeMaterializationArtifactError("value is not a tensor") from error


def _shape(tensor: Any) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in tensor.shape)
    except Exception as error:
        raise ProbeMaterializationArtifactError("tensor shape is invalid") from error


def _report_semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(_canonical(payload))


def _write_json_candidate_atomic(
    path: Path, value: Mapping[str, Any], *, verifier: Any
) -> None:
    candidate: Path | None = None
    try:
        payload = _canonical(dict(value)) + b"\n"
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".candidate.json",
            delete=False,
        ) as temporary:
            candidate = Path(temporary.name)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        verifier(candidate)
        os.replace(candidate, path)
        candidate = None
        _fsync_directory(path.parent)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def _fsync_file(path: Path) -> None:
    with path.open("rb") as source:
        os.fsync(source.fileno())


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_json(path: Path, *, label: str) -> Any:
    try:
        return load_strict_json(path)
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"{label} is invalid JSON: {type(error).__name__}: {error}"
        ) from None


def _canonical(value: Any) -> bytes:
    try:
        return canonical_json_bytes(value)
    except Exception as error:
        raise ProbeMaterializationArtifactError(
            f"value is not strict canonical JSON: {error}"
        ) from error


def _exact_mapping(value: Any, keys: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProbeMaterializationArtifactError(
            f"{label} schema differs: observed={type(value).__name__}"
        )
    if any(type(key) is not str for key in value):
        raise ProbeMaterializationArtifactError(f"{label} keys must be strings")
    if set(value) != keys:
        raise ProbeMaterializationArtifactError(
            f"{label} schema differs: observed={sorted(value)}"
        )
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise ProbeMaterializationArtifactError(f"{label} must be an array")
    return value


def _require_canonical_equal(value: Any, expected: Any, label: str) -> None:
    if _canonical(value) != _canonical(expected):
        raise ProbeMaterializationArtifactError(f"{label} differs")


def _require_constant(value: Any, expected: Any, label: str) -> None:
    _require_canonical_equal(value, expected, label)


def _sha256(value: Any, label: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ProbeMaterializationArtifactError(f"{label} must be an exact SHA-256")
    return value


def _exact_int(value: Any, label: str) -> int:
    if type(value) is not int:
        raise ProbeMaterializationArtifactError(f"{label} must be an exact integer")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    result = _exact_int(value, label)
    if result < 0:
        raise ProbeMaterializationArtifactError(f"{label} must be non-negative")
    return result


def _positive_int(value: Any, label: str) -> int:
    result = _exact_int(value, label)
    if result <= 0:
        raise ProbeMaterializationArtifactError(f"{label} must be positive")
    return result


def _nonnegative_float(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ProbeMaterializationArtifactError(
            f"{label} must be a finite non-negative number"
        )
    return float(value)


def _exact_bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ProbeMaterializationArtifactError(f"{label} must be an exact boolean")
    return value


def _nonempty_string(value: Any, label: str) -> str:
    if not _is_nonempty_string(value):
        raise ProbeMaterializationArtifactError(f"{label} must be a non-empty string")
    return value


def _is_nonempty_string(value: Any) -> bool:
    return type(value) is str and bool(value) and len(value) <= 4_096


def _reject_sensitive_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if type(key) is not str:
                raise ProbeMaterializationArtifactError(
                    "persisted metadata key must be a string"
                )
            if key.casefold() in _FORBIDDEN_PERSISTED_KEYS:
                raise ProbeMaterializationArtifactError(
                    f"raw or sensitive persisted field is forbidden: {key}"
                )
            _reject_sensitive_keys(child)
    elif isinstance(value, list):
        for child in value:
            _reject_sensitive_keys(child)
    elif value is None or type(value) in (str, int, float, bool):
        if type(value) is float and not math.isfinite(value):
            raise ProbeMaterializationArtifactError(
                "persisted metadata contains a non-finite number"
            )
    else:
        raise ProbeMaterializationArtifactError(
            f"persisted metadata contains non-JSON type: {type(value).__name__}"
        )
