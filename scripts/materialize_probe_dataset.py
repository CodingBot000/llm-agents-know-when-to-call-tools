#!/usr/bin/env python3
"""Run, resume, verify, and compact the fixed Phase 1-G materialization."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.datasets.preparation import (  # noqa: E402
    DEFAULT_SOURCE,
    download_verified_source,
    sha256_file,
    verify_project_notice,
)
from agent_tool_reliability.datasets.probe_materialization import (  # noqa: E402
    ProbeMaterializationPlan,
    ProbeMaterializationReadiness,
    build_probe_materialization_plan,
    compute_probe_materialization_readiness,
)
from agent_tool_reliability.datasets.probe_split import (  # noqa: E402
    build_prepared_probe_split,
    load_and_verify_smoke_rows,
    verify_probe_split_index_file,
)
from agent_tool_reliability.datasets.when2tool import (  # noqa: E402
    When2ToolTask,
    load_tasks_from_parquet,
)
from agent_tool_reliability.evaluation.probe_materialization_contract import (  # noqa: E402
    EXPECTED_IMPLEMENTATION_PATHS,
    assert_materialization_implementation_unchanged,
    assert_probe_materialization_contract_matches,
    build_probe_materialization_contract,
    capture_materialization_implementation,
)
from agent_tool_reliability.evaluation.probe_materialization_protocol import (  # noqa: E402
    PERSISTENCE_FLAGS,
    validate_materialization_json_safety,
)
from agent_tool_reliability.models.provenance import (  # noqa: E402
    DEFAULT_SOURCE as DEFAULT_MODEL_SOURCE,
    assert_model_manifest_matches,
    build_model_manifest,
    canonical_json_bytes,
    download_verified_model,
    load_strict_json,
    sha256_bytes,
    verify_model_project_notice,
)
from agent_tool_reliability.models.probe_materialization_artifacts import (  # noqa: E402
    ProbeMaterializationArtifactError,
    build_feature_shard_report,
    build_label_shard_report,
    build_preflight_evidence,
    build_preflight_feature_report,
    build_preflight_label_report,
    capture_probe_execution_anchors,
    check_feature_shard_resume,
    check_label_shard_resume,
    check_preflight_resume,
    load_verified_feature_readiness_records,
    load_verified_label_readiness_records,
    resolve_phase1g_output_paths,
    resolve_preflight_artifact_paths,
    verify_feature_shard_report,
    verify_label_shard_report,
    verify_preflight_evidence,
    write_feature_shard_artifact_atomic,
    write_feature_shard_report_atomic,
    write_label_shard_report_atomic,
    write_preflight_evidence_atomic,
    write_preflight_feature_artifact_atomic,
    write_preflight_feature_report_atomic,
    write_preflight_label_report_atomic,
)
from agent_tool_reliability.models.qwen3 import (  # noqa: E402
    load_verified_tokenizer,
)
from agent_tool_reliability.models.qwen3_probe_materialization import (  # noqa: E402
    ProbeHiddenExtractionRun,
    ProbeInputPair,
    ProbeInputSummary,
    ProbeLabelGenerationRun,
    run_qwen_probe_hidden_extraction,
    run_qwen_probe_label_generation,
    tokenize_probe_feature_inputs,
    tokenize_probe_label_inputs,
    tokenize_probe_materialization_inputs,
)
from agent_tool_reliability.utils.runtime import (  # noqa: E402
    RuntimeDiagnostics,
    RuntimeSelection,
    collect_runtime_diagnostics,
)


DEFAULT_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
DEFAULT_MODEL_MANIFEST = PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json"
DEFAULT_MODEL_NOTICE = PROJECT_ROOT / "models/notices/QWEN3_1_7B.md"
DEFAULT_DATASET_MANIFEST = (
    PROJECT_ROOT / "data/manifests/when2tool_calculator_train_12.v1.json"
)
DEFAULT_DATASET_NOTICE = PROJECT_ROOT / "data/notices/WHEN2TOOL_DATASET.md"
DEFAULT_SPLIT_MANIFEST = (
    PROJECT_ROOT / "data/manifests/when2tool_single_hop_probe_split.v1.json"
)
DEFAULT_SPLIT_INDEX = (
    PROJECT_ROOT / "data/processed/when2tool/single_hop_probe_split_index.v1.json"
)
DEFAULT_CONTRACT = (
    PROJECT_ROOT
    / "configs/materialization/qwen3_1_7b_single_hop900.v1.json"
)
DEFAULT_LOCAL_ROOT = PROJECT_ROOT / "experiments/local/phase1g/qwen3_1_7b"
DEFAULT_PREFLIGHT_LABEL_REPORT = (
    DEFAULT_LOCAL_ROOT / "preflight/labels.v1.json"
)
DEFAULT_PREFLIGHT_FEATURE_TENSORS = (
    DEFAULT_LOCAL_ROOT / "preflight/features.v1.safetensors"
)
DEFAULT_PREFLIGHT_FEATURE_REPORT = (
    DEFAULT_LOCAL_ROOT / "preflight/features.v1.json"
)
DEFAULT_COMPACT_LABELS = DEFAULT_LOCAL_ROOT / "consolidated/labels.v1.json"
DEFAULT_COMPACT_FEATURES = (
    DEFAULT_LOCAL_ROOT / "consolidated/features.v1.safetensors"
)
DEFAULT_COMPACT_FEATURE_REPORT = (
    DEFAULT_LOCAL_ROOT / "consolidated/features.v1.json"
)
DEFAULT_READINESS_REPORT = (
    DEFAULT_LOCAL_ROOT / "consolidated/readiness.v1.json"
)
DEFAULT_PREFLIGHT_EVIDENCE = (
    PROJECT_ROOT / "experiments/manifests/phase1g_qwen3_1_7b_preflight.v1.json"
)
DEFAULT_LABEL_EVIDENCE = (
    PROJECT_ROOT / "experiments/manifests/phase1g_qwen3_1_7b_labels.v1.json"
)
DEFAULT_FEATURE_EVIDENCE = (
    PROJECT_ROOT / "experiments/manifests/phase1g_qwen3_1_7b_features.v1.json"
)
DEFAULT_READINESS_EVIDENCE = (
    PROJECT_ROOT / "experiments/manifests/phase1g_qwen3_1_7b_readiness.v1.json"
)
TRACKED_EVIDENCE_ROOT = PROJECT_ROOT / "experiments/manifests"

READINESS_REPORT_VERSION = 1
READINESS_REPORT_SCOPE = "phase1g-qwen3-single-hop900-readiness-v1"
COMPACT_LABEL_SCOPE = "phase1g-qwen3-single-hop900-compact-labels-v1"
COMPACT_FEATURE_SCOPE = "phase1g-qwen3-single-hop900-compact-features-v1"
COMPACT_ROW_COUNT = 900
COMPACT_ROWS_PER_SHARD = 20
COMPACT_LAYER_COUNT = 29
COMPACT_HIDDEN_SIZE = 2_048
EVIDENCE_VERSION = 1
LABEL_EVIDENCE_SCOPE = "phase1g-qwen3-single-hop900-label-evidence-v1"
FEATURE_EVIDENCE_SCOPE = "phase1g-qwen3-single-hop900-feature-evidence-v1"
READINESS_EVIDENCE_SCOPE = "phase1g-qwen3-single-hop900-readiness-evidence-v1"

CONTRACT_IMPLEMENTATION_PATHS = {
    relative_path: PROJECT_ROOT / relative_path
    for relative_path in EXPECTED_IMPLEMENTATION_PATHS
}
EXECUTION_IMPLEMENTATION_RELATIVE_PATHS = tuple(
    sorted(
        (
            *EXPECTED_IMPLEMENTATION_PATHS,
            "scripts/materialize_probe_dataset.py",
            "src/agent_tool_reliability/models/probe_materialization_artifacts.py",
        )
    )
)
EXECUTION_IMPLEMENTATION_PATHS = {
    relative_path: PROJECT_ROOT / relative_path
    for relative_path in EXECUTION_IMPLEMENTATION_RELATIVE_PATHS
}


class ProbeMaterializationCliError(RuntimeError):
    """The fixed execution, local output, or evidence contract failed."""


@dataclass(frozen=True, slots=True)
class MaterializationContext:
    verified_model: Any
    tokenizer: Any
    tasks: tuple[When2ToolTask, ...]
    tasks_by_id: Mapping[int, When2ToolTask]
    plan: ProbeMaterializationPlan
    inputs: ProbeInputPair
    contract: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RunnerServices:
    """Injectable runtime boundary; production always uses the defaults below."""

    collect_diagnostics: Callable[[], RuntimeDiagnostics]
    run_labels: Callable[..., ProbeLabelGenerationRun]
    run_features: Callable[..., ProbeHiddenExtractionRun]


DEFAULT_SERVICES = RunnerServices(
    collect_diagnostics=collect_runtime_diagnostics,
    run_labels=run_qwen_probe_label_generation,
    run_features=run_qwen_probe_hidden_extraction,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "preflight",
            "materialize-labels",
            "materialize-features",
            "verify",
            "readiness",
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only pinned, verified local Hub snapshots.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--model-notice", type=Path, default=DEFAULT_MODEL_NOTICE)
    parser.add_argument(
        "--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST
    )
    parser.add_argument("--dataset-notice", type=Path, default=DEFAULT_DATASET_NOTICE)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--split-index", type=Path, default=DEFAULT_SPLIT_INDEX)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    return parser


def capture_execution_anchors() -> dict[str, Any]:
    """Capture every file that can change materialization semantics."""

    value = capture_probe_execution_anchors(
        project_root=PROJECT_ROOT,
        materialization_contract_path=DEFAULT_CONTRACT,
    )
    validate_materialization_json_safety(value)
    return value


def assert_execution_anchors_unchanged(expected: Mapping[str, Any]) -> None:
    actual = capture_execution_anchors()
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError(
            "materialization contract or implementation changed during execution"
        )


def ensure_local_output_file(path: Path, *, local_root: Path) -> Path:
    """Resolve a local artifact without permitting collisions or symlink escape."""

    project = PROJECT_ROOT.resolve()
    root_lexical = Path(os.path.abspath(local_root.expanduser()))
    candidate_lexical = path.expanduser()
    if not candidate_lexical.is_absolute():
        candidate_lexical = PROJECT_ROOT / candidate_lexical
    candidate_lexical = Path(os.path.abspath(candidate_lexical))
    try:
        root_relative = root_lexical.relative_to(project)
        relative = candidate_lexical.relative_to(root_lexical)
    except ValueError:
        raise ProbeMaterializationCliError(
            f"local output must remain below {root_lexical}: {path}"
        ) from None
    if not relative.parts:
        raise ProbeMaterializationCliError("local output must be a file")

    # Inspect the lexical path before resolve(): checking only the resolved
    # child misses an ancestor such as experiments/local/phase1g -> /outside.
    current = project
    for part in (*root_relative.parts, *relative.parts):
        current = current / part
        if current.is_symlink():
            raise ProbeMaterializationCliError(
                f"local output path cannot contain a symlink: {current}"
            )
    root = root_lexical.resolve(strict=False)
    resolved = candidate_lexical.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ProbeMaterializationCliError(
            f"resolved local output escapes {root}: {path}"
        ) from None
    return resolved


def validate_fixed_cli_paths(args: argparse.Namespace) -> None:
    """Prevent a runner flag from redirecting fixed evidence or input contracts."""

    fixed = {
        "model manifest": (args.model_manifest, DEFAULT_MODEL_MANIFEST),
        "model notice": (args.model_notice, DEFAULT_MODEL_NOTICE),
        "dataset manifest": (args.dataset_manifest, DEFAULT_DATASET_MANIFEST),
        "dataset notice": (args.dataset_notice, DEFAULT_DATASET_NOTICE),
        "split manifest": (args.split_manifest, DEFAULT_SPLIT_MANIFEST),
        "split index": (args.split_index, DEFAULT_SPLIT_INDEX),
        "materialization contract": (args.contract, DEFAULT_CONTRACT),
    }
    for label, (observed, expected) in fixed.items():
        if observed.expanduser().resolve() != expected.resolve():
            raise ProbeMaterializationCliError(
                f"{label} must use the fixed path {expected.resolve()}"
            )


def build_context(args: argparse.Namespace) -> MaterializationContext:
    implementation = capture_materialization_implementation(
        CONTRACT_IMPLEMENTATION_PATHS
    )
    verified_model = download_verified_model(args.cache_dir, offline=True)
    verify_model_project_notice(args.model_notice)
    assert_model_manifest_matches(
        args.model_manifest,
        build_model_manifest(verified_model),
    )

    verified_source = download_verified_source(
        args.cache_dir,
        source=DEFAULT_SOURCE,
        offline=True,
    )
    verify_project_notice(args.dataset_notice)
    tasks = load_tasks_from_parquet(
        verified_source.train_path,
        expected_rows=DEFAULT_SOURCE.expected_rows,
    )
    smoke_hashes, predecessor_sha256 = load_and_verify_smoke_rows(
        args.dataset_manifest,
        tasks,
    )
    prepared_split = build_prepared_probe_split(
        tasks,
        smoke_hashes=smoke_hashes,
        predecessor_manifest_sha256=predecessor_sha256,
    )
    verify_probe_split_index_file(
        prepared_split,
        manifest_path=args.split_manifest,
        index_path=args.split_index,
    )
    plan = build_probe_materialization_plan(tasks, prepared_split.index_value)
    tokenizer = load_verified_tokenizer(verified_model)
    inputs = tokenize_probe_materialization_inputs(tokenizer, tasks)
    contract = build_probe_materialization_contract(
        plan=plan,
        inputs=inputs,
        model_manifest_path=args.model_manifest,
        dataset_manifest_path=args.dataset_manifest,
        split_manifest_path=args.split_manifest,
        split_index_path=args.split_index,
        uv_lock_path=PROJECT_ROOT / "uv.lock",
        implementation=implementation,
    )
    assert_probe_materialization_contract_matches(args.contract, contract)
    assert_materialization_implementation_unchanged(
        CONTRACT_IMPLEMENTATION_PATHS,
        implementation,
    )
    ordered = tuple(sorted(tasks, key=lambda item: item.id))
    return MaterializationContext(
        verified_model=verified_model,
        tokenizer=tokenizer,
        tasks=ordered,
        tasks_by_id={task.id: task for task in ordered},
        plan=plan,
        inputs=inputs,
        contract=contract,
    )


def require_mps_fp16(
    diagnostics: RuntimeDiagnostics,
    *,
    allow_cpu_for_injected_tests: bool = False,
) -> RuntimeSelection:
    selection = diagnostics.selection
    if allow_cpu_for_injected_tests and selection == RuntimeSelection(
        device="cpu", dtype="float32", reason="mps_not_available"
    ):
        return selection
    if selection != RuntimeSelection(
        device="mps", dtype="float16", reason="mps_available"
    ):
        raise ProbeMaterializationCliError(
            "recorded materialization requires exact MPS/FP16 runtime selection"
        )
    fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if fallback not in (None, "", "0"):
        raise ProbeMaterializationCliError(
            "PYTORCH_ENABLE_MPS_FALLBACK must be unset or zero"
        )
    return selection


def select_tasks(
    context: MaterializationContext,
    task_ids: Sequence[int],
) -> tuple[When2ToolTask, ...]:
    if tuple(task_ids) != tuple(dict.fromkeys(task_ids)):
        raise ProbeMaterializationCliError("selected task IDs must be unique")
    try:
        return tuple(context.tasks_by_id[task_id] for task_id in task_ids)
    except KeyError as error:
        raise ProbeMaterializationCliError(
            f"selected task is absent from the fixed 900 rows: {error.args[0]}"
        ) from None


def assert_input_subset_matches(
    subset: ProbeInputSummary,
    full: ProbeInputSummary,
) -> None:
    expected_by_id = {item.task_id: item for item in full.selected}
    try:
        expected = [expected_by_id[item.task_id].to_dict() for item in subset.selected]
    except KeyError as error:
        raise ProbeMaterializationCliError(
            f"tokenized task is outside the fixed contract: {error.args[0]}"
        ) from None
    observed = [item.to_dict() for item in subset.selected]
    if canonical_json_bytes(observed) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError(
            f"{subset.kind} tokenization differs from the fixed 900-row contract"
        )


def _input_subset_sha256(summary: ProbeInputSummary) -> str:
    return sha256_bytes(
        canonical_json_bytes([item.to_dict() for item in summary.selected])
    )


def _source_hashes(
    context: MaterializationContext,
    task_ids: Sequence[int],
) -> dict[int, str]:
    row_by_id = {row.task_id: row for row in context.plan.rows}
    return {task_id: row_by_id[task_id].source_semantic_sha256 for task_id in task_ids}


def resolve_shard_paths(shard: Any) -> Any:
    """Derive one collision-checked, deterministic three-file shard layout."""

    stem = f"{shard.shard_id}.v1"
    return resolve_phase1g_output_paths(
        label_report=DEFAULT_LOCAL_ROOT / "labels" / f"{stem}.json",
        feature_tensors=DEFAULT_LOCAL_ROOT / "features" / f"{stem}.safetensors",
        feature_report=DEFAULT_LOCAL_ROOT / "features" / f"{stem}.json",
        project_root=PROJECT_ROOT,
    )


def shard_input_summary(
    context: MaterializationContext,
    shard: Any,
    *,
    kind: str,
) -> ProbeInputSummary:
    tasks = select_tasks(context, shard.task_ids)
    if kind == "label":
        summary = tokenize_probe_label_inputs(context.tokenizer, tasks)
        full = context.inputs.label
    elif kind == "feature":
        summary = tokenize_probe_feature_inputs(context.tokenizer, tasks)
        full = context.inputs.feature
    else:
        raise ProbeMaterializationCliError(f"unsupported shard input kind: {kind}")
    assert_input_subset_matches(summary, full)
    return summary


def _project_relative(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        relative = resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        raise ProbeMaterializationCliError(
            f"evidence artifact is outside the project: {path}"
        ) from None
    if not relative.parts:
        raise ProbeMaterializationCliError("evidence artifact path is empty")
    return relative.as_posix()


def _file_reference(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ProbeMaterializationCliError(f"evidence file is missing: {resolved}")
    size = resolved.stat().st_size
    if size <= 0:
        raise ProbeMaterializationCliError(f"evidence file is empty: {resolved}")
    return {
        "file_sha256": sha256_file(resolved),
        "relative_path": _project_relative(resolved),
        "size_bytes": size,
    }


def collect_label_inventory(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    records: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    for shard in context.plan.shards:
        paths = resolve_shard_paths(shard)
        inputs = shard_input_summary(context, shard, kind="label")
        summary = verify_label_shard_report(
            paths.label_report,
            plan=context.plan,
            shard=shard,
            label_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        current_records = load_verified_label_readiness_records(
            paths.label_report,
            plan=context.plan,
            shard=shard,
            label_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        records.extend(current_records)
        shards.append(
            {
                "label_one_count": summary.label_one_count,
                "label_zero_count": summary.label_zero_count,
                "report": _file_reference(paths.label_report),
                "row_count": len(summary.task_ids),
                "rows_sha256": shard.rows_sha256,
                "semantic_sha256": summary.semantic_sha256,
                "shard_id": shard.shard_id,
                "task_ids_sha256": sha256_bytes(
                    canonical_json_bytes(summary.task_ids)
                ),
                "unresolved_null_count": summary.unresolved_null_count,
            }
        )
    ordered = tuple(records)
    if tuple(item["task_id"] for item in ordered) != context.plan.task_ids:
        raise ProbeMaterializationCliError(
            "verified label records do not match canonical 900-row order"
        )
    return ordered, tuple(shards)


def collect_feature_inventory(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    records: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    for shard in context.plan.shards:
        paths = resolve_shard_paths(shard)
        inputs = shard_input_summary(context, shard, kind="feature")
        summary = verify_feature_shard_report(
            paths.feature_report,
            feature_artifact_path=paths.feature_tensors,
            plan=context.plan,
            shard=shard,
            feature_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        current_records = load_verified_feature_readiness_records(
            paths.feature_report,
            feature_artifact_path=paths.feature_tensors,
            plan=context.plan,
            shard=shard,
            feature_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        records.extend(current_records)
        artifact = summary.artifact
        shards.append(
            {
                "artifact": {
                    **_file_reference(paths.feature_tensors),
                    "hidden_payload_sha256": artifact.hidden_payload_sha256,
                    "hidden_payload_size_bytes": artifact.hidden_payload_size_bytes,
                    "semantic_sha256": artifact.semantic_sha256,
                },
                "report": {
                    **_file_reference(paths.feature_report),
                    "semantic_sha256": summary.semantic_sha256,
                },
                "row_count": len(artifact.task_ids),
                "rows_sha256": shard.rows_sha256,
                "shard_id": shard.shard_id,
                "task_ids_sha256": sha256_bytes(
                    canonical_json_bytes(artifact.task_ids)
                ),
            }
        )
    ordered = tuple(records)
    if tuple(item["task_id"] for item in ordered) != context.plan.task_ids:
        raise ProbeMaterializationCliError(
            "verified feature records do not match canonical 900-row order"
        )
    return ordered, tuple(shards)


def ensure_tracked_evidence_file(path: Path) -> Path:
    allowed = {
        item.resolve()
        for item in (
            DEFAULT_PREFLIGHT_EVIDENCE,
            DEFAULT_LABEL_EVIDENCE,
            DEFAULT_FEATURE_EVIDENCE,
            DEFAULT_READINESS_EVIDENCE,
        )
    }
    lexical = Path(os.path.abspath(path.expanduser()))
    if lexical.resolve(strict=False) not in allowed:
        raise ProbeMaterializationCliError(
            f"tracked evidence path is not a fixed Phase 1-G manifest: {path}"
        )
    project = PROJECT_ROOT.resolve()
    try:
        relative = lexical.relative_to(project)
    except ValueError:
        raise ProbeMaterializationCliError(
            f"tracked evidence escapes the project: {path}"
        ) from None
    current = project
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ProbeMaterializationCliError(
                f"tracked evidence path contains a symlink: {current}"
            )
    resolved = lexical.resolve(strict=False)
    try:
        resolved.relative_to(TRACKED_EVIDENCE_ROOT.resolve())
    except ValueError:
        raise ProbeMaterializationCliError(
            f"tracked evidence escapes {TRACKED_EVIDENCE_ROOT}: {path}"
        ) from None
    return resolved


def write_exact_json_atomic(
    path: Path,
    value: Mapping[str, Any],
    *,
    verifier: Callable[[Path], Any],
    tracked: bool,
    tracked_kind: str | None = None,
) -> None:
    if tracked:
        tracked_paths = {
            "feature": DEFAULT_FEATURE_EVIDENCE,
            "label": DEFAULT_LABEL_EVIDENCE,
            "readiness": DEFAULT_READINESS_EVIDENCE,
        }
        expected = tracked_paths.get(tracked_kind or "")
        if expected is None or path.expanduser().resolve() != expected.resolve():
            raise ProbeMaterializationCliError(
                "tracked writer kind/path pair is not an exact Phase 1-G destination"
            )
    elif tracked_kind is not None:
        raise ProbeMaterializationCliError(
            "tracked_kind is forbidden for a local-only JSON writer"
        )
    destination = (
        ensure_tracked_evidence_file(path)
        if tracked
        else ensure_local_output_file(path, local_root=DEFAULT_LOCAL_ROOT)
    )
    if tracked:
        _reject_orphan_candidates((destination,))
    if tracked and destination.exists():
        try:
            verifier(destination)
        except Exception as error:
            raise ProbeMaterializationCliError(
                "refusing to replace an existing unrelated or stale tracked "
                f"evidence file: {destination}: {error}"
            ) from error
        # A current exact tracked manifest is immutable evidence.  Reuse it;
        # do not rewrite even identical bytes and change filesystem metadata.
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".candidate",
            delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            candidate = Path(temporary.name)
        verifier(candidate)
        os.replace(candidate, destination)
        candidate = None
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def build_completion_evidence(
    *,
    kind: str,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if kind not in {"label", "feature"}:
        raise ProbeMaterializationCliError(f"unsupported evidence kind: {kind}")
    if len(records) != 900 or len(shards) != 45:
        raise ProbeMaterializationCliError(
            f"{kind} completion evidence requires exact 900 rows and 45 shards"
        )
    if tuple(item["task_id"] for item in records) != context.plan.task_ids:
        raise ProbeMaterializationCliError(
            f"{kind} evidence record order differs from the fixed plan"
        )
    preflight_reference = _file_reference(DEFAULT_PREFLIGHT_EVIDENCE)
    summary: dict[str, Any]
    scope: str
    if kind == "label":
        labels = [item["derived_tool_necessary"] for item in records]
        summary = {
            "label_one_count": sum(item == 1 for item in labels),
            "label_zero_count": sum(item == 0 for item in labels),
            "unresolved_null_count": sum(item is None for item in labels),
        }
        scope = LABEL_EVIDENCE_SCOPE
    else:
        if any(
            item["all_finite"] is not True or item["any_nonzero"] is not True
            for item in records
        ):
            raise ProbeMaterializationCliError(
                "feature completion evidence contains an invalid row"
            )
        summary = {
            "all_finite": True,
            "all_rows_nonzero": True,
            "hidden_payload_size_bytes": sum(
                item["artifact"]["hidden_payload_size_bytes"] for item in shards
            ),
        }
        scope = FEATURE_EVIDENCE_SCOPE
    value = {
        "evidence_version": EVIDENCE_VERSION,
        "scope": scope,
        "status": "complete",
        "anchors": dict(anchors),
        "source": {
            "assignment_sha256": context.plan.assignment_sha256,
            "plan_sha256": context.plan.plan_sha256,
            "source_rows_sha256": context.plan.source_rows_sha256,
        },
        "preflight_evidence": preflight_reference,
        "artifact_kind": kind,
        "record_inventory": {
            "record_count": len(records),
            "records_sha256": sha256_bytes(canonical_json_bytes(records)),
            "task_ids_sha256": sha256_bytes(
                canonical_json_bytes([item["task_id"] for item in records])
            ),
        },
        "shards": [dict(item) for item in shards],
        "summary": summary,
        "runtime_metadata_bound_in_each_shard_report": True,
        "persistence": dict(PERSISTENCE_FLAGS),
        "official_test_rows_accessed": False,
        "probe_training_performed": False,
    }
    validate_materialization_json_safety(value)
    return value


def verify_completion_evidence(
    path: Path,
    *,
    kind: str,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
) -> Mapping[str, Any]:
    expected_path = (
        DEFAULT_LABEL_EVIDENCE if kind == "label" else DEFAULT_FEATURE_EVIDENCE
    )
    destination = path.expanduser().resolve()
    is_candidate = (
        destination.parent == expected_path.parent.resolve()
        and destination.name.startswith(f".{expected_path.name}.")
        and destination.name.endswith(".candidate")
    )
    if destination != expected_path.resolve() and not is_candidate:
        raise ProbeMaterializationCliError(
            f"{kind} evidence path is not the fixed destination"
        )
    if kind == "label":
        records, shards = collect_label_inventory(context, anchors=anchors)
    elif kind == "feature":
        records, shards = collect_feature_inventory(context, anchors=anchors)
    else:
        raise ProbeMaterializationCliError(f"unsupported evidence kind: {kind}")
    expected = build_completion_evidence(
        kind=kind,
        context=context,
        anchors=anchors,
        records=records,
        shards=shards,
    )
    actual = load_strict_json(destination)
    if not isinstance(actual, Mapping):
        raise ProbeMaterializationCliError(f"{kind} evidence must be an object")
    validate_materialization_json_safety(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError(f"{kind} tracked evidence differs")
    return actual


def write_completion_evidence(
    *,
    kind: str,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    path = DEFAULT_LABEL_EVIDENCE if kind == "label" else DEFAULT_FEATURE_EVIDENCE
    _reject_orphan_candidates((path,))
    if path.exists():
        # Never replace an existing tracked manifest merely because a new
        # candidate can be built.  Exact current evidence may be reused;
        # unrelated, corrupt, or stale bytes fail and remain untouched.
        return verify_completion_evidence(
            path,
            kind=kind,
            context=context,
            anchors=anchors,
        )
    value = build_completion_evidence(
        kind=kind,
        context=context,
        anchors=anchors,
        records=records,
        shards=shards,
    )
    write_exact_json_atomic(
        path,
        value,
        verifier=lambda candidate: verify_completion_evidence(
            candidate,
            kind=kind,
            context=context,
            anchors=anchors,
        ),
        tracked=True,
        tracked_kind=kind,
    )
    return verify_completion_evidence(
        path,
        kind=kind,
        context=context,
        anchors=anchors,
    )


def _source_value(context: MaterializationContext) -> dict[str, str]:
    return {
        "assignment_sha256": context.plan.assignment_sha256,
        "plan_sha256": context.plan.plan_sha256,
        "source_rows_sha256": context.plan.source_rows_sha256,
    }


def _semantic_value(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _require_fixed_or_candidate(path: Path, expected: Path, *, suffix: str) -> Path:
    resolved = path.expanduser().resolve()
    expected_resolved = expected.resolve()
    candidate = (
        resolved.parent == expected_resolved.parent
        and resolved.name.startswith(f".{expected.name}.")
        and resolved.name.endswith(suffix)
    )
    if resolved != expected_resolved and not candidate:
        raise ProbeMaterializationCliError(
            f"path is neither the fixed output nor its atomic candidate: {path}"
        )
    return resolved


def build_compact_label_value(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(records) != COMPACT_ROW_COUNT or tuple(
        item["task_id"] for item in records
    ) != context.plan.task_ids:
        raise ProbeMaterializationCliError(
            "compact label metadata requires canonical 900-row order"
        )
    labels = [item["derived_tool_necessary"] for item in records]
    value = {
        "artifact_version": 1,
        "scope": COMPACT_LABEL_SCOPE,
        "status": "complete",
        "anchors": dict(anchors),
        "source": _source_value(context),
        "upstream_label_evidence": _file_reference(DEFAULT_LABEL_EVIDENCE),
        "shard_count": len(shards),
        "shard_inventory_sha256": sha256_bytes(canonical_json_bytes(shards)),
        "records": [dict(item) for item in records],
        "records_sha256": sha256_bytes(canonical_json_bytes(records)),
        "summary": {
            "label_one_count": sum(item == 1 for item in labels),
            "label_zero_count": sum(item == 0 for item in labels),
            "row_count": len(records),
            "unresolved_null_count": sum(item is None for item in labels),
        },
        "persistence": dict(PERSISTENCE_FLAGS),
        "official_test_rows_accessed": False,
        "probe_training_performed": False,
    }
    value["semantic_sha256"] = _semantic_value(value)
    validate_materialization_json_safety(value)
    return value


def verify_compact_labels(
    path: Path,
    *,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    resolved = _require_fixed_or_candidate(
        path, DEFAULT_COMPACT_LABELS, suffix=".candidate"
    )
    records, shards = collect_label_inventory(context, anchors=anchors)
    expected = build_compact_label_value(
        context,
        anchors=anchors,
        records=records,
        shards=shards,
    )
    actual = load_strict_json(resolved)
    if not isinstance(actual, Mapping):
        raise ProbeMaterializationCliError("compact labels must be a JSON object")
    validate_materialization_json_safety(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError("compact label metadata differs")
    return records


def write_compact_labels(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    value = build_compact_label_value(
        context,
        anchors=anchors,
        records=records,
        shards=shards,
    )
    write_exact_json_atomic(
        DEFAULT_COMPACT_LABELS,
        value,
        verifier=lambda candidate: verify_compact_labels(
            candidate, context=context, anchors=anchors
        ),
        tracked=False,
    )
    return verify_compact_labels(
        DEFAULT_COMPACT_LABELS,
        context=context,
        anchors=anchors,
    )


def _feature_payload_summary(
    hidden: Any,
    *,
    expected_row_hashes: Sequence[str],
) -> dict[str, Any]:
    import torch

    expected_shape = (
        COMPACT_ROW_COUNT,
        COMPACT_LAYER_COUNT,
        COMPACT_HIDDEN_SIZE,
    )
    if hidden.dtype != torch.float32 or tuple(hidden.shape) != expected_shape:
        raise ProbeMaterializationCliError(
            "compact hidden states must have float32 shape [900,29,2048]"
        )
    if not bool(torch.isfinite(hidden).all().item()):
        raise ProbeMaterializationCliError("compact hidden states are non-finite")
    payload = sha256()
    row_hashes: list[str] = []
    for index in range(COMPACT_ROW_COUNT):
        row = hidden[index].detach().to("cpu").contiguous()
        if not bool(torch.count_nonzero(row).item()):
            raise ProbeMaterializationCliError(
                f"compact hidden state row is all-zero: {index}"
            )
        raw = row.numpy().tobytes(order="C")
        payload.update(raw)
        row_hashes.append(sha256_bytes(raw))
    if tuple(row_hashes) != tuple(expected_row_hashes):
        raise ProbeMaterializationCliError(
            "compact feature rows differ from verified shard observations"
        )
    return {
        "hidden_payload_sha256": payload.hexdigest(),
        "hidden_payload_size_bytes": (
            COMPACT_ROW_COUNT
            * COMPACT_LAYER_COUNT
            * COMPACT_HIDDEN_SIZE
            * 4
        ),
        "row_sha256_aggregate": sha256_bytes(canonical_json_bytes(row_hashes)),
    }


def verify_compact_feature_artifact(
    path: Path,
    *,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    resolved = _require_fixed_or_candidate(
        path, DEFAULT_COMPACT_FEATURES, suffix=".candidate.safetensors"
    )
    if records is None:
        records, _ = collect_feature_inventory(context, anchors=anchors)
    if len(records) != COMPACT_ROW_COUNT:
        raise ProbeMaterializationCliError(
            f"compact feature records must total {COMPACT_ROW_COUNT}"
        )
    from safetensors import safe_open
    import torch

    try:
        with safe_open(str(resolved), framework="pt", device="cpu") as source:
            if frozenset(source.keys()) != frozenset(
                {"hidden_states", "input_token_counts", "layer_indices", "task_ids"}
            ):
                raise ProbeMaterializationCliError(
                    "compact feature tensor keys differ"
                )
            if source.metadata() is not None:
                raise ProbeMaterializationCliError(
                    "compact feature Safetensors metadata must be empty"
                )
            tensors = {name: source.get_tensor(name) for name in source.keys()}
    except ProbeMaterializationCliError:
        raise
    except Exception as error:
        raise ProbeMaterializationCliError(
            f"compact feature Safetensors is invalid: {type(error).__name__}"
        ) from None
    task_ids = tensors["task_ids"]
    counts = tensors["input_token_counts"]
    layers = tensors["layer_indices"]
    expected_counts = tuple(item.token_count for item in context.inputs.feature.selected)
    if (
        task_ids.dtype != torch.int64
        or tuple(task_ids.shape) != (COMPACT_ROW_COUNT,)
        or tuple(int(item) for item in task_ids.tolist()) != context.plan.task_ids
        or counts.dtype != torch.int64
        or tuple(counts.shape) != (COMPACT_ROW_COUNT,)
        or tuple(int(item) for item in counts.tolist()) != expected_counts
        or layers.dtype != torch.int64
        or tuple(layers.shape) != (COMPACT_LAYER_COUNT,)
        or tuple(int(item) for item in layers.tolist())
        != tuple(range(COMPACT_LAYER_COUNT))
    ):
        raise ProbeMaterializationCliError(
            "compact feature ID/count/layer tensors differ"
        )
    payload = _feature_payload_summary(
        tensors["hidden_states"],
        expected_row_hashes=[item["feature_values_sha256"] for item in records],
    )
    size = resolved.stat().st_size
    if size <= payload["hidden_payload_size_bytes"]:
        raise ProbeMaterializationCliError("compact feature file is too small")
    semantic_payload = {
        "anchors": dict(anchors),
        "source": _source_value(context),
        "upstream_feature_evidence": _file_reference(DEFAULT_FEATURE_EVIDENCE),
        "file_sha256": sha256_file(resolved),
        **payload,
        "task_ids_sha256": sha256_bytes(canonical_json_bytes(context.plan.task_ids)),
        "input_token_counts_sha256": sha256_bytes(
            canonical_json_bytes(expected_counts)
        ),
        "layer_indices_sha256": sha256_bytes(
            canonical_json_bytes(tuple(range(COMPACT_LAYER_COUNT)))
        ),
    }
    return {
        "file_sha256": sha256_file(resolved),
        "size_bytes": size,
        "semantic_sha256": sha256_bytes(canonical_json_bytes(semantic_payload)),
        **payload,
    }


def write_compact_feature_artifact(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    destination = ensure_local_output_file(
        DEFAULT_COMPACT_FEATURES, local_root=DEFAULT_LOCAL_ROOT
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    hidden = torch.empty(
        (COMPACT_ROW_COUNT, COMPACT_LAYER_COUNT, COMPACT_HIDDEN_SIZE),
        dtype=torch.float32,
    )
    offset = 0
    for shard in context.plan.shards:
        paths = resolve_shard_paths(shard)
        with safe_open(str(paths.feature_tensors), framework="pt", device="cpu") as source:
            current = source.get_tensor("hidden_states")
        hidden[offset : offset + COMPACT_ROWS_PER_SHARD].copy_(current)
        offset += COMPACT_ROWS_PER_SHARD
    if offset != COMPACT_ROW_COUNT:
        raise ProbeMaterializationCliError("compact feature copy row count differs")
    tensors = {
        "hidden_states": hidden.contiguous(),
        "input_token_counts": torch.tensor(
            [item.token_count for item in context.inputs.feature.selected],
            dtype=torch.int64,
        ),
        "layer_indices": torch.arange(COMPACT_LAYER_COUNT, dtype=torch.int64),
        "task_ids": torch.tensor(context.plan.task_ids, dtype=torch.int64),
    }
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".candidate.safetensors",
            delete=False,
        ) as temporary:
            candidate = Path(temporary.name)
        save_file(tensors, str(candidate))
        with candidate.open("rb") as source:
            os.fsync(source.fileno())
        verify_compact_feature_artifact(
            candidate,
            context=context,
            anchors=anchors,
            records=records,
        )
        os.replace(candidate, destination)
        candidate = None
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
    return verify_compact_feature_artifact(
        destination,
        context=context,
        anchors=anchors,
        records=records,
    )


def build_compact_feature_report_value(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    if len(records) != COMPACT_ROW_COUNT or tuple(
        item["task_id"] for item in records
    ) != context.plan.task_ids:
        raise ProbeMaterializationCliError(
            "compact feature report requires canonical 900-row order"
        )
    value = {
        "artifact_version": 1,
        "scope": COMPACT_FEATURE_SCOPE,
        "status": "complete",
        "anchors": dict(anchors),
        "source": _source_value(context),
        "upstream_feature_evidence": _file_reference(DEFAULT_FEATURE_EVIDENCE),
        "shard_count": len(shards),
        "shard_inventory_sha256": sha256_bytes(canonical_json_bytes(shards)),
        "records": [dict(item) for item in records],
        "records_sha256": sha256_bytes(canonical_json_bytes(records)),
        "artifact": {
            **dict(artifact),
            "relative_path": _project_relative(DEFAULT_COMPACT_FEATURES),
            "hidden_shape": [
                COMPACT_ROW_COUNT,
                COMPACT_LAYER_COUNT,
                COMPACT_HIDDEN_SIZE,
            ],
            "stored_dtype": "float32",
            "metadata_empty": True,
        },
        "summary": {
            "all_finite": True,
            "all_rows_nonzero": True,
            "row_count": len(records),
        },
        "persistence": dict(PERSISTENCE_FLAGS),
        "official_test_rows_accessed": False,
        "probe_training_performed": False,
    }
    value["semantic_sha256"] = _semantic_value(value)
    validate_materialization_json_safety(value)
    return value


def verify_compact_feature_report(
    path: Path,
    *,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    resolved = _require_fixed_or_candidate(
        path, DEFAULT_COMPACT_FEATURE_REPORT, suffix=".candidate"
    )
    records, shards = collect_feature_inventory(context, anchors=anchors)
    artifact = verify_compact_feature_artifact(
        DEFAULT_COMPACT_FEATURES,
        context=context,
        anchors=anchors,
        records=records,
    )
    expected = build_compact_feature_report_value(
        context,
        anchors=anchors,
        records=records,
        shards=shards,
        artifact=artifact,
    )
    actual = load_strict_json(resolved)
    if not isinstance(actual, Mapping):
        raise ProbeMaterializationCliError(
            "compact feature report must be a JSON object"
        )
    validate_materialization_json_safety(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError("compact feature report differs")
    return records


def write_compact_feature_report(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    shards: Sequence[Mapping[str, Any]],
    artifact: Mapping[str, Any],
) -> tuple[dict[str, Any], ...]:
    value = build_compact_feature_report_value(
        context,
        anchors=anchors,
        records=records,
        shards=shards,
        artifact=artifact,
    )
    write_exact_json_atomic(
        DEFAULT_COMPACT_FEATURE_REPORT,
        value,
        verifier=lambda candidate: verify_compact_feature_report(
            candidate, context=context, anchors=anchors
        ),
        tracked=False,
    )
    return verify_compact_feature_report(
        DEFAULT_COMPACT_FEATURE_REPORT,
        context=context,
        anchors=anchors,
    )


def build_readiness_report_value(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    label_records: Sequence[Mapping[str, Any]],
    feature_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ProbeMaterializationReadiness]:
    if (
        tuple(item["task_id"] for item in label_records) != context.plan.task_ids
        or tuple(item["task_id"] for item in feature_records)
        != context.plan.task_ids
    ):
        raise ProbeMaterializationCliError(
            "readiness compact label/feature exact join differs"
        )
    readiness = compute_probe_materialization_readiness(
        context.plan,
        label_records=label_records,
        feature_records=feature_records,
    )
    value = {
        "report_version": READINESS_REPORT_VERSION,
        "scope": READINESS_REPORT_SCOPE,
        "status": "complete",
        "anchors": dict(anchors),
        "source": _source_value(context),
        "compact_artifacts": {
            "feature_report": _file_reference(DEFAULT_COMPACT_FEATURE_REPORT),
            "feature_tensors": _file_reference(DEFAULT_COMPACT_FEATURES),
            "labels": _file_reference(DEFAULT_COMPACT_LABELS),
        },
        "input_records": {
            "feature_count": len(feature_records),
            "feature_records_sha256": sha256_bytes(
                canonical_json_bytes(feature_records)
            ),
            "label_count": len(label_records),
            "label_records_sha256": sha256_bytes(
                canonical_json_bytes(label_records)
            ),
        },
        "readiness": readiness.to_json_value(),
        "manual_readiness_override": False,
        "official_test_rows_accessed": False,
        "probe_training_performed": False,
    }
    value["semantic_sha256"] = _semantic_value(value)
    validate_materialization_json_safety(value)
    return value, readiness


def verify_readiness_report(
    path: Path,
    *,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
) -> ProbeMaterializationReadiness:
    resolved = _require_fixed_or_candidate(
        path, DEFAULT_READINESS_REPORT, suffix=".candidate"
    )
    label_records = verify_compact_labels(
        DEFAULT_COMPACT_LABELS,
        context=context,
        anchors=anchors,
    )
    feature_records = verify_compact_feature_report(
        DEFAULT_COMPACT_FEATURE_REPORT,
        context=context,
        anchors=anchors,
    )
    expected, readiness = build_readiness_report_value(
        context,
        anchors=anchors,
        label_records=label_records,
        feature_records=feature_records,
    )
    actual = load_strict_json(resolved)
    if not isinstance(actual, Mapping):
        raise ProbeMaterializationCliError("readiness report must be a JSON object")
    validate_materialization_json_safety(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError("readiness report differs")
    return readiness


def write_readiness_report(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    label_records: Sequence[Mapping[str, Any]],
    feature_records: Sequence[Mapping[str, Any]],
) -> ProbeMaterializationReadiness:
    value, _ = build_readiness_report_value(
        context,
        anchors=anchors,
        label_records=label_records,
        feature_records=feature_records,
    )
    write_exact_json_atomic(
        DEFAULT_READINESS_REPORT,
        value,
        verifier=lambda candidate: verify_readiness_report(
            candidate, context=context, anchors=anchors
        ),
        tracked=False,
    )
    return verify_readiness_report(
        DEFAULT_READINESS_REPORT,
        context=context,
        anchors=anchors,
    )


def build_readiness_evidence_value(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    readiness: ProbeMaterializationReadiness,
) -> dict[str, Any]:
    value = {
        "evidence_version": EVIDENCE_VERSION,
        "scope": READINESS_EVIDENCE_SCOPE,
        "status": "verified_complete",
        "anchors": dict(anchors),
        "source": _source_value(context),
        "upstream_evidence": {
            "features": _file_reference(DEFAULT_FEATURE_EVIDENCE),
            "labels": _file_reference(DEFAULT_LABEL_EVIDENCE),
            "preflight": _file_reference(DEFAULT_PREFLIGHT_EVIDENCE),
        },
        "local_artifacts": {
            "feature_report": _file_reference(DEFAULT_COMPACT_FEATURE_REPORT),
            "feature_tensors": _file_reference(DEFAULT_COMPACT_FEATURES),
            "labels": _file_reference(DEFAULT_COMPACT_LABELS),
            "readiness_report": _file_reference(DEFAULT_READINESS_REPORT),
        },
        "readiness": {
            "probe_training_allowed": readiness.probe_training_allowed,
            "readiness_report_semantic_sha256": _semantic_value(
                load_strict_json(DEFAULT_READINESS_REPORT)
            ),
        },
        "manual_readiness_override": False,
        "official_test_rows_accessed": False,
        "probe_training_performed": False,
    }
    value["semantic_sha256"] = _semantic_value(value)
    validate_materialization_json_safety(value)
    return value


def verify_readiness_evidence(
    path: Path,
    *,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
) -> ProbeMaterializationReadiness:
    expected_path = DEFAULT_READINESS_EVIDENCE
    resolved = path.expanduser().resolve()
    is_candidate = (
        resolved.parent == expected_path.parent.resolve()
        and resolved.name.startswith(f".{expected_path.name}.")
        and resolved.name.endswith(".candidate")
    )
    if resolved != expected_path.resolve() and not is_candidate:
        raise ProbeMaterializationCliError("readiness evidence path differs")
    readiness = verify_readiness_report(
        DEFAULT_READINESS_REPORT,
        context=context,
        anchors=anchors,
    )
    expected = build_readiness_evidence_value(
        context,
        anchors=anchors,
        readiness=readiness,
    )
    actual = load_strict_json(resolved)
    if not isinstance(actual, Mapping):
        raise ProbeMaterializationCliError("readiness evidence must be an object")
    validate_materialization_json_safety(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise ProbeMaterializationCliError("readiness tracked evidence differs")
    return readiness


def write_readiness_evidence(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    readiness: ProbeMaterializationReadiness,
) -> ProbeMaterializationReadiness:
    _reject_orphan_candidates((DEFAULT_READINESS_EVIDENCE,))
    if DEFAULT_READINESS_EVIDENCE.exists():
        return verify_readiness_evidence(
            DEFAULT_READINESS_EVIDENCE,
            context=context,
            anchors=anchors,
        )
    value = build_readiness_evidence_value(
        context,
        anchors=anchors,
        readiness=readiness,
    )
    write_exact_json_atomic(
        DEFAULT_READINESS_EVIDENCE,
        value,
        verifier=lambda candidate: verify_readiness_evidence(
            candidate, context=context, anchors=anchors
        ),
        tracked=True,
        tracked_kind="readiness",
    )
    return verify_readiness_evidence(
        DEFAULT_READINESS_EVIDENCE,
        context=context,
        anchors=anchors,
    )


def run_preflight(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    services: RunnerServices = DEFAULT_SERVICES,
    allow_cpu_for_injected_tests: bool = False,
    torch_module: Any | None = None,
) -> Any:
    diagnostics = services.collect_diagnostics()
    selection = require_mps_fp16(
        diagnostics,
        allow_cpu_for_injected_tests=allow_cpu_for_injected_tests,
    )
    preflight = context.contract["preflight"]
    task_ids = tuple(preflight["task_ids"])
    tasks = select_tasks(context, task_ids)
    label_tokens = tokenize_probe_label_inputs(context.tokenizer, tasks)
    feature_tokens = tokenize_probe_feature_inputs(context.tokenizer, tasks)
    assert_input_subset_matches(label_tokens, context.inputs.label)
    assert_input_subset_matches(feature_tokens, context.inputs.feature)
    if (
        _input_subset_sha256(label_tokens) != preflight["label_input_sha256"]
        or _input_subset_sha256(feature_tokens)
        != preflight["feature_input_sha256"]
    ):
        raise ProbeMaterializationCliError("preflight aggregate input hash differs")
    paths = resolve_preflight_artifact_paths(
        label_report=DEFAULT_PREFLIGHT_LABEL_REPORT,
        feature_tensors=DEFAULT_PREFLIGHT_FEATURE_TENSORS,
        feature_report=DEFAULT_PREFLIGHT_FEATURE_REPORT,
        tracked_evidence=DEFAULT_PREFLIGHT_EVIDENCE,
        project_root=PROJECT_ROOT,
    )
    decision = check_preflight_resume(
        label_report_path=paths.label_report,
        feature_artifact_path=paths.feature_tensors,
        feature_report_path=paths.feature_report,
        evidence_path=paths.tracked_evidence,
        plan=context.plan,
        preflight_contract=preflight,
        label_inputs=label_tokens,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    if decision.action == "skip":
        return verify_preflight_evidence(
            paths.tracked_evidence,
            label_report_path=paths.label_report,
            feature_artifact_path=paths.feature_tensors,
            feature_report_path=paths.feature_report,
            plan=context.plan,
            preflight_contract=preflight,
            label_inputs=label_tokens,
            feature_inputs=feature_tokens,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
    source_hashes = _source_hashes(context, task_ids)
    common_kwargs: dict[str, Any] = {
        "verified": context.verified_model,
        "tokenizer": context.tokenizer,
        "tasks": tasks,
        "source_semantic_hashes": source_hashes,
        "selection": selection,
    }
    if torch_module is not None:
        common_kwargs["torch_module"] = torch_module
    label_run = services.run_labels(
        **common_kwargs,
        tokenization=label_tokens,
    )
    label_report = build_preflight_label_report(
        plan=context.plan,
        preflight_contract=preflight,
        run=label_run,
        label_inputs=label_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    assert_execution_anchors_unchanged(anchors)
    write_preflight_label_report_atomic(
        paths.label_report,
        label_report,
        plan=context.plan,
        preflight_contract=preflight,
        label_inputs=label_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    feature_run = services.run_features(
        **common_kwargs,
        tokenization=feature_tokens,
    )
    assert_execution_anchors_unchanged(anchors)
    write_preflight_feature_artifact_atomic(
        paths.feature_tensors,
        feature_run,
        plan=context.plan,
        preflight_contract=preflight,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    feature_report = build_preflight_feature_report(
        plan=context.plan,
        preflight_contract=preflight,
        run=feature_run,
        feature_inputs=feature_tokens,
        feature_artifact_path=paths.feature_tensors,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    write_preflight_feature_report_atomic(
        paths.feature_report,
        feature_report,
        feature_artifact_path=paths.feature_tensors,
        plan=context.plan,
        preflight_contract=preflight,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    evidence = build_preflight_evidence(
        label_report_path=paths.label_report,
        feature_artifact_path=paths.feature_tensors,
        feature_report_path=paths.feature_report,
        plan=context.plan,
        preflight_contract=preflight,
        label_inputs=label_tokens,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    assert_execution_anchors_unchanged(anchors)
    return write_preflight_evidence_atomic(
        paths.tracked_evidence,
        evidence,
        label_report_path=paths.label_report,
        feature_artifact_path=paths.feature_tensors,
        feature_report_path=paths.feature_report,
        plan=context.plan,
        preflight_contract=preflight,
        label_inputs=label_tokens,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )


def require_current_preflight(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    services: RunnerServices = DEFAULT_SERVICES,
) -> tuple[Any, RuntimeDiagnostics]:
    diagnostics = services.collect_diagnostics()
    require_mps_fp16(diagnostics)
    preflight = context.contract["preflight"]
    task_ids = tuple(preflight["task_ids"])
    tasks = select_tasks(context, task_ids)
    label_tokens = tokenize_probe_label_inputs(context.tokenizer, tasks)
    feature_tokens = tokenize_probe_feature_inputs(context.tokenizer, tasks)
    assert_input_subset_matches(label_tokens, context.inputs.label)
    assert_input_subset_matches(feature_tokens, context.inputs.feature)
    paths = resolve_preflight_artifact_paths(
        label_report=DEFAULT_PREFLIGHT_LABEL_REPORT,
        feature_tensors=DEFAULT_PREFLIGHT_FEATURE_TENSORS,
        feature_report=DEFAULT_PREFLIGHT_FEATURE_REPORT,
        tracked_evidence=DEFAULT_PREFLIGHT_EVIDENCE,
        project_root=PROJECT_ROOT,
    )
    decision = check_preflight_resume(
        label_report_path=paths.label_report,
        feature_artifact_path=paths.feature_tensors,
        feature_report_path=paths.feature_report,
        evidence_path=paths.tracked_evidence,
        plan=context.plan,
        preflight_contract=preflight,
        label_inputs=label_tokens,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    if decision.action != "skip":
        raise ProbeMaterializationCliError(
            "successful current preflight evidence is required before full materialization"
        )
    summary = verify_preflight_evidence(
        paths.tracked_evidence,
        label_report_path=paths.label_report,
        feature_artifact_path=paths.feature_tensors,
        feature_report_path=paths.feature_report,
        plan=context.plan,
        preflight_contract=preflight,
        label_inputs=label_tokens,
        feature_inputs=feature_tokens,
        materialization_contract_path=DEFAULT_CONTRACT,
        execution_anchors=anchors,
        project_root=PROJECT_ROOT,
    )
    return summary, diagnostics


def materialize_labels(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    services: RunnerServices = DEFAULT_SERVICES,
) -> dict[str, Any]:
    _, diagnostics = require_current_preflight(
        context,
        anchors=anchors,
        services=services,
    )
    selection = require_mps_fp16(diagnostics)
    ran = 0
    skipped = 0
    started = perf_counter()
    _reject_orphan_candidates((DEFAULT_LABEL_EVIDENCE,))
    if DEFAULT_LABEL_EVIDENCE.exists():
        verify_completion_evidence(
            DEFAULT_LABEL_EVIDENCE,
            kind="label",
            context=context,
            anchors=anchors,
        )
        records, _ = collect_label_inventory(context, anchors=anchors)
        return {
            "action": "skip",
            "elapsed_seconds": round(perf_counter() - started, 6),
            "evidence": _file_reference(DEFAULT_LABEL_EVIDENCE),
            "ran_shards": 0,
            "record_count": len(records),
            "records_sha256": sha256_bytes(canonical_json_bytes(records)),
            "skipped_shards": len(context.plan.shards),
        }
    for shard in context.plan.shards:
        assert_execution_anchors_unchanged(anchors)
        paths = resolve_shard_paths(shard)
        inputs = shard_input_summary(context, shard, kind="label")
        decision = check_label_shard_resume(
            paths.label_report,
            plan=context.plan,
            shard=shard,
            label_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        if decision.action == "skip":
            skipped += 1
            continue
        tasks = select_tasks(context, shard.task_ids)
        run = services.run_labels(
            verified=context.verified_model,
            tokenizer=context.tokenizer,
            tasks=tasks,
            source_semantic_hashes=_source_hashes(context, shard.task_ids),
            tokenization=inputs,
            selection=selection,
        )
        report = build_label_shard_report(
            plan=context.plan,
            shard=shard,
            run=run,
            label_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        assert_execution_anchors_unchanged(anchors)
        write_label_shard_report_atomic(
            paths.label_report,
            report,
            plan=context.plan,
            shard=shard,
            label_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        ran += 1
    records, shard_inventory = collect_label_inventory(context, anchors=anchors)
    write_completion_evidence(
        kind="label",
        context=context,
        anchors=anchors,
        records=records,
        shards=shard_inventory,
    )
    return {
        "action": "run-or-resume",
        "elapsed_seconds": round(perf_counter() - started, 6),
        "evidence": _file_reference(DEFAULT_LABEL_EVIDENCE),
        "ran_shards": ran,
        "record_count": len(records),
        "records_sha256": sha256_bytes(canonical_json_bytes(records)),
        "skipped_shards": skipped,
    }


def materialize_features(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
    services: RunnerServices = DEFAULT_SERVICES,
) -> dict[str, Any]:
    _, diagnostics = require_current_preflight(
        context,
        anchors=anchors,
        services=services,
    )
    selection = require_mps_fp16(diagnostics)
    ran = 0
    skipped = 0
    started = perf_counter()
    _reject_orphan_candidates((DEFAULT_FEATURE_EVIDENCE,))
    if DEFAULT_FEATURE_EVIDENCE.exists():
        verify_completion_evidence(
            DEFAULT_FEATURE_EVIDENCE,
            kind="feature",
            context=context,
            anchors=anchors,
        )
        records, _ = collect_feature_inventory(context, anchors=anchors)
        return {
            "action": "skip",
            "elapsed_seconds": round(perf_counter() - started, 6),
            "evidence": _file_reference(DEFAULT_FEATURE_EVIDENCE),
            "ran_shards": 0,
            "record_count": len(records),
            "records_sha256": sha256_bytes(canonical_json_bytes(records)),
            "skipped_shards": len(context.plan.shards),
        }
    for shard in context.plan.shards:
        assert_execution_anchors_unchanged(anchors)
        paths = resolve_shard_paths(shard)
        inputs = shard_input_summary(context, shard, kind="feature")
        decision = check_feature_shard_resume(
            feature_artifact_path=paths.feature_tensors,
            feature_report_path=paths.feature_report,
            plan=context.plan,
            shard=shard,
            feature_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        if decision.action == "skip":
            skipped += 1
            continue
        tasks = select_tasks(context, shard.task_ids)
        run = services.run_features(
            verified=context.verified_model,
            tokenizer=context.tokenizer,
            tasks=tasks,
            source_semantic_hashes=_source_hashes(context, shard.task_ids),
            tokenization=inputs,
            selection=selection,
        )
        assert_execution_anchors_unchanged(anchors)
        write_feature_shard_artifact_atomic(
            paths.feature_tensors,
            run,
            plan=context.plan,
            shard=shard,
            feature_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        report = build_feature_shard_report(
            plan=context.plan,
            shard=shard,
            run=run,
            feature_inputs=inputs,
            feature_artifact_path=paths.feature_tensors,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        write_feature_shard_report_atomic(
            paths.feature_report,
            report,
            feature_artifact_path=paths.feature_tensors,
            plan=context.plan,
            shard=shard,
            feature_inputs=inputs,
            materialization_contract_path=DEFAULT_CONTRACT,
            execution_anchors=anchors,
            project_root=PROJECT_ROOT,
        )
        ran += 1
    records, shard_inventory = collect_feature_inventory(context, anchors=anchors)
    write_completion_evidence(
        kind="feature",
        context=context,
        anchors=anchors,
        records=records,
        shards=shard_inventory,
    )
    return {
        "action": "run-or-resume",
        "elapsed_seconds": round(perf_counter() - started, 6),
        "evidence": _file_reference(DEFAULT_FEATURE_EVIDENCE),
        "ran_shards": ran,
        "record_count": len(records),
        "records_sha256": sha256_bytes(canonical_json_bytes(records)),
        "skipped_shards": skipped,
    }


def _reject_orphan_candidates(paths: Sequence[Path]) -> None:
    for path in paths:
        parent = path.parent
        if not parent.exists():
            continue
        matches = tuple(parent.glob(f".{path.name}.*candidate*"))
        if matches:
            raise ProbeMaterializationCliError(
                f"orphan atomic candidate requires inspection: {matches[0]}"
            )


def run_readiness(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
) -> dict[str, Any]:
    require_current_preflight(context, anchors=anchors)
    verify_completion_evidence(
        DEFAULT_LABEL_EVIDENCE,
        kind="label",
        context=context,
        anchors=anchors,
    )
    verify_completion_evidence(
        DEFAULT_FEATURE_EVIDENCE,
        kind="feature",
        context=context,
        anchors=anchors,
    )
    outputs = (
        DEFAULT_COMPACT_LABELS,
        DEFAULT_COMPACT_FEATURES,
        DEFAULT_COMPACT_FEATURE_REPORT,
        DEFAULT_READINESS_REPORT,
        DEFAULT_READINESS_EVIDENCE,
    )
    _reject_orphan_candidates(outputs)
    exists = tuple(path.exists() for path in outputs)
    if all(exists):
        readiness = verify_readiness_evidence(
            DEFAULT_READINESS_EVIDENCE,
            context=context,
            anchors=anchors,
        )
        return {
            "action": "skip",
            "probe_training_allowed": readiness.probe_training_allowed,
            "readiness_evidence": _file_reference(DEFAULT_READINESS_EVIDENCE),
            "readiness_report": _file_reference(DEFAULT_READINESS_REPORT),
        }
    if any(exists):
        raise ProbeMaterializationCliError(
            "consolidated readiness output is partial; existing files require inspection"
        )

    label_records, label_shards = collect_label_inventory(
        context, anchors=anchors
    )
    feature_records, feature_shards = collect_feature_inventory(
        context, anchors=anchors
    )
    assert_execution_anchors_unchanged(anchors)
    compact_labels = write_compact_labels(
        context,
        anchors=anchors,
        records=label_records,
        shards=label_shards,
    )
    compact_feature_artifact = write_compact_feature_artifact(
        context,
        anchors=anchors,
        records=feature_records,
    )
    assert_execution_anchors_unchanged(anchors)
    compact_features = write_compact_feature_report(
        context,
        anchors=anchors,
        records=feature_records,
        shards=feature_shards,
        artifact=compact_feature_artifact,
    )
    readiness = write_readiness_report(
        context,
        anchors=anchors,
        label_records=compact_labels,
        feature_records=compact_features,
    )
    assert_execution_anchors_unchanged(anchors)
    readiness = write_readiness_evidence(
        context,
        anchors=anchors,
        readiness=readiness,
    )
    return {
        "action": "run",
        "compact_feature_shape": [
            COMPACT_ROW_COUNT,
            COMPACT_LAYER_COUNT,
            COMPACT_HIDDEN_SIZE,
        ],
        "probe_training_allowed": readiness.probe_training_allowed,
        "readiness_evidence": _file_reference(DEFAULT_READINESS_EVIDENCE),
        "readiness_report": _file_reference(DEFAULT_READINESS_REPORT),
    }


def verify_all_outputs(
    context: MaterializationContext,
    *,
    anchors: Mapping[str, Any],
) -> dict[str, Any]:
    preflight, _ = require_current_preflight(context, anchors=anchors)
    verify_completion_evidence(
        DEFAULT_LABEL_EVIDENCE,
        kind="label",
        context=context,
        anchors=anchors,
    )
    verify_completion_evidence(
        DEFAULT_FEATURE_EVIDENCE,
        kind="feature",
        context=context,
        anchors=anchors,
    )
    readiness = verify_readiness_evidence(
        DEFAULT_READINESS_EVIDENCE,
        context=context,
        anchors=anchors,
    )
    return {
        "preflight_evidence_semantic_sha256": preflight.semantic_sha256,
        "label_evidence": _file_reference(DEFAULT_LABEL_EVIDENCE),
        "feature_evidence": _file_reference(DEFAULT_FEATURE_EVIDENCE),
        "readiness_evidence": _file_reference(DEFAULT_READINESS_EVIDENCE),
        "probe_training_allowed": readiness.probe_training_allowed,
    }


def _command_report(
    *,
    command: str,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
    details: Mapping[str, Any],
) -> dict[str, Any]:
    value = {
        "command": command,
        "status": "success",
        "offline": True,
        "model": DEFAULT_MODEL_SOURCE.repo_id,
        "model_revision": DEFAULT_MODEL_SOURCE.revision,
        "dataset": DEFAULT_SOURCE.repo_id,
        "dataset_revision": DEFAULT_SOURCE.revision,
        "row_count": len(context.plan.rows),
        "shard_count": len(context.plan.shards),
        "plan_sha256": context.plan.plan_sha256,
        "contract_sha256": anchors["contract_sha256"],
        "official_test_rows_accessed": False,
        "probe_training_performed": False,
        **details,
    }
    validate_materialization_json_safety(value)
    return value


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = build_parser()
    args = parser.parse_args()
    if not args.offline:
        parser.error("every Phase 1-G materialization command requires --offline")
    try:
        validate_fixed_cli_paths(args)
        preflight_paths = resolve_preflight_artifact_paths(
            label_report=DEFAULT_PREFLIGHT_LABEL_REPORT,
            feature_tensors=DEFAULT_PREFLIGHT_FEATURE_TENSORS,
            feature_report=DEFAULT_PREFLIGHT_FEATURE_REPORT,
            tracked_evidence=DEFAULT_PREFLIGHT_EVIDENCE,
            project_root=PROJECT_ROOT,
        )
        compact_paths = tuple(
            ensure_local_output_file(path, local_root=DEFAULT_LOCAL_ROOT)
            for path in (
                DEFAULT_COMPACT_LABELS,
                DEFAULT_COMPACT_FEATURES,
                DEFAULT_COMPACT_FEATURE_REPORT,
                DEFAULT_READINESS_REPORT,
            )
        )
        for path in (
            DEFAULT_LABEL_EVIDENCE,
            DEFAULT_FEATURE_EVIDENCE,
            DEFAULT_READINESS_EVIDENCE,
        ):
            ensure_tracked_evidence_file(path)
        all_local_paths = {
            preflight_paths.label_report,
            preflight_paths.feature_tensors,
            preflight_paths.feature_report,
            *compact_paths,
        }
        if len(all_local_paths) != 7:
            raise ProbeMaterializationCliError(
                "Phase 1-G local output paths collide"
            )
        anchors = capture_execution_anchors()
        context = build_context(args)
        if args.command == "preflight":
            summary = run_preflight(context, anchors=anchors)
            details = {
                "preflight_artifacts": {
                    "feature_report": _file_reference(
                        preflight_paths.feature_report
                    ),
                    "feature_tensors": _file_reference(
                        preflight_paths.feature_tensors
                    ),
                    "label_report": _file_reference(preflight_paths.label_report),
                },
                "preflight_evidence": _file_reference(
                    preflight_paths.tracked_evidence
                ),
                "preflight_evidence_semantic_sha256": summary.semantic_sha256,
                "preflight_task_ids": list(summary.task_ids),
            }
        else:
            details = _dispatch_artifact_command(
                args.command,
                context=context,
                anchors=anchors,
            )
        assert_execution_anchors_unchanged(anchors)
        result = _command_report(
            command=args.command,
            context=context,
            anchors=anchors,
            details=details,
        )
    except (
        ProbeMaterializationArtifactError,
        ProbeMaterializationCliError,
        ValueError,
    ) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _dispatch_artifact_command(
    command: str,
    *,
    context: MaterializationContext,
    anchors: Mapping[str, Any],
) -> dict[str, Any]:
    if command == "materialize-labels":
        return materialize_labels(context, anchors=anchors)
    if command == "materialize-features":
        return materialize_features(context, anchors=anchors)
    if command == "verify":
        return verify_all_outputs(context, anchors=anchors)
    if command == "readiness":
        return run_readiness(context, anchors=anchors)
    raise ProbeMaterializationCliError(f"command is not wired yet: {command}")


if __name__ == "__main__":
    raise SystemExit(main())
