"""Author, extract, and verify the Phase 1-E Qwen3 hidden-state artifact."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agent_tool_reliability.datasets.preparation import (
    download_verified_source,
    verify_prepared_artifact,
)
from agent_tool_reliability.datasets.when2tool import task_sha256
from agent_tool_reliability.models.provenance import (
    DEFAULT_SOURCE as DEFAULT_MODEL_SOURCE,
    assert_model_manifest_matches,
    build_model_manifest,
    download_verified_model,
    load_strict_json,
    sha256_file,
    verify_model_project_notice,
    write_json_atomic,
)
from agent_tool_reliability.models.qwen3 import load_verified_tokenizer
from agent_tool_reliability.models.qwen3_generation import EXPECTED_SELECTED_IDS
from agent_tool_reliability.models.qwen3_hidden_states import (
    assert_feature_protocol_matches,
    build_feature_protocol_config,
    build_hidden_state_evidence,
    build_hidden_state_report,
    ensure_local_output_path,
    load_verified_label_join,
    run_qwen_hidden_state_extraction,
    tokenize_feature_inputs,
    verify_hidden_state_artifact,
    verify_hidden_state_evidence,
    verify_hidden_state_report,
    write_hidden_state_artifact_atomic,
    write_verified_json_atomic,
)
from agent_tool_reliability.utils.runtime import collect_runtime_diagnostics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_OUTPUT_ROOT = PROJECT_ROOT / "experiments/local/phase1e"
DEFAULT_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
DEFAULT_MODEL_MANIFEST = PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json"
DEFAULT_MODEL_NOTICE = PROJECT_ROOT / "models/notices/QWEN3_1_7B.md"
DEFAULT_DATASET_MANIFEST = (
    PROJECT_ROOT / "data/manifests/when2tool_calculator_train_12.v1.json"
)
DEFAULT_DATASET_NOTICE = PROJECT_ROOT / "data/notices/WHEN2TOOL_DATASET.md"
DEFAULT_DATASET_PROCESSED = (
    PROJECT_ROOT
    / "data/processed/when2tool/calculator_train_12.project-json-v1.json"
)
DEFAULT_PHASE1C_PROTOCOL = (
    PROJECT_ROOT / "configs/models/qwen3_1_7b_phase1c.v1.json"
)
DEFAULT_PHASE1D_PROTOCOL = (
    PROJECT_ROOT
    / "configs/labels/qwen3_1_7b_calculator12_local_no_tool.v1.json"
)
DEFAULT_PHASE1D_REPORT = (
    PROJECT_ROOT
    / "experiments/local/phase1d/qwen3_1_7b/calculator12_label_report.v1.json"
)
DEFAULT_PHASE1D_EVIDENCE = (
    PROJECT_ROOT
    / "experiments/manifests/phase1d_qwen3_1_7b_calculator12.v1.json"
)
DEFAULT_FEATURE_PROTOCOL = (
    PROJECT_ROOT
    / "configs/features/qwen3_1_7b_calculator12_current_hidden.v1.json"
)
DEFAULT_ARTIFACT = (
    LOCAL_OUTPUT_ROOT
    / "qwen3_1_7b/calculator12_last_input_all_layers.v1.safetensors"
)
DEFAULT_REPORT = (
    LOCAL_OUTPUT_ROOT
    / "qwen3_1_7b/calculator12_hidden_state_report.v1.json"
)
DEFAULT_EVIDENCE = (
    PROJECT_ROOT
    / "experiments/manifests/phase1e_qwen3_1_7b_calculator12.v1.json"
)
IMPLEMENTATION_PATHS = {
    "scripts/extract_qwen3_hidden_states.py": Path(__file__).resolve(),
    "src/agent_tool_reliability/datasets/preparation.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/datasets/preparation.py"
    ),
    "src/agent_tool_reliability/datasets/when2tool.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/datasets/when2tool.py"
    ),
    "src/agent_tool_reliability/evaluation/feature_protocol.py": (
        PROJECT_ROOT
        / "src/agent_tool_reliability/evaluation/feature_protocol.py"
    ),
    "src/agent_tool_reliability/evaluation/label_protocol.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/evaluation/label_protocol.py"
    ),
    "src/agent_tool_reliability/models/provenance.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/models/provenance.py"
    ),
    "src/agent_tool_reliability/models/qwen3.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/models/qwen3.py"
    ),
    "src/agent_tool_reliability/models/qwen3_generation.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/models/qwen3_generation.py"
    ),
    "src/agent_tool_reliability/models/qwen3_hidden_states.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/models/qwen3_hidden_states.py"
    ),
    "src/agent_tool_reliability/utils/runtime.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/utils/runtime.py"
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract fixed local last-input-token Qwen3 hidden states."
    )
    parser.add_argument(
        "command", choices=("write-protocol", "tokenize", "extract", "verify")
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only verified local Hub snapshots.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--model-notice", type=Path, default=DEFAULT_MODEL_NOTICE)
    parser.add_argument(
        "--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST
    )
    parser.add_argument("--dataset-notice", type=Path, default=DEFAULT_DATASET_NOTICE)
    parser.add_argument(
        "--dataset-processed", type=Path, default=DEFAULT_DATASET_PROCESSED
    )
    parser.add_argument(
        "--phase1c-protocol", type=Path, default=DEFAULT_PHASE1C_PROTOCOL
    )
    parser.add_argument(
        "--phase1d-protocol", type=Path, default=DEFAULT_PHASE1D_PROTOCOL
    )
    parser.add_argument(
        "--phase1d-report", type=Path, default=DEFAULT_PHASE1D_REPORT
    )
    parser.add_argument(
        "--phase1d-evidence", type=Path, default=DEFAULT_PHASE1D_EVIDENCE
    )
    parser.add_argument(
        "--feature-protocol", type=Path, default=DEFAULT_FEATURE_PROTOCOL
    )
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-id", type=int)
    selection.add_argument("--all-selected", action="store_true")
    parser.add_argument(
        "--confirm-extraction",
        action="store_true",
        help="Explicitly acknowledge that the actual 1.7B model will run.",
    )
    return parser


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = build_parser()
    args = parser.parse_args()
    if not args.offline:
        parser.error("every Phase 1-E command requires --offline")
    _validate_cli_args(parser, args)
    context = _build_context(args)
    result: dict[str, object] = {
        "command": args.command,
        "status": "success",
        "offline": True,
        "model": DEFAULT_MODEL_SOURCE.repo_id,
        "revision": DEFAULT_MODEL_SOURCE.revision,
        "selected_ids": list(EXPECTED_SELECTED_IDS),
        "tokenization": {
            "aggregate_sha256": context["tokenization"].aggregate_sha256,
            "total_tokens": context["tokenization"].total_tokens,
            "min_tokens": context["tokenization"].min_tokens,
            "max_tokens": context["tokenization"].max_tokens,
            "terminal_token_ids": list(
                context["tokenization"].terminal_token_ids
            ),
        },
        "raw_prompt_or_hidden_values_persisted_in_json": False,
        "probe_training_performed": False,
    }

    if args.command == "write-protocol":
        write_json_atomic(args.feature_protocol, context["protocol"])
        assert_feature_protocol_matches(args.feature_protocol, context["protocol"])
        result["feature_protocol_path"] = str(args.feature_protocol)
        result["feature_protocol_sha256"] = sha256_file(args.feature_protocol)
    else:
        assert_feature_protocol_matches(args.feature_protocol, context["protocol"])
        result["feature_protocol_sha256"] = sha256_file(args.feature_protocol)
        if args.command == "extract":
            run_tasks = (
                context["tasks"]
                if args.all_selected
                else tuple(
                    task for task in context["tasks"] if task.id == args.task_id
                )
            )
            execution_anchors = (
                _capture_execution_anchors(args, context)
                if args.all_selected
                else None
            )
            diagnostics = collect_runtime_diagnostics()
            if args.all_selected and diagnostics.selection.device != "mps":
                raise RuntimeError(
                    "the tracked full Phase 1-E artifact requires MPS/FP16"
                )
            source_hashes = {
                task.id: task_sha256(task) for task in run_tasks
            }
            run = run_qwen_hidden_state_extraction(
                verified=context["verified_model"],
                tokenizer=context["tokenizer"],
                tasks=run_tasks,
                source_semantic_hashes=source_hashes,
                tokenization=context["tokenization"],
                labels=context["labels"],
                selection=diagnostics.selection,
            )
            artifact = write_hidden_state_artifact_atomic(args.artifact, run)
            hidden_report = build_hidden_state_report(
                model_manifest_path=args.model_manifest,
                dataset_manifest_path=args.dataset_manifest,
                phase1c_protocol_path=args.phase1c_protocol,
                phase1d_protocol_path=args.phase1d_protocol,
                phase1d_report_path=args.phase1d_report,
                phase1d_evidence_path=args.phase1d_evidence,
                feature_protocol_path=args.feature_protocol,
                dataset_manifest=context["dataset_manifest"],
                tokenization=context["tokenization"],
                labels=context["labels"],
                selection=diagnostics.selection,
                run=run,
                artifact_path=args.artifact,
                artifact=artifact,
                project_root=PROJECT_ROOT,
            )
            expected_run_ids = [task.id for task in run_tasks]
            write_verified_json_atomic(
                args.report,
                hidden_report,
                verifier=lambda candidate: verify_hidden_state_report(
                    candidate,
                    artifact_path=args.artifact,
                    model_manifest_path=args.model_manifest,
                    dataset_manifest_path=args.dataset_manifest,
                    phase1c_protocol_path=args.phase1c_protocol,
                    phase1d_protocol_path=args.phase1d_protocol,
                    phase1d_report_path=args.phase1d_report,
                    phase1d_evidence_path=args.phase1d_evidence,
                    feature_protocol_path=args.feature_protocol,
                    expected_run_ids=expected_run_ids,
                    project_root=PROJECT_ROOT,
                ),
            )
            if args.all_selected:
                if execution_anchors is None:
                    raise RuntimeError("full extraction anchors are missing")
                evidence = build_hidden_state_evidence(
                    artifact_path=args.artifact,
                    artifact=artifact,
                    report_path=args.report,
                    verified_report=hidden_report,
                    model_manifest_path=args.model_manifest,
                    dataset_manifest_path=args.dataset_manifest,
                    phase1c_protocol_path=args.phase1c_protocol,
                    phase1d_protocol_path=args.phase1d_protocol,
                    phase1d_report_path=args.phase1d_report,
                    phase1d_evidence_path=args.phase1d_evidence,
                    feature_protocol_path=args.feature_protocol,
                    implementation_paths=IMPLEMENTATION_PATHS,
                    uv_lock_path=PROJECT_ROOT / "uv.lock",
                    recorded_contracts=execution_anchors["contracts"],
                    recorded_implementation_files_sha256=execution_anchors[
                        "implementation_files_sha256"
                    ],
                    recorded_uv_lock_sha256=execution_anchors[
                        "uv_lock_sha256"
                    ],
                    recorded_runtime=diagnostics.to_dict(),
                    project_root=PROJECT_ROOT,
                )
                write_verified_json_atomic(
                    args.evidence,
                    evidence,
                    verifier=lambda candidate: verify_hidden_state_evidence(
                        candidate,
                        artifact_path=args.artifact,
                        artifact=artifact,
                        report_path=args.report,
                        verified_report=hidden_report,
                        model_manifest_path=args.model_manifest,
                        dataset_manifest_path=args.dataset_manifest,
                        phase1c_protocol_path=args.phase1c_protocol,
                        phase1d_protocol_path=args.phase1d_protocol,
                        phase1d_report_path=args.phase1d_report,
                        phase1d_evidence_path=args.phase1d_evidence,
                        feature_protocol_path=args.feature_protocol,
                        implementation_paths=IMPLEMENTATION_PATHS,
                        uv_lock_path=PROJECT_ROOT / "uv.lock",
                        project_root=PROJECT_ROOT,
                    ),
                )
                result["evidence_path"] = str(args.evidence)
                result["evidence_sha256"] = sha256_file(args.evidence)
            result.update(
                {
                    "artifact_path": str(args.artifact),
                    "artifact_sha256": artifact.file_sha256,
                    "artifact_semantic_sha256": artifact.semantic_sha256,
                    "hidden_shape": list(artifact.hidden_shape),
                    "hidden_payload_size_bytes": artifact.hidden_payload_size_bytes,
                    "report_path": str(args.report),
                    "report_sha256": sha256_file(args.report),
                    "runtime": diagnostics.selection.to_dict(),
                    "summary": hidden_report["summary"],
                }
            )
        elif args.command == "verify":
            expected_ids = (
                (args.task_id,)
                if args.task_id is not None
                else EXPECTED_SELECTED_IDS
            )
            verified_report = verify_hidden_state_report(
                args.report,
                artifact_path=args.artifact,
                model_manifest_path=args.model_manifest,
                dataset_manifest_path=args.dataset_manifest,
                phase1c_protocol_path=args.phase1c_protocol,
                phase1d_protocol_path=args.phase1d_protocol,
                phase1d_report_path=args.phase1d_report,
                phase1d_evidence_path=args.phase1d_evidence,
                feature_protocol_path=args.feature_protocol,
                expected_run_ids=expected_ids,
                project_root=PROJECT_ROOT,
            )
            token_by_id = {
                item.task_id: item for item in context["tokenization"].selected
            }
            artifact = verify_hidden_state_artifact(
                args.artifact,
                expected_task_ids=expected_ids,
                expected_input_token_counts=[
                    token_by_id[task_id].token_count for task_id in expected_ids
                ],
            )
            if args.task_id is None:
                verify_hidden_state_evidence(
                    args.evidence,
                    artifact_path=args.artifact,
                    artifact=artifact,
                    report_path=args.report,
                    verified_report=verified_report,
                    model_manifest_path=args.model_manifest,
                    dataset_manifest_path=args.dataset_manifest,
                    phase1c_protocol_path=args.phase1c_protocol,
                    phase1d_protocol_path=args.phase1d_protocol,
                    phase1d_report_path=args.phase1d_report,
                    phase1d_evidence_path=args.phase1d_evidence,
                    feature_protocol_path=args.feature_protocol,
                    implementation_paths=IMPLEMENTATION_PATHS,
                    uv_lock_path=PROJECT_ROOT / "uv.lock",
                    project_root=PROJECT_ROOT,
                )
                result["evidence_sha256"] = sha256_file(args.evidence)
            result.update(
                {
                    "artifact_sha256": artifact.file_sha256,
                    "artifact_semantic_sha256": artifact.semantic_sha256,
                    "hidden_shape": list(artifact.hidden_shape),
                    "report_sha256": sha256_file(args.report),
                    "summary": verified_report["summary"],
                }
            )

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _validate_cli_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    args.artifact = ensure_local_output_path(
        args.artifact, local_root=LOCAL_OUTPUT_ROOT
    )
    args.report = ensure_local_output_path(args.report, local_root=LOCAL_OUTPUT_ROOT)
    if args.artifact == args.report:
        parser.error("artifact and report paths must be different files")
    if args.command == "extract":
        if not args.confirm_extraction:
            parser.error("extract requires --confirm-extraction")
        if args.task_id is None and not args.all_selected:
            parser.error("extract requires --task-id or --all-selected")
        if args.task_id is not None and args.task_id not in EXPECTED_SELECTED_IDS:
            parser.error(f"task ID is not in the fixed selection: {args.task_id}")
        if args.task_id is not None and (
            args.artifact == DEFAULT_ARTIFACT.resolve()
            or args.report == DEFAULT_REPORT.resolve()
        ):
            parser.error(
                "single-task extraction requires non-default artifact and report paths"
            )
        if args.all_selected and (
            args.artifact != DEFAULT_ARTIFACT.resolve()
            or args.report != DEFAULT_REPORT.resolve()
            or args.evidence.resolve() != DEFAULT_EVIDENCE.resolve()
        ):
            parser.error("full extraction requires all fixed default output paths")
    elif args.command == "verify":
        if args.all_selected or args.confirm_extraction:
            parser.error("verify accepts only an optional --task-id")
        if args.task_id is not None and args.task_id not in EXPECTED_SELECTED_IDS:
            parser.error(f"task ID is not in the fixed selection: {args.task_id}")
        if args.task_id is not None and (
            args.artifact == DEFAULT_ARTIFACT.resolve()
            or args.report == DEFAULT_REPORT.resolve()
        ):
            parser.error("single-task verification requires non-default local paths")
        if args.task_id is None and (
            args.artifact != DEFAULT_ARTIFACT.resolve()
            or args.report != DEFAULT_REPORT.resolve()
            or args.evidence.resolve() != DEFAULT_EVIDENCE.resolve()
        ):
            parser.error("full verification requires all fixed default paths")
    elif args.task_id is not None or args.all_selected or args.confirm_extraction:
        parser.error("extraction-selection flags are invalid for this command")


def _build_context(args: argparse.Namespace) -> dict[str, object]:
    verified_model = download_verified_model(args.cache_dir, offline=True)
    verify_model_project_notice(args.model_notice)
    model_manifest = build_model_manifest(verified_model)
    assert_model_manifest_matches(args.model_manifest, model_manifest)

    verified_dataset = download_verified_source(args.cache_dir, offline=True)
    prepared_dataset = verify_prepared_artifact(
        verified_dataset,
        manifest_path=args.dataset_manifest,
        notice_path=args.dataset_notice,
        processed_path=args.dataset_processed,
    )
    dataset_manifest = load_strict_json(args.dataset_manifest)
    if not isinstance(dataset_manifest, dict):
        raise RuntimeError("dataset manifest must be a JSON object")
    tokenizer = load_verified_tokenizer(verified_model)
    tokenization = tokenize_feature_inputs(
        tokenizer, prepared_dataset.selected_tasks
    )
    labels = load_verified_label_join(
        label_report_path=args.phase1d_report,
        label_evidence_path=args.phase1d_evidence,
        model_manifest_path=args.model_manifest,
        dataset_manifest_path=args.dataset_manifest,
        phase1c_protocol_path=args.phase1c_protocol,
        label_protocol_path=args.phase1d_protocol,
        project_root=PROJECT_ROOT,
    )
    protocol = build_feature_protocol_config(
        model_manifest_path=args.model_manifest,
        dataset_manifest_path=args.dataset_manifest,
        phase1c_protocol_path=args.phase1c_protocol,
        phase1d_protocol_path=args.phase1d_protocol,
        phase1d_report_path=args.phase1d_report,
        phase1d_evidence_path=args.phase1d_evidence,
        dataset_manifest=dataset_manifest,
        tokenization=tokenization,
        labels=labels,
    )
    return {
        "verified_model": verified_model,
        "dataset_manifest": dataset_manifest,
        "tasks": prepared_dataset.selected_tasks,
        "tokenizer": tokenizer,
        "tokenization": tokenization,
        "labels": labels,
        "protocol": protocol,
    }


def _capture_execution_anchors(
    args: argparse.Namespace, context: dict[str, object]
) -> dict[str, object]:
    """Capture immutable inputs before the expensive model forward begins."""

    tokenization = context["tokenization"]
    return {
        "contracts": {
            "model_manifest_sha256": sha256_file(args.model_manifest),
            "dataset_manifest_sha256": sha256_file(args.dataset_manifest),
            "phase1c_protocol_sha256": sha256_file(args.phase1c_protocol),
            "phase1d_protocol_sha256": sha256_file(args.phase1d_protocol),
            "phase1d_report_sha256": sha256_file(args.phase1d_report),
            "phase1d_evidence_sha256": sha256_file(args.phase1d_evidence),
            "feature_protocol_sha256": sha256_file(args.feature_protocol),
            "feature_tokenization_sha256": tokenization.aggregate_sha256,
        },
        "implementation_files_sha256": {
            relative: sha256_file(path)
            for relative, path in sorted(IMPLEMENTATION_PATHS.items())
        },
        "uv_lock_sha256": sha256_file(PROJECT_ROOT / "uv.lock"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
