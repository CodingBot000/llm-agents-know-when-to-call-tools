"""Inspect, download, contract, and smoke the pinned Qwen3-1.7B model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agent_tool_reliability.datasets.preparation import (
    download_verified_source,
    verify_prepared_artifact,
)
from agent_tool_reliability.models.provenance import (
    DEFAULT_SOURCE,
    assert_model_manifest_matches,
    build_model_manifest,
    download_verified_model,
    inspect_remote_model,
    load_strict_json,
    sha256_file,
    verify_model_project_notice,
    write_json_atomic,
)
from agent_tool_reliability.models.qwen3 import (
    assert_protocol_config_matches,
    build_forward_report,
    build_protocol_config,
    load_verified_tokenizer,
    run_forward_smoke,
    select_forward_task,
    tokenize_selected_tasks,
    verify_forward_report,
)
from agent_tool_reliability.utils.runtime import collect_runtime_diagnostics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
DEFAULT_MODEL_MANIFEST = PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json"
DEFAULT_MODEL_NOTICE = PROJECT_ROOT / "models/notices/QWEN3_1_7B.md"
DEFAULT_PROTOCOL_CONFIG = (
    PROJECT_ROOT / "configs/models/qwen3_1_7b_phase1c.v1.json"
)
DEFAULT_DATASET_CACHE = PROJECT_ROOT / "data/cache/huggingface/hub"
DEFAULT_DATASET_MANIFEST = (
    PROJECT_ROOT / "data/manifests/when2tool_calculator_train_12.v1.json"
)
DEFAULT_DATASET_NOTICE = PROJECT_ROOT / "data/notices/WHEN2TOOL_DATASET.md"
DEFAULT_DATASET_PROCESSED = (
    PROJECT_ROOT
    / "data/processed/when2tool/calculator_train_12.project-json-v1.json"
)
DEFAULT_FORWARD_REPORT = (
    PROJECT_ROOT
    / "experiments/local/phase1c/qwen3_1_7b/forward_report.v1.json"
)
OFFLINE_ONLY_COMMANDS = {
    "write-manifest",
    "write-protocol",
    "tokenize",
    "forward",
    "verify",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and smoke the fixed-revision Qwen3-1.7B model."
    )
    parser.add_argument(
        "command",
        choices=(
            "inspect",
            "download",
            "write-manifest",
            "write-protocol",
            "tokenize",
            "forward",
            "verify",
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only the local Hub cache. Required after the download gate.",
    )
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--model-notice", type=Path, default=DEFAULT_MODEL_NOTICE)
    parser.add_argument("--protocol-config", type=Path, default=DEFAULT_PROTOCOL_CONFIG)
    parser.add_argument("--dataset-cache", type=Path, default=DEFAULT_DATASET_CACHE)
    parser.add_argument(
        "--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST
    )
    parser.add_argument("--dataset-notice", type=Path, default=DEFAULT_DATASET_NOTICE)
    parser.add_argument(
        "--dataset-processed", type=Path, default=DEFAULT_DATASET_PROCESSED
    )
    parser.add_argument("--forward-report", type=Path, default=DEFAULT_FORWARD_REPORT)
    return parser


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "inspect" and args.offline:
        parser.error("inspect reads remote metadata and cannot be offline")
    if args.command in OFFLINE_ONLY_COMMANDS and not args.offline:
        parser.error(f"{args.command} requires --offline after verified download")

    if args.command == "inspect":
        inspect_remote_model()
        report = _base_report(
            args.command,
            remote_metadata_verified=True,
            offline=False,
        )
        report["expected_tree_files"] = len(DEFAULT_SOURCE.files)
        report["expected_snapshot_size_bytes"] = (
            DEFAULT_SOURCE.total_snapshot_size_bytes
        )
        report["expected_weight_file_size_bytes"] = (
            DEFAULT_SOURCE.weight_file_size_bytes
        )
    else:
        verified_model = download_verified_model(
            args.model_cache,
            offline=args.offline,
        )
        report = _base_report(
            args.command,
            remote_metadata_verified=verified_model.remote_metadata_verified,
            offline=args.offline,
        )
        report["snapshot_path"] = str(verified_model.snapshot_path)

        if args.command == "download":
            report["verified_files"] = len(verified_model.file_paths)
            report["verified_snapshot_size_bytes"] = (
                DEFAULT_SOURCE.total_snapshot_size_bytes
            )
        elif args.command == "write-manifest":
            verify_model_project_notice(args.model_notice)
            model_manifest = build_model_manifest(verified_model)
            write_json_atomic(args.model_manifest, model_manifest)
            report["model_manifest_path"] = str(args.model_manifest)
            report["model_manifest_sha256"] = sha256_file(args.model_manifest)
        else:
            context = _build_contract_context(args, verified_model)
            report.update(_tokenizer_report(context, args.model_manifest))
            if args.command == "write-protocol":
                write_json_atomic(args.protocol_config, context["protocol"])
                report["protocol_config_path"] = str(args.protocol_config)
                report["protocol_config_sha256"] = sha256_file(
                    args.protocol_config
                )
            else:
                assert_protocol_config_matches(
                    args.protocol_config,
                    context["protocol"],
                )
                report["protocol_config_sha256"] = sha256_file(
                    args.protocol_config
                )
                if args.command == "forward":
                    diagnostics = collect_runtime_diagnostics()
                    forward = run_forward_smoke(
                        verified=verified_model,
                        tokenizer=context["tokenizer"],
                        task=select_forward_task(context["tasks"]),
                        selection=diagnostics.selection,
                    )
                    forward_report = build_forward_report(
                        model_revision=DEFAULT_SOURCE.revision,
                        model_manifest_path=args.model_manifest,
                        dataset_manifest_path=args.dataset_manifest,
                        protocol_config_path=args.protocol_config,
                        tokenization=context["tokenization"],
                        selection=diagnostics.selection,
                        forward=forward,
                    )
                    write_json_atomic(args.forward_report, forward_report)
                    report["forward_report_path"] = str(args.forward_report)
                    report["forward_report_sha256"] = sha256_file(
                        args.forward_report
                    )
                    report["runtime"] = diagnostics.selection.to_dict()
                    report["forward"] = forward.to_dict()
                elif args.command == "verify":
                    verified_report = verify_forward_report(
                        args.forward_report,
                        model_manifest_path=args.model_manifest,
                        dataset_manifest_path=args.dataset_manifest,
                        protocol_config_path=args.protocol_config,
                    )
                    report["forward_report_path"] = str(args.forward_report)
                    report["forward_report_sha256"] = sha256_file(
                        args.forward_report
                    )
                    report["forward_status"] = verified_report["status"]

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _build_contract_context(args: argparse.Namespace, verified_model) -> dict[str, object]:
    verify_model_project_notice(args.model_notice)
    model_manifest = build_model_manifest(verified_model)
    assert_model_manifest_matches(args.model_manifest, model_manifest)

    verified_dataset = download_verified_source(
        args.dataset_cache,
        offline=True,
    )
    prepared_dataset = verify_prepared_artifact(
        verified_dataset,
        manifest_path=args.dataset_manifest,
        notice_path=args.dataset_notice,
        processed_path=args.dataset_processed,
    )
    tokenizer = load_verified_tokenizer(verified_model)
    tokenization = tokenize_selected_tasks(
        tokenizer,
        prepared_dataset.selected_tasks,
    )
    dataset_manifest = load_strict_json(args.dataset_manifest)
    if not isinstance(dataset_manifest, dict):
        raise RuntimeError("dataset manifest must be a JSON object")
    protocol = build_protocol_config(
        model_manifest_path=args.model_manifest,
        dataset_manifest_path=args.dataset_manifest,
        model_revision=DEFAULT_SOURCE.revision,
        dataset_manifest=dataset_manifest,
        tokenization=tokenization,
    )
    return {
        "model_manifest": model_manifest,
        "dataset_manifest": dataset_manifest,
        "tasks": prepared_dataset.selected_tasks,
        "tokenizer": tokenizer,
        "tokenization": tokenization,
        "protocol": protocol,
    }


def _base_report(
    command: str,
    *,
    remote_metadata_verified: bool,
    offline: bool,
) -> dict[str, object]:
    return {
        "command": command,
        "status": "success",
        "offline": offline,
        "model": DEFAULT_SOURCE.repo_id,
        "revision": DEFAULT_SOURCE.revision,
        "remote_metadata_verified": remote_metadata_verified,
        "excluded_scopes": [
            "generation",
            "tool_or_no_tool_labels",
            "hidden_state_extraction",
            "quality_metrics",
            "performance_benchmarking",
        ],
    }


def _tokenizer_report(
    context: dict[str, object], model_manifest_path: Path
) -> dict[str, object]:
    tokenization = context["tokenization"]
    return {
        "model_manifest_sha256": sha256_file(model_manifest_path),
        "selected_ids": [item.task_id for item in tokenization.selected],
        "tokenization_aggregate_sha256": tokenization.aggregate_sha256,
        "token_counts": {
            "total": tokenization.total_tokens,
            "min": tokenization.min_tokens,
            "max": tokenization.max_tokens,
        },
        "persisted_prompt_text": False,
        "persisted_token_id_arrays": False,
    }
if __name__ == "__main__":
    raise SystemExit(main())
