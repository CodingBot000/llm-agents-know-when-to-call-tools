"""Author, generate, and verify the fixed local Qwen3 label protocol."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent_tool_reliability.datasets.preparation import (
    download_verified_source,
    verify_prepared_artifact,
)
from agent_tool_reliability.models.provenance import (
    DEFAULT_SOURCE as DEFAULT_MODEL_SOURCE,
    assert_model_manifest_matches,
    build_model_manifest,
    canonical_json_bytes,
    download_verified_model,
    load_strict_json,
    sha256_bytes,
    sha256_file,
    verify_model_project_notice,
    write_json_atomic,
)
from agent_tool_reliability.models.qwen3 import load_verified_tokenizer
from agent_tool_reliability.models.qwen3_generation import (
    EXPECTED_SELECTED_IDS,
    assert_label_protocol_matches,
    build_label_protocol_config,
    build_label_report,
    run_qwen_label_generation,
    source_semantic_hashes,
    tokenize_label_inputs,
    verify_label_report,
)
from agent_tool_reliability.evaluation.label_protocol import (
    LabelArtifactError,
    require_exact_keys,
)
from agent_tool_reliability.utils.runtime import (
    choose_runtime,
    collect_runtime_diagnostics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
DEFAULT_LABEL_PROTOCOL = (
    PROJECT_ROOT
    / "configs/labels/qwen3_1_7b_calculator12_local_no_tool.v1.json"
)
DEFAULT_LABEL_REPORT = (
    PROJECT_ROOT
    / "experiments/local/phase1d/qwen3_1_7b/calculator12_label_report.v1.json"
)
DEFAULT_RESULT_EVIDENCE = (
    PROJECT_ROOT
    / "experiments/manifests/phase1d_qwen3_1_7b_calculator12.v1.json"
)
RESULT_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1d/qwen3_1_7b/calculator12_label_report.v1.json"
)
IMPLEMENTATION_PATHS = {
    "scripts/generate_qwen3_labels.py": Path(__file__).resolve(),
    "src/agent_tool_reliability/datasets/preparation.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/datasets/preparation.py"
    ),
    "src/agent_tool_reliability/datasets/when2tool.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/datasets/when2tool.py"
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
    "src/agent_tool_reliability/utils/runtime.py": (
        PROJECT_ROOT / "src/agent_tool_reliability/utils/runtime.py"
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build and run the fixed local behavioral no-tool label protocol."
        )
    )
    parser.add_argument(
        "command",
        choices=(
            "write-protocol",
            "tokenize",
            "generate",
            "verify",
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: resolve only already verified local Hub artifacts.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST
    )
    parser.add_argument("--model-notice", type=Path, default=DEFAULT_MODEL_NOTICE)
    parser.add_argument(
        "--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST
    )
    parser.add_argument(
        "--dataset-notice", type=Path, default=DEFAULT_DATASET_NOTICE
    )
    parser.add_argument(
        "--dataset-processed", type=Path, default=DEFAULT_DATASET_PROCESSED
    )
    parser.add_argument(
        "--phase1c-protocol", type=Path, default=DEFAULT_PHASE1C_PROTOCOL
    )
    parser.add_argument(
        "--label-protocol", type=Path, default=DEFAULT_LABEL_PROTOCOL
    )
    parser.add_argument("--label-report", type=Path, default=DEFAULT_LABEL_REPORT)
    parser.add_argument(
        "--evidence-manifest", type=Path, default=DEFAULT_RESULT_EVIDENCE
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-id", type=int)
    selection.add_argument("--all-selected", action="store_true")
    parser.add_argument(
        "--confirm-generation",
        action="store_true",
        help="Explicitly acknowledge that actual model generation will run.",
    )
    return parser


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = build_parser()
    args = parser.parse_args()
    if not args.offline:
        parser.error("every Phase 1-D command requires --offline")
    if args.command == "generate":
        if not args.confirm_generation:
            parser.error("generate requires --confirm-generation")
        if args.task_id is None and not args.all_selected:
            parser.error("generate requires --task-id or --all-selected")
        if args.task_id is not None and args.task_id not in EXPECTED_SELECTED_IDS:
            parser.error(f"task ID is not in the fixed selection: {args.task_id}")
        if (
            args.task_id is not None
            and args.label_report.resolve() == DEFAULT_LABEL_REPORT.resolve()
        ):
            parser.error(
                "single-task generation requires a non-default --label-report "
                "so it cannot replace the complete report"
            )
        if (
            args.all_selected
            and args.label_report.resolve() != DEFAULT_LABEL_REPORT.resolve()
        ):
            parser.error("full generation must write the fixed default label report")
    elif args.command == "verify":
        if args.all_selected or args.confirm_generation:
            parser.error("verify accepts only an optional --task-id selection")
        if args.task_id is not None and args.task_id not in EXPECTED_SELECTED_IDS:
            parser.error(f"task ID is not in the fixed selection: {args.task_id}")
        if (
            args.task_id is not None
            and args.label_report.resolve() == DEFAULT_LABEL_REPORT.resolve()
        ):
            parser.error(
                "single-task verification requires its non-default --label-report"
            )
        if (
            args.task_id is None
            and args.label_report.resolve() != DEFAULT_LABEL_REPORT.resolve()
        ):
            parser.error("full verification requires the fixed default label report")
    elif args.task_id is not None or args.all_selected or args.confirm_generation:
        parser.error("generation-selection flags are not valid for this command")

    context = _build_context(args)
    report = {
        "command": args.command,
        "status": "success",
        "offline": True,
        "model": DEFAULT_MODEL_SOURCE.repo_id,
        "revision": DEFAULT_MODEL_SOURCE.revision,
        "selected_ids": list(EXPECTED_SELECTED_IDS),
        "initial_tokenization": {
            "aggregate_sha256": context["tokenization"].aggregate_sha256,
            "total_tokens": context["tokenization"].total_tokens,
            "min_tokens": context["tokenization"].min_tokens,
            "max_tokens": context["tokenization"].max_tokens,
        },
        "persisted_prompt_text": False,
        "persisted_decoded_output": False,
    }

    if args.command == "write-protocol":
        write_json_atomic(args.label_protocol, context["protocol"])
        report["label_protocol_path"] = str(args.label_protocol)
        report["label_protocol_sha256"] = sha256_file(args.label_protocol)
    else:
        assert_label_protocol_matches(args.label_protocol, context["protocol"])
        report["label_protocol_sha256"] = sha256_file(args.label_protocol)
        if args.command == "generate":
            if args.all_selected:
                tasks = context["tasks"]
            else:
                tasks = tuple(
                    task
                    for task in context["tasks"]
                    if task.id == args.task_id
                )
            diagnostics = collect_runtime_diagnostics()
            run = run_qwen_label_generation(
                verified=context["verified_model"],
                tokenizer=context["tokenizer"],
                tasks=tasks,
                source_semantic_hashes=source_semantic_hashes(
                    context["dataset_manifest"],
                    [task.id for task in tasks],
                ),
                selection=diagnostics.selection,
            )
            label_report = build_label_report(
                model_manifest_path=args.model_manifest,
                dataset_manifest_path=args.dataset_manifest,
                phase1c_protocol_path=args.phase1c_protocol,
                label_protocol_path=args.label_protocol,
                dataset_manifest=context["dataset_manifest"],
                tokenization=context["tokenization"],
                selection=diagnostics.selection,
                run=run,
            )
            _write_verified_report_atomic(
                args.label_report,
                label_report,
                model_manifest_path=args.model_manifest,
                dataset_manifest_path=args.dataset_manifest,
                phase1c_protocol_path=args.phase1c_protocol,
                label_protocol_path=args.label_protocol,
                expected_run_ids=[task.id for task in tasks],
            )
            if args.all_selected:
                evidence = _build_result_evidence(
                    report_path=args.label_report,
                    verified_report=label_report,
                    model_manifest_path=args.model_manifest,
                    dataset_manifest_path=args.dataset_manifest,
                    phase1c_protocol_path=args.phase1c_protocol,
                    label_protocol_path=args.label_protocol,
                    implementation_paths=IMPLEMENTATION_PATHS,
                    uv_lock_path=PROJECT_ROOT / "uv.lock",
                    recorded_runtime=diagnostics.to_dict(),
                )
                _write_verified_evidence_atomic(
                    args.evidence_manifest,
                    evidence,
                    report_path=args.label_report,
                    verified_report=label_report,
                    model_manifest_path=args.model_manifest,
                    dataset_manifest_path=args.dataset_manifest,
                    phase1c_protocol_path=args.phase1c_protocol,
                    label_protocol_path=args.label_protocol,
                    implementation_paths=IMPLEMENTATION_PATHS,
                    uv_lock_path=PROJECT_ROOT / "uv.lock",
                )
                report["result_evidence_manifest_path"] = str(
                    args.evidence_manifest
                )
                report["result_evidence_manifest_sha256"] = sha256_file(
                    args.evidence_manifest
                )
            report["label_report_path"] = str(args.label_report)
            report["label_report_sha256"] = sha256_file(args.label_report)
            report["runtime"] = diagnostics.selection.to_dict()
            report["summary"] = label_report["summary"]
        elif args.command == "verify":
            verified_report = verify_label_report(
                args.label_report,
                model_manifest_path=args.model_manifest,
                dataset_manifest_path=args.dataset_manifest,
                phase1c_protocol_path=args.phase1c_protocol,
                label_protocol_path=args.label_protocol,
                expected_run_ids=(
                    [args.task_id]
                    if args.task_id is not None
                    else EXPECTED_SELECTED_IDS
                ),
            )
            report["label_report_path"] = str(args.label_report)
            report["label_report_sha256"] = sha256_file(args.label_report)
            report["summary"] = verified_report["summary"]
            if args.task_id is None:
                _verify_result_evidence(
                    args.evidence_manifest,
                    report_path=args.label_report,
                    verified_report=verified_report,
                    model_manifest_path=args.model_manifest,
                    dataset_manifest_path=args.dataset_manifest,
                    phase1c_protocol_path=args.phase1c_protocol,
                    label_protocol_path=args.label_protocol,
                    implementation_paths=IMPLEMENTATION_PATHS,
                    uv_lock_path=PROJECT_ROOT / "uv.lock",
                )
                report["result_evidence_manifest_sha256"] = sha256_file(
                    args.evidence_manifest
                )

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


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
    tokenization = tokenize_label_inputs(
        tokenizer,
        prepared_dataset.selected_tasks,
    )
    protocol = build_label_protocol_config(
        model_manifest_path=args.model_manifest,
        dataset_manifest_path=args.dataset_manifest,
        phase1c_protocol_path=args.phase1c_protocol,
        dataset_manifest=dataset_manifest,
        tokenization=tokenization,
    )
    return {
        "verified_model": verified_model,
        "dataset_manifest": dataset_manifest,
        "tasks": prepared_dataset.selected_tasks,
        "tokenizer": tokenizer,
        "tokenization": tokenization,
        "protocol": protocol,
    }


def _build_result_evidence(
    *,
    report_path: Path,
    verified_report: dict[str, object] | object,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    implementation_paths: dict[str, Path],
    uv_lock_path: Path,
    recorded_runtime: dict[str, object],
) -> dict[str, object]:
    """Anchor a metadata-only report to tracked contracts and implementation."""

    if not isinstance(verified_report, dict):
        raise LabelArtifactError("verified label report must be an object")
    return {
        "evidence_version": 1,
        "scope": "phase1d-local-behavioral-no-tool-labels",
        "report": {
            "relative_path": RESULT_REPORT_RELATIVE_PATH,
            "sha256": sha256_file(report_path),
        },
        "contracts": {
            "model_manifest_sha256": sha256_file(model_manifest_path),
            "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
            "phase1c_protocol_sha256": sha256_file(phase1c_protocol_path),
            "label_protocol_sha256": sha256_file(label_protocol_path),
            "initial_tokenization_sha256": verified_report["protocol"][
                "initial_tokenization_sha256"
            ],
        },
        "implementation": {
            "files_sha256": {
                relative: sha256_file(path)
                for relative, path in sorted(implementation_paths.items())
            },
            "uv_lock_sha256": sha256_file(uv_lock_path),
        },
        "runtime": recorded_runtime,
        "summary": verified_report["summary"],
        "verification_boundary": {
            "report_bytes_anchored": True,
            "structural_report_revalidation": True,
            "raw_output_persisted": False,
            "raw_output_reparsed": False,
            "numeric_correctness_recomputed_on_verify": False,
            "second_round_prompt_lineage_recomputed_on_verify": False,
            "threat_model": "accidental-or-post-anchor-report-drift",
        },
    }


def _verify_result_evidence(
    evidence_path: Path,
    *,
    report_path: Path,
    verified_report: dict[str, object] | object,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    implementation_paths: dict[str, Path],
    uv_lock_path: Path,
) -> None:
    """Verify the tracked digest anchor without claiming raw-output replay."""

    if not evidence_path.is_file():
        raise LabelArtifactError(f"result evidence manifest is missing: {evidence_path}")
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
        "result evidence manifest",
    )
    runtime = evidence["runtime"]
    _validate_recorded_runtime(runtime, verified_report)
    expected = _build_result_evidence(
        report_path=report_path,
        verified_report=verified_report,
        model_manifest_path=model_manifest_path,
        dataset_manifest_path=dataset_manifest_path,
        phase1c_protocol_path=phase1c_protocol_path,
        label_protocol_path=label_protocol_path,
        implementation_paths=implementation_paths,
        uv_lock_path=uv_lock_path,
        recorded_runtime=runtime,
    )
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise LabelArtifactError(
            "result evidence differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"observed={sha256_bytes(canonical_json_bytes(evidence))}"
        )


def _validate_recorded_runtime(
    value: object,
    verified_report: dict[str, object] | object,
) -> None:
    require_exact_keys(
        value,
        {"python", "platform", "packages", "torch", "selection"},
        "result evidence runtime",
    )
    python = value["python"]
    platform = value["platform"]
    packages = value["packages"]
    torch = value["torch"]
    selection = value["selection"]
    require_exact_keys(
        python,
        {"version", "target", "matches_target"},
        "result evidence runtime.python",
    )
    require_exact_keys(
        platform,
        {"system", "machine"},
        "result evidence runtime.platform",
    )
    require_exact_keys(
        packages,
        {"numpy", "safetensors", "torch", "transformers"},
        "result evidence runtime.packages",
    )
    require_exact_keys(
        torch,
        {
            "version",
            "mps_backend_present",
            "mps_built",
            "mps_available",
            "cuda_available",
            "deterministic_algorithms_enabled",
        },
        "result evidence runtime.torch",
    )
    expected_static = {
        "python": {
            "version": "3.11.15",
            "target": "3.11",
            "matches_target": True,
        },
        "packages": {
            "numpy": "2.2.6",
            "safetensors": "0.5.3",
            "torch": "2.6.0",
            "transformers": "4.55.2",
        },
        "selection": verified_report["runtime"],
    }
    observed_static = {
        "python": python,
        "packages": packages,
        "selection": selection,
    }
    if canonical_json_bytes(observed_static) != canonical_json_bytes(expected_static):
        raise LabelArtifactError("result evidence runtime differs")
    if (
        not isinstance(platform["system"], str)
        or not platform["system"]
        or not isinstance(platform["machine"], str)
        or not platform["machine"]
        or torch["version"] != "2.6.0"
        or any(
            type(torch[name]) is not bool
            for name in (
                "mps_backend_present",
                "mps_built",
                "mps_available",
                "cuda_available",
                "deterministic_algorithms_enabled",
            )
        )
    ):
        raise LabelArtifactError("result evidence runtime capabilities differ")

    capability_selection = choose_runtime(
        mps_backend_present=torch["mps_backend_present"],
        mps_built=torch["mps_built"],
        mps_available=torch["mps_available"],
    ).to_dict()
    if canonical_json_bytes(selection) != canonical_json_bytes(capability_selection):
        raise LabelArtifactError("result evidence runtime selection differs")
    if selection["device"] == "mps" and platform != {
        "system": "Darwin",
        "machine": "arm64",
    }:
        raise LabelArtifactError("result evidence MPS platform differs")


def _write_verified_evidence_atomic(
    path: Path,
    evidence: dict[str, object],
    *,
    report_path: Path,
    verified_report: dict[str, object] | object,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    implementation_paths: dict[str, Path],
    uv_lock_path: Path,
) -> None:
    """Verify an evidence candidate before replacing a previous anchor."""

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
            candidate = Path(temporary.name)
        write_json_atomic(candidate, evidence)
        _verify_result_evidence(
            candidate,
            report_path=report_path,
            verified_report=verified_report,
            model_manifest_path=model_manifest_path,
            dataset_manifest_path=dataset_manifest_path,
            phase1c_protocol_path=phase1c_protocol_path,
            label_protocol_path=label_protocol_path,
            implementation_paths=implementation_paths,
            uv_lock_path=uv_lock_path,
        )
        os.replace(candidate, path)
        candidate = None
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


def _write_verified_report_atomic(
    path: Path,
    report: dict[str, object],
    *,
    model_manifest_path: Path,
    dataset_manifest_path: Path,
    phase1c_protocol_path: Path,
    label_protocol_path: Path,
    expected_run_ids: list[int],
) -> None:
    """Verify a candidate before atomically replacing an existing success."""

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
            candidate = Path(temporary.name)
        write_json_atomic(candidate, report)
        verify_label_report(
            candidate,
            model_manifest_path=model_manifest_path,
            dataset_manifest_path=dataset_manifest_path,
            phase1c_protocol_path=phase1c_protocol_path,
            label_protocol_path=label_protocol_path,
            expected_run_ids=expected_run_ids,
        )
        os.replace(candidate, path)
        candidate = None
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
    canonical_json_bytes,
    sha256_bytes,
