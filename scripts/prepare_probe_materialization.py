#!/usr/bin/env python3
"""Author or verify the raw-free Phase 1-G materialization contract."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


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
    build_probe_materialization_plan,
)
from agent_tool_reliability.datasets.probe_split import (  # noqa: E402
    build_prepared_probe_split,
    load_and_verify_smoke_rows,
    verify_probe_split_index_file,
)
from agent_tool_reliability.datasets.when2tool import (  # noqa: E402
    load_tasks_from_parquet,
)
from agent_tool_reliability.evaluation.probe_materialization_contract import (  # noqa: E402
    EXPECTED_IMPLEMENTATION_PATHS,
    assert_materialization_implementation_unchanged,
    assert_probe_materialization_contract_matches,
    build_probe_materialization_contract,
    capture_materialization_implementation,
    write_probe_materialization_contract_atomic,
)
from agent_tool_reliability.models.provenance import (  # noqa: E402
    DEFAULT_SOURCE as DEFAULT_MODEL_SOURCE,
    assert_model_manifest_matches,
    build_model_manifest,
    download_verified_model,
    verify_model_project_notice,
)
from agent_tool_reliability.models.qwen3 import load_verified_tokenizer  # noqa: E402
from agent_tool_reliability.models.qwen3_probe_materialization import (  # noqa: E402
    tokenize_probe_materialization_inputs,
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
    PROJECT_ROOT
    / "data/processed/when2tool/single_hop_probe_split_index.v1.json"
)
DEFAULT_PROTOCOL = (
    PROJECT_ROOT
    / "configs/materialization/qwen3_1_7b_single_hop900.v1.json"
)
IMPLEMENTATION_PATHS = {
    relative_path: PROJECT_ROOT / relative_path
    for relative_path in EXPECTED_IMPLEMENTATION_PATHS
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-protocol", "verify-protocol"))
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
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--split-index", type=Path, default=DEFAULT_SPLIT_INDEX)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    return parser


def _require_below(path: Path, root: Path, label: str) -> None:
    resolved = path.expanduser().resolve()
    expected_root = root.expanduser().resolve()
    try:
        relative = resolved.relative_to(expected_root)
    except ValueError:
        raise ValueError(f"{label} must remain below {expected_root}") from None
    if not relative.parts:
        raise ValueError(f"{label} must be a file below {expected_root}")


def _validate_protocol_path(path: Path) -> None:
    _require_below(
        path,
        PROJECT_ROOT / "configs/materialization",
        "protocol path",
    )
    if path.expanduser().resolve() != DEFAULT_PROTOCOL.resolve():
        raise ValueError(
            f"protocol path must be the fixed contract path {DEFAULT_PROTOCOL.resolve()}"
        )


def _build_context(args: argparse.Namespace) -> dict[str, object]:
    implementation = capture_materialization_implementation(IMPLEMENTATION_PATHS)
    verified_model = download_verified_model(args.cache_dir, offline=True)
    verify_model_project_notice(args.model_notice)
    model_manifest = build_model_manifest(verified_model)
    assert_model_manifest_matches(args.model_manifest, model_manifest)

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
    assert_materialization_implementation_unchanged(
        IMPLEMENTATION_PATHS,
        implementation,
    )
    return {
        "contract": contract,
        "inputs": inputs,
        "plan": plan,
    }


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = build_parser()
    args = parser.parse_args()
    if not args.offline:
        parser.error("every materialization-contract command requires --offline")
    try:
        _validate_protocol_path(args.protocol)
    except ValueError as error:
        parser.error(str(error))
    context = _build_context(args)
    if args.command == "write-protocol":
        write_probe_materialization_contract_atomic(
            args.protocol,
            context["contract"],
        )
    else:
        assert_probe_materialization_contract_matches(
            args.protocol,
            context["contract"],
        )
    inputs = context["inputs"]
    plan = context["plan"]
    report = {
        "command": args.command,
        "status": "success",
        "offline": True,
        "model": DEFAULT_MODEL_SOURCE.repo_id,
        "model_revision": DEFAULT_MODEL_SOURCE.revision,
        "dataset": DEFAULT_SOURCE.repo_id,
        "dataset_revision": DEFAULT_SOURCE.revision,
        "row_count": len(plan.rows),
        "shard_count": len(plan.shards),
        "plan_sha256": plan.plan_sha256,
        "label_tokenization": {
            "aggregate_sha256": inputs.label.aggregate_sha256,
            "total_tokens": inputs.label.total_tokens,
            "min_tokens": inputs.label.min_tokens,
            "max_tokens": inputs.label.max_tokens,
        },
        "feature_tokenization": {
            "aggregate_sha256": inputs.feature.aggregate_sha256,
            "total_tokens": inputs.feature.total_tokens,
            "min_tokens": inputs.feature.min_tokens,
            "max_tokens": inputs.feature.max_tokens,
        },
        "preflight_task_ids": context["contract"]["preflight"]["task_ids"],
        "protocol_path": str(args.protocol),
        "protocol_sha256": sha256_file(args.protocol),
        "official_test_rows_accessed": False,
        "model_generation_or_hidden_extraction_performed": False,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
