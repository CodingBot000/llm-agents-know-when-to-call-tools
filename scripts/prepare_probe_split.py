"""Author, materialize, or verify the label-blind When2Tool probe split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_tool_reliability.datasets.preparation import (
    DEFAULT_PROJECT_POLICY,
    DEFAULT_SOURCE,
    download_verified_source,
    verify_project_notice,
)
from agent_tool_reliability.datasets.probe_split import (
    DEFAULT_INDEX_RELATIVE_PATH,
    DEFAULT_PREDECESSOR_MANIFEST_RELATIVE_PATH,
    ProbeSplitManifestError,
    build_prepared_probe_split,
    load_and_verify_smoke_rows,
    prepare_probe_split_index,
    verify_probe_split_index_file,
    write_probe_split_manifest,
)
from agent_tool_reliability.datasets.when2tool import load_tasks_from_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data/cache/huggingface/hub"
DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/when2tool_single_hop_probe_split.v1.json"
)
MANIFEST_ROOT = PROJECT_ROOT / "data/manifests"
DEFAULT_PREDECESSOR_MANIFEST_PATH = (
    PROJECT_ROOT / DEFAULT_PREDECESSOR_MANIFEST_RELATIVE_PATH
)
DEFAULT_NOTICE_PATH = PROJECT_ROOT / DEFAULT_PROJECT_POLICY.notice_relative_path
DEFAULT_INDEX_PATH = PROJECT_ROOT / DEFAULT_INDEX_RELATIVE_PATH
INDEX_ROOT = PROJECT_ROOT / "data/processed/when2tool"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-register and verify a label-blind environment holdout for "
            "the pinned When2Tool single-hop train source."
        )
    )
    parser.add_argument(
        "command",
        choices=("write-manifest", "prepare", "verify"),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Resolve the already pinned source from the local Hub cache only.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument(
        "--predecessor-manifest",
        type=Path,
        default=DEFAULT_PREDECESSOR_MANIFEST_PATH,
    )
    parser.add_argument("--notice", type=Path, default=DEFAULT_NOTICE_PATH)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    return parser


def _validate_cli_paths(args: argparse.Namespace) -> None:
    paths = {
        "manifest": args.manifest.resolve(),
        "predecessor_manifest": args.predecessor_manifest.resolve(),
        "notice": args.notice.resolve(),
        "index": args.index.resolve(),
    }
    if len(set(paths.values())) != len(paths):
        raise ProbeSplitManifestError(
            "manifest, predecessor manifest, notice, and index paths must be distinct"
        )
    output_roots = {
        "manifest": MANIFEST_ROOT.resolve(),
        "index": INDEX_ROOT.resolve(),
    }
    for label, root in output_roots.items():
        path = paths[label]
        if path == root or not path.is_relative_to(root):
            raise ProbeSplitManifestError(
                f"{label} path must resolve below {root}"
            )


def main() -> int:
    args = build_parser().parse_args()
    _validate_cli_paths(args)
    verified = download_verified_source(
        args.cache_dir,
        source=DEFAULT_SOURCE,
        offline=args.offline,
    )
    verify_project_notice(args.notice)
    tasks = load_tasks_from_parquet(
        verified.train_path,
        expected_rows=DEFAULT_SOURCE.expected_rows,
    )
    smoke_hashes, predecessor_manifest_sha256 = load_and_verify_smoke_rows(
        args.predecessor_manifest,
        tasks,
    )
    prepared = build_prepared_probe_split(
        tasks,
        smoke_hashes=smoke_hashes,
        predecessor_manifest_sha256=predecessor_manifest_sha256,
    )

    if args.command == "write-manifest":
        write_probe_split_manifest(args.manifest, prepared.manifest)
    elif args.command == "prepare":
        prepare_probe_split_index(
            prepared,
            manifest_path=args.manifest,
            index_path=args.index,
        )
    else:
        verify_probe_split_index_file(
            prepared,
            manifest_path=args.manifest,
            index_path=args.index,
        )

    assignment = prepared.manifest["independent_track"]["assignment"]
    holdout = prepared.manifest["independent_track"]["environment_holdout"]
    selected_fold = holdout["selected_validation_fold"]
    report = {
        "assignment_sha256": assignment["assignment_sha256"],
        "command": args.command,
        "full_rows_semantic_sha256": prepared.manifest["source"][
            "full_rows_semantic_sha256"
        ],
        "index_path": str(args.index),
        "index_sha256": prepared.manifest["processed_index"]["sha256"],
        "manifest_path": str(args.manifest),
        "offline": args.offline,
        "probe_training_allowed": prepared.manifest["readiness"][
            "probe_training_allowed"
        ],
        "selected_validation_environments": holdout["folds"][selected_fold][
            "environments"
        ],
        "split_counts": assignment["split_counts"],
        "status": "success",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
