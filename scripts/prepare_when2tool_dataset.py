"""Download, derive, materialize, or verify the pinned When2Tool smoke data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_tool_reliability.datasets.preparation import (
    DEFAULT_PROJECT_POLICY,
    DEFAULT_SOURCE,
    PROCESSED_RELATIVE_PATH,
    build_prepared_dataset,
    download_verified_source,
    prepare_processed_artifact,
    verify_prepared_artifact,
    verify_project_notice,
    write_manifest_atomic,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data/cache/huggingface/hub"
DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/when2tool_calculator_train_12.v1.json"
)
DEFAULT_NOTICE_PATH = PROJECT_ROOT / DEFAULT_PROJECT_POLICY.notice_relative_path
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / PROCESSED_RELATIVE_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare the fixed-revision When2Tool Calculator smoke subset."
    )
    parser.add_argument(
        "command",
        choices=("download", "write-manifest", "prepare", "verify"),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Resolve source files from the local Hugging Face cache only.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--notice", type=Path, default=DEFAULT_NOTICE_PATH)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_PATH)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    verified = download_verified_source(
        args.cache_dir,
        source=DEFAULT_SOURCE,
        offline=args.offline,
    )

    if args.command == "download":
        prepared = None
    elif args.command == "write-manifest":
        verify_project_notice(args.notice)
        prepared = build_prepared_dataset(verified)
        write_manifest_atomic(args.manifest, prepared.manifest)
    elif args.command == "prepare":
        prepared = prepare_processed_artifact(
            verified,
            manifest_path=args.manifest,
            notice_path=args.notice,
            processed_path=args.processed,
        )
    else:
        prepared = verify_prepared_artifact(
            verified,
            manifest_path=args.manifest,
            notice_path=args.notice,
            processed_path=args.processed,
        )

    report: dict[str, object] = {
        "command": args.command,
        "dataset": DEFAULT_SOURCE.repo_id,
        "revision": DEFAULT_SOURCE.revision,
        "remote_metadata_verified": verified.remote_metadata_verified,
        "source_files": {
            path: str(local_path) for path, local_path in verified.file_paths.items()
        },
    }
    if prepared is not None:
        if args.command == "write-manifest":
            report["manifest_path"] = str(args.manifest)
        else:
            report["processed_path"] = str(args.processed)
        report["selected_ids"] = prepared.manifest["selection"]["selected_ids"]
        report["semantic_rows_sha256"] = prepared.manifest["selection"][
            "semantic_rows_sha256"
        ]
        report["processed_sha256"] = prepared.manifest["processed_artifact"]["sha256"]
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
