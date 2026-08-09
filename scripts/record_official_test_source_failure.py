#!/usr/bin/env python3
"""Author or verify the fixed raw-free official source-attempt failure record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true")
    return parser


def _load_api():
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import (
        probe_official_test_source_failure,
    )

    return probe_official_test_source_failure


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("source-failure evidence commands require --offline")
    try:
        api = _load_api()
        result = (
            api.author_failure_evidence()
            if args.command == "author"
            else api.verify_failure_evidence()
        )
    except Exception as error:
        error_type = getattr(
            locals().get("api"), "OfficialTestSourceFailureError", ()
        )
        if error_type and isinstance(error, error_type):
            parser.error(str(error))
        raise
    print(
        json.dumps(
            {
                "artifact_namespace": api.ARTIFACT_NAMESPACE,
                "command": args.command,
                "evidence_file_sha256": result.evidence_file_sha256,
                "evidence_relative_path": api.EVIDENCE_RELATIVE_PATH,
                "evidence_semantic_sha256": result.evidence_semantic_sha256,
                "evidence_size_bytes": result.evidence_size_bytes,
                "fit_prediction_or_metric_performed": False,
                "marker_file_sha256": result.marker_file_sha256,
                "marker_modified": False,
                "network_or_row_access_performed_by_recorder": False,
                "offline": True,
                "same_version_retry_performed": False,
                "status": "success",
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
