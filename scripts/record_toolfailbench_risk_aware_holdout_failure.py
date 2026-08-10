#!/usr/bin/env python3
"""Author or verify the fixed Phase 9 materialization failure evidence."""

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
        toolfailbench_risk_aware_holdout_failure,
    )

    return toolfailbench_risk_aware_holdout_failure


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every failure-evidence command requires --offline")
    api = _load_api()
    try:
        result = (
            api.author_failure_evidence()
            if args.command == "author"
            else api.verify_failure_evidence()
        )
    except api.ToolFailBenchRiskAwareHoldoutFailureError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "action": args.command,
                "candidate_modified": False,
                "failure_evidence_file_sha256": result.file_sha256,
                "failure_evidence_semantic_sha256": result.semantic_sha256,
                "failure_evidence_size_bytes": result.size_bytes,
                "generation_or_feature_forward_performed": False,
                "marker_file_sha256": result.marker_file_sha256,
                "metric_computed": False,
                "official_test_accessed": False,
                "report_file_sha256": result.report_file_sha256,
                "tensor_file_sha256": result.tensor_file_sha256,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
