#!/usr/bin/env python3
"""Author or verify the fixed raw-free Phase 1-H attempt-1 failure record."""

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
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: inspect only the fixed preserved local attempt.",
    )
    return parser


def _load_api():
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import probe_training_failure

    return probe_training_failure


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every probe-failure evidence command requires --offline")
    try:
        api = _load_api()
        if args.command == "author":
            result = api.author_failure_evidence(PROJECT_ROOT)
        else:
            result = api.verify_failure_evidence(PROJECT_ROOT)
    except Exception as error:
        error_type = getattr(locals().get("api"), "ProbeTrainingFailureEvidenceError", ())
        if error_type and isinstance(error, error_type):
            parser.error(str(error))
        raise
    summary = {
        "artifact_namespace": api.ARTIFACT_NAMESPACE,
        "candidate_marker_modified": False,
        "command": args.command,
        "failure_evidence_file_sha256": result.file_sha256,
        "failure_evidence_relative_path": api.FAILURE_EVIDENCE_RELATIVE_PATH,
        "failure_evidence_semantic_sha256": result.semantic_sha256,
        "failure_evidence_size_bytes": result.size_bytes,
        "marker_file_sha256": result.marker_file_sha256,
        "model_or_scaler_api_fit_called": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "prediction_or_project_metric_called": False,
        "status": "success",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
