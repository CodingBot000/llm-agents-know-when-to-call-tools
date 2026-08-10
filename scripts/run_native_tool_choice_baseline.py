#!/usr/bin/env python3
"""Run and verify the fixed Phase 2 native tool-choice validation baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "run", "verify"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-generation", action="store_true")
    return parser


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.agent import native_tool_choice

    return native_tool_choice


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.command == "run":
        if not args.confirm_generation:
            parser.error("run requires --confirm-generation")
    elif args.confirm_generation:
        parser.error("--confirm-generation is valid only for run")
    try:
        api = _load_api()
        if args.command == "verify-input":
            context = api.verify_production_context(require_clean=True)
            paths = api.NativeToolChoicePaths.production()
            action = api.inspect_resume(paths)
            overall = api.EXPECTED_VALIDATION
            payload = {
                "action": "verified-input",
                "assigned_count": overall["assigned_count"],
                "binary_valid_count": overall["binary_valid_count"],
                "generation_performed": False,
                "metric_evaluation_performed": False,
                "official_test_rows_accessed": False,
                "resume_action": action,
                "status": "success",
                "tool_execution_performed": False,
                "tokenized_input_rows": len(context.tokenized_inputs),
            }
        elif args.command == "run":
            summary = api.run_production_transaction()
            payload = {
                "action": summary.action,
                "assigned_count": summary.assigned_count,
                "evaluable_count": summary.evaluable_count,
                "evidence_file_sha256": summary.evidence_file_sha256,
                "evidence_semantic_sha256": summary.evidence_semantic_sha256,
                "generation_performed": summary.generation_performed,
                "metric_evaluation_performed": summary.metric_evaluation_performed,
                "official_test_rows_accessed": False,
                "report_file_sha256": summary.report_file_sha256,
                "report_semantic_sha256": summary.report_semantic_sha256,
                "status": "success",
                "tool_execution_performed": summary.tool_execution_performed,
            }
        else:
            summary = api.verify_production_outputs()
            payload = {
                "action": summary.action,
                "assigned_count": summary.assigned_count,
                "evaluable_count": summary.evaluable_count,
                "evidence_file_sha256": summary.evidence_file_sha256,
                "evidence_semantic_sha256": summary.evidence_semantic_sha256,
                "generation_performed": False,
                "metric_evaluation_performed": False,
                "official_test_rows_accessed": False,
                "report_file_sha256": summary.report_file_sha256,
                "report_semantic_sha256": summary.report_semantic_sha256,
                "status": "success",
                "tool_execution_performed": False,
            }
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
