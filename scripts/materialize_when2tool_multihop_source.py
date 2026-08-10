#!/usr/bin/env python3
"""Acquire and index the fixed When2Tool multi-hop source exactly once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation.when2tool_multihop_source import (  # noqa: E402
    MultiHopSourceError,
    SourcePaths,
    inspect_state,
    run_production_transaction,
    verify_production_artifacts,
    verify_production_context,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "index", "verify"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-source-access", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"verify-input", "verify"} and not args.offline:
        parser.error(f"{args.command} requires --offline")
    if args.command == "index" and args.offline:
        parser.error("index is the sole online command and rejects --offline")
    if args.command == "index" and not args.confirm_source_access:
        parser.error("index requires --confirm-source-access")
    if args.command != "index" and args.confirm_source_access:
        parser.error("--confirm-source-access is allowed only for index")
    try:
        if args.command == "verify-input":
            context = verify_production_context(require_clean=True)
            decision = inspect_state(
                paths=SourcePaths.production(), policy=context.policy
            )
            result = {
                "action": "verified-input",
                "contract_sha256": context.contract_file_sha256,
                "execution_files_sha256": context.execution[
                    "execution_files_sha256"
                ],
                "network_performed": False,
                "probe_or_model_loaded": False,
                "probe_score_or_performance_metric_computed": False,
                "resume_action": decision.action,
                "row_values_read": False,
                "tool_or_model_executed": False,
            }
        elif args.command == "index":
            context = verify_production_context(require_clean=True)
            summary = run_production_transaction(context)
            result = {
                "action": summary.action,
                "manifest_file_sha256": summary.manifest_file_sha256,
                "manifest_semantic_sha256": summary.manifest_semantic_sha256,
                "network_performed": summary.network_performed,
                "probe_or_model_loaded": False,
                "probe_score_or_performance_metric_computed": False,
                "row_values_read": summary.row_values_read,
                "test_rows": summary.test_rows,
                "tool_or_model_executed": False,
                "train_rows": summary.train_rows,
            }
        else:
            summary = verify_production_artifacts()
            result = {
                "action": "verified",
                "manifest_file_sha256": summary.manifest_file_sha256,
                "manifest_semantic_sha256": summary.manifest_semantic_sha256,
                "network_performed": False,
                "probe_or_model_loaded": False,
                "probe_score_or_performance_metric_computed": False,
                "row_values_read": False,
                "test_rows": summary.test_rows,
                "tool_or_model_executed": False,
                "train_rows": summary.train_rows,
            }
    except MultiHopSourceError as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
