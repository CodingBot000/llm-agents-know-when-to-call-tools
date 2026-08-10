#!/usr/bin/env python3
"""Run or verify the fixed CountingEnv LangGraph workflow replay."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "run", "verify", "strict-replay"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-workflow", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.command == "run" and not args.confirm_workflow:
        parser.error("run requires --confirm-workflow")
    if args.command != "run" and args.confirm_workflow:
        parser.error("--confirm-workflow is allowed only for run")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation import counting_langgraph_workflow_artifacts as artifacts

        if args.command == "verify-input":
            value = artifacts.verify_production_input()
            payload = {
                "action": "verified-input",
                "assigned_count": value["assigned_count"],
                "dataset_fingerprint": value["dataset_fingerprint"],
                "execution_files_sha256": value["execution_files_sha256"],
                "graph_invocation_performed": False,
                "metric_evaluation_performed": False,
                "model_generation_performed": False,
                "official_test_rows_accessed": False,
                "resume_action": value["resume_action"],
                "status": "success",
                "threshold_or_model_selection_performed": False,
                "tool_execution_performed": False,
            }
        else:
            summary = (
                artifacts.run_production_transaction()
                if args.command == "run"
                else artifacts.verify_production_outputs()
                if args.command == "verify"
                else artifacts.strict_replay_production()
            )
            payload = {**asdict(summary), "status": "success"}
        print(json.dumps(payload, sort_keys=True))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
