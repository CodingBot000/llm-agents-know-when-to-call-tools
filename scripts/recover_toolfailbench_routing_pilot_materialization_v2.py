#!/usr/bin/env python3
"""Verify or publish the ToolFailBench materialization recovery v2."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "recover", "verify"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-recovery", action="store_true")
    return parser


def _load_api():
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.agent import toolfailbench_routing_pilot_recovery_v2

    return toolfailbench_routing_pilot_recovery_v2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every recovery command requires --offline")
    if args.command == "recover" and not args.confirm_recovery:
        parser.error("recover requires --confirm-recovery")
    if args.command != "recover" and args.confirm_recovery:
        parser.error("--confirm-recovery is allowed only for recover")
    api = _load_api()
    try:
        if args.command == "verify-input":
            context = api.verify_recovery_input(require_clean=True)
            action = api.inspect_recovery_state()
            value = {
                "action": "verified-input",
                "contract_file_sha256": context.contract_file_sha256,
                "evidence_file_sha256": None,
                "evidence_semantic_sha256": None,
                "execution_files_sha256": context.execution["files_sha256"],
                "source_candidate_read": True,
                "full_candidate_verified": False,
                "resume_action": action,
            }
        else:
            result = (
                api.run_production_recovery()
                if args.command == "recover"
                else api.verify_production_recovery()
            )
            value = asdict(result)
    except api.ToolFailBenchRecoveryError as error:
        parser.error(str(error))
    value.update(
        {
            "generation_performed": False,
            "feature_forward_performed": False,
            "prediction_or_metric_computed": False,
            "probe_fit_or_refit_performed": False,
            "tool_execution_performed": False,
        }
    )
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
