#!/usr/bin/env python3
"""Run or verify the fixed CountingEnv routing-success pilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
_FIXED_ENV = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "run", "verify", "strict-replay"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-run", action="store_true")
    return parser


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.agent import counting_routing_pilot

    return counting_routing_pilot


def main(argv: Sequence[str] | None = None, *, api_loader: Any = _load_api) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.command == "run" and not args.confirm_run:
        parser.error("run requires --confirm-run")
    if args.command != "run" and args.confirm_run:
        parser.error("--confirm-run is allowed only for run")
    observed = {name: os.environ.get(name) for name in _FIXED_ENV}
    if observed != _FIXED_ENV:
        parser.error(f"fixed environment differs: {observed}")
    try:
        api = api_loader()
        if args.command == "verify-input":
            context = api.verify_production_context(require_clean=True)
            value = {
                "action": "verified-input",
                "assigned_count": len(context.rows),
                "action_generation_performed": False,
                "tool_execution_performed": False,
                "metric_evaluation_performed": False,
                "strict_replay_performed": False,
                "official_test_rows_accessed": False,
                "status": "success",
            }
        elif args.command == "run":
            context = api.verify_production_context(require_clean=True)
            value = {"status": "success", **asdict(api.run_production_transaction(context))}
        elif args.command == "verify":
            value = {"status": "success", **asdict(api.verify_outputs())}
        else:
            value = {"status": "success", **asdict(api.strict_replay())}
        print(json.dumps(value, sort_keys=True))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
