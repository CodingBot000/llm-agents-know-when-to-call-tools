#!/usr/bin/env python3
"""Run or verify the frozen probe/native/prompt validation comparison."""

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
FIXED_ENV = {
    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "17", "VECLIB_MAXIMUM_THREADS": "1",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "compare", "verify", "strict-replay"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-comparison", action="store_true")
    return parser


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import three_router_comparison
    return three_router_comparison


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.command == "compare":
        if not args.confirm_comparison:
            parser.error("compare requires --confirm-comparison")
    elif args.confirm_comparison:
        parser.error("--confirm-comparison is valid only for compare")
    observed = {name: os.environ.get(name) for name in FIXED_ENV}
    if observed != FIXED_ENV:
        parser.error(f"fixed environment differs: {observed}")
    try:
        api = _load_api()
        if args.command == "verify-input":
            api.verify_input_anchors(require_clean=True)
            payload = {
                "action": "verified-input",
                "binary_label_count": 167,
                "fit_or_refit_performed": False,
                "metric_evaluation_performed": False,
                "native_or_prompt_regeneration_performed": False,
                "official_test_rows_accessed": False,
                "probe_prediction_recomputed": False,
                "resume_action": api.inspect_state(api.ComparisonPaths.production()),
                "row_join_performed": False,
                "status": "success",
                "tool_execution_performed": False,
            }
        else:
            summary = (
                api.run_production_transaction() if args.command == "compare"
                else api.verify_outputs() if args.command == "verify"
                else api.strict_replay()
            )
            payload = asdict(summary)
            payload["official_test_rows_accessed"] = False
            payload["status"] = "success"
        print(json.dumps(payload, sort_keys=True))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
