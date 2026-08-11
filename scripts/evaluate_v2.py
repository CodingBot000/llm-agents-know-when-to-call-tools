#!/usr/bin/env python3
"""Build, verify, or list the read-only unified evaluation catalog v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "list"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.unified_eval_harness_v2 import (
            SOURCE_SPECS,
            verify_catalog,
            write_catalog,
        )

        if args.command == "build":
            outputs = write_catalog()
            action = "built"
        elif args.command == "verify":
            outputs = verify_catalog()
            action = "verified"
        else:
            outputs = ()
            action = "listed"
        print(json.dumps({
            "action": action,
            "aggregate_metric_algebra_validated": args.command != "list",
            "experiment_ids": [item["experiment_id"] for item in SOURCE_SPECS],
            "model_prediction_fit_or_tool_operation_performed": False,
            "new_performance_metric_computed": False,
            "outputs": [
                path.relative_to(PROJECT_ROOT).as_posix() for path in outputs
            ],
            "policy_prompt_threshold_or_winner_selected": False,
            "source_count": len(SOURCE_SPECS),
            "status": "success",
        }, sort_keys=True, separators=(",", ":")))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
