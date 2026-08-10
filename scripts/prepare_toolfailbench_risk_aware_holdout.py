#!/usr/bin/env python3
"""Author or verify the Phase 9 ToolFailBench risk-aware holdout contract."""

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
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.toolfailbench_risk_aware_holdout_contract import (
            author_contract,
            verify_contract_file,
        )

        result = (
            author_contract() if args.command == "author" else verify_contract_file()
        )
        print(
            json.dumps(
                {
                    "action": "authored" if args.command == "author" else "verified",
                    **result,
                    "holdout_model_output_observed": False,
                    "metric_computed": False,
                    "probe_fit_or_refit_performed": False,
                    "status": "success",
                    "tool_execution_performed": False,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
