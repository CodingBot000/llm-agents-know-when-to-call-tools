#!/usr/bin/env python3
"""Author or verify the ToolFailBench recovered evaluation-v2 contract."""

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
        toolfailbench_routing_pilot_evaluation_v2_contract,
    )

    return toolfailbench_routing_pilot_evaluation_v2_contract


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every evaluation-v2 contract command requires --offline")
    api = _load_api()
    try:
        result = api.author_contract() if args.command == "author" else api.verify_contract_file()
    except api.ToolFailBenchEvaluationV2ContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "action": args.command,
                **result,
                "generation_performed": False,
                "metric_computed": False,
                "prediction_replayed": False,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
