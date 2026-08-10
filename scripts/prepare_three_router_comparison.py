#!/usr/bin/env python3
"""Author or verify the frozen probe/native/prompt comparison contract."""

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.three_router_comparison_contract import (
            CONTRACT_PATH,
            verify_contract,
            write_contract_atomic,
        )

        value = (
            write_contract_atomic(CONTRACT_PATH)
            if args.command == "author"
            else verify_contract(CONTRACT_PATH)
        )
        print(
            json.dumps(
                {
                    "action": "authored" if args.command == "author" else "verified",
                    "cross_router_join_performed": False,
                    "fit_or_refit_performed": False,
                    "metric_evaluation_performed": False,
                    "native_or_prompt_regeneration_performed": False,
                    "official_test_rows_accessed": False,
                    "semantic_sha256": value["semantic_sha256"],
                    "status": "success",
                    "tool_execution_performed": False,
                },
                sort_keys=True,
            )
        )
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
