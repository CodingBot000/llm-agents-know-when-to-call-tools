#!/usr/bin/env python3
"""Author or verify the failure-informed CountingEnv threshold-sweep v2 contract."""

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
        from agent_tool_reliability.evaluation.counting_threshold_sweep_contract_v2 import author, verify

        value = author() if args.command == "author" else verify()
        print(json.dumps({
            "action": "authored" if args.command == "author" else "verified",
            "metric_evaluation_performed": False,
            "model_generation_performed": False,
            "official_test_rows_accessed": False,
            "probability_replay_performed": False,
            "semantic_sha256": value["semantic_sha256"],
            "status": "success",
            "tool_execution_performed": False,
            "v1_retry_performed": False,
        }, sort_keys=True))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
