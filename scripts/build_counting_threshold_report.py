#!/usr/bin/env python3
"""Build or verify deterministic CountingEnv threshold table and SVG."""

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
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.counting_threshold_report import build, verify

        summary = build() if args.command == "build" else verify()
        print(json.dumps({
            "action": "built" if args.command == "build" else "verified",
            "metric_evaluation_performed": False,
            "model_operation_performed": False,
            "status": "success",
            "threshold_selection_performed": False,
            **summary,
        }, sort_keys=True))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
