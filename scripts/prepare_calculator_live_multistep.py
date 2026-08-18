#!/usr/bin/env python3
"""Author or verify the bounded CalculatorEnv live multi-step pilot contract."""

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
    arguments = parser.parse_args(argv)
    if not arguments.offline:
        parser.error("every calculator live contract command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.calculator_live_multistep_contract import (
            CONTRACT_RELATIVE_PATH,
            PLANNED_IMPLEMENTATION_FILES,
            SELECTED_TASK_IDS,
            author,
            verify,
        )

        value = author() if arguments.command == "author" else verify()
    except Exception as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "action": "authored" if arguments.command == "author" else "verified",
                "contract": CONTRACT_RELATIVE_PATH,
                "model_or_probe_inference_performed": False,
                "planned_implementation_file_count": len(PLANNED_IMPLEMENTATION_FILES),
                "prediction_or_probability_values_read": 0,
                "production_marker_or_result_created": False,
                "semantic_sha256": value["semantic_sha256"],
                "status": "success",
                "task_count": len(SELECTED_TASK_IDS),
                "tool_or_workflow_executed": False,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
