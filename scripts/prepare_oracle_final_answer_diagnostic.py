#!/usr/bin/env python3
"""Author or verify the bounded oracle-route final-answer contract."""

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
        parser.error("every final-answer contract command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.oracle_final_answer_contract import (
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
                "final_answer_generation_performed": False,
                "model_or_tokenizer_loaded": False,
                "planned_implementation_file_count": len(PLANNED_IMPLEMENTATION_FILES),
                "semantic_sha256": value["semantic_sha256"],
                "source_row_values_read": 0,
                "status": "success",
                "task_count": len(SELECTED_TASK_IDS),
                "tool_executed": False,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
