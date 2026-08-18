#!/usr/bin/env python3
"""Author or verify the Phase 13 agent-event to trace adapter contract."""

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
        parser.error("every agent-trace adapter contract command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.observability.agent_trace_adapter_contract import (
            CONTRACT_RELATIVE_PATH,
            EVENT_FIELDS,
            PLANNED_IMPLEMENTATION_FILES,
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
                "event_field_count": len(EVENT_FIELDS),
                "existing_local_trace_rows_read": 0,
                "model_or_agent_invoked": False,
                "performance_metric_computed": False,
                "planned_implementation_file_count": len(
                    PLANNED_IMPLEMENTATION_FILES
                ),
                "production_trace_written": False,
                "semantic_sha256": value["semantic_sha256"],
                "status": "success",
                "tool_executed": False,
                "workflow_invoked": False,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
