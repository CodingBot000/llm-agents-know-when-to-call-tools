#!/usr/bin/env python3
"""Author or verify the bounded workflow-to-trace integration-smoke contract."""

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
        parser.error("every integration-smoke contract command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.observability.agent_trace_integration_smoke_contract import (
            CASE_ROLES,
            CONTRACT_RELATIVE_PATH,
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
                "adapter_invoked": False,
                "case_count": len(CASE_ROLES),
                "contract": CONTRACT_RELATIVE_PATH,
                "langgraph_imported_or_invoked": False,
                "model_or_probe_invoked": False,
                "planned_implementation_file_count": len(PLANNED_IMPLEMENTATION_FILES),
                "production_trace_written": False,
                "semantic_sha256": value["semantic_sha256"],
                "status": "success",
                "tool_executed": False,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
