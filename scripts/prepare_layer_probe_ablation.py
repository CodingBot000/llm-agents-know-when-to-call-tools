#!/usr/bin/env python3
"""Author or verify the Phase 12 single-layer probe ablation contract."""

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
    parser.add_argument("command", choices=("write-contract", "verify-contract"))
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.offline:
        parser.error("every command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.layer_probe_ablation_contract import (
            contract_summary,
            verify_contract_file,
            write_contract,
        )

        if arguments.command == "write-contract":
            write_contract()
            value = verify_contract_file()
            action = "written"
        else:
            value = verify_contract_file()
            action = "verified"
        summary = contract_summary(value)
        summary["action"] = action
        print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
