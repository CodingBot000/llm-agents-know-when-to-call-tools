#!/usr/bin/env python3
"""Author or verify the warning-corrected oracle final-answer contract v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every v2 contract command requires --offline")
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    try:
        from agent_tool_reliability.evaluation.oracle_final_answer_contract_v2 import author, verify
        value = author() if args.command == "author" else verify()
    except Exception as error:
        parser.error(str(error))
    print(json.dumps({
        "action": "authored" if args.command == "author" else "verified",
        "behavior_policy_changed": False,
        "production_operation_performed": False,
        "semantic_sha256": value["semantic_sha256"],
        "status": "success",
        "tokenizers_parallelism": "false",
    }, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
