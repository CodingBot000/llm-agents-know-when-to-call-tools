#!/usr/bin/env python3
"""Record or verify the preserved official-test materialization v2 failure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.offline:
        parser.error("every command requires --offline")
    from agent_tool_reliability.evaluation.probe_official_test_materialization_failure_v2 import (
        EVIDENCE_RELATIVE_PATH,
        MaterializationFailureV2Error,
        sha256_file,
        verify_evidence,
        write_evidence,
    )
    try:
        action = write_evidence(PROJECT_ROOT) if args.command == "author" else "verified"
        value = verify_evidence(PROJECT_ROOT)
    except MaterializationFailureV2Error as error:
        parser.error(str(error))
    path = PROJECT_ROOT / EVIDENCE_RELATIVE_PATH
    print(json.dumps({
        "action": action,
        "command": args.command,
        "evidence_sha256": sha256_file(path),
        "outcome": value["outcome"]["kind"],
        "same_version_retry_allowed": False,
        "status": "success",
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
