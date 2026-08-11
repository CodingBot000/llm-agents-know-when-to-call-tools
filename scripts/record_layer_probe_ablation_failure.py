#!/usr/bin/env python3
"""Author or verify the raw-free Phase 12 terminal failure evidence."""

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
        parser.error("every failure-evidence command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.layer_probe_ablation_failure import (
            FAILURE_EVIDENCE_RELATIVE_PATH,
            build_failure_evidence,
            verify_failure_evidence_file,
            write_failure_evidence,
        )

        if arguments.command == "author":
            write_failure_evidence()
            value = verify_failure_evidence_file()
            action = "authored"
        else:
            value = verify_failure_evidence_file()
            action = "verified"
        print(
            json.dumps(
                {
                    "action": action,
                    "candidate_or_final_bytes_modified": False,
                    "failure_evidence": FAILURE_EVIDENCE_RELATIVE_PATH,
                    "metric_values_read_or_interpreted": False,
                    "numeric_tensor_decoded": False,
                    "production_command_retried": False,
                    "result_claim_accepted": False,
                    "semantic_sha256": value["semantic_sha256"],
                    "status": "success",
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
