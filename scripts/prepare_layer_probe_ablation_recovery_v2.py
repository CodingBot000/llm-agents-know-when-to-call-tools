#!/usr/bin/env python3
"""Author or verify the Phase 12 verifier-only recovery v2 contract."""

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
        parser.error("every recovery-contract command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.layer_probe_ablation_recovery_contract_v2 import (
            CONTRACT_RELATIVE_PATH,
            PLANNED_RECOVERY_FILES,
            contract_file_sha256,
            verify_contract_file,
            write_contract,
        )

        if arguments.command == "author":
            write_contract()
            value = verify_contract_file()
            action = "authored"
        else:
            value = verify_contract_file()
            action = "verified"
        print(
            json.dumps(
                {
                    "action": action,
                    "contract_file_sha256": contract_file_sha256(),
                    "contract_semantic_sha256": value["semantic_sha256"],
                    "metric_values_read": False,
                    "numeric_tensor_decoded": False,
                    "output": CONTRACT_RELATIVE_PATH,
                    "planned_recovery_file_count": len(PLANNED_RECOVERY_FILES),
                    "production_command_retried": False,
                    "result_claim_accepted": False,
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
