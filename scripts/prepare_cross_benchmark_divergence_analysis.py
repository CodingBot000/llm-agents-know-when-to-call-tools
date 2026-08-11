#!/usr/bin/env python3
"""Author or verify the raw-free cross-benchmark divergence contract."""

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
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.cross_benchmark_divergence_contract import (
            CONTRACT_RELATIVE_PATH,
            contract_file_sha256,
            verify_contract_file,
            write_contract,
        )

        if args.command == "write-contract":
            path = write_contract()
            action = "written"
            value = verify_contract_file()
        else:
            value = verify_contract_file()
            path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
            action = "verified"
        print(json.dumps({
            "action": action,
            "aggregate_source_validation_performed": True,
            "contract_file_sha256": contract_file_sha256(),
            "contract_semantic_sha256": value["semantic_sha256"],
            "cross_benchmark_decomposition_computed": False,
            "fit_prediction_or_tool_operation_performed": False,
            "new_policy_prompt_threshold_or_winner_selected": False,
            "output": path.relative_to(PROJECT_ROOT).as_posix(),
            "row_level_values_read": False,
            "source_count": len(value["sources"]),
            "status": "success",
        }, sort_keys=True, separators=(",", ":")))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
