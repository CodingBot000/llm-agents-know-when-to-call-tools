#!/usr/bin/env python3
"""Author or verify the offline BFCL confirmation-source contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation.bfcl_confirmation_source_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    BFCLConfirmationSourceContractError,
    CONTRACT_RELATIVE_PATH,
    author_contract,
    load_and_validate_contract,
    require_fixed_contract_path,
    sha256_file,
    write_contract_atomic,
)


CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-contract", "verify-contract"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every contract command requires --offline")
    try:
        require_fixed_contract_path(args.contract)
        if args.command == "write-contract":
            value = author_contract()
            write_contract_atomic(args.contract, value)
        else:
            value = load_and_validate_contract(args.contract)
    except BFCLConfirmationSourceContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "command": args.command,
                "confirmation_metric_observed": False,
                "contract_path": CONTRACT_RELATIVE_PATH,
                "contract_sha256": sha256_file(CONTRACT_PATH),
                "model_prompt_or_probe_executed": False,
                "remote_task_file_bodies_read": False,
                "remote_task_row_values_read": False,
                "source_selection_ids_computed": False,
                "status": "success",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
