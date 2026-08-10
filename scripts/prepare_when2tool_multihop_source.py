#!/usr/bin/env python3
"""Author or verify the fixed When2Tool multi-hop source contract."""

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

from agent_tool_reliability.evaluation.when2tool_multihop_source_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    MultiHopSourceContractError,
    author_contract,
    load_and_validate_contract,
    require_fixed_contract_path,
    sha256_file,
    write_contract_atomic,
)


CONTRACT_PATH = PROJECT_ROOT / CONTRACT_RELATIVE_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-contract", "verify-contract"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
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
    except MultiHopSourceContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "command": args.command,
                "contract_path": CONTRACT_RELATIVE_PATH,
                "contract_sha256": sha256_file(CONTRACT_PATH),
                "multi_hop_parquet_downloaded": False,
                "multi_hop_row_values_read": False,
                "network_performed": False,
                "probe_or_model_loaded": False,
                "probe_score_or_performance_metric_computed": False,
                "status": "success",
                "tool_or_model_executed": False,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
