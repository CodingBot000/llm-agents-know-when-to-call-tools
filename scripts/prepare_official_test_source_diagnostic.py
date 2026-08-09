#!/usr/bin/env python3
"""Author or verify the no-network official-test source diagnostic contract."""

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

from agent_tool_reliability.evaluation.probe_official_test_source_diagnostic_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    OfficialTestSourceDiagnosticContractError,
    assert_source_diagnostic_contract_matches,
    build_source_diagnostic_contract,
    capture_contract_implementation,
    require_fixed_project_path,
    sha256_file,
    verify_source_diagnostic_inputs,
    write_source_diagnostic_contract_atomic,
)


DEFAULT_CONTRACT = PROJECT_ROOT / CONTRACT_RELATIVE_PATH


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-contract", "verify-contract"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: inspect only fixed local predecessor evidence.",
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    return parser


def _build_contract() -> dict[str, object]:
    before = capture_contract_implementation()
    inputs = verify_source_diagnostic_inputs(project_root=PROJECT_ROOT)
    contract = build_source_diagnostic_contract(
        input_anchors=inputs,
        implementation=before,
    )
    after = capture_contract_implementation()
    if before != after:
        raise OfficialTestSourceDiagnosticContractError(
            "contract implementation changed during derivation"
        )
    return contract


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every source-diagnostic contract command requires --offline")
    try:
        require_fixed_project_path(
            args.contract,
            expected_relative_path=CONTRACT_RELATIVE_PATH,
            label="source diagnostic contract",
        )
        contract = _build_contract()
        if args.command == "write-contract":
            write_source_diagnostic_contract_atomic(args.contract, contract)
        else:
            assert_source_diagnostic_contract_matches(args.contract, contract)
    except OfficialTestSourceDiagnosticContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "command": args.command,
                "contract_path": str(args.contract),
                "contract_sha256": sha256_file(args.contract),
                "huggingface_hub_imported": False,
                "network_accessed": False,
                "official_test_row_values_read": False,
                "offline": True,
                "parquet_or_dataset_loader_imported": False,
                "prediction_fit_or_metric_called": False,
                "status": "success",
                "subprocess_executed": False,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
