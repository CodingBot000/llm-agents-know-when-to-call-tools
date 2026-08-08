#!/usr/bin/env python3
"""Author or verify the no-numeric Phase 1-H warning diagnostic contract."""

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

from agent_tool_reliability.evaluation.probe_warning_diagnostic_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    EXPECTED_IMPLEMENTATION_PATHS,
    ProbeWarningDiagnosticContractError,
    assert_probe_warning_diagnostic_contract_matches,
    assert_warning_diagnostic_contract_implementation_unchanged,
    build_probe_warning_diagnostic_contract,
    capture_warning_diagnostic_contract_implementation,
    require_fixed_project_path,
    verify_warning_diagnostic_inputs,
    write_probe_warning_diagnostic_contract_atomic,
)
from agent_tool_reliability.models.provenance import sha256_file  # noqa: E402


DEFAULT_CONTRACT = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
IMPLEMENTATION_PATHS = {
    relative_path: PROJECT_ROOT / relative_path
    for relative_path in EXPECTED_IMPLEMENTATION_PATHS
}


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
    implementation = capture_warning_diagnostic_contract_implementation(
        IMPLEMENTATION_PATHS
    )
    input_anchors = verify_warning_diagnostic_inputs(project_root=PROJECT_ROOT)
    contract = build_probe_warning_diagnostic_contract(
        input_anchors=input_anchors,
        implementation=implementation,
    )
    assert_warning_diagnostic_contract_implementation_unchanged(
        IMPLEMENTATION_PATHS, implementation
    )
    return contract


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every warning-diagnostic contract command requires --offline")
    try:
        require_fixed_project_path(
            args.contract,
            project_root=PROJECT_ROOT,
            expected_relative_path=CONTRACT_RELATIVE_PATH,
            label="warning diagnostic contract",
        )
        contract = _build_contract()
        if args.command == "write-contract":
            write_probe_warning_diagnostic_contract_atomic(args.contract, contract)
        else:
            assert_probe_warning_diagnostic_contract_matches(args.contract, contract)
    except ProbeWarningDiagnosticContractError as error:
        parser.error(str(error))
    summary = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "command": args.command,
        "contract_path": str(args.contract),
        "contract_sha256": sha256_file(args.contract),
        "feature_tensor_values_loaded": False,
        "model_or_scaler_api_fit_called": False,
        "network_accessed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "prediction_api_called": False,
        "project_metric_api_called": False,
        "status": "success",
        "subprocess_executed": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
