#!/usr/bin/env python3
"""Author or verify the official-test HTTP transport preflight contract."""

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

from agent_tool_reliability.evaluation.probe_official_test_source_http_preflight_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    OfficialTestSourceHttpPreflightContractError,
    assert_http_preflight_contract_matches,
    build_http_preflight_contract,
    capture_contract_implementation,
    require_fixed_project_path,
    sha256_file,
    verify_http_preflight_inputs,
    write_http_preflight_contract_atomic,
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
    inputs = verify_http_preflight_inputs(project_root=PROJECT_ROOT)
    value = build_http_preflight_contract(
        input_anchors=inputs,
        implementation=before,
    )
    after = capture_contract_implementation()
    if before != after:
        raise OfficialTestSourceHttpPreflightContractError(
            "HTTP preflight contract implementation changed during derivation"
        )
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every HTTP preflight contract command requires --offline")
    try:
        require_fixed_project_path(
            args.contract,
            expected_relative_path=CONTRACT_RELATIVE_PATH,
            label="HTTP preflight contract",
        )
        value = _build_contract()
        if args.command == "write-contract":
            write_http_preflight_contract_atomic(args.contract, value)
        else:
            assert_http_preflight_contract_matches(args.contract, value)
    except OfficialTestSourceHttpPreflightContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "command": args.command,
                "contract_path": str(args.contract),
                "contract_sha256": sha256_file(args.contract),
                "dependency_graph_changed": False,
                "huggingface_hub_imported": False,
                "network_or_download_performed": False,
                "official_test_row_values_read": False,
                "offline": True,
                "parquet_or_row_parser_imported": False,
                "preflight_result_observed": False,
                "source_index_or_downstream_stage_started": False,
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
