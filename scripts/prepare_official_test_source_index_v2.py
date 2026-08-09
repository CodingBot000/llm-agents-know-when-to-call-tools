#!/usr/bin/env python3
"""Author or verify the offline official-test source-index v2 contract."""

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

from agent_tool_reliability.evaluation.probe_official_test_source_index_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    OfficialTestSourceIndexContractError,
    assert_source_index_contract_matches,
    build_source_index_contract,
    capture_contract_implementation,
    capture_source_index_inputs,
    forbidden_author_imports_loaded,
    sha256_file,
    write_source_index_contract_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: inspect only fixed local predecessor artifacts.",
    )
    return parser


def _build_contract() -> dict[str, object]:
    forbidden_before = forbidden_author_imports_loaded()
    if forbidden_before:
        raise OfficialTestSourceIndexContractError(
            "forbidden author imports were already loaded: "
            + ", ".join(forbidden_before)
        )
    implementation_before = capture_contract_implementation(PROJECT_ROOT)
    inputs = capture_source_index_inputs(PROJECT_ROOT)
    value = build_source_index_contract(
        input_anchors=inputs,
        implementation=implementation_before,
    )
    implementation_after = capture_contract_implementation(PROJECT_ROOT)
    if implementation_before != implementation_after:
        raise OfficialTestSourceIndexContractError(
            "source-index contract implementation changed during derivation"
        )
    forbidden_after = forbidden_author_imports_loaded()
    if forbidden_after:
        raise OfficialTestSourceIndexContractError(
            "contract derivation imported forbidden packages: "
            + ", ".join(forbidden_after)
        )
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every source-index contract command requires --offline")
    destination = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    try:
        value = _build_contract()
        if args.command == "author":
            action = write_source_index_contract_atomic(
                value,
                project_root=PROJECT_ROOT,
            )
        else:
            assert_source_index_contract_matches(
                destination,
                value,
                project_root=PROJECT_ROOT,
            )
            action = "verified"
    except OfficialTestSourceIndexContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "action": action,
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "blob_bytes_read_for_sha256_only": True,
                "command": args.command,
                "contract_path": CONTRACT_RELATIVE_PATH,
                "contract_sha256": sha256_file(destination),
                "network_or_subprocess_executed": False,
                "official_test_metric_or_performance_observed": False,
                "official_test_row_values_read": False,
                "offline": True,
                "parquet_opened": False,
                "pyarrow_or_row_parser_imported": False,
                "source_index_built": False,
                "status": "success",
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
