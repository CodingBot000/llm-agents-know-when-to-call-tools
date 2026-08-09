#!/usr/bin/env python3
"""Author or verify the official-test materialization v2 contract."""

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

from agent_tool_reliability.evaluation.probe_official_test_materialization_contract_v2 import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    OfficialTestMaterializationContractError,
    assert_authoring_git_boundary,
    assert_materialization_contract_matches,
    build_materialization_contract,
    capture_contract_implementation,
    capture_materialization_inputs,
    forbidden_author_imports_loaded,
    sha256_file,
    write_materialization_contract_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true", help="Required: fixed local inputs only.")
    return parser


def _build() -> dict[str, object]:
    forbidden_before = forbidden_author_imports_loaded()
    if forbidden_before:
        raise OfficialTestMaterializationContractError("forbidden imports already loaded: " + ", ".join(forbidden_before))
    implementation_before = capture_contract_implementation(PROJECT_ROOT)
    inputs = capture_materialization_inputs(PROJECT_ROOT)
    value = build_materialization_contract(input_anchors=inputs, implementation=implementation_before)
    if capture_contract_implementation(PROJECT_ROOT) != implementation_before:
        raise OfficialTestMaterializationContractError("implementation changed during derivation")
    forbidden_after = forbidden_author_imports_loaded()
    if forbidden_after:
        raise OfficialTestMaterializationContractError("derivation imported forbidden packages: " + ", ".join(forbidden_after))
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    destination = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    try:
        if args.command == "author":
            assert_authoring_git_boundary(PROJECT_ROOT)
        value = _build()
        if args.command == "author":
            action = write_materialization_contract_atomic(value, project_root=PROJECT_ROOT)
        else:
            assert_materialization_contract_matches(destination, value, project_root=PROJECT_ROOT)
            action = "verified"
    except OfficialTestMaterializationContractError as error:
        parser.error(str(error))
    print(json.dumps({
        "action": action,
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "command": args.command,
        "contract_path": CONTRACT_RELATIVE_PATH,
        "contract_sha256": sha256_file(destination),
        "feature_materialization_executed": False,
        "label_materialization_executed": False,
        "model_or_tokenizer_loaded": False,
        "network_accessed": False,
        "official_test_metric_or_performance_observed": False,
        "offline": True,
        "prediction_or_metric_computed": False,
        "source_index_rows_read_for_raw_free_plan_derivation": True,
        "status": "success",
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
