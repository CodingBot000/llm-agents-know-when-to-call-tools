#!/usr/bin/env python3
"""Author or verify the official-test materialization v3 adapter contract."""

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

from agent_tool_reliability.evaluation.probe_official_test_materialization_contract_v3 import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    OfficialTestMaterializationContractV3Error,
    assert_authoring_git_boundary,
    assert_materialization_v3_contract_matches,
    build_materialization_v3_contract,
    capture_contract_implementation,
    capture_materialization_v3_inputs,
    forbidden_author_imports_loaded,
    sha256_file,
    write_materialization_v3_contract_atomic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true")
    return parser


def _build() -> dict[str, object]:
    forbidden_before = forbidden_author_imports_loaded()
    if forbidden_before:
        raise OfficialTestMaterializationContractV3Error(
            "forbidden imports already loaded: " + ", ".join(forbidden_before)
        )
    implementation = capture_contract_implementation(PROJECT_ROOT)
    inputs = capture_materialization_v3_inputs(PROJECT_ROOT)
    value = build_materialization_v3_contract(
        input_anchors=inputs,
        implementation=implementation,
    )
    if capture_contract_implementation(PROJECT_ROOT) != implementation:
        raise OfficialTestMaterializationContractV3Error(
            "implementation changed during derivation"
        )
    forbidden_after = forbidden_author_imports_loaded()
    if forbidden_after:
        raise OfficialTestMaterializationContractV3Error(
            "derivation imported forbidden packages: " + ", ".join(forbidden_after)
        )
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
            action = write_materialization_v3_contract_atomic(
                value, project_root=PROJECT_ROOT
            )
        else:
            assert_materialization_v3_contract_matches(
                destination, value, project_root=PROJECT_ROOT
            )
            action = "verified"
    except OfficialTestMaterializationContractV3Error as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "action": action,
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "command": args.command,
                "contract_path": CONTRACT_RELATIVE_PATH,
                "contract_sha256": sha256_file(destination),
                "id_adapter_executed": False,
                "label_or_feature_materialization_executed": False,
                "model_or_tokenizer_loaded": False,
                "official_test_metric_or_performance_observed": False,
                "prediction_or_metric_computed": False,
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
