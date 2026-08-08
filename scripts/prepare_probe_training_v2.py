#!/usr/bin/env python3
"""Author or verify the metadata-only Phase 1-H linear-probe v2 contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation.probe_training_contract_v2 import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    EXPECTED_IMPLEMENTATION_PATHS,
    PROBE_V1_PROJECT_RELATIVE_PATH,
    PROBE_V1_PYTHON_VERSION_RELATIVE_PATH,
    PROBE_V1_UV_LOCK_RELATIVE_PATH,
    PROBE_V2_PROJECT_RELATIVE_PATH,
    PROBE_V2_PYTHON_VERSION_RELATIVE_PATH,
    PROBE_V2_UV_LOCK_RELATIVE_PATH,
    ProbeTrainingV2ContractError,
    assert_probe_training_v2_contract_implementation_unchanged,
    assert_probe_training_v2_contract_matches,
    assert_probe_training_v2_output_state_clean,
    build_probe_training_v2_contract,
    capture_probe_training_v2_contract_implementation,
    capture_probe_v2_environment,
    require_fixed_project_path,
    verify_probe_training_v2_inputs,
    write_probe_training_v2_contract_atomic,
)
from agent_tool_reliability.models.provenance import sha256_file  # noqa: E402


DEFAULT_CONTRACT = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
DEFAULT_PROBE_V1_PROJECT = PROJECT_ROOT / PROBE_V1_PROJECT_RELATIVE_PATH
DEFAULT_PROBE_V1_UV_LOCK = PROJECT_ROOT / PROBE_V1_UV_LOCK_RELATIVE_PATH
DEFAULT_PROBE_V1_PYTHON_VERSION = (
    PROJECT_ROOT / PROBE_V1_PYTHON_VERSION_RELATIVE_PATH
)
DEFAULT_PROBE_V2_PROJECT = PROJECT_ROOT / PROBE_V2_PROJECT_RELATIVE_PATH
DEFAULT_PROBE_V2_UV_LOCK = PROJECT_ROOT / PROBE_V2_UV_LOCK_RELATIVE_PATH
DEFAULT_PROBE_V2_PYTHON_VERSION = (
    PROJECT_ROOT / PROBE_V2_PYTHON_VERSION_RELATIVE_PATH
)
IMPLEMENTATION_PATHS = {
    relative: PROJECT_ROOT / relative for relative in EXPECTED_IMPLEMENTATION_PATHS
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write-contract", "verify-contract"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: contract preparation may access only frozen local bytes.",
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument(
        "--probe-v1-project", type=Path, default=DEFAULT_PROBE_V1_PROJECT
    )
    parser.add_argument(
        "--probe-v1-uv-lock", type=Path, default=DEFAULT_PROBE_V1_UV_LOCK
    )
    parser.add_argument(
        "--probe-v1-python-version",
        type=Path,
        default=DEFAULT_PROBE_V1_PYTHON_VERSION,
    )
    parser.add_argument(
        "--probe-v2-project", type=Path, default=DEFAULT_PROBE_V2_PROJECT
    )
    parser.add_argument(
        "--probe-v2-uv-lock", type=Path, default=DEFAULT_PROBE_V2_UV_LOCK
    )
    parser.add_argument(
        "--probe-v2-python-version",
        type=Path,
        default=DEFAULT_PROBE_V2_PYTHON_VERSION,
    )
    return parser


def _validate_paths(args: argparse.Namespace) -> None:
    for path, relative, label in (
        (args.contract, CONTRACT_RELATIVE_PATH, "linear-probe v2 contract"),
        (
            args.probe_v1_project,
            PROBE_V1_PROJECT_RELATIVE_PATH,
            "probe v1 project",
        ),
        (
            args.probe_v1_uv_lock,
            PROBE_V1_UV_LOCK_RELATIVE_PATH,
            "probe v1 uv.lock",
        ),
        (
            args.probe_v1_python_version,
            PROBE_V1_PYTHON_VERSION_RELATIVE_PATH,
            "probe v1 Python pin",
        ),
        (
            args.probe_v2_project,
            PROBE_V2_PROJECT_RELATIVE_PATH,
            "probe v2 project",
        ),
        (
            args.probe_v2_uv_lock,
            PROBE_V2_UV_LOCK_RELATIVE_PATH,
            "probe v2 uv.lock",
        ),
        (
            args.probe_v2_python_version,
            PROBE_V2_PYTHON_VERSION_RELATIVE_PATH,
            "probe v2 Python pin",
        ),
    ):
        require_fixed_project_path(
            path,
            project_root=PROJECT_ROOT,
            expected_relative_path=relative,
            label=label,
        )


def _build_contract(args: argparse.Namespace) -> dict[str, object]:
    implementation = capture_probe_training_v2_contract_implementation(
        IMPLEMENTATION_PATHS
    )
    input_anchors = verify_probe_training_v2_inputs(project_root=PROJECT_ROOT)
    environment = capture_probe_v2_environment(
        v1_project_path=args.probe_v1_project,
        v1_uv_lock_path=args.probe_v1_uv_lock,
        v1_python_version_path=args.probe_v1_python_version,
        v2_project_path=args.probe_v2_project,
        v2_uv_lock_path=args.probe_v2_uv_lock,
        v2_python_version_path=args.probe_v2_python_version,
    )
    contract = build_probe_training_v2_contract(
        input_anchors=input_anchors,
        implementation=implementation,
        probe_v2_environment=environment,
    )
    assert_probe_training_v2_contract_implementation_unchanged(
        IMPLEMENTATION_PATHS, implementation
    )
    return contract


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.offline:
        parser.error("every v2 contract command requires --offline")
    try:
        _validate_paths(args)
        if args.command == "write-contract":
            assert_probe_training_v2_output_state_clean(project_root=PROJECT_ROOT)
        contract = _build_contract(args)
        if args.command == "write-contract":
            write_probe_training_v2_contract_atomic(args.contract, contract)
        else:
            assert_probe_training_v2_contract_matches(args.contract, contract)
    except ProbeTrainingV2ContractError as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_namespace": ARTIFACT_NAMESPACE,
                "command": args.command,
                "contract_path": str(args.contract),
                "contract_sha256": sha256_file(args.contract),
                "identity_matmul_preflight_executed": False,
                "model_fit_prediction_or_metric_evaluation_performed": False,
                "numpy_version_change": "2.2.6-to-2.3.1",
                "official_test_rows_accessed": False,
                "offline": True,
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
