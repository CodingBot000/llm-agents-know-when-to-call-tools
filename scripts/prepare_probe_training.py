#!/usr/bin/env python3
"""Author or verify the no-training Phase 1-H linear-probe contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation.probe_training_contract import (  # noqa: E402
    ARTIFACT_NAMESPACE,
    CONTRACT_RELATIVE_PATH,
    EXPECTED_IMPLEMENTATION_PATHS,
    PROBE_PROJECT_RELATIVE_PATH,
    PROBE_PYTHON_VERSION_RELATIVE_PATH,
    PROBE_UV_LOCK_RELATIVE_PATH,
    READINESS_EVIDENCE_RELATIVE_PATH,
    ROOT_UV_LOCK_RELATIVE_PATH,
    ProbeTrainingContractError,
    assert_probe_training_contract_matches,
    assert_probe_training_implementation_unchanged,
    build_probe_training_contract,
    capture_probe_environment,
    capture_probe_training_implementation,
    require_fixed_project_path,
    verify_probe_training_input,
    write_probe_training_contract_atomic,
)
from agent_tool_reliability.models.provenance import sha256_file  # noqa: E402


DEFAULT_CONTRACT = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
DEFAULT_READINESS_EVIDENCE = PROJECT_ROOT / READINESS_EVIDENCE_RELATIVE_PATH
DEFAULT_ROOT_UV_LOCK = PROJECT_ROOT / ROOT_UV_LOCK_RELATIVE_PATH
DEFAULT_PROBE_PROJECT = PROJECT_ROOT / PROBE_PROJECT_RELATIVE_PATH
DEFAULT_PROBE_UV_LOCK = PROJECT_ROOT / PROBE_UV_LOCK_RELATIVE_PATH
DEFAULT_PROBE_PYTHON_VERSION = PROJECT_ROOT / PROBE_PYTHON_VERSION_RELATIVE_PATH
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
        help="Required: contract preparation may not access any network resource.",
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument(
        "--readiness-evidence", type=Path, default=DEFAULT_READINESS_EVIDENCE
    )
    parser.add_argument("--root-uv-lock", type=Path, default=DEFAULT_ROOT_UV_LOCK)
    parser.add_argument("--probe-project", type=Path, default=DEFAULT_PROBE_PROJECT)
    parser.add_argument("--probe-uv-lock", type=Path, default=DEFAULT_PROBE_UV_LOCK)
    parser.add_argument(
        "--probe-python-version",
        type=Path,
        default=DEFAULT_PROBE_PYTHON_VERSION,
    )
    return parser


def _validate_paths(args: argparse.Namespace) -> None:
    for path, relative_path, label in (
        (args.contract, CONTRACT_RELATIVE_PATH, "probe contract path"),
        (
            args.readiness_evidence,
            READINESS_EVIDENCE_RELATIVE_PATH,
            "readiness evidence path",
        ),
        (args.root_uv_lock, ROOT_UV_LOCK_RELATIVE_PATH, "root uv.lock path"),
        (args.probe_project, PROBE_PROJECT_RELATIVE_PATH, "probe project path"),
        (args.probe_uv_lock, PROBE_UV_LOCK_RELATIVE_PATH, "probe uv.lock path"),
        (
            args.probe_python_version,
            PROBE_PYTHON_VERSION_RELATIVE_PATH,
            "probe Python version path",
        ),
    ):
        require_fixed_project_path(
            path,
            project_root=PROJECT_ROOT,
            expected_relative_path=relative_path,
            label=label,
        )


def _build_contract(args: argparse.Namespace) -> dict[str, object]:
    implementation = capture_probe_training_implementation(IMPLEMENTATION_PATHS)
    input_anchor = verify_probe_training_input(
        project_root=PROJECT_ROOT,
        readiness_evidence_path=args.readiness_evidence,
        root_uv_lock_path=args.root_uv_lock,
    )
    probe_environment = capture_probe_environment(
        project_path=args.probe_project,
        uv_lock_path=args.probe_uv_lock,
        python_version_path=args.probe_python_version,
    )
    contract = build_probe_training_contract(
        input_anchor=input_anchor,
        implementation=implementation,
        probe_environment=probe_environment,
    )
    assert_probe_training_implementation_unchanged(
        IMPLEMENTATION_PATHS, implementation
    )
    return contract


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.offline:
        parser.error("every probe-contract command requires --offline")
    try:
        _validate_paths(args)
        contract = _build_contract(args)
        if args.command == "write-contract":
            write_probe_training_contract_atomic(args.contract, contract)
        else:
            assert_probe_training_contract_matches(args.contract, contract)
    except ProbeTrainingContractError as error:
        parser.error(str(error))
    report = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "command": args.command,
        "contract_path": str(args.contract),
        "contract_sha256": sha256_file(args.contract),
        "fit_binary_rows": 602,
        "model_fit_or_metric_evaluation_performed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "probe_training_performed": False,
        "readiness_evidence_sha256": (
            contract["input_anchor"]["readiness_evidence"]["file_sha256"]
        ),
        "selection_binary_rows": 167,
        "status": "success",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
