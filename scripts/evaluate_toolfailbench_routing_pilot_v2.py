#!/usr/bin/env python3
"""Run the recovered ToolFailBench routing-pilot evaluation v2."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
COMMANDS = ("verify-input", "evaluate", "verify", "strict-replay")
REQUIRED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}


class ToolFailBenchEvaluationV2CliError(RuntimeError):
    """The fixed command, environment, or evaluation boundary differs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-evaluation", action="store_true")
    return parser


def _require_environment() -> None:
    observed = {name: os.environ.get(name) for name in REQUIRED_ENVIRONMENT}
    if observed != REQUIRED_ENVIRONMENT:
        raise ToolFailBenchEvaluationV2CliError(
            f"fixed environment differs: {observed}"
        )


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.agent import toolfailbench_routing_pilot_evaluation_v2

    api = toolfailbench_routing_pilot_evaluation_v2
    return SimpleNamespace(
        contract_sha256=api.CONTRACT_FILE_SHA256,
        error=api.public_error_types(),
        inspect=api.inspect_evaluation_state,
        run=api.run_production_evaluation,
        strict_replay=api.strict_replay_production_evaluation,
        verify=api.verify_production_evaluation,
        verify_context=api.verify_evaluation_context,
    )


def _base() -> dict[str, Any]:
    return {
        "descriptive_pilot_only": True,
        "generation_performed": False,
        "official_test_accessed": False,
        "probe_fit_or_refit_performed": False,
        "status": "success",
        "tool_execution_performed": False,
    }


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    if command == "verify-input":
        context = api.verify_context(require_clean=True)
        return {
            **_base(),
            "action": "verified-input",
            "contract_file_sha256": api.contract_sha256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "evaluation_resume_action": api.inspect(),
            "execution_files_sha256": context.git_provenance["files_sha256"],
            "metric_computed": False,
            "prediction_replay_performed": False,
            "row_count": len(context.rows),
        }
    result = (
        api.run()
        if command == "evaluate"
        else api.verify()
        if command == "verify"
        else api.strict_replay()
    )
    return {**_base(), **asdict(result), "status": "success"}


def main(
    argv: Sequence[str] | None = None,
    *, api_loader: Callable[[], Any] = _load_api,
) -> int:
    args = build_parser().parse_args(argv)
    if not args.offline:
        raise ToolFailBenchEvaluationV2CliError("all commands require --offline")
    if args.confirm_evaluation is not (args.command == "evaluate"):
        raise ToolFailBenchEvaluationV2CliError(
            "--confirm-evaluation is required exactly for evaluate"
        )
    _require_environment()
    api = api_loader()
    try:
        value = _dispatch(args.command, api)
    except api.error as error:
        raise ToolFailBenchEvaluationV2CliError(str(error)) from error
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ToolFailBenchEvaluationV2CliError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
