#!/usr/bin/env python3
"""Run the failure-informed CountingEnv saved-probe threshold sweep v2."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
REQUIRED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
COMMANDS = ("verify-input", "sweep", "verify", "strict-replay")


class CountingThresholdSweepV2CliError(RuntimeError):
    """The fixed threshold v2 CLI boundary differs."""


def validate_environment(environment: Mapping[str, str] | None = None) -> None:
    observed = os.environ if environment is None else environment
    for name, expected in REQUIRED_ENVIRONMENT.items():
        if observed.get(name) != expected:
            raise CountingThresholdSweepV2CliError(f"required environment differs: {name}")


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import counting_threshold_sweep_v2 as core

    return SimpleNamespace(
        errors=(core.CountingThresholdSweepV2Error,),
        verify_input=core.verify_input_metadata,
        sweep=core.run_production_transaction,
        verify=core.verify_outputs,
        strict_replay=core.strict_replay,
    )


def main(argv: Sequence[str] | None = None, *, api_loader: Any = _load_api) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-sweep", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.command == "sweep" and not args.confirm_sweep:
        parser.error("sweep requires --confirm-sweep")
    if args.command != "sweep" and args.confirm_sweep:
        parser.error("--confirm-sweep is allowed only for sweep")
    try:
        validate_environment()
    except CountingThresholdSweepV2CliError as error:
        parser.error(str(error))
    api = api_loader()
    try:
        if args.command == "verify-input":
            api.verify_input(require_clean=True)
            payload = {
                "action": "verified-input",
                "assigned_count": 55,
                "metric_evaluation_performed": False,
                "model_generation_performed": False,
                "official_test_rows_accessed": False,
                "prediction_replay_performed": False,
                "tool_execution_performed": False,
                "v1_retry_performed": False,
            }
        else:
            summary = (
                api.sweep()
                if args.command == "sweep"
                else api.verify()
                if args.command == "verify"
                else api.strict_replay()
            )
            payload = asdict(summary)
            payload.update({
                "model_generation_performed": False,
                "official_test_rows_accessed": False,
                "tool_execution_performed": False,
                "v1_retry_performed": False,
            })
        payload["status"] = "success"
        print(json.dumps(payload, sort_keys=True))
        return 0
    except api.errors as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
