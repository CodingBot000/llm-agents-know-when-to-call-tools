#!/usr/bin/env python3
"""Run the fixed v3-handoff official-test evaluation exactly once."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
REQUIRED_PROCESS_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}


class OfficialTestEvaluationV2CliError(RuntimeError):
    """The fixed evaluation CLI process boundary differs."""


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    observed = os.environ if environment is None else environment
    result = {}
    for name, expected in REQUIRED_PROCESS_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise OfficialTestEvaluationV2CliError(
                f"required process environment differs: {name}={actual!r}; expected {expected!r}"
            )
        result[name] = actual
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("verify-input", "evaluate", "verify", "strict-replay")
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-evaluation", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every evaluation command requires --offline")
    if args.confirm_evaluation != (args.command == "evaluate"):
        parser.error("--confirm-evaluation is required only for evaluate")
    try:
        validate_process_environment()
        if str(SRC_ROOT) not in sys.path:
            sys.path.insert(0, str(SRC_ROOT))
        from agent_tool_reliability.evaluation.probe_official_test_v2 import (
            EvaluationPaths,
            capture_execution_context,
            inspect_state,
            run_production_evaluation_transaction,
            strict_replay,
            verify_evidence,
            verify_production_inputs,
            verify_runtime_identity,
        )

        paths = EvaluationPaths.production()
        execution = capture_execution_context(require_clean=True)
        inputs = verify_production_inputs(execution=execution)
        runtime = verify_runtime_identity()
        if args.command == "verify-input":
            print(
                json.dumps(
                    {
                        "action": "verified-input",
                        "command": args.command,
                        "fit_or_partial_fit_calls": 0,
                        "input_summary": inputs,
                        "metric_evaluation_performed": False,
                        "official_test_prediction_performed": False,
                        "refit_performed": False,
                        "state": inspect_state(paths),
                        "status": "success",
                        "threshold_search_performed": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "evaluate":
            summary = run_production_evaluation_transaction(
                execution=execution,
                runtime_identity=runtime,
            )
            report = summary.report
            action = summary.action
            metric = summary.metric_evaluation_performed
            prediction = summary.prediction_performed
            replay = summary.prediction_replay_performed
        elif args.command == "verify":
            report = verify_evidence(paths)
            action = "verified-structural"
            metric = prediction = replay = False
        else:
            report = strict_replay(paths)
            action = "verified-strict-saved-parameter-replay"
            metric = replay = True
            prediction = False
        print(
            json.dumps(
                {
                    "action": action,
                    "candidate_C": report["model"]["candidate_C"],
                    "candidate_index": report["model"]["candidate_index"],
                    "command": args.command,
                    "fit_or_partial_fit_calls": 0,
                    "metric_evaluation_performed": metric,
                    "official_test_prediction_performed": prediction,
                    "official_test_result_published": paths.evidence.exists(),
                    "overall_metrics": report["result"]["overall"],
                    "prediction_replay_performed": replay,
                    "refit_performed": False,
                    "state": inspect_state(paths),
                    "status": "success",
                    "threshold_search_performed": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
