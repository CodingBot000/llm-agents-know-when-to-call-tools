#!/usr/bin/env python3
"""Evaluate the frozen train-only probe on the fixed official-test handoff."""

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


class ProbeOfficialEvaluationCliError(RuntimeError):
    """The fixed evaluation process boundary differs."""


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    observed = os.environ if environment is None else environment
    result = {}
    for name, expected in REQUIRED_PROCESS_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise ProbeOfficialEvaluationCliError(
                f"required process environment differs: {name}={actual!r}; expected {expected!r}"
            )
        result[name] = actual
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate", "verify", "strict-replay"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-evaluation", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every official-test evaluation command requires --offline")
    if args.confirm_evaluation != (args.command == "evaluate"):
        parser.error("--confirm-evaluation is required only for evaluate")
    try:
        # The six variables are checked before exposing the source tree to any
        # module that can lazily import NumPy or Safetensors.
        validate_process_environment()
        if str(SRC_ROOT) not in sys.path:
            sys.path.insert(0, str(SRC_ROOT))
        from agent_tool_reliability.evaluation.probe_official_test import (
            OfficialTestPaths,
            capture_execution_context,
            inspect_state,
            load_source_index,
            require_committed_file,
            run_evaluation_transaction,
            verify_evaluation,
            verify_evaluation_runtime,
            verify_readiness,
            verify_source_manifest,
        )

        paths = OfficialTestPaths.production()
        execution = capture_execution_context(require_clean=True)
        verify_source_manifest(paths)
        _, plan, _ = load_source_index(paths)
        require_committed_file(paths.source_manifest, context=execution)
        verify_readiness(paths, plan)
        require_committed_file(paths.evidence["readiness"], context=execution)
        runtime = verify_evaluation_runtime()
        if args.command == "evaluate":
            prior_final = paths.evaluation_final.exists()
            prior_evidence = paths.evidence["evaluation"].exists()
            report = run_evaluation_transaction(
                paths=paths,
                plan=plan,
                execution=execution,
                runtime_identity=runtime,
                production=True,
            )
            if not prior_final and not prior_evidence:
                action = "run-terminal-evaluation"
                replay = False
                metrics = True
            elif prior_final and not prior_evidence:
                action = "finalize-evidence-no-replay"
                replay = False
                metrics = False
            else:
                action = "verified-terminal-no-op"
                replay = False
                metrics = False
        else:
            report = verify_evaluation(
                paths,
                plan,
                strict_replay=args.command == "strict-replay",
            )
            if json.dumps(report["runtime_identity"], sort_keys=True) != json.dumps(
                runtime, sort_keys=True
            ):
                raise ProbeOfficialEvaluationCliError(
                    "persisted evaluation runtime differs"
                )
            action = (
                "verified-structural"
                if args.command == "verify"
                else "verified-strict-no-fit-replay"
            )
            replay = args.command == "strict-replay"
            metrics = replay
        print(
            json.dumps(
                {
                    "action": action,
                    "candidate_C": report["model"]["candidate_C"],
                    "candidate_index": report["model"]["candidate_index"],
                    "command": args.command,
                    "fit_or_partial_fit_calls": 0,
                    "metric_evaluation_performed": metrics,
                    "official_test_rows_accessed": True,
                    "official_test_result_published": paths.evidence["evaluation"].exists(),
                    "prediction_replay_performed": replay,
                    "prediction_performed": (
                        args.command == "evaluate"
                        and action == "run-terminal-evaluation"
                    ),
                    "refit_performed": False,
                    "status": "success",
                    "strict_replay_uses_saved_parameters": replay,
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
