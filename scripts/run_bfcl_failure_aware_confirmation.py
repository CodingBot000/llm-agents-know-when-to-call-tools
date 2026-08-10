#!/usr/bin/env python3
"""Run the fixed BFCL failure-aware confirmation experiment."""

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
COMMANDS = (
    "verify-input",
    "materialize",
    "verify-materialization",
    "evaluate",
    "verify",
    "strict-replay",
)
REQUIRED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}


class BFCLFailureAwareConfirmationCliError(RuntimeError):
    """The command, confirmation, or fixed execution environment differs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-materialization", action="store_true")
    parser.add_argument("--confirm-evaluation", action="store_true")
    return parser


def _require_environment() -> None:
    observed = {name: os.environ.get(name) for name in REQUIRED_ENVIRONMENT}
    if observed != REQUIRED_ENVIRONMENT:
        raise BFCLFailureAwareConfirmationCliError(
            f"fixed environment differs: {observed}"
        )


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.agent import (
        bfcl_failure_aware_confirmation as api,
    )

    return SimpleNamespace(
        contract_sha256=api.CONTRACT_FILE_SHA256,
        error_types=api.public_error_types,
        inspect_evaluation=api.inspect_evaluation_state,
        inspect_materialization=api.inspect_materialization_state,
        run_evaluation=api.run_production_evaluation,
        run_materialization=api.run_production_materialization,
        shard_slugs=api.shard_slugs,
        strict_replay=api.strict_replay_production_evaluation,
        verify_evaluation=api.verify_production_evaluation,
        verify_evaluation_context=api.verify_evaluation_context,
        verify_materialization=api.verify_production_materialization,
        verify_materialization_context=api.verify_materialization_context,
    )


def _base_result() -> dict[str, Any]:
    return {
        "bfcl_answer_correctness_evaluated": False,
        "feature_forward_performed": False,
        "generation_performed": False,
        "metric_computed": False,
        "model_loaded": False,
        "prediction_replay_performed": False,
        "probe_fit_or_refit_performed": False,
        "router_or_threshold_selection_performed": False,
        "status": "success",
        "tool_execution_performed": False,
    }


def _summary_result(summary: Any) -> dict[str, Any]:
    return {**_base_result(), **asdict(summary), "status": "success"}


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    if command == "verify-input":
        context = api.verify_materialization_context(require_clean=True)
        return {
            **_base_result(),
            "action": "verified-input",
            "contract_file_sha256": api.contract_sha256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution_files_sha256": context.execution["files_sha256"],
            "materialization_resume_action": api.inspect_materialization(),
            "planned_shards": len(api.shard_slugs()),
            "selected_rows_read": len(context.rows),
            "tokenization_fingerprint": context.tokenization_fingerprint,
            "tokenization_performed": True,
        }
    if command == "materialize":
        context = api.verify_materialization_context(require_clean=True)
        return _summary_result(api.run_materialization(context))
    if command == "verify-materialization":
        return _summary_result(api.verify_materialization())
    if command == "evaluate":
        context = api.verify_evaluation_context(require_clean=True)
        return _summary_result(api.run_evaluation(context))
    if command == "verify":
        return _summary_result(api.verify_evaluation())
    if command == "strict-replay":
        return _summary_result(api.strict_replay())
    raise BFCLFailureAwareConfirmationCliError("unsupported command")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    args = build_parser().parse_args(argv)
    if not args.offline:
        raise BFCLFailureAwareConfirmationCliError("all commands require --offline")
    if args.confirm_materialization is not (args.command == "materialize"):
        raise BFCLFailureAwareConfirmationCliError(
            "--confirm-materialization is required exactly for materialize"
        )
    if args.confirm_evaluation is not (args.command == "evaluate"):
        raise BFCLFailureAwareConfirmationCliError(
            "--confirm-evaluation is required exactly for evaluate"
        )
    _require_environment()
    api = api_loader()
    try:
        result = _dispatch(args.command, api)
    except api.error_types() as error:
        raise BFCLFailureAwareConfirmationCliError(str(error)) from error
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BFCLFailureAwareConfirmationCliError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
