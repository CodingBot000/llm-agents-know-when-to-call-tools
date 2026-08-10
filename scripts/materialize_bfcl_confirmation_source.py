#!/usr/bin/env python3
"""Acquire and index the pinned BFCL confirmation source exactly once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
COMMANDS = ("verify-input", "index-source", "verify")


class BFCLConfirmationSourceCliError(RuntimeError):
    """The fixed BFCL source CLI boundary differs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-source-access", action="store_true")
    return parser


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import bfcl_confirmation_source as api

    return SimpleNamespace(
        error=api.BFCLConfirmationSourceError,
        paths=api.SourcePaths.production,
        verify_context=api.verify_production_context,
        inspect=api.inspect_state,
        run=api.run_production_transaction,
        verify=api.verify_production_artifacts,
    )


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    base = {
        "failure_aware_policy_selected": False,
        "model_prompt_probe_or_metric_executed": False,
        "status": "success",
        "tool_or_final_answer_evaluated": False,
    }
    if command == "verify-input":
        context = api.verify_context(require_clean=True)
        decision = api.inspect(
            api.paths(), context.policy, verify_artifacts=False
        )
        return {
            **base,
            "action": "verified-input",
            "contract_sha256": context.contract_file_sha256,
            "execution_files_sha256": context.execution["execution_files_sha256"],
            "network_performed": False,
            "remote_source_bytes_read": False,
            "resume_action": decision.action,
            "row_values_read": False,
            "selected_rows": context.policy.expected_selected_rows,
            "source_rows": context.policy.total_source_rows,
        }
    if command == "index-source":
        context = api.verify_context(require_clean=True)
        summary = api.run(context)
        return {
            **base,
            "action": summary.action,
            "manifest_file_sha256": summary.manifest_file_sha256,
            "manifest_semantic_sha256": summary.manifest_semantic_sha256,
            "network_performed": summary.network_performed,
            "remote_source_bytes_read": summary.source_bytes_read,
            "row_values_read": summary.task_row_values_read,
            "selected_direct_rows": summary.selected_direct_rows,
            "selected_rows": summary.selected_rows,
            "selected_tool_rows": summary.selected_tool_rows,
            "source_rows": summary.source_rows,
        }
    if command == "verify":
        summary = api.verify()
        return {
            **base,
            "action": summary.action,
            "manifest_file_sha256": summary.manifest_file_sha256,
            "manifest_semantic_sha256": summary.manifest_semantic_sha256,
            "network_performed": False,
            "remote_source_bytes_read": summary.source_bytes_read,
            "row_values_read": summary.task_row_values_read,
            "selected_direct_rows": summary.selected_direct_rows,
            "selected_rows": summary.selected_rows,
            "selected_tool_rows": summary.selected_tool_rows,
            "source_rows": summary.source_rows,
        }
    raise BFCLConfirmationSourceCliError("unsupported command")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command in {"verify-input", "verify"} and not args.offline:
        raise BFCLConfirmationSourceCliError(f"{args.command} requires --offline")
    if args.command == "index-source" and args.offline:
        raise BFCLConfirmationSourceCliError("index-source is the sole online command")
    if args.confirm_source_access is not (args.command == "index-source"):
        raise BFCLConfirmationSourceCliError(
            "--confirm-source-access is required exactly for index-source"
        )
    api = api_loader()
    try:
        result = _dispatch(args.command, api)
    except api.error as error:
        raise BFCLConfirmationSourceCliError(str(error)) from error
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BFCLConfirmationSourceCliError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
