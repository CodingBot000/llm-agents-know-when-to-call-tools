#!/usr/bin/env python3
"""Run or verify the preregistered official-test regular-HTTP preflight."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
REQUIRED_ENVIRONMENT = {"HF_HUB_DISABLE_XET": "1"}
REQUIRED_ABSENT_ENVIRONMENT = (
    "HF_HUB_ENABLE_HF_TRANSFER",
    "HF_HUB_OFFLINE",
    "HF_XET_HIGH_PERFORMANCE",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "run", "verify"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required for verify-input and verify; forbidden for run.",
    )
    parser.add_argument(
        "--confirm-preflight",
        action="store_true",
        help="Required only for the one-shot online run command.",
    )
    return parser


def _validate_command_gate(parser: argparse.ArgumentParser, args: Any) -> None:
    if args.command == "run":
        if args.offline:
            parser.error("run is online and cannot use --offline")
        if not args.confirm_preflight:
            parser.error("run requires --confirm-preflight")
    else:
        if not args.offline:
            parser.error(f"{args.command} requires --offline")
        if args.confirm_preflight:
            parser.error("--confirm-preflight is allowed only for run")


def _validate_environment_before_core(parser: argparse.ArgumentParser) -> None:
    for name, expected in REQUIRED_ENVIRONMENT.items():
        if os.environ.get(name) != expected:
            parser.error(f"required environment differs: {name}")
    for name in REQUIRED_ABSENT_ENVIRONMENT:
        if name in os.environ:
            parser.error(f"forbidden environment is set: {name}")
    if any(
        name == "huggingface_hub" or name.startswith("huggingface_hub.")
        for name in sys.modules
    ):
        parser.error("huggingface_hub was imported before the durable marker")


def _load_core() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import (
        probe_official_test_source_http_preflight as core,
    )

    return core


def _summary_base(command: str) -> dict[str, Any]:
    return {
        "artifact_namespace": (
            "project_independent_official_test_source_http_preflight_v2"
        ),
        "command": command,
        "dependency_graph_changed": False,
        "fit_prediction_or_metric_performed": False,
        "official_test_performance_observed": False,
        "official_test_row_parser_imported": False,
        "official_test_row_values_read": False,
        "original_v1_or_diagnostic_retry_performed": False,
        "source_index_or_downstream_stage_started": False,
        "status": "success",
        "warning_policy_relaxed": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_command_gate(parser, args)
    _validate_environment_before_core(parser)
    core = _load_core()
    try:
        context = core.verify_production_http_preflight_context(PROJECT_ROOT)
        paths = core.HttpPreflightPaths.production(PROJECT_ROOT)
        if args.command == "verify-input":
            decision = core.inspect_http_preflight_state(
                paths=paths,
                expected_execution=context.execution,
                contract_file_sha256=context.contract_file_sha256,
                environment=context.environment,
                require_production=True,
            )
            summary = _summary_base(args.command)
            summary.update(
                {
                    "action": "verified-input",
                    "contract_sha256": context.contract_file_sha256,
                    "network_operation_entered": False,
                    "preflight_executed": False,
                    "resume_action": decision.action,
                }
            )
        elif args.command == "run":
            transaction = core.run_production_http_preflight_transaction(
                context, project_root=PROJECT_ROOT
            )
            summary = _summary_base(args.command)
            summary.update(
                {
                    "action": transaction.action,
                    "evidence": {
                        "file_sha256": transaction.evidence.file_sha256,
                        "semantic_sha256": transaction.evidence.semantic_sha256,
                        "size_bytes": transaction.evidence.size_bytes,
                    },
                    "network_operation_entered": (
                        transaction.network_operation_entered
                    ),
                    "outcome_kind": transaction.report.outcome_kind,
                    "preflight_executed": transaction.preflight_executed,
                    "report": {
                        "file_sha256": transaction.report.file_sha256,
                        "semantic_sha256": transaction.report.semantic_sha256,
                        "size_bytes": transaction.report.size_bytes,
                    },
                }
            )
        else:
            evidence = core.verify_production_http_preflight_artifacts(
                context, project_root=PROJECT_ROOT
            )
            summary = _summary_base(args.command)
            summary.update(
                {
                    "action": "verified-terminal-artifacts",
                    "evidence": {
                        "file_sha256": evidence.file_sha256,
                        "semantic_sha256": evidence.semantic_sha256,
                        "size_bytes": evidence.size_bytes,
                    },
                    "network_operation_entered": False,
                    "outcome_kind": evidence.report.outcome_kind,
                    "preflight_executed": False,
                    "report": {
                        "file_sha256": evidence.report.file_sha256,
                        "semantic_sha256": evidence.report.semantic_sha256,
                        "size_bytes": evidence.report.size_bytes,
                    },
                }
            )
    except core.SourceHttpPreflightError as error:
        parser.error(str(error))
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
