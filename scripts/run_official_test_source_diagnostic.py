#!/usr/bin/env python3
"""Verify or run the fixed one-shot official-test source diagnostic."""

from __future__ import annotations

# Keep this import surface standard-library-only.  In particular,
# huggingface_hub is loaded only inside the durable production transaction,
# after the attempt marker has been fsynced.
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
COMMANDS = ("verify-input", "run", "verify")


class OfficialTestSourceDiagnosticCliError(RuntimeError):
    """The fixed command boundary is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class OfficialTestSourceDiagnosticCliSession:
    api: Any
    context: Any
    paths: Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required for verify-input and verify; forbidden for run.",
    )
    parser.add_argument(
        "--confirm-diagnostic",
        action="store_true",
        help="Required only for the one-shot online run command.",
    )
    return parser


def _load_production_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import (
        probe_official_test_source_diagnostic as core,
    )

    return SimpleNamespace(
        ARTIFACT_NAMESPACE=core.contract.ARTIFACT_NAMESPACE,
        CONTRACT_SHA256=core.EXPECTED_CONTRACT_SHA256,
        Paths=core.SourceDiagnosticPaths,
        errors=(core.SourceDiagnosticError,),
        verify_context=core.verify_production_source_diagnostic_context,
        assert_context=core.assert_source_diagnostic_context_unchanged,
        inspect_state=core.inspect_source_diagnostic_state,
        run_transaction=core.run_production_source_diagnostic_transaction,
        verify_artifacts=core.verify_production_source_diagnostic_artifacts,
    )


def _build_production_session(api: Any) -> OfficialTestSourceDiagnosticCliSession:
    context = api.verify_context(PROJECT_ROOT)
    paths = api.Paths.production(PROJECT_ROOT)
    api.assert_context(context, project_root=PROJECT_ROOT)
    return OfficialTestSourceDiagnosticCliSession(api, context, paths)


def _report_json(report: Any) -> dict[str, Any]:
    return {
        "file_sha256": report.file_sha256,
        "outcome_kind": report.outcome_kind,
        "semantic_sha256": report.semantic_sha256,
        "size_bytes": report.size_bytes,
    }


def _evidence_json(evidence: Any) -> dict[str, Any]:
    return {
        "file_sha256": evidence.file_sha256,
        "semantic_sha256": evidence.semantic_sha256,
        "size_bytes": evidence.size_bytes,
    }


def _base_summary(command: str, artifact_namespace: str) -> dict[str, Any]:
    return {
        "artifact_namespace": artifact_namespace,
        "command": command,
        "diagnostic_preflight_executed": False,
        "linear_probe_fit_performed": False,
        "metric_evaluation_performed": False,
        "official_test_row_parser_imported": False,
        "official_test_row_values_accessed": False,
        "official_test_source_index_accessed": False,
        "production_v1_retry_performed": False,
        "selection_performed": False,
        "status": "success",
    }


def _dispatch(
    command: str, session: OfficialTestSourceDiagnosticCliSession
) -> dict[str, Any]:
    api = session.api
    context = session.context
    base = _base_summary(command, api.ARTIFACT_NAMESPACE)
    api.assert_context(context, project_root=PROJECT_ROOT)
    if command == "verify-input":
        decision = api.inspect_state(
            paths=session.paths,
            expected_execution=context.execution,
            contract_file_sha256=context.contract_file_sha256,
            require_production=True,
        )
        result = {
            **base,
            "action": "verified-input",
            "contract_sha256": api.CONTRACT_SHA256,
            "network_path_executed": False,
            "resume_action": decision.action,
        }
    elif command == "run":
        transaction = api.run_transaction(context, project_root=PROJECT_ROOT)
        result = {
            **base,
            "action": transaction.action,
            "evidence": _evidence_json(transaction.evidence),
            "network_path_executed": transaction.network_path_executed,
            "outcome_kind": transaction.report.outcome_kind,
            "report": _report_json(transaction.report),
        }
    elif command == "verify":
        evidence = api.verify_artifacts(context, project_root=PROJECT_ROOT)
        result = {
            **base,
            "action": "verified-terminal-artifacts",
            "evidence": _evidence_json(evidence),
            "network_path_executed": False,
            "outcome_kind": evidence.report.outcome_kind,
            "report": _report_json(evidence.report),
        }
    else:  # pragma: no cover - argparse and COMMANDS narrow this
        raise OfficialTestSourceDiagnosticCliError(
            f"unsupported command: {command}"
        )
    api.assert_context(context, project_root=PROJECT_ROOT)
    return result


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_production_api,
    session_factory: Callable[
        [Any], OfficialTestSourceDiagnosticCliSession
    ] = _build_production_session,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.offline:
            parser.error("run is the one-shot online diagnostic and forbids --offline")
        if not args.confirm_diagnostic:
            parser.error("run requires --confirm-diagnostic")
    else:
        if not args.offline:
            parser.error("verify-input and verify require --offline")
        if args.confirm_diagnostic:
            parser.error("--confirm-diagnostic is valid only for run")
    try:
        api = api_loader()
        session = session_factory(api)
        summary = _dispatch(args.command, session)
    except OfficialTestSourceDiagnosticCliError as error:
        parser.error(str(error))
    except Exception as error:
        error_types = getattr(locals().get("api"), "errors", ())
        if error_types and isinstance(error, error_types):
            parser.error(str(error))
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
