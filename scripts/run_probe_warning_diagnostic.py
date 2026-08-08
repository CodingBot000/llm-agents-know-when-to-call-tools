#!/usr/bin/env python3
"""Run or verify the fixed one-shot Phase 1-H warning diagnostic."""

from __future__ import annotations

# This import surface must remain standard-library-only.  Numeric packages and
# the diagnostic core load only after inherited hash/thread variables pass.
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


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
COMMANDS = ("verify-input", "run", "verify")


class WarningDiagnosticCliError(RuntimeError):
    """The command-line diagnostic boundary is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class WarningDiagnosticCliSession:
    api: Any
    context: Any
    paths: Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only the frozen local inputs and locked runtime.",
    )
    parser.add_argument(
        "--confirm-diagnostic",
        action="store_true",
        help="Required only for the single durable diagnostic transaction.",
    )
    return parser


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    observed = os.environ if environment is None else environment
    exact: dict[str, str] = {}
    for name, expected in REQUIRED_PROCESS_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise WarningDiagnosticCliError(
                f"required process environment differs: {name}={actual!r}; "
                f"expected {expected!r}"
            )
        exact[name] = actual
    return exact


def _load_production_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.models import probe_warning_diagnostic as core

    if dict(core.REQUIRED_ENVIRONMENT) != REQUIRED_PROCESS_ENVIRONMENT:
        raise WarningDiagnosticCliError(
            "runner and core process environment policies differ"
        )
    return SimpleNamespace(
        ARTIFACT_NAMESPACE=core.ARTIFACT_NAMESPACE,
        CONTRACT_SHA256=core.EXPECTED_CONTRACT_SHA256,
        Paths=core.WarningDiagnosticPaths,
        errors=(core.WarningDiagnosticError,),
        verify_context=core.verify_production_warning_diagnostic_context,
        assert_context=core.assert_warning_diagnostic_context_unchanged,
        inspect_state=core.inspect_warning_diagnostic_state,
        run_transaction=core.run_production_warning_diagnostic_transaction,
        verify_artifacts=core.verify_production_warning_diagnostic_artifacts,
    )


def _build_production_session(api: Any) -> WarningDiagnosticCliSession:
    context = api.verify_context(PROJECT_ROOT)
    paths = api.Paths.production(PROJECT_ROOT)
    api.assert_context(context, project_root=PROJECT_ROOT)
    return WarningDiagnosticCliSession(api=api, context=context, paths=paths)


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
        "candidate_indices_one_through_five_executed": False,
        "command": command,
        "final_refit_performed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "production_v1_retry_performed": False,
        "project_metric_evaluation_performed": False,
        "selection_performed": False,
        "status": "success",
    }


def _dispatch(
    command: str, session: WarningDiagnosticCliSession
) -> dict[str, Any]:
    api = session.api
    context = session.context
    base = _base_summary(command, api.ARTIFACT_NAMESPACE)
    api.assert_context(context, project_root=PROJECT_ROOT)
    if command == "verify-input":
        decision = api.inspect_state(
            paths=session.paths,
            execution_anchors=context.execution_anchors,
            input_anchors_sha256=context.input_anchors_sha256,
            runtime_identity=context.runtime_identity,
            require_production_paths=True,
        )
        result = {
            **base,
            "action": "verified-input",
            "contract_sha256": api.CONTRACT_SHA256,
            "diagnostic_numeric_path_executed": False,
            "execution_files_sha256": context.execution_anchors["files_sha256"],
            "resume_action": decision.action,
            "source_row_count": context.dataset.source_row_count,
            "train_binary_count": len(context.dataset.train.labels),
            "validation_binary_count": len(context.dataset.validation.labels),
        }
    elif command == "run":
        transaction = api.run_transaction(context, project_root=PROJECT_ROOT)
        result = {
            **base,
            "action": transaction.action,
            "classifier_fit_entered": transaction.classifier_fit_entered,
            "diagnostic_numeric_path_executed": transaction.numeric_path_executed,
            "evidence": _evidence_json(transaction.evidence),
            "outcome_kind": transaction.report.outcome_kind,
            "report": _report_json(transaction.report),
        }
    elif command == "verify":
        evidence = api.verify_artifacts(context, project_root=PROJECT_ROOT)
        result = {
            **base,
            "action": "verified-terminal-artifacts",
            "classifier_fit_entered": False,
            "diagnostic_numeric_path_executed": False,
            "evidence": _evidence_json(evidence),
            "outcome_kind": evidence.report.outcome_kind,
            "report": _report_json(evidence.report),
        }
    else:  # pragma: no cover - argparse and COMMANDS narrow this
        raise WarningDiagnosticCliError(f"unsupported command: {command}")
    api.assert_context(context, project_root=PROJECT_ROOT)
    return result


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_production_api,
    session_factory: Callable[[Any], WarningDiagnosticCliSession] = (
        _build_production_session
    ),
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every warning diagnostic command requires --offline")
    if args.command == "run" and not args.confirm_diagnostic:
        parser.error("run requires --confirm-diagnostic")
    if args.command != "run" and args.confirm_diagnostic:
        parser.error("--confirm-diagnostic is valid only for run")
    try:
        validate_process_environment()
        api = api_loader()
        session = session_factory(api)
        summary = _dispatch(args.command, session)
    except WarningDiagnosticCliError as error:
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
