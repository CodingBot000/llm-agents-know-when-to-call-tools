#!/usr/bin/env python3
"""Run the fixed official-test source-index v2 protocol.

The command surface has no path override.  ``verify-input`` and ``verify``
are structural and row-free.  Only ``index --confirm-source-access`` may open
the preregistered Parquet source, and the core imports PyArrow only after the
durable attempt marker has been fsynced.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
COMMANDS = ("verify-input", "index", "verify")


class SourceIndexCliError(RuntimeError):
    """The fixed source-index CLI boundary is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class SourceIndexCliSession:
    api: Any
    context: Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only frozen local files and the locked environment.",
    )
    parser.add_argument(
        "--confirm-source-access",
        action="store_true",
        help="Required only for the one durable source-index attempt.",
    )
    return parser


def _assert_stdlib_startup() -> None:
    forbidden = tuple(
        name
        for name in sys.modules
        if name == "pyarrow"
        or name.startswith("pyarrow.")
        or name == "agent_tool_reliability.datasets.when2tool"
    )
    if forbidden:
        raise SourceIndexCliError(
            "PyArrow or the When2Tool parser was imported before CLI dispatch"
        )


def _load_production_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import (
        probe_official_test_source_index_v2 as core,
    )

    return SimpleNamespace(
        ARTIFACT_NAMESPACE=core.contract.ARTIFACT_NAMESPACE,
        errors=(core.SourceIndexRunnerError,),
        Paths=core.SourceIndexPaths,
        verify_context=core.verify_production_source_index_context,
        inspect_state=core.inspect_source_index_state,
        run_transaction=core.run_production_source_index_transaction,
        verify_artifacts=core.verify_production_source_index_artifacts,
    )


def _build_session(api: Any) -> SourceIndexCliSession:
    return SourceIndexCliSession(api=api, context=api.verify_context(PROJECT_ROOT))


def _report_summary(value: Any) -> dict[str, Any]:
    return {
        "file_sha256": value.file_sha256,
        "outcome_kind": value.outcome_kind,
        "semantic_sha256": value.semantic_sha256,
        "size_bytes": value.size_bytes,
    }


def _evidence_summary(value: Any) -> dict[str, Any]:
    return {
        "file_sha256": value.file_sha256,
        "index_file_sha256": value.index_file_sha256,
        "semantic_sha256": value.semantic_sha256,
        "size_bytes": value.size_bytes,
    }


def _base(command: str, namespace: str) -> dict[str, Any]:
    return {
        "artifact_namespace": namespace,
        "command": command,
        "fit_prediction_or_metric_performed": False,
        "network_performed": False,
        "official_test_performance_observed": False,
        "offline": True,
        "qwen_model_or_tokenizer_used": False,
        "status": "success",
    }


def _decision(session: SourceIndexCliSession) -> Any:
    api = session.api
    context = session.context
    return api.inspect_state(
        paths=api.Paths.production(PROJECT_ROOT),
        expected_execution=context.execution,
        contract_file_sha256=context.contract_file_sha256,
        input_anchors=context.input_anchors,
        policy=context.policy,
        require_production=True,
    )


def _dispatch(command: str, session: SourceIndexCliSession) -> dict[str, Any]:
    api = session.api
    context = session.context
    base = _base(command, api.ARTIFACT_NAMESPACE)
    if command == "verify-input":
        decision = _decision(session)
        return {
            **base,
            "action": "verified-input",
            "contract_sha256": context.contract_file_sha256,
            "parquet_table_read_performed": False,
            "production_row_values_read": False,
            "resume_action": decision.action,
            "source_index_built": False,
            "verified_blob_sha256": context.policy.expected_blob_sha256,
            "verified_blob_size_bytes": context.policy.expected_blob_size,
        }
    if command == "index":
        result = api.run_transaction(context, project_root=PROJECT_ROOT)
        return {
            **base,
            "action": result.action,
            "evidence": _evidence_summary(result.evidence),
            "parquet_table_read_performed": result.row_access_performed,
            "production_row_values_read": result.row_access_performed,
            "report": _report_summary(result.report),
            "source_index_built": result.source_index_built,
        }
    if command == "verify":
        decision = _decision(session)
        if decision.action == "start":
            return {
                **base,
                "action": "verified-absent",
                "parquet_table_read_performed": False,
                "production_row_values_read": False,
                "resume_action": "start",
                "source_index_built": False,
            }
        if decision.action != "skip":
            raise SourceIndexCliError(
                "verify found a finalized report without tracked evidence"
            )
        evidence = api.verify_artifacts(context, project_root=PROJECT_ROOT)
        return {
            **base,
            "action": "verified-structural",
            "evidence": _evidence_summary(evidence),
            "parquet_table_read_performed": False,
            "production_row_values_read": False,
            "report": _report_summary(evidence.report),
            "resume_action": "skip",
            "source_index_built": False,
        }
    raise SourceIndexCliError(f"unsupported source-index command: {command}")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_production_api,
    session_factory: Callable[[Any], SourceIndexCliSession] = _build_session,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every source-index v2 command requires --offline")
    if args.confirm_source_access != (args.command == "index"):
        parser.error("--confirm-source-access is required only for index")
    try:
        _assert_stdlib_startup()
        api = api_loader()
        session = session_factory(api)
        summary = _dispatch(args.command, session)
    except SourceIndexCliError as error:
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
