#!/usr/bin/env python3
"""Run the fixed Phase 1-H NumPy-corrected linear-probe v2 protocol.

The CLI has no input or output path overrides.  Numeric modules are imported
only after the six frozen process variables are checked.  Preflight and
training are separate one-shot commands; neither command can invoke the other.
"""

from __future__ import annotations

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
COMMANDS = (
    "verify-input",
    "preflight",
    "verify-preflight",
    "train",
    "verify",
    "strict-replay",
)


class ProbeTrainingV2CliError(RuntimeError):
    """The fixed v2 CLI boundary is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class ProbeTrainingV2CliSession:
    api: Any
    metadata: Any
    production_context: Any | None = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only frozen local files and locked environments.",
    )
    parser.add_argument(
        "--confirm-preflight",
        action="store_true",
        help="Required only for the one durable identity preflight.",
    )
    parser.add_argument(
        "--confirm-training",
        action="store_true",
        help="Required only for the one durable production fit.",
    )
    return parser


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Reject startup before importing NumPy, SciPy, or scikit-learn."""

    observed = os.environ if environment is None else environment
    result: dict[str, str] = {}
    for name, expected in REQUIRED_PROCESS_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise ProbeTrainingV2CliError(
                f"required process environment differs: {name}={actual!r}; "
                f"expected {expected!r}"
            )
        result[name] = actual
    return result


def _load_production_api() -> Any:
    """Load numeric/core code only after :func:`validate_process_environment`."""

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.models import probe_training_v2 as core
    from agent_tool_reliability.models import probe_training_artifacts_v2 as artifacts

    if dict(core.REQUIRED_ENVIRONMENT) != REQUIRED_PROCESS_ENVIRONMENT:
        raise ProbeTrainingV2CliError("CLI and core process policies differ")
    return SimpleNamespace(
        ARTIFACT_NAMESPACE=artifacts.ARTIFACT_NAMESPACE,
        errors=(core.ProbeTrainingError, artifacts.ProbeTrainingArtifactError),
        build_metadata=artifacts.build_probe_v2_execution_context,
        build_preflight_verification_metadata=(
            artifacts.build_probe_v2_preflight_verification_context
        ),
        build_training_verification_metadata=(
            artifacts.build_probe_v2_training_verification_context
        ),
        verify_context=core.verify_production_probe_context,
        PreflightPaths=artifacts.ProbeV2PreflightPaths,
        TrainingPaths=artifacts.ProbeTrainingArtifactPaths,
        inspect_preflight=artifacts.inspect_probe_v2_preflight_state,
        run_preflight=artifacts.run_production_probe_v2_preflight_transaction,
        verify_preflight=artifacts.verify_probe_v2_preflight_evidence,
        run_training=artifacts.run_production_probe_training_transaction,
        verify_bundle=artifacts.verify_probe_training_bundle,
        verify_evidence_structural=(
            artifacts.verify_probe_training_evidence_structural
        ),
        verify_evidence_strict=artifacts.verify_probe_training_evidence,
        production_policy=artifacts.PRODUCTION_ARTIFACT_POLICY,
    )


def _build_session(
    api: Any, *, command: str, load_production_data: bool
) -> ProbeTrainingV2CliSession:
    if command == "verify-preflight":
        metadata = api.build_preflight_verification_metadata(PROJECT_ROOT)
    elif command in {"verify", "strict-replay"}:
        metadata = api.build_training_verification_metadata(PROJECT_ROOT)
    elif command in {"preflight", "train"}:
        # The mutating production transaction owns its marker-time context.
        metadata = None
    else:
        metadata = api.build_metadata(PROJECT_ROOT)
    production = api.verify_context(PROJECT_ROOT) if load_production_data else None
    if metadata is not None and production is not None and json.dumps(
        production.runtime, sort_keys=True, separators=(",", ":")
    ) != json.dumps(metadata.runtime_identity, sort_keys=True, separators=(",", ":")):
        raise ProbeTrainingV2CliError("metadata and production runtimes differ")
    return ProbeTrainingV2CliSession(api, metadata, production)


def _file_summary(value: Any) -> dict[str, Any]:
    return {
        "file_sha256": value.file_sha256,
        "semantic_sha256": value.semantic_sha256,
        "size_bytes": value.size_bytes,
    }


def _bundle_summary(value: Any) -> dict[str, Any]:
    return {
        "checkpoint_semantic_sha256": value.checkpoint_semantic_sha256,
        "checkpoint_sha256": value.checkpoint_sha256,
        "checkpoint_size_bytes": value.checkpoint_size_bytes,
        "report_semantic_sha256": value.report_semantic_sha256,
        "report_sha256": value.report_sha256,
        "report_size_bytes": value.report_size_bytes,
        "selected_c": value.selected_c,
        "selected_candidate_index": value.selected_candidate_index,
    }


def _base(command: str, namespace: str) -> dict[str, Any]:
    return {
        "artifact_namespace": namespace,
        "command": command,
        "final_refit_performed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "status": "success",
    }


def _dispatch(command: str, session: ProbeTrainingV2CliSession) -> dict[str, Any]:
    api = session.api
    base = _base(command, api.ARTIFACT_NAMESPACE)
    if command == "verify-input":
        context = session.production_context
        if context is None:
            raise ProbeTrainingV2CliError("verify-input requires production context")
        decision = api.inspect_preflight(
            paths=api.PreflightPaths.production(PROJECT_ROOT),
            context=session.metadata,
            require_production=True,
        )
        return {
            **base,
            "action": "verified-input",
            "contract_sha256": session.metadata.execution_anchors["contract_sha256"],
            "execution_files_sha256": session.metadata.execution_anchors["files_sha256"],
            "identity_matmul_preflight_executed": False,
            "metric_evaluation_performed": False,
            "preflight_resume_action": decision.action,
            "prediction_replay_performed": False,
            "probe_fit_performed": False,
            "source_row_count": context.dataset.source_row_count,
            "train_binary_count": len(context.dataset.train.labels),
            "validation_binary_count": len(context.dataset.validation.labels),
        }
    if command == "preflight":
        transaction = api.run_preflight(project_root=PROJECT_ROOT)
        return {
            **base,
            "action": transaction.action,
            "evidence": _file_summary(transaction.evidence),
            "identity_matmul_preflight_executed": (
                transaction.identity_operation_performed
            ),
            "outcome": transaction.report.outcome_kind,
            "production_data_loaded": False,
            "probe_fit_performed": False,
            "report": _file_summary(transaction.report),
        }
    if command == "verify-preflight":
        paths = api.PreflightPaths.production(PROJECT_ROOT)
        decision = api.inspect_preflight(
            paths=paths,
            context=session.metadata,
            require_production=True,
        )
        if decision.action != "skip":
            raise ProbeTrainingV2CliError(
                "verify-preflight requires finalized report and evidence"
            )
        evidence = api.verify_preflight(
            paths=paths,
            context=session.metadata,
        )
        return {
            **base,
            "action": "verified-preflight",
            "evidence": _file_summary(evidence),
            "identity_matmul_preflight_executed": False,
            "outcome": evidence.report.outcome_kind,
            "production_data_loaded": False,
            "probe_fit_performed": False,
            "report": _file_summary(evidence.report),
        }
    if command == "train":
        transaction = api.run_training(project_root=PROJECT_ROOT)
        replay_performed = transaction.action in {"run", "finalize_evidence"}
        return {
            **base,
            "action": transaction.action,
            "bundle": _bundle_summary(transaction.bundle),
            "evidence": _file_summary(transaction.evidence),
            "identity_matmul_preflight_executed": False,
            "metric_evaluation_performed": replay_performed,
            "prediction_replay_performed": replay_performed,
            "probe_fit_performed": transaction.fit_performed,
        }
    context = session.production_context
    if context is None:
        raise ProbeTrainingV2CliError(f"{command} requires production context")
    paths = api.TrainingPaths.production(PROJECT_ROOT)
    anchors = session.metadata.execution_anchors
    if command == "verify":
        bundle = api.verify_bundle(
            paths=paths,
            dataset=context.dataset,
            anchors=anchors,
            policy=api.production_policy,
        )
        evidence = api.verify_evidence_structural(
            paths=paths,
            dataset=context.dataset,
            anchors=anchors,
            policy=api.production_policy,
        )
        if evidence.bundle != bundle:
            raise ProbeTrainingV2CliError("bundle/evidence summaries differ")
        return {
            **base,
            "action": "verified-structural",
            "bundle": _bundle_summary(bundle),
            "evidence": _file_summary(evidence),
            "identity_matmul_preflight_executed": False,
            "metric_evaluation_performed": False,
            "prediction_replay_performed": False,
            "probe_fit_performed": False,
        }
    if command == "strict-replay":
        evidence = api.verify_evidence_strict(
            paths=paths,
            dataset=context.dataset,
            anchors=anchors,
            policy=api.production_policy,
        )
        return {
            **base,
            "action": "verified-strict-no-fit-replay",
            "bundle": _bundle_summary(evidence.bundle),
            "evidence": _file_summary(evidence),
            "identity_matmul_preflight_executed": False,
            "metric_evaluation_performed": True,
            "prediction_replay_performed": True,
            "probe_fit_performed": False,
        }
    raise ProbeTrainingV2CliError(f"unsupported command: {command}")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_production_api,
    session_factory: Callable[..., ProbeTrainingV2CliSession] = _build_session,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every Phase 1-H v2 command requires --offline")
    if args.confirm_preflight != (args.command == "preflight"):
        parser.error("--confirm-preflight is required only for preflight")
    if args.confirm_training != (args.command == "train"):
        parser.error("--confirm-training is required only for train")
    try:
        validate_process_environment()
        api = api_loader()
        session = session_factory(
            api,
            command=args.command,
            load_production_data=args.command
            in {"verify-input", "verify", "strict-replay"},
        )
        summary = _dispatch(args.command, session)
    except ProbeTrainingV2CliError as error:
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
