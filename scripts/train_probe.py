#!/usr/bin/env python3
"""Run the fixed, leakage-free Phase 1-H linear-probe workflow.

The root Phase 1-G strict verifier is an external prerequisite.  This nested
probe-environment worker never spawns the root environment and never accesses
the sealed official test split.
"""

from __future__ import annotations

# Keep top-level imports in the Python standard library.  NumPy, scipy, and
# scikit-learn must not load until the inherited hash/thread policy is checked.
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
COMMANDS = ("verify-input", "train", "verify", "strict-replay")


class ProbeTrainingCliError(RuntimeError):
    """The production CLI boundary is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class ProbeTrainingCliSession:
    api: Any
    context: Any
    anchors: Mapping[str, Any]
    paths: Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only the fixed local Phase 1-G handoff and locks.",
    )
    parser.add_argument(
        "--confirm-training",
        action="store_true",
        help="Required only for the one durable train transaction.",
    )
    return parser


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Validate hash/thread variables before importing any numeric package."""

    observed = os.environ if environment is None else environment
    exact: dict[str, str] = {}
    for name, expected in REQUIRED_PROCESS_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise ProbeTrainingCliError(
                f"required process environment differs: {name}={actual!r}; "
                f"expected {expected!r}"
            )
        exact[name] = actual
    return exact


def _load_production_api() -> Any:
    """Import numeric/core modules only after startup validation succeeds."""

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.models import probe_training as core
    from agent_tool_reliability.models import probe_training_artifacts as artifacts

    if dict(core.REQUIRED_ENVIRONMENT) != REQUIRED_PROCESS_ENVIRONMENT:
        raise ProbeTrainingCliError("runner and core process environment policy differ")
    return SimpleNamespace(
        ARTIFACT_NAMESPACE=artifacts.ARTIFACT_NAMESPACE,
        ArtifactPaths=artifacts.ProbeTrainingArtifactPaths,
        errors=(core.ProbeTrainingError, artifacts.ProbeTrainingArtifactError),
        verify_context=core.verify_production_probe_context,
        capture_anchors=artifacts.capture_probe_training_execution_anchors,
        assert_anchors=artifacts.assert_probe_training_execution_anchors_unchanged,
        run_production_transaction=(
            artifacts.run_production_probe_training_transaction
        ),
        verify_bundle=artifacts.verify_probe_training_bundle,
        verify_evidence_structural=(
            artifacts.verify_probe_training_evidence_structural
        ),
        verify_evidence_strict=artifacts.verify_probe_training_evidence,
        production_policy=artifacts.PRODUCTION_ARTIFACT_POLICY,
    )


def _build_production_session(api: Any) -> ProbeTrainingCliSession:
    context = api.verify_context(PROJECT_ROOT)
    anchors = api.capture_anchors(PROJECT_ROOT, runtime=context.runtime)
    paths = api.ArtifactPaths.production(PROJECT_ROOT)
    api.assert_anchors(
        anchors,
        project_root=PROJECT_ROOT,
        runtime=context.runtime,
    )
    return ProbeTrainingCliSession(api, context, anchors, paths)


def _bundle_json(bundle: Any) -> dict[str, Any]:
    return {
        "checkpoint_semantic_sha256": bundle.checkpoint_semantic_sha256,
        "checkpoint_sha256": bundle.checkpoint_sha256,
        "checkpoint_size_bytes": bundle.checkpoint_size_bytes,
        "report_semantic_sha256": bundle.report_semantic_sha256,
        "report_sha256": bundle.report_sha256,
        "report_size_bytes": bundle.report_size_bytes,
        "selected_c": bundle.selected_c,
        "selected_candidate_index": bundle.selected_candidate_index,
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
        "final_refit_performed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "phase1g_root_strict_verify_is_external_prerequisite": True,
        "status": "success",
    }


def _dispatch(command: str, session: ProbeTrainingCliSession) -> dict[str, Any]:
    """Dispatch one already-validated session; tests may inject synthetic APIs."""

    api = session.api
    context = session.context
    base = _base_summary(command, api.ARTIFACT_NAMESPACE)
    api.assert_anchors(
        session.anchors,
        project_root=PROJECT_ROOT,
        runtime=context.runtime,
    )
    if command == "verify-input":
        result = {
            **base,
            "action": "verified-input",
            "contract_sha256": session.anchors["contract_sha256"],
            "execution_files_sha256": session.anchors["files_sha256"],
            "metric_evaluation_performed": False,
            "prediction_replay_performed": False,
            "probe_fit_performed": False,
            "source_row_count": context.dataset.source_row_count,
            "train_binary_count": len(context.dataset.train.labels),
            "validation_binary_count": len(context.dataset.validation.labels),
        }
    elif command == "train":
        transaction = api.run_production_transaction(
            context,
            project_root=PROJECT_ROOT,
        )
        result = {
            **base,
            "action": transaction.action,
            "bundle": _bundle_json(transaction.bundle),
            "evidence": _evidence_json(transaction.evidence),
            "metric_evaluation_performed": True,
            "prediction_replay_performed": True,
            "probe_fit_performed": transaction.fit_performed,
        }
    elif command == "verify":
        bundle = api.verify_bundle(
            paths=session.paths,
            dataset=context.dataset,
            anchors=session.anchors,
            policy=api.production_policy,
        )
        evidence = api.verify_evidence_structural(
            paths=session.paths,
            dataset=context.dataset,
            anchors=session.anchors,
            policy=api.production_policy,
        )
        if evidence.bundle != bundle:
            raise ProbeTrainingCliError("structural bundle/evidence summaries differ")
        result = {
            **base,
            "action": "verified-structural",
            "bundle": _bundle_json(bundle),
            "evidence": _evidence_json(evidence),
            "metric_evaluation_performed": False,
            "prediction_replay_performed": False,
            "probe_fit_performed": False,
        }
    elif command == "strict-replay":
        evidence = api.verify_evidence_strict(
            paths=session.paths,
            dataset=context.dataset,
            anchors=session.anchors,
            policy=api.production_policy,
        )
        result = {
            **base,
            "action": "verified-strict-no-fit-replay",
            "bundle": _bundle_json(evidence.bundle),
            "evidence": _evidence_json(evidence),
            "metric_evaluation_performed": True,
            "prediction_replay_performed": True,
            "probe_fit_performed": False,
            "replay_source": "saved-scaler-and-candidate-parameters",
        }
    else:
        raise ProbeTrainingCliError(f"unsupported command: {command}")
    api.assert_anchors(
        session.anchors,
        project_root=PROJECT_ROOT,
        runtime=context.runtime,
    )
    return result


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_production_api,
    session_factory: Callable[[Any], ProbeTrainingCliSession] = (
        _build_production_session
    ),
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every Phase 1-H probe command requires --offline")
    if args.command == "train" and not args.confirm_training:
        parser.error("train requires --confirm-training")
    if args.command != "train" and args.confirm_training:
        parser.error("--confirm-training is valid only for train")
    try:
        validate_process_environment()
        api = api_loader()
        session = session_factory(api)
        summary = _dispatch(args.command, session)
    except ProbeTrainingCliError as error:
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
