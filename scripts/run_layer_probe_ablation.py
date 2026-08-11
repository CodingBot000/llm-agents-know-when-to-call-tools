#!/usr/bin/env python3
"""Run or verify the fixed Phase 12 two-layer validation ablation."""

from __future__ import annotations

import argparse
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
COMMANDS = ("verify-input", "run", "verify", "strict-replay")


class LayerProbeAblationCliError(RuntimeError):
    """The fixed Phase 12 CLI boundary is missing or inconsistent."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: use only frozen local files and locked environments.",
    )
    parser.add_argument(
        "--confirm-ablation",
        action="store_true",
        help="Required only for the one-shot production run command.",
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
            raise LayerProbeAblationCliError(
                f"required process environment differs: {name}={actual!r}; "
                f"expected {expected!r}"
            )
        result[name] = actual
    return result


def _load_production_api() -> Any:
    """Import the numeric runner only after the six process gates pass."""

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.models import layer_probe_ablation as core

    if dict(core.probe.REQUIRED_ENVIRONMENT) != REQUIRED_PROCESS_ENVIRONMENT:
        raise LayerProbeAblationCliError("CLI and core process policies differ")
    return SimpleNamespace(
        artifact_namespace=core.ARTIFACT_NAMESPACE,
        error=core.LayerProbeAblationError,
        verify_input=core.verify_production_input_state,
        run=core.run_production_ablation_transaction,
        verify=core.verify_production_ablation_structural,
        strict_replay=core.strict_replay_production_ablation,
    )


def _bundle_summary(value: Any) -> dict[str, Any]:
    return {
        "checkpoint_semantic_sha256": value.checkpoint_semantic_sha256,
        "checkpoint_sha256": value.checkpoint_sha256,
        "checkpoint_size_bytes": value.checkpoint_size_bytes,
        "marker_sha256": value.marker_sha256,
        "report_semantic_sha256": value.report_semantic_sha256,
        "report_sha256": value.report_sha256,
        "report_size_bytes": value.report_size_bytes,
    }


def _evidence_summary(value: Any) -> dict[str, Any]:
    return {
        "file_sha256": value.file_sha256,
        "semantic_sha256": value.semantic_sha256,
        "size_bytes": value.size_bytes,
    }


def _base(command: str, namespace: str) -> dict[str, Any]:
    return {
        "artifact_namespace": namespace,
        "command": command,
        "model_generation_or_tool_operation_performed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "representation_or_policy_winner_selected": False,
        "status": "success",
    }


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    base = _base(command, api.artifact_namespace)
    if command == "verify-input":
        value = api.verify_input(PROJECT_ROOT)
        return {
            **base,
            "action": "verified-input-metadata-only",
            "contract_file_sha256": value["contract_file_sha256"],
            "contract_semantic_sha256": value["contract_semantic_sha256"],
            "feature_tensor_decoded": False,
            "fit_performed": False,
            "metric_evaluation_performed": False,
            "resume_action": value["resume_action"],
            "runner_commit_sha": value["execution_provenance"][
                "runner_commit_sha"
            ],
            "strict_replay_performed": False,
        }
    if command == "run":
        value = api.run(project_root=PROJECT_ROOT)
        return {
            **base,
            "action": value.action,
            "bundle": _bundle_summary(value.bundle),
            "evidence": _evidence_summary(value.evidence),
            "fit_performed": value.fit_performed,
            "metric_evaluation_performed": (
                value.fit_performed or value.strict_replay_performed
            ),
            "strict_replay_performed": value.strict_replay_performed,
        }
    if command == "verify":
        value = api.verify(PROJECT_ROOT)
        return {
            **base,
            "action": "verified-structural",
            "bundle": _bundle_summary(value.bundle),
            "evidence": _evidence_summary(value),
            "feature_tensor_decoded": False,
            "fit_performed": False,
            "metric_evaluation_performed": False,
            "strict_replay_performed": False,
        }
    if command == "strict-replay":
        value = api.strict_replay(PROJECT_ROOT)
        return {
            **base,
            "action": "verified-saved-parameter-strict-replay",
            "bundle": _bundle_summary(value),
            "feature_tensor_decoded": True,
            "fit_performed": False,
            "metric_evaluation_performed": True,
            "strict_replay_performed": True,
        }
    raise LayerProbeAblationCliError(f"unsupported command: {command}")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_production_api,
) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if not arguments.offline:
        parser.error("every Phase 12 ablation command requires --offline")
    if arguments.confirm_ablation != (arguments.command == "run"):
        parser.error("--confirm-ablation is required only for run")
    try:
        validate_process_environment()
        api = api_loader()
        summary = _dispatch(arguments.command, api)
    except LayerProbeAblationCliError as error:
        parser.error(str(error))
    except Exception as error:
        error_type = getattr(locals().get("api"), "error", None)
        if error_type is not None and isinstance(error, error_type):
            parser.error(str(error))
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
