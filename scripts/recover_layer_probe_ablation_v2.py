#!/usr/bin/env python3
"""Recover or verify the preserved Phase 12 layer-ablation evidence."""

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
COMMANDS = ("verify-input", "recover-evidence", "verify", "strict-replay")


class LayerProbeRecoveryCliError(RuntimeError):
    """The fixed recovery CLI boundary differs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-recovery", action="store_true")
    return parser


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    observed = os.environ if environment is None else environment
    result: dict[str, str] = {}
    for name, expected in REQUIRED_PROCESS_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise LayerProbeRecoveryCliError(
                f"required process environment differs: {name}={actual!r}; "
                f"expected {expected!r}"
            )
        result[name] = actual
    return result


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.models import layer_probe_ablation_recovery_v2 as core

    if dict(core.probe.REQUIRED_ENVIRONMENT) != REQUIRED_PROCESS_ENVIRONMENT:
        raise LayerProbeRecoveryCliError("CLI and recovery runtime policies differ")
    return SimpleNamespace(
        namespace=core.ARTIFACT_NAMESPACE,
        error=core.LayerProbeAblationRecoveryError,
        verify_input=core.verify_production_recovery_input,
        recover=core.run_production_recovery,
        verify=core.verify_production_recovery_structural,
        strict_replay=core.strict_replay_production_recovered_result,
    )


def _original_summary(value: Any) -> dict[str, Any]:
    return {
        "checkpoint_semantic_sha256": value.checkpoint_semantic_sha256,
        "checkpoint_sha256": value.checkpoint_sha256,
        "checkpoint_size_bytes": value.checkpoint_size_bytes,
        "marker_sha256": value.marker_sha256,
        "report_semantic_sha256": value.report_semantic_sha256,
        "report_sha256": value.report_sha256,
        "report_size_bytes": value.report_size_bytes,
    }


def _recovery_summary(value: Any) -> dict[str, Any]:
    return {
        "marker_sha256": value.marker_sha256,
        "report_semantic_sha256": value.report_semantic_sha256,
        "report_sha256": value.report_sha256,
        "report_size_bytes": value.report_size_bytes,
    }


def _base(command: str, namespace: str) -> dict[str, Any]:
    return {
        "artifact_namespace": namespace,
        "command": command,
        "fit_performed": False,
        "model_generation_or_tool_operation_performed": False,
        "official_test_rows_accessed": False,
        "offline": True,
        "production_command_retried": False,
        "representation_or_policy_winner_selected": False,
        "score_or_metric_recalculated": False,
        "status": "success",
    }


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    base = _base(command, api.namespace)
    if command == "verify-input":
        value = api.verify_input(PROJECT_ROOT)
        return {
            **base,
            "action": "verified-input-metadata-only",
            "contract_file_sha256": value["contract_file_sha256"],
            "contract_semantic_sha256": value["contract_semantic_sha256"],
            "metric_values_read": False,
            "recovery_commit_sha1": value["recovery_provenance"][
                "recovery_commit_sha1"
            ],
            "resume_action": value["resume_action"],
            "source_tensor_loaded": False,
            "structural_recovery_executed": False,
        }
    if command == "recover-evidence":
        value = api.recover(PROJECT_ROOT)
        return {
            **base,
            "action": value.action,
            "evidence": {
                "file_sha256": value.evidence.file_sha256,
                "semantic_sha256": value.evidence.semantic_sha256,
                "size_bytes": value.evidence.size_bytes,
            },
            "metric_values_read": value.metric_values_read,
            "original_bundle": _original_summary(value.evidence.original_bundle),
            "recovery_bundle": _recovery_summary(value.evidence.recovery_bundle),
            "source_tensor_loaded": value.source_tensor_loaded,
            "strict_replay_performed": False,
        }
    if command == "verify":
        value = api.verify(PROJECT_ROOT)
        return {
            **base,
            "action": "verified-corrected-structural",
            "evidence": {
                "file_sha256": value.file_sha256,
                "semantic_sha256": value.semantic_sha256,
                "size_bytes": value.size_bytes,
            },
            "metric_values_read": True,
            "original_bundle": _original_summary(value.original_bundle),
            "recovery_bundle": _recovery_summary(value.recovery_bundle),
            "source_tensor_loaded": False,
            "strict_replay_performed": False,
        }
    if command == "strict-replay":
        value = api.strict_replay(PROJECT_ROOT)
        return {
            **base,
            "action": "verified-post-recovery-saved-parameter-strict-replay",
            "metric_values_read": True,
            "original_bundle": _original_summary(value),
            "source_tensor_loaded": True,
            "score_or_metric_recalculated": True,
            "strict_replay_performed": True,
        }
    raise LayerProbeRecoveryCliError(f"unsupported command: {command}")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if not arguments.offline:
        parser.error("every recovery command requires --offline")
    if arguments.confirm_recovery != (arguments.command == "recover-evidence"):
        parser.error("--confirm-recovery is required only for recover-evidence")
    try:
        validate_process_environment()
        api = api_loader()
        summary = _dispatch(arguments.command, api)
    except LayerProbeRecoveryCliError as error:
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
