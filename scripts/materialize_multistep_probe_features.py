#!/usr/bin/env python3
"""Materialize the fixed Phase 7 multi-step hidden-state features."""

from __future__ import annotations

import argparse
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
    "preflight",
    "verify-preflight-features",
    "materialize",
    "verify-features",
)


class MultiStepFeatureCliError(RuntimeError):
    """The fixed feature CLI boundary differs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-feature-forward", action="store_true")
    return parser


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import multistep_probe_features as api

    return SimpleNamespace(
        errors=(api.MultiStepFeatureError,),
        namespace=api.contract.ARTIFACT_NAMESPACE,
        capture=api.capture_execution_context,
        verify_inputs=api.verify_production_inputs,
        paths=api.FeaturePaths.production,
        run_preflight=api.production_prepare_preflight,
        verify_prepared=api.verify_prepared_preflight,
        run_features=api.production_materialize_features,
        verify_features=api.verify_completed_features,
    )


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    base = {
        "artifact_namespace": api.namespace,
        "command": command,
        "fit_refit_or_selection_performed": False,
        "generation_or_tool_execution_performed": False,
        "metric_evaluation_performed": False,
        "network_performed": False,
        "offline": True,
        "status": "success",
    }
    if command == "verify-input":
        inputs = api.verify_inputs()
        context = api.capture(require_clean=True)
        return {
            **base,
            "action": "verified-input",
            "contract_sha256": inputs["contract_sha256"],
            "execution_files_sha256": context.files_sha256,
            "feature_forward_performed": False,
            "source_task_count": 450,
            "state_count": 1_350,
        }
    if command == "preflight":
        context = api.capture(require_clean=True)
        summary = api.run_preflight(context)
        return {
            **base,
            "action": summary.action,
            "awaiting_probe_score": summary.awaiting_probe_score,
            "feature_forward_performed": summary.feature_forward_performed,
            "state_count": summary.state_count,
        }
    if command == "verify-preflight-features":
        report = api.verify_prepared(api.paths())
        return {
            **base,
            "action": "verified-preflight-features",
            "feature_forward_performed": False,
            "state_count": report["summary"]["state_count"],
        }
    if command == "materialize":
        context = api.capture(require_clean=True)
        summary = api.run_features(context)
        return {
            **base,
            "action": summary.action,
            "evidence_sha256": summary.evidence_sha256,
            "feature_forward_performed": summary.feature_forward_performed,
            "state_count": summary.state_count,
        }
    if command == "verify-features":
        payload = api.verify_features(api.paths())
        return {
            **base,
            "action": "verified-features",
            "feature_forward_performed": False,
            "state_count": payload["report"]["summary"]["state_count"],
        }
    raise MultiStepFeatureCliError("unsupported feature command")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    args = build_parser().parse_args(argv)
    if not args.offline:
        raise MultiStepFeatureCliError("--offline is required")
    mutating = args.command in {"preflight", "materialize"}
    if args.confirm_feature_forward is not mutating:
        raise MultiStepFeatureCliError(
            "--confirm-feature-forward is required exactly for numeric feature commands"
        )
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
        raise MultiStepFeatureCliError("MPS fallback must remain disabled")
    api = api_loader()
    try:
        result = _dispatch(args.command, api)
    except api.errors as error:
        raise MultiStepFeatureCliError(str(error)) from error
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MultiStepFeatureCliError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
