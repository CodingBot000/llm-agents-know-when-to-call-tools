#!/usr/bin/env python3
"""Score and evaluate the frozen Phase 7 multi-step probe transfer."""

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
COMMANDS = (
    "verify-input",
    "complete-preflight",
    "verify-preflight",
    "evaluate",
    "verify",
    "strict-replay",
)
REQUIRED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}


class MultiStepTransferCliError(RuntimeError):
    """The fixed probe-v2 CLI boundary differs."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-preflight-score", action="store_true")
    parser.add_argument("--confirm-evaluation", action="store_true")
    return parser


def validate_process_environment(
    environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    observed = os.environ if environment is None else environment
    result: dict[str, str] = {}
    for name, expected in REQUIRED_ENVIRONMENT.items():
        actual = observed.get(name)
        if actual != expected:
            raise MultiStepTransferCliError(
                f"required process environment differs: {name}={actual!r}"
            )
        result[name] = actual
    return result


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import multistep_probe_features as feature
    from agent_tool_reliability.evaluation import multistep_probe_transfer as api

    return SimpleNamespace(
        errors=(feature.MultiStepFeatureError, api.MultiStepTransferError),
        namespace=api.contract.ARTIFACT_NAMESPACE,
        capture=feature.capture_execution_context,
        paths=api.EvaluationPaths.production,
        verify_inputs=api.verify_production_score_inputs,
        complete_preflight=api.production_complete_preflight,
        verify_preflight=api.verify_completed_preflight,
        evaluate=api.production_evaluate,
        verify=api.verify_evaluation_structural,
        strict_replay=api.strict_replay_evaluation,
    )


def _base(command: str, namespace: str) -> dict[str, Any]:
    return {
        "artifact_namespace": namespace,
        "command": command,
        "fit_refit_or_selection_performed": False,
        "generation_or_tool_execution_performed": False,
        "network_performed": False,
        "official_test_access_performed": False,
        "offline": True,
        "status": "success",
    }


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    base = _base(command, api.namespace)
    if command == "verify-input":
        metadata = api.verify_inputs()
        context = api.capture(require_clean=True)
        return {
            **base,
            "action": "verified-input",
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "execution_files_sha256": context.files_sha256,
            "metric_evaluation_performed": False,
            "saved_parameter_score_performed": False,
        }
    if command == "complete-preflight":
        context = api.capture(require_clean=True)
        summary = api.complete_preflight(context)
        return {
            **base,
            "action": summary.action,
            "evidence_sha256": summary.evidence_sha256,
            "metric_evaluation_performed": summary.metric_evaluation_performed,
            "saved_parameter_score_performed": summary.score_replay_performed,
            "state_count": summary.state_count,
        }
    if command == "verify-preflight":
        metadata = api.verify_inputs()
        context = api.capture(require_clean=True)
        payload = api.verify_preflight(api.paths(), current_execution=context)
        if json.dumps(payload["score_report"]["runtime"], sort_keys=True, separators=(",", ":")) != json.dumps(metadata["runtime"], sort_keys=True, separators=(",", ":")):
            raise MultiStepTransferCliError("preflight runtime identity differs")
        return {
            **base,
            "action": "verified-preflight",
            "metric_evaluation_performed": False,
            "saved_parameter_score_performed": False,
            "state_count": payload["score_report"]["state_count"],
        }
    if command == "evaluate":
        context = api.capture(require_clean=True)
        summary = api.evaluate(context)
        return {
            **base,
            "action": summary.action,
            "evidence_sha256": summary.evidence_sha256,
            "metric_evaluation_performed": summary.metric_evaluation_performed,
            "saved_parameter_score_performed": summary.score_replay_performed,
            "state_count": summary.state_count,
        }
    if command == "verify":
        metadata = api.verify_inputs()
        payload = api.verify(api.paths())
        if json.dumps(payload["result"]["runtime"], sort_keys=True, separators=(",", ":")) != json.dumps(metadata["runtime"], sort_keys=True, separators=(",", ":")):
            raise MultiStepTransferCliError("evaluation runtime identity differs")
        return {
            **base,
            "action": "verified",
            "metric_evaluation_performed": False,
            "saved_parameter_score_performed": False,
            "state_count": payload["result"]["state_count"],
        }
    if command == "strict-replay":
        metadata = api.verify_inputs()
        payload = api.verify(api.paths())
        if json.dumps(payload["result"]["runtime"], sort_keys=True, separators=(",", ":")) != json.dumps(metadata["runtime"], sort_keys=True, separators=(",", ":")):
            raise MultiStepTransferCliError("evaluation runtime identity differs")
        replay = api.strict_replay(api.paths())
        return {**base, "action": "strict-replay", **replay}
    raise MultiStepTransferCliError("unsupported evaluation command")


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    args = build_parser().parse_args(argv)
    if not args.offline:
        raise MultiStepTransferCliError("--offline is required")
    validate_process_environment()
    if args.confirm_preflight_score is not (args.command == "complete-preflight"):
        raise MultiStepTransferCliError(
            "--confirm-preflight-score is required exactly for complete-preflight"
        )
    if args.confirm_evaluation is not (args.command == "evaluate"):
        raise MultiStepTransferCliError(
            "--confirm-evaluation is required exactly for evaluate"
        )
    api = api_loader()
    try:
        result = _dispatch(args.command, api)
    except api.errors as error:
        raise MultiStepTransferCliError(str(error)) from error
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MultiStepTransferCliError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
