#!/usr/bin/env python3
"""Run the preregistered official-test materialization v3 campaign."""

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
    "materialize-labels",
    "materialize-features",
    "readiness",
    "verify",
)
MUTATING_COMMANDS = {
    "preflight", "materialize-labels", "materialize-features", "readiness"
}


class OfficialMaterializationCliError(RuntimeError):
    """The fixed CLI boundary is invalid."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required for every command; network access is forbidden.",
    )
    parser.add_argument(
        "--confirm-materialization",
        action="store_true",
        help="Required only for the four one-shot materialization commands.",
    )
    return parser


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import (
        probe_official_test_materialization_v3 as core,
    )

    return SimpleNamespace(
        errors=(core.OfficialTestMaterializationV3Error,),
        Paths=core.MaterializationPaths,
        capture=core.capture_execution_context,
        inspect=core.inspect_state,
        load=core.load_source_and_plan,
        materialize=core.run_production_materialization_stage,
        preflight=core.run_production_preflight_campaign,
        readiness=core.run_production_readiness_campaign,
        verify_all=core.verify_all,
        verify_completion=core.verify_completion_evidence,
        verify_preflight=core.verify_preflight,
        verify_readiness=core.verify_readiness,
    )


def _base(command: str) -> dict[str, Any]:
    return {
        "command": command,
        "id_domain_adapter_performed": False,
        "network_accessed": False,
        "official_test_metric_or_performance_observed": False,
        "offline": True,
        "prediction_or_metric_computed": False,
        "probe_refit_performed": False,
        "status": "success",
    }


def _dispatch(command: str, api: Any) -> dict[str, Any]:
    paths = api.Paths.production(PROJECT_ROOT)
    execution = api.capture(PROJECT_ROOT, require_clean=True)
    tasks, plan = api.load(paths)
    state = api.inspect(paths=paths, plan=plan, production=True)
    if any(state["candidates"].values()):
        stage = next(name for name, present in state["candidates"].items() if present)
        raise OfficialMaterializationCliError(
            f"orphan candidate requires inspection: {stage}"
        )
    base = _base(command)
    if command == "verify-input":
        return {
            **base,
            "action": "verified-input",
            "execution_files_sha256": execution.files_sha256,
            "feature_materialization_performed": False,
            "label_materialization_performed": False,
            "model_or_tokenizer_loaded": False,
            "row_count": len(plan.rows),
            "shard_count": len(plan.shards),
            "state": state,
        }
    if command == "preflight":
        result, performed = api.preflight(
            paths=paths,
            execution=execution,
        )
        return {
            **base,
            "action": "run" if performed else "skip",
            "evidence_sha256": result["semantic_sha256"],
            "feature_materialization_performed": performed,
            "id_domain_adapter_performed": performed,
            "label_materialization_performed": performed,
            "model_or_tokenizer_loaded": performed,
            "outcome": result["outcome"]["outcome"],
            "preflight_row_count": len(plan.preflight_rows),
        }
    if command in {"materialize-labels", "materialize-features"}:
        stage = "labels" if command == "materialize-labels" else "features"
        result = api.materialize(
            stage=stage,
            paths=paths,
            execution=execution,
        )
        return {
            **base,
            **result,
            "feature_materialization_performed": stage == "features" and result["ran_shards"] > 0,
            "id_domain_adapter_performed": result["ran_shards"] > 0,
            "label_materialization_performed": stage == "labels" and result["ran_shards"] > 0,
            "model_or_tokenizer_loaded": result["ran_shards"] > 0,
        }
    if command == "readiness":
        result, performed = api.readiness(
            paths=paths,
            execution=execution,
        )
        return {
            **base,
            "action": "run" if performed else "skip",
            "evidence_sha256": result["semantic_sha256"],
            "feature_materialization_performed": False,
            "label_materialization_performed": False,
            "materialization_ready": result["outcome"]["gate"]["materialization_ready"],
            "model_or_tokenizer_loaded": False,
            "row_count": result["outcome"]["row_count"],
        }
    # Verify the longest completed prefix without creating or changing files.
    next_command = "preflight"
    verified: list[str] = []
    if state["evidence"]["preflight"]:
        api.verify_preflight(paths=paths, plan=plan, production=True)
        verified.append("preflight")
        next_command = "materialize-labels"
    if state["evidence"]["labels"]:
        api.verify_completion(
            stage="labels", paths=paths, plan=plan, production=True
        )
        verified.append("labels")
        next_command = "materialize-features"
    if state["evidence"]["features"]:
        api.verify_completion(
            stage="features", paths=paths, plan=plan, production=True
        )
        verified.append("features")
        next_command = "readiness"
    if state["evidence"]["readiness"]:
        api.verify_readiness(paths=paths, plan=plan, production=True)
        verified.append("readiness")
        next_command = "stop-before-evaluation"
    return {
        **base,
        "action": "verified-current-prefix",
        "feature_materialization_performed": False,
        "label_materialization_performed": False,
        "model_or_tokenizer_loaded": False,
        "next_command": next_command,
        "row_count": len(plan.rows),
        "state": state,
        "verified_stages": verified,
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.confirm_materialization != (args.command in MUTATING_COMMANDS):
        parser.error(
            "--confirm-materialization is required only for preflight, "
            "materialize-labels, materialize-features, and readiness"
        )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        api = api_loader()
        summary = _dispatch(args.command, api)
    except OfficialMaterializationCliError as error:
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
