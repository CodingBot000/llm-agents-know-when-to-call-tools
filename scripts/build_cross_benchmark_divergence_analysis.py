#!/usr/bin/env python3
"""Verify inputs, build, or verify the fixed cross-benchmark analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def _load_api() -> Any:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import (
        cross_benchmark_divergence_analysis as api,
    )

    return api


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "build", "verify"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-analysis", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every command requires --offline")
    if args.command == "build" and not args.confirm_analysis:
        parser.error("build requires --confirm-analysis")
    if args.command != "build" and args.confirm_analysis:
        parser.error("--confirm-analysis is allowed only for build")
    try:
        api = api_loader()
        if args.command == "verify-input":
            summary, _, _, _ = api.verify_production_inputs()
            outputs: list[Path] = []
            action = "verified-input"
            decomposition = False
            aggregate_replay = False
            semantic_sha256 = None
        elif args.command == "build":
            json_path, markdown_path, result = api.write_analysis()
            outputs = [json_path, markdown_path]
            action = "built"
            decomposition = True
            aggregate_replay = False
            semantic_sha256 = result["semantic_sha256"]
            summary = None
        else:
            json_path, markdown_path, result = api.verify_analysis()
            outputs = [json_path, markdown_path]
            action = "verified"
            decomposition = False
            aggregate_replay = True
            semantic_sha256 = result["semantic_sha256"]
            summary = None
        payload = {
            "action": action,
            "aggregate_decomposition_computed": decomposition,
            "aggregate_decomposition_replayed": aggregate_replay,
            "causal_or_significance_claim_computed": False,
            "fit_prediction_or_tool_operation_performed": False,
            "new_policy_prompt_threshold_or_winner_selected": False,
            "outputs": [
                path.relative_to(PROJECT_ROOT).as_posix() for path in outputs
            ],
            "pooled_cross_population_effect_computed": False,
            "result_semantic_sha256": semantic_sha256,
            "row_level_values_read": False,
            "status": "success",
        }
        if summary is not None:
            payload.update({
                "contract_file_sha256": summary.contract_file_sha256,
                "contract_semantic_sha256": summary.contract_semantic_sha256,
                "execution_commit": summary.execution_commit,
                "execution_tree": summary.execution_tree,
                "populations": list(summary.populations),
                "resume_action": summary.resume_action,
                "source_count": summary.source_count,
            })
        print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
