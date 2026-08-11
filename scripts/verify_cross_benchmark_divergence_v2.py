#!/usr/bin/env python3
"""Verify the preserved divergence result with the preregistered v2 correction."""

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
        cross_benchmark_divergence_verifier_v2 as api,
    )

    return api


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("verify-input", "verify-result", "verify", "strict-replay"),
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-verification", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every corrected-verifier command requires --offline")
    if args.command == "verify-result" and not args.confirm_verification:
        parser.error("verify-result requires --confirm-verification")
    if args.command != "verify-result" and args.confirm_verification:
        parser.error(
            "--confirm-verification is allowed only for verify-result"
        )
    try:
        api = api_loader()
        if args.command == "verify-input":
            summary, _ = api.verify_production_inputs()
            payload = {
                "action": "verified-input",
                "contract_file_sha256": summary.contract_file_sha256,
                "contract_semantic_sha256": summary.contract_semantic_sha256,
                "corrected_aggregate_replay_performed": False,
                "execution_commit": summary.execution_commit,
                "execution_tree": summary.execution_tree,
                "preserved_result_file_count": summary.preserved_result_file_count,
                "result_claim_accepted": False,
                "resume_action": summary.resume_action,
            }
        else:
            if args.command == "verify-result":
                summary = api.run_verification_transaction()
            elif args.command == "verify":
                summary = api.verify_outputs_structural()
            else:
                summary = api.strict_replay()
            payload = {
                "action": summary.action,
                "corrected_aggregate_replay_performed": (
                    summary.corrected_replay_performed
                ),
                "evidence_file_sha256": summary.evidence_file_sha256,
                "evidence_semantic_sha256": summary.evidence_semantic_sha256,
                "report_file_sha256": summary.report_file_sha256,
                "report_semantic_sha256": summary.report_semantic_sha256,
                "result_claim_accepted": summary.result_claim_accepted,
            }
        payload.update({
            "causal_or_significance_claim_computed": False,
            "fit_prediction_or_tool_operation_performed": False,
            "new_policy_prompt_threshold_or_winner_selected": False,
            "pooled_cross_population_effect_computed": False,
            "preserved_result_files_modified": False,
            "result_metrics_interpreted": False,
            "row_level_values_read": False,
            "status": "success",
        })
        print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
