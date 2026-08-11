#!/usr/bin/env python3
"""Author or verify the fixed cross-benchmark verification-failure evidence."""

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
        cross_benchmark_divergence_failure as api,
    )

    return api


def main(
    argv: Sequence[str] | None = None,
    *,
    api_loader: Callable[[], Any] = _load_api,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every failure-evidence command requires --offline")
    try:
        api = api_loader()
        summary = (
            api.author_failure_evidence()
            if args.command == "author"
            else api.verify_failure_evidence()
        )
    except Exception as error:
        parser.error(str(error))
    print(json.dumps({
        "action": args.command,
        "aggregate_decomposition_computed": False,
        "aggregate_decomposition_replayed": False,
        "analysis_result_claim_accepted": False,
        "causal_or_significance_claim_computed": False,
        "failure_evidence_file_sha256": summary.evidence_file_sha256,
        "failure_evidence_semantic_sha256": summary.evidence_semantic_sha256,
        "failure_evidence_size_bytes": summary.evidence_size_bytes,
        "fit_prediction_or_tool_operation_performed": False,
        "new_policy_prompt_threshold_or_winner_selected": False,
        "result_files_modified": False,
        "result_json_file_sha256": summary.result_json_file_sha256,
        "result_markdown_file_sha256": summary.result_markdown_file_sha256,
        "result_metrics_interpreted": False,
        "result_semantic_sha256": summary.result_semantic_sha256,
        "row_level_values_read": False,
        "versioned_verifier_only_correction_required": True,
    }, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
