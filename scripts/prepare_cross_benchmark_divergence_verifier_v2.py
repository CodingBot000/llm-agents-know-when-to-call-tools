#!/usr/bin/env python3
"""Author or verify the cross-benchmark verifier-only correction contract."""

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
        cross_benchmark_divergence_verifier_contract_v2 as api,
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
        parser.error("every verifier-contract command requires --offline")
    try:
        api = api_loader()
        summary = (
            api.author_contract()
            if args.command == "author"
            else api.verify_contract_file()
        )
    except Exception as error:
        parser.error(str(error))
    print(json.dumps({
        "action": args.command,
        "aggregate_decomposition_replayed": False,
        "contract_file_sha256": summary["contract_file_sha256"],
        "contract_semantic_sha256": summary["contract_semantic_sha256"],
        "contract_size_bytes": summary["contract_size_bytes"],
        "corrected_verification_performed": False,
        "fit_prediction_or_tool_operation_performed": False,
        "new_policy_prompt_threshold_or_winner_selected": False,
        "planned_runner_file_count": summary["planned_runner_file_count"],
        "preserved_result_file_count": summary["preserved_result_file_count"],
        "result_files_modified": False,
        "result_metrics_interpreted": False,
        "row_level_values_read": False,
    }, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
