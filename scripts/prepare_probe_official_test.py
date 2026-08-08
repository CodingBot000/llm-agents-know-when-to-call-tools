#!/usr/bin/env python3
"""Author or verify the official-test evaluation preregistration contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("author", "verify"))
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Required: do not access the official test split or network.",
    )
    return parser


def _load_api():
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from agent_tool_reliability.evaluation import probe_official_test_contract

    return probe_official_test_contract


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("every official-test contract command requires --offline")
    try:
        api = _load_api()
        if args.command == "author":
            result = api.write_official_test_contract_atomic()
        else:
            result = api.verify_official_test_contract()
    except Exception as error:
        error_type = getattr(
            locals().get("api"), "ProbeOfficialTestContractError", ()
        )
        if error_type and isinstance(error, error_type):
            parser.error(str(error))
        raise
    summary = {
        "action": args.command,
        "artifact_namespace": api.ARTIFACT_NAMESPACE,
        "contract_file_sha256": result.file_sha256,
        "contract_relative_path": result.relative_path,
        "contract_semantic_sha256": result.semantic_sha256,
        "contract_size_bytes": result.size_bytes,
        "fit_prediction_or_metric_performed": False,
        "network_or_subprocess_used": False,
        "official_test_rows_accessed": False,
        "official_test_performance_observed": False,
        "offline": True,
        "status": "success",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
