#!/usr/bin/env python3
"""Author or verify the v3-to-evaluation handoff contract without metrics."""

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
    parser.add_argument("--offline", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.offline:
        parser.error("contract authoring and verification require --offline")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.evaluation.probe_official_test_evaluation_contract_v2 import (
            CONTRACT_RELATIVE_PATH,
            numeric_modules_loaded,
            sha256_file,
            verify_contract,
            write_contract,
        )

        before = numeric_modules_loaded()
        value = write_contract() if args.command == "author" else verify_contract()
        after = numeric_modules_loaded()
        if before or after:
            raise RuntimeError(f"numeric packages loaded during contract command: {after}")
        path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
        print(
            json.dumps(
                {
                    "action": "authored" if args.command == "author" else "verified",
                    "command": args.command,
                    "contract_file_sha256": sha256_file(path),
                    "contract_semantic_sha256": value["semantic_sha256"],
                    "fit_refit_selection_or_threshold_search_performed": False,
                    "numeric_packages_loaded": after,
                    "official_test_metric_or_prediction_observed": False,
                    "status": "success",
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
