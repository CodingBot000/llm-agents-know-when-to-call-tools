#!/usr/bin/env python3
"""Inspect process memory with explicit RSS/VSZ/peak units."""

from __future__ import annotations

import argparse
import json
import os

from agent_tool_reliability.observability.resource_snapshot import (
    ResourceObservationError,
    capture_process_snapshot,
    explain_memory_accounting,
    sample_process,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    explain = subparsers.add_parser("explain")
    explain.add_argument("--offline", action="store_true")
    snapshot = subparsers.add_parser("snapshot")
    snapshot.add_argument("--offline", action="store_true")
    snapshot.add_argument("--pid", type=int, default=os.getpid())
    sample = subparsers.add_parser("sample")
    sample.add_argument("--offline", action="store_true")
    sample.add_argument("--pid", type=int, required=True)
    sample.add_argument("--sample-count", type=int, default=60)
    sample.add_argument("--interval-seconds", type=float, default=1.0)
    return parser


def main() -> int:
    parser = _parser()
    arguments = parser.parse_args()
    if not arguments.offline:
        parser.error("every command requires --offline")
    try:
        if arguments.command == "explain":
            result = {
                "action": "explained",
                "network_performed": False,
                "interpretation": explain_memory_accounting(),
            }
        elif arguments.command == "snapshot":
            result = capture_process_snapshot(arguments.pid)
            result = {"action": "snapshotted", "network_performed": False, **result}
        else:
            result = sample_process(
                arguments.pid,
                sample_count=arguments.sample_count,
                interval_seconds=arguments.interval_seconds,
            )
            result = {"action": "sampled", "network_performed": False, **result}
    except (OSError, ResourceObservationError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
