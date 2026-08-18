#!/usr/bin/env python3
"""Run or verify the bounded frozen-probe CalculatorEnv live tool pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "run", "verify", "strict-replay"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-live-pilot", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.offline:
        parser.error("every live pilot command requires --offline")
    if arguments.command == "run" and not arguments.confirm_live_pilot:
        parser.error("run requires --confirm-live-pilot")
    if arguments.command != "run" and arguments.confirm_live_pilot:
        parser.error("confirmation is allowed only for run")
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.agent.calculator_live_multistep import (
            PilotPaths,
            capture_execution_context,
            run_once,
            verify_input,
            verify_result,
        )

        paths = PilotPaths.production_paths()
        if arguments.command == "verify-input":
            value, action, strict = verify_input(), "verified-input", False
        elif arguments.command == "run":
            value = run_once(paths, context=capture_execution_context())
            action, strict = "ran", False
        else:
            strict = arguments.command == "strict-replay"
            value = verify_result(paths, strict_replay=strict)
            action = "strict-replayed" if strict else "verified"
    except Exception as error:
        parser.error(f"live pilot failed: {type(error).__name__}")
    aggregate = value.get("aggregate", {})
    print(
        json.dumps(
            {
                "action": action,
                "assigned_task_count": aggregate.get("assigned_task_count", value.get("task_count", 3)),
                "model_or_probe_inference_performed": False,
                "network_performed": False,
                "performance_values_read": action != "verified-input",
                "production_state": value.get("production_state", "complete"),
                "raw_or_sensitive_value_emitted": False,
                "status": "success",
                "strict_replay_performed": strict,
                "tool_execution_count": aggregate.get("tool_call_count", 0),
                "trace_persisted": action == "ran",
                "workflow_executed": action == "ran",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
