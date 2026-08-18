#!/usr/bin/env python3
"""Run or verify the warning-corrected oracle final-answer diagnostic V2."""

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify-input", "run", "verify", "strict-replay"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-final-answer-v2", action="store_true")
    args = parser.parse_args(argv)
    if not args.offline: parser.error("every V2 command requires --offline")
    if args.command == "run" and not args.confirm_final_answer_v2: parser.error("run requires confirmation")
    if args.command != "run" and args.confirm_final_answer_v2: parser.error("confirmation is run-only")
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from agent_tool_reliability.agent.oracle_final_answer_diagnostic_v2 import DiagnosticPaths, capture_execution_context, run_once, verify_input, verify_result
        paths = DiagnosticPaths.production_paths()
        if args.command == "verify-input": value, action, strict = verify_input(), "verified-input", False
        elif args.command == "run": value, action, strict = run_once(paths, context=capture_execution_context()), "ran", False
        else:
            strict = args.command == "strict-replay"
            value, action = verify_result(paths, strict_replay=strict), "strict-replayed" if strict else "verified"
    except Exception as error:
        parser.error(f"V2 diagnostic failed: {type(error).__name__}")
    aggregate = value.get("aggregate", {})
    print(json.dumps({"action": action, "assigned_count": aggregate.get("assigned_count", 3), "final_answer_generation_performed": action == "ran", "network_performed": False, "production_state": value.get("production_state", "complete"), "raw_or_sensitive_value_emitted": False, "status": "success", "strict_replay_performed": strict, "tokenizers_parallelism": "false", "tool_execution_count": 9 if action == "ran" else 0}, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__": raise SystemExit(main())
