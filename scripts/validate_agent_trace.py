#!/usr/bin/env python3
"""Validate, locally store, or verify one Phase 13 agent trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"


def _read_stdin_bytes(maximum: int) -> bytes:
    stream = getattr(sys.stdin, "buffer", sys.stdin)
    payload = stream.read(maximum + 1)
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    if len(payload) > maximum:
        raise ValueError("agent trace stdin exceeds the byte limit")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "store", "verify"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-store", action="store_true")
    parser.add_argument("--trace-id")
    arguments = parser.parse_args(argv)
    if not arguments.offline:
        parser.error("every agent-trace command requires --offline")
    if arguments.command == "store" and not arguments.confirm_store:
        parser.error("store requires --confirm-store")
    if arguments.command != "store" and arguments.confirm_store:
        parser.error("--confirm-store is allowed only for store")
    if arguments.command == "verify" and arguments.trace_id is None:
        parser.error("verify requires --trace-id")
    if arguments.command != "verify" and arguments.trace_id is not None:
        parser.error("--trace-id is allowed only for verify")

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    try:
        from agent_tool_reliability.observability.agent_trace import (
            LOCAL_TRACE_RELATIVE_ROOT,
            MAX_TRACE_FILE_BYTES,
            AgentTraceError,
            load_trace_bytes,
            store_trace,
            trace_file_sha256,
            verify_stored_trace,
        )
    except (ImportError, OSError, RuntimeError) as error:
        parser.error(f"agent trace runtime import failed: {type(error).__name__}")
    try:
        if arguments.command in ("validate", "store"):
            value = load_trace_bytes(_read_stdin_bytes(MAX_TRACE_FILE_BYTES))
        else:
            value = verify_stored_trace(arguments.trace_id)
        if arguments.command == "store":
            store_trace(value)
        action = {
            "validate": "validated",
            "store": "stored",
            "verify": "verified",
        }[arguments.command]
        summary = {
            "action": action,
            "agent_or_model_invoked": False,
            "contract": "configs/observability/agent_trace.v1.json",
            "field_count": len(value),
            "local_trace_root": LOCAL_TRACE_RELATIVE_ROOT,
            "network_performed": False,
            "performance_metric_computed": False,
            "raw_or_sensitive_value_emitted": False,
            "status": "success",
            "tool_executed": False,
            "trace_file_sha256": trace_file_sha256(value),
            "trace_persisted": arguments.command == "store",
        }
    except AgentTraceError as error:
        parser.error(str(error))
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(f"agent trace operation failed: {type(error).__name__}")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
