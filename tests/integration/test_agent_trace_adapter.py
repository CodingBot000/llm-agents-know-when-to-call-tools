from __future__ import annotations

from pathlib import Path
import stat
import tempfile
import unittest

from agent_tool_reliability.observability.agent_trace import (
    inspect_trace_state,
    store_trace,
    verify_stored_trace,
)
from agent_tool_reliability.observability.agent_trace_adapter import adapt_agent_event


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_TRACE_ROOT = PROJECT_ROOT / "experiments/local/phase13/agent_traces_v1"


def event(route: str, trace_id: str) -> dict[str, object]:
    value: dict[str, object] = {
        "adapter_schema_version": 1,
        "trace_id": trace_id,
        "task_id": f"synthetic-{route}",
        "query": f"synthetic {route} query",
        "probe_probability": 0.1 if route == "direct" else 0.9,
        "route": route,
        "tool": None,
        "tool_started_monotonic_ns": None,
        "tool_finished_monotonic_ns": None,
        "tool_result": None,
        "verifier": "not_run",
        "retry_count": 0,
        "final_status": "success",
        "input_tokens": 3,
        "output_tokens": 2,
    }
    if route == "tool":
        value.update(
            {
                "tool": "synthetic_tool",
                "tool_started_monotonic_ns": 10_000_000,
                "tool_finished_monotonic_ns": 12_000_000,
                "tool_result": {"status": "ok"},
                "verifier": "passed",
            }
        )
    return value


class AgentTraceAdapterIntegrationTests(unittest.TestCase):
    def test_synthetic_direct_and_tool_outputs_use_existing_private_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            for route, trace_id in (("direct", "3" * 32), ("tool", "4" * 32)):
                with self.subTest(route=route):
                    trace = adapt_agent_event(event(route, trace_id))
                    path = store_trace(trace, root=root)
                    self.assertEqual(inspect_trace_state(trace_id, root=root), "final")
                    self.assertEqual(verify_stored_trace(trace_id, root=root), trace)
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(root.stat().st_mode), 0o700)

    def test_synthetic_tool_failure_maps_to_abstained_private_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            value = event("tool", "5" * 32)
            value["tool_result"] = {"status": "error"}
            value["verifier"] = "failed"
            value["final_status"] = "abstained"
            trace = adapt_agent_event(value)
            store_trace(trace, root=root)
            stored = verify_stored_trace("5" * 32, root=root)
            self.assertEqual(stored["route"], "tool")
            self.assertEqual(stored["final_status"], "abstained")
            self.assertEqual(stored["tool_latency_ms"], 2.0)

    def test_synthetic_integration_never_mutates_production_trace_inventory(self) -> None:
        before = (
            PRODUCTION_TRACE_ROOT.exists(),
            tuple(
                sorted(
                    (path.name, path.stat().st_ino, path.stat().st_mtime_ns, path.stat().st_size)
                    for path in PRODUCTION_TRACE_ROOT.glob("*")
                )
            ),
        )
        adapt_agent_event(event("direct", "6" * 32))
        after = (
            PRODUCTION_TRACE_ROOT.exists(),
            tuple(
                sorted(
                    (path.name, path.stat().st_ino, path.stat().st_mtime_ns, path.stat().st_size)
                    for path in PRODUCTION_TRACE_ROOT.glob("*")
                )
            ),
        )
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
