from __future__ import annotations

from copy import deepcopy
import importlib
import inspect
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from agent_tool_reliability.observability import agent_trace_adapter as adapter


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def direct_event() -> dict[str, object]:
    return {
        "adapter_schema_version": 1,
        "trace_id": "1" * 32,
        "task_id": "synthetic-direct",
        "query": "synthetic direct query",
        "probe_probability": 0.2,
        "route": "direct",
        "tool": None,
        "tool_started_monotonic_ns": None,
        "tool_finished_monotonic_ns": None,
        "tool_result": None,
        "verifier": "not_run",
        "retry_count": 0,
        "final_status": "success",
        "input_tokens": 11,
        "output_tokens": 7,
    }


def tool_event() -> dict[str, object]:
    value = direct_event()
    value.update(
        {
            "trace_id": "2" * 32,
            "task_id": "synthetic-tool",
            "query": "synthetic tool query",
            "probe_probability": 0.8,
            "route": "tool",
            "tool": "synthetic_lookup",
            "tool_started_monotonic_ns": 4_000_000_000,
            "tool_finished_monotonic_ns": 4_012_500_000,
            "tool_result": {"status": "ok", "value": 3},
            "verifier": "passed",
            "input_tokens": 20,
            "output_tokens": 5,
        }
    )
    return value


class AgentTraceAdapterTests(unittest.TestCase):
    def test_direct_event_maps_exact_fields_tokens_and_null_latency(self) -> None:
        trace = adapter.adapt_agent_event(direct_event())
        self.assertEqual(trace["schema_version"], 1)
        self.assertEqual(trace["route"], "direct")
        self.assertIsNone(trace["tool_latency_ms"])
        self.assertEqual(trace["tokens"], 18)
        self.assertNotIn("input_tokens", trace)
        self.assertNotIn("output_tokens", trace)

    def test_tool_event_derives_millisecond_latency_and_total_tokens(self) -> None:
        trace = adapter.adapt_agent_event(tool_event())
        self.assertEqual(trace["route"], "tool")
        self.assertEqual(trace["tool_latency_ms"], 12.5)
        self.assertEqual(trace["tokens"], 25)
        self.assertEqual(trace["tool_result"], {"status": "ok", "value": 3})

    def test_tool_failure_abstain_preserves_attempted_route(self) -> None:
        event = tool_event()
        event["verifier"] = "failed"
        event["final_status"] = "abstained"
        event["tool_result"] = {"status": "error"}
        trace = adapter.adapt_agent_event(event)
        self.assertEqual(trace["route"], "tool")
        self.assertEqual(trace["final_status"], "abstained")
        self.assertEqual(trace["verifier"], "failed")

    def test_input_is_not_mutated_and_nested_output_is_independent(self) -> None:
        event = tool_event()
        original = deepcopy(event)
        trace = adapter.adapt_agent_event(event)
        self.assertEqual(event, original)
        assert isinstance(trace["tool_result"], dict)
        trace["tool_result"]["value"] = 99
        self.assertEqual(event, original)

    def test_repeated_mapping_is_byte_equivalent(self) -> None:
        first = adapter.adapt_agent_event(tool_event())
        second = adapter.adapt_agent_event(tool_event())
        self.assertEqual(first, second)

    def test_exact_event_fields_and_integer_version_are_required(self) -> None:
        for mutate in (
            lambda value: value.pop("query"),
            lambda value: value.__setitem__("extra", 1),
            lambda value: value.__setitem__("adapter_schema_version", True),
            lambda value: value.__setitem__("adapter_schema_version", 2),
        ):
            with self.subTest(mutate=mutate):
                event = direct_event()
                mutate(event)
                with self.assertRaises(adapter.AgentTraceAdapterError):
                    adapter.adapt_agent_event(event)

    def test_direct_route_rejects_each_tool_timestamp(self) -> None:
        for field in (
            "tool_started_monotonic_ns",
            "tool_finished_monotonic_ns",
        ):
            event = direct_event()
            event[field] = 1
            with self.subTest(field=field), self.assertRaisesRegex(
                adapter.AgentTraceAdapterError, "direct route"
            ):
                adapter.adapt_agent_event(event)

    def test_tool_route_requires_bounded_ordered_integer_timestamps(self) -> None:
        invalid_pairs = (
            (None, 1),
            (1, None),
            (True, 1),
            (-1, 1),
            (2, 1),
            (1, adapter.MAX_EXACT_COUNTER + 1),
        )
        for started, finished in invalid_pairs:
            event = tool_event()
            event["tool_started_monotonic_ns"] = started
            event["tool_finished_monotonic_ns"] = finished
            with self.subTest(started=started, finished=finished), self.assertRaises(
                adapter.AgentTraceAdapterError
            ):
                adapter.adapt_agent_event(event)

    def test_token_counters_reject_bool_negative_bound_and_sum_overflow(self) -> None:
        invalid_pairs = (
            (True, 0),
            (-1, 0),
            (adapter.MAX_EXACT_COUNTER + 1, 0),
            (adapter.MAX_EXACT_COUNTER, 1),
        )
        for input_tokens, output_tokens in invalid_pairs:
            event = direct_event()
            event["input_tokens"] = input_tokens
            event["output_tokens"] = output_tokens
            with self.subTest(
                input_tokens=input_tokens, output_tokens=output_tokens
            ), self.assertRaises(adapter.AgentTraceAdapterError):
                adapter.adapt_agent_event(event)

    def test_base_trace_validator_rejects_identity_probability_and_secret_drift(self) -> None:
        mutations = (
            ("trace_id", "NOT-HEX"),
            ("probe_probability", float("nan")),
            ("tool_result", {"nested": {"api_key": "do-not-echo"}}),
            ("final_status", "unknown"),
        )
        for field, value in mutations:
            event = tool_event()
            event[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                adapter.AgentTraceAdapterError, "base trace contract"
            ):
                adapter.adapt_agent_event(event)

    def test_errors_do_not_echo_sensitive_event_values(self) -> None:
        secret_value = "sensitive-value-must-not-appear"
        event = tool_event()
        event["tool_result"] = {"authorization": secret_value}
        with self.assertRaises(adapter.AgentTraceAdapterError) as captured:
            adapter.adapt_agent_event(event)
        self.assertNotIn(secret_value, str(captured.exception))
        self.assertNotIn(event["query"], str(captured.exception))
        self.assertNotIn(event["trace_id"], str(captured.exception))

    def test_adapter_contract_is_verified_before_event_access(self) -> None:
        class ExplodingMapping(dict[str, object]):
            def __iter__(self):
                raise AssertionError("event accessed before contract verification")

        with mock.patch.object(
            adapter,
            "verify_adapter_contract",
            side_effect=adapter.AgentTraceAdapterContractError("drift"),
        ):
            with self.assertRaisesRegex(
                adapter.AgentTraceAdapterError, "contract verification failed"
            ):
                adapter.adapt_agent_event(ExplodingMapping())

    def test_adapter_imports_no_agent_workflow_clock_uuid_or_persistence_module(self) -> None:
        source = inspect.getsource(adapter)
        for forbidden in (
            "agent.counting_langgraph_workflow",
            "import time",
            "import uuid",
            "import random",
            "import os",
            "from pathlib",
            "store_trace",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)

        tracked_roots = {"langgraph", "torch", "numpy", "sklearn", "safetensors"}
        before = {name for name in sys.modules if name.split(".")[0] in tracked_roots}
        importlib.reload(adapter)
        after = {name for name in sys.modules if name.split(".")[0] in tracked_roots}
        self.assertEqual(after, before)

    def test_preregistration_commit_precedes_adapter_blob_when_git_is_available(self) -> None:
        self.assertEqual(
            adapter.PREREGISTRATION_COMMIT,
            "f11d7ee56aea8ed44dd8a52767e0cd43abc226dd",
        )
        if not (PROJECT_ROOT / ".git").exists():
            return
        result = subprocess.run(
            [
                "git",
                "cat-file",
                "-e",
                f"{adapter.PREREGISTRATION_COMMIT}:src/agent_tool_reliability/observability/agent_trace_adapter.py",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
