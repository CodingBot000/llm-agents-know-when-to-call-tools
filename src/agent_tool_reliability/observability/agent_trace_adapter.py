"""Deterministically adapt one caller-owned agent event into a v1 trace.

The adapter is intentionally unaware of any agent or workflow implementation.
It does not read a clock, generate an identifier, write a file, or persist a
trace.  Callers provide the complete event; this module derives only tool
latency and total tokens before delegating to the existing trace validator.
"""

from __future__ import annotations

from typing import Any, Mapping

from .agent_trace import (
    AgentTraceError,
    load_trace_bytes,
    trace_json_bytes,
    validate_trace,
)
from .agent_trace_adapter_contract import (
    AgentTraceAdapterContractError,
    EVENT_FIELDS,
    MAX_EXACT_COUNTER,
    PASSTHROUGH_FIELDS,
    verify as verify_adapter_contract,
)
from .agent_trace_contract import AgentTraceContractError


PREREGISTRATION_COMMIT = "f11d7ee56aea8ed44dd8a52767e0cd43abc226dd"


class AgentTraceAdapterError(RuntimeError):
    """An event cannot be deterministically mapped to the fixed trace schema."""


def _require_counter(value: Any, label: str) -> int:
    if type(value) is not int or value < 0 or value > MAX_EXACT_COUNTER:
        raise AgentTraceAdapterError(f"{label} must be a bounded nonnegative integer")
    return value


def _tool_latency_ms(event: Mapping[str, Any], route: str) -> float | None:
    started = event["tool_started_monotonic_ns"]
    finished = event["tool_finished_monotonic_ns"]
    if route == "direct":
        if started is not None or finished is not None:
            raise AgentTraceAdapterError("direct route cannot contain tool timestamps")
        return None
    if started is None or finished is None:
        raise AgentTraceAdapterError("tool route requires both tool timestamps")
    checked_started = _require_counter(started, "tool start timestamp")
    checked_finished = _require_counter(finished, "tool finish timestamp")
    if checked_finished < checked_started:
        raise AgentTraceAdapterError("tool finish timestamp precedes start")
    return (checked_finished - checked_started) / 1_000_000


def adapt_agent_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Map one exact event to a deeply independent, validated trace object."""

    try:
        verify_adapter_contract()
    except (AgentTraceAdapterContractError, OSError):
        raise AgentTraceAdapterError("agent trace adapter contract verification failed") from None
    if type(event) is not dict:
        raise AgentTraceAdapterError("agent event must be an exact dictionary")
    if set(event) != set(EVENT_FIELDS):
        raise AgentTraceAdapterError("agent event field set differs")
    if (
        type(event["adapter_schema_version"]) is not int
        or event["adapter_schema_version"] != 1
    ):
        raise AgentTraceAdapterError("adapter_schema_version must be integer 1")

    route = event["route"]
    if type(route) is not str or route not in ("direct", "tool"):
        raise AgentTraceAdapterError("agent event route differs")
    latency = _tool_latency_ms(event, route)

    input_tokens = _require_counter(event["input_tokens"], "input_tokens")
    output_tokens = _require_counter(event["output_tokens"], "output_tokens")
    total_tokens = input_tokens + output_tokens
    if total_tokens > MAX_EXACT_COUNTER:
        raise AgentTraceAdapterError("total token count exceeds the fixed maximum")

    output: dict[str, Any] = {"schema_version": 1}
    for field in PASSTHROUGH_FIELDS:
        output[field] = event[field]
    output["tool_latency_ms"] = latency
    output["tokens"] = total_tokens
    try:
        validated = validate_trace(output)
        return load_trace_bytes(trace_json_bytes(validated))
    except (AgentTraceError, AgentTraceContractError):
        raise AgentTraceAdapterError(
            "adapted event violates the base trace contract"
        ) from None
