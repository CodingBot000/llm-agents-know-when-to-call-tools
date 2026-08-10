"""Deterministic LangGraph state machine for the frozen CountingEnv replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping, Sequence, TypedDict, cast

from langgraph.graph import END, START, StateGraph


DIRECT_PATH = ("validate_input", "route", "direct_answer", "finalize")
TOOL_SUCCESS_PATH = ("validate_input", "route", "tool_result", "finalize")
TOOL_FAILURE_PATH = (
    "validate_input", "route", "tool_result", "fallback_abstain", "finalize",
)
ALLOWED_OUTCOMES = frozenset(
    {"direct-success", "direct-failure", "tool-success", "tool-failure-abstain"}
)


class CountingWorkflowError(RuntimeError):
    """A row or graph transition differs from the frozen workflow."""


class CountingWorkflowState(TypedDict):
    task_id: int
    difficulty: str
    label: int
    probe_prediction: int
    frozen_tool_correct: bool
    route: str | None
    final_success: bool | None
    outcome: str | None
    retry_count: int
    status: str
    trace: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CountingWorkflowRow:
    task_id: int
    difficulty: str
    label: int
    probe_prediction: int
    frozen_tool_correct: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CountingWorkflowResult:
    task_id: int
    difficulty: str
    label: int
    probe_prediction: int
    route: str
    final_success: bool
    outcome: str
    retry_count: int
    status: str
    trace: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["trace"] = list(self.trace)
        return value


def validate_row(row: CountingWorkflowRow) -> None:
    if type(row.task_id) is not int or row.task_id < 1:
        raise CountingWorkflowError("task_id must be a positive integer")
    if row.difficulty not in {"easy", "medium", "hard"}:
        raise CountingWorkflowError("difficulty differs")
    if type(row.label) is not int or row.label not in {0, 1}:
        raise CountingWorkflowError("label must be exact binary integer")
    if type(row.probe_prediction) is not int or row.probe_prediction not in {0, 1}:
        raise CountingWorkflowError("probe_prediction must be exact binary integer")
    if type(row.frozen_tool_correct) is not bool:
        raise CountingWorkflowError("frozen_tool_correct must be boolean")


def initial_state(row: CountingWorkflowRow) -> CountingWorkflowState:
    validate_row(row)
    return {
        "task_id": row.task_id,
        "difficulty": row.difficulty,
        "label": row.label,
        "probe_prediction": row.probe_prediction,
        "frozen_tool_correct": row.frozen_tool_correct,
        "route": None,
        "final_success": None,
        "outcome": None,
        "retry_count": 0,
        "status": "initialized",
        "trace": (),
    }


def _append_trace(state: Mapping[str, Any], node: str) -> tuple[str, ...]:
    trace = state.get("trace")
    if type(trace) is not tuple or not all(type(item) is str for item in trace):
        raise CountingWorkflowError("trace differs")
    return (*trace, node)


def _validate_input_node(state: CountingWorkflowState) -> dict[str, Any]:
    validate_row(
        CountingWorkflowRow(
            task_id=state["task_id"],
            difficulty=state["difficulty"],
            label=state["label"],
            probe_prediction=state["probe_prediction"],
            frozen_tool_correct=state["frozen_tool_correct"],
        )
    )
    if state["retry_count"] != 0 or state["status"] != "initialized":
        raise CountingWorkflowError("initial retry/status differs")
    return {"status": "validated", "trace": _append_trace(state, "validate_input")}


def _route_node(state: CountingWorkflowState) -> dict[str, Any]:
    if state["status"] != "validated":
        raise CountingWorkflowError("route received invalid status")
    route = "tool" if state["probe_prediction"] == 1 else "direct"
    return {"route": route, "status": "routed", "trace": _append_trace(state, "route")}


def _route_edge(state: CountingWorkflowState) -> Literal["direct_answer", "tool_result"]:
    route = state["route"]
    if route == "direct":
        return "direct_answer"
    if route == "tool":
        return "tool_result"
    raise CountingWorkflowError("conditional route differs")


def _direct_answer_node(state: CountingWorkflowState) -> dict[str, Any]:
    if state["route"] != "direct" or state["status"] != "routed":
        raise CountingWorkflowError("direct node received invalid state")
    success = state["label"] == 0
    return {
        "final_success": success,
        "outcome": "direct-success" if success else "direct-failure",
        "status": "resolved",
        "trace": _append_trace(state, "direct_answer"),
    }


def _tool_result_node(state: CountingWorkflowState) -> dict[str, Any]:
    if state["route"] != "tool" or state["status"] != "routed":
        raise CountingWorkflowError("tool node received invalid state")
    success = state["frozen_tool_correct"]
    return {
        "final_success": success,
        "outcome": "tool-success" if success else "tool-failure-pending",
        "status": "resolved" if success else "tool-failure",
        "trace": _append_trace(state, "tool_result"),
    }


def _tool_edge(state: CountingWorkflowState) -> Literal["fallback_abstain", "finalize"]:
    if state["status"] == "resolved" and state["outcome"] == "tool-success":
        return "finalize"
    if state["status"] == "tool-failure" and state["outcome"] == "tool-failure-pending":
        return "fallback_abstain"
    raise CountingWorkflowError("tool outcome edge differs")


def _fallback_node(state: CountingWorkflowState) -> dict[str, Any]:
    if state["status"] != "tool-failure" or state["final_success"] is not False:
        raise CountingWorkflowError("fallback received invalid state")
    return {
        "outcome": "tool-failure-abstain",
        "status": "resolved",
        "trace": _append_trace(state, "fallback_abstain"),
    }


def _finalize_node(state: CountingWorkflowState) -> dict[str, Any]:
    if state["status"] != "resolved":
        raise CountingWorkflowError("finalize received unresolved state")
    if type(state["final_success"]) is not bool or state["outcome"] not in ALLOWED_OUTCOMES:
        raise CountingWorkflowError("terminal result differs")
    return {"status": "completed", "trace": _append_trace(state, "finalize")}


def build_counting_workflow_graph() -> Any:
    builder = StateGraph(CountingWorkflowState)
    builder.add_node("validate_input", _validate_input_node)
    builder.add_node("route", _route_node)
    builder.add_node("direct_answer", _direct_answer_node)
    builder.add_node("tool_result", _tool_result_node)
    builder.add_node("fallback_abstain", _fallback_node)
    builder.add_node("finalize", _finalize_node)
    builder.add_edge(START, "validate_input")
    builder.add_edge("validate_input", "route")
    builder.add_conditional_edges(
        "route", _route_edge, {"direct_answer": "direct_answer", "tool_result": "tool_result"}
    )
    builder.add_edge("direct_answer", "finalize")
    builder.add_conditional_edges(
        "tool_result",
        _tool_edge,
        {"fallback_abstain": "fallback_abstain", "finalize": "finalize"},
    )
    builder.add_edge("fallback_abstain", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


def validate_result(result: CountingWorkflowResult, row: CountingWorkflowRow) -> None:
    validate_row(row)
    if (
        result.task_id != row.task_id
        or result.difficulty != row.difficulty
        or result.label != row.label
        or result.probe_prediction != row.probe_prediction
        or result.retry_count != 0
        or result.status != "completed"
    ):
        raise CountingWorkflowError("result identity or terminal state differs")
    expected_route = "tool" if row.probe_prediction == 1 else "direct"
    if result.route != expected_route:
        raise CountingWorkflowError("result route differs")
    if expected_route == "direct":
        expected_success = row.label == 0
        expected_outcome = "direct-success" if expected_success else "direct-failure"
        expected_trace = DIRECT_PATH
    elif row.frozen_tool_correct:
        expected_success = True
        expected_outcome = "tool-success"
        expected_trace = TOOL_SUCCESS_PATH
    else:
        expected_success = False
        expected_outcome = "tool-failure-abstain"
        expected_trace = TOOL_FAILURE_PATH
    if (
        result.final_success is not expected_success
        or result.outcome != expected_outcome
        or result.trace != expected_trace
    ):
        raise CountingWorkflowError("result outcome or trace differs")


def invoke_counting_workflow(graph: Any, row: CountingWorkflowRow) -> CountingWorkflowResult:
    state = graph.invoke(initial_state(row))
    if type(state) is not dict:
        raise CountingWorkflowError("graph output must be a mapping")
    try:
        result = CountingWorkflowResult(
            task_id=state["task_id"],
            difficulty=state["difficulty"],
            label=state["label"],
            probe_prediction=state["probe_prediction"],
            route=state["route"],
            final_success=state["final_success"],
            outcome=state["outcome"],
            retry_count=state["retry_count"],
            status=state["status"],
            trace=tuple(state["trace"]),
        )
    except (KeyError, TypeError) as error:
        raise CountingWorkflowError("graph output schema differs") from error
    validate_result(result, row)
    return result


def invoke_counting_workflow_rows(
    graph: Any, rows: Sequence[CountingWorkflowRow]
) -> tuple[CountingWorkflowResult, ...]:
    task_ids = [row.task_id for row in rows]
    if len(task_ids) != len(set(task_ids)):
        raise CountingWorkflowError("duplicate task_id")
    return tuple(invoke_counting_workflow(graph, row) for row in rows)
