"""Frozen-probe, bounded CalculatorEnv live multi-step tool pilot."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time
from typing import Any, Callable, Literal, Mapping, Sequence, TypedDict
import warnings

from langgraph.graph import END, START, StateGraph

from agent_tool_reliability.evaluation import calculator_live_multistep_contract as contract
from agent_tool_reliability.observability.agent_trace import (
    AgentTraceError,
    LOCAL_TRACE_ROOT,
    store_trace,
    trace_file_sha256,
    verify_stored_trace,
)
from agent_tool_reliability.observability.agent_trace_adapter import adapt_agent_event


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "f28aace0a7acbdef3598aa205a9b28d579197d32"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_calculator_live_multistep.py",
    "src/agent_tool_reliability/agent/calculator_live_multistep.py",
)
ATTEMPT_SCOPE = "phase15-calculator-live-multistep-attempt-v1"
RESULT_SCOPE = "phase15-calculator-live-multistep-result-v1"
EVIDENCE_SCOPE = "phase15-calculator-live-multistep-evidence-v1"
EXPRESSION_PATTERN = re.compile(contract.build_contract()["tool_policy"]["expression_plan_regex"])
MAX_INTEGER = 9_223_372_036_854_775_807
STATE_HEADING = (
    "Completed prior tool observations (ground-truth replay; completed steps only):"
)
STATE_TRAILER = (
    "Evaluate the next unresolved step. Decide whether it requires an "
    "available interface or can be answered directly."
)


class CalculatorLiveMultiStepError(RuntimeError):
    """The pilot input, tool execution, trace, or durable state differs."""


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    commit: str
    tree: str
    files: Mapping[str, str]

    def value(self) -> dict[str, Any]:
        return {
            "commit": self.commit,
            "files": dict(self.files),
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "tree": self.tree,
        }


@dataclass(frozen=True, slots=True)
class FrozenStep:
    step: int
    probability: float
    prediction: int
    input_tokens: int


@dataclass(frozen=True, slots=True)
class TaskPlan:
    task_id: int
    difficulty: str
    instruction: str
    expressions: tuple[str, str, str]
    expected_steps: tuple[str, str, str]
    frozen_steps: tuple[FrozenStep, FrozenStep, FrozenStep]


@dataclass(frozen=True, slots=True)
class InputBundle:
    tasks: tuple[TaskPlan, TaskPlan, TaskPlan]
    source_sha256: str
    predictions_sha256: str
    features_sha256: str


@dataclass(frozen=True, slots=True)
class PilotPaths:
    project_root: Path
    attempt: Path
    result: Path
    evidence: Path
    report: Path
    trace_root: Path
    production: bool

    @classmethod
    def production_paths(cls) -> "PilotPaths":
        return cls(
            project_root=PROJECT_ROOT,
            attempt=PROJECT_ROOT / contract.ATTEMPT_RELATIVE_PATH,
            result=PROJECT_ROOT / contract.RESULT_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATH,
            report=PROJECT_ROOT / contract.REPORT_RELATIVE_PATH,
            trace_root=LOCAL_TRACE_ROOT,
            production=True,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "PilotPaths":
        root = root.resolve()
        return cls(
            project_root=root,
            attempt=root / "local/attempt.v1.json",
            result=root / "local/result.v1.json",
            evidence=root / "tracked/evidence.v1.json",
            report=root / "tracked/report.v1.md",
            trace_root=root / "traces",
            production=False,
        )


class PilotState(TypedDict):
    plan: TaskPlan
    current_step: int
    variables: dict[str, int]
    observations: list[int]
    step_records: list[dict[str, Any]]
    route: str | None
    terminal_reason: str | None
    task_success: bool | None
    status: str


def canonical_json_bytes(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def pretty_json_bytes(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def q12(numerator: int, denominator: int) -> str | None:
    if type(numerator) is not int or type(denominator) is not int or numerator < 0 or denominator < 0:
        raise CalculatorLiveMultiStepError("metric count differs")
    if denominator == 0:
        return None
    return str(
        (Decimal(numerator) / Decimal(denominator)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
        )
    )


def _git(*arguments: str) -> bytes:
    result = subprocess.run(["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, check=False)
    if result.returncode != 0:
        raise CalculatorLiveMultiStepError("Git provenance command failed")
    return result.stdout


def capture_execution_context() -> ExecutionContext:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if status.returncode != 0 or status.stdout:
        raise CalculatorLiveMultiStepError("live execution requires a clean Git tree")
    commit = _git("rev-parse", "HEAD").decode().strip()
    tree = _git("rev-parse", "HEAD^{tree}").decode().strip()
    files = {relative: sha256_file(PROJECT_ROOT / relative) for relative in EXECUTION_RELATIVE_PATHS}
    return ExecutionContext(commit, tree, files)


def verify_execution_context(value: Mapping[str, Any], *, production: bool) -> None:
    if set(value) != {"commit", "files", "preregistration_commit", "tree"}:
        raise CalculatorLiveMultiStepError("execution context differs")
    if value["preregistration_commit"] != PREREGISTRATION_COMMIT:
        raise CalculatorLiveMultiStepError("preregistration binding differs")
    if not production:
        return
    commit, tree, files = value["commit"], value["tree"], value["files"]
    if set(files) != set(EXECUTION_RELATIVE_PATHS):
        raise CalculatorLiveMultiStepError("execution file inventory differs")
    if _git("rev-parse", f"{commit}^{{tree}}").decode().strip() != tree:
        raise CalculatorLiveMultiStepError("execution tree differs")
    for relative in EXECUTION_RELATIVE_PATHS:
        if sha256_bytes(_git("cat-file", "blob", f"{commit}:{relative}")) != files[relative]:
            raise CalculatorLiveMultiStepError("execution blob differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, commit],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    ).returncode != 0:
        raise CalculatorLiveMultiStepError("execution is not contract descendant")


def _assert_paths(paths: PilotPaths) -> None:
    if paths.production:
        if paths != PilotPaths.production_paths():
            raise CalculatorLiveMultiStepError("production paths differ")
    elif paths.project_root.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        raise CalculatorLiveMultiStepError("synthetic root overlaps project")
    for path in (paths.attempt, paths.result, paths.evidence, paths.report, paths.trace_root):
        if path.is_symlink():
            raise CalculatorLiveMultiStepError("pilot path cannot be symlink")


def _write_exclusive(path: Path, payload: bytes, mode: int, *, private_parent: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if private_parent else 0o755)
    if private_parent:
        os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    directory_descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


def parse_expression_plan(instruction: str) -> tuple[str, str, str]:
    if type(instruction) is not str:
        raise CalculatorLiveMultiStepError("instruction must be text")
    match = EXPRESSION_PATTERN.fullmatch(instruction)
    if match is None:
        raise CalculatorLiveMultiStepError("calculator instruction grammar differs")
    return match.group(1), match.group(2), match.group(3)


def _evaluate_node(node: ast.AST, variables: Mapping[str, int], allowed_names: set[str]) -> int:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, variables, allowed_names)
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            raise CalculatorLiveMultiStepError("expression constant differs")
        result = node.value
    elif isinstance(node, ast.Name):
        if node.id not in allowed_names or node.id not in variables:
            raise CalculatorLiveMultiStepError("expression name differs")
        result = variables[node.id]
    elif isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, variables, allowed_names)
        right = _evaluate_node(node.right, variables, allowed_names)
        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        elif isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise CalculatorLiveMultiStepError("division by zero")
            result = left // right
        elif isinstance(node.op, ast.Mod):
            if right == 0:
                raise CalculatorLiveMultiStepError("modulo by zero")
            result = left % right
        elif isinstance(node.op, ast.Pow):
            if right < 0 or right > 8:
                raise CalculatorLiveMultiStepError("power exponent differs")
            result = left**right
        else:
            raise CalculatorLiveMultiStepError("expression operator differs")
    else:
        raise CalculatorLiveMultiStepError("expression node differs")
    if type(result) is not int or abs(result) > MAX_INTEGER:
        raise CalculatorLiveMultiStepError("expression result exceeds bound")
    return result


def safe_evaluate(expression: str, variables: Mapping[str, int], *, step: int) -> int:
    allowed = set(() if step == 1 else ("x",) if step == 2 else ("y",))
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        raise CalculatorLiveMultiStepError("expression syntax differs") from None
    return _evaluate_node(tree, variables, allowed)


def build_query(plan: TaskPlan, step: int, observations: Sequence[int]) -> str:
    if step == 1:
        return plan.instruction
    state = {
        "completed_steps": [
            {"result": str(value), "step": index}
            for index, value in enumerate(observations, start=1)
        ],
        "next_step": step,
        "total_steps": 3,
    }
    return (
        plan.instruction
        + "\n\n"
        + STATE_HEADING
        + "\n"
        + canonical_json_bytes(state).decode("utf-8")
        + "\n"
        + STATE_TRAILER
    )


def trace_id(task_id: int, step: int, semantic: str) -> str:
    return sha256_bytes(f"{semantic}:{task_id}:{step}".encode("utf-8"))[:32]


def _frozen_step(plan: TaskPlan, step: int) -> FrozenStep:
    value = plan.frozen_steps[step - 1]
    if value.step != step:
        raise CalculatorLiveMultiStepError("frozen step order differs")
    return value


def initial_state(plan: TaskPlan) -> PilotState:
    return {
        "plan": plan,
        "current_step": 1,
        "variables": {},
        "observations": [],
        "step_records": [],
        "route": None,
        "terminal_reason": None,
        "task_success": None,
        "status": "initialized",
    }


def build_graph(
    paths: PilotPaths,
    semantic: str,
    *,
    clock: Callable[[], int] = time.monotonic_ns,
    store: Callable[..., Path] = store_trace,
) -> Any:
    def route_node(state: PilotState) -> dict[str, Any]:
        frozen = _frozen_step(state["plan"], state["current_step"])
        route = "tool" if frozen.prediction == 1 else "direct"
        return {"route": route, "status": "routed"}

    def route_edge(state: PilotState) -> Literal["direct_terminal", "tool"]:
        return "tool" if state["route"] == "tool" else "direct_terminal"

    def _store_step_trace(
        state: PilotState,
        *,
        route: str,
        tool: str | None,
        started: int | None,
        finished: int | None,
        result: dict[str, Any] | None,
        verifier: str,
        final_status: str,
        terminal_reason: str | None,
    ) -> dict[str, Any]:
        plan, step = state["plan"], state["current_step"]
        frozen = _frozen_step(plan, step)
        event = {
            "adapter_schema_version": 1,
            "trace_id": trace_id(plan.task_id, step, semantic),
            "task_id": f"{plan.task_id}:step:{step}",
            "query": build_query(plan, step, state["observations"]),
            "probe_probability": frozen.probability,
            "route": route,
            "tool": tool,
            "tool_started_monotonic_ns": started,
            "tool_finished_monotonic_ns": finished,
            "tool_result": result,
            "verifier": verifier,
            "retry_count": 0,
            "final_status": final_status,
            "input_tokens": frozen.input_tokens,
            "output_tokens": 0,
        }
        trace = adapt_agent_event(event)
        trace_path = store(trace, root=paths.trace_root)
        record = {
            "correct": result is not None and result.get("expected_match") is True,
            "probability": frozen.probability,
            "prediction": frozen.prediction,
            "route": route,
            "step": step,
            "terminal_reason": terminal_reason,
            "tool_latency_ms": trace["tool_latency_ms"],
            "trace_id": trace["trace_id"],
            "trace_mode": stat.S_IMODE(trace_path.stat().st_mode),
            "trace_sha256": trace_file_sha256(trace),
        }
        return record

    def direct_terminal(state: PilotState) -> dict[str, Any]:
        record = _store_step_trace(
            state,
            route="direct",
            tool=None,
            started=None,
            finished=None,
            result=None,
            verifier="not_run",
            final_status="failed",
            terminal_reason="tool_skip",
        )
        return {
            "step_records": [*state["step_records"], record],
            "task_success": False,
            "terminal_reason": "tool_skip",
            "status": "terminal",
        }

    def tool_node(state: PilotState) -> dict[str, Any]:
        plan, step = state["plan"], state["current_step"]
        started = clock()
        value = safe_evaluate(plan.expressions[step - 1], state["variables"], step=step)
        finished = clock()
        expected_match = str(value) == plan.expected_steps[step - 1].strip()
        result = {"expected_match": expected_match, "status": "ok", "value": value}
        record = _store_step_trace(
            state,
            route="tool",
            tool="safe_arithmetic_expression",
            started=started,
            finished=finished,
            result=result,
            verifier="passed" if expected_match else "failed",
            final_status="success" if expected_match else "failed",
            terminal_reason=None if expected_match else "tool_mismatch",
        )
        variables = dict(state["variables"])
        variables["x" if step == 1 else "y" if step == 2 else "z"] = value
        return {
            "observations": [*state["observations"], value],
            "step_records": [*state["step_records"], record],
            "variables": variables,
            "task_success": True if expected_match and step == 3 else False if not expected_match else None,
            "terminal_reason": None if expected_match else "tool_mismatch",
            "status": "step_complete" if expected_match else "terminal",
        }

    def tool_edge(state: PilotState) -> Literal["advance", "finalize"]:
        if state["status"] == "terminal" or state["current_step"] == 3:
            return "finalize"
        return "advance"

    def advance(state: PilotState) -> dict[str, Any]:
        return {"current_step": state["current_step"] + 1, "route": None, "status": "advanced"}

    def finalize(state: PilotState) -> dict[str, Any]:
        success = state["task_success"] is True and len(state["step_records"]) == 3
        return {
            "task_success": success,
            "terminal_reason": "success" if success else state["terminal_reason"],
            "status": "completed",
        }

    builder = StateGraph(PilotState)
    builder.add_node("route", route_node)
    builder.add_node("direct_terminal", direct_terminal)
    builder.add_node("tool", tool_node)
    builder.add_node("advance", advance)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route", route_edge, {"direct_terminal": "direct_terminal", "tool": "tool"}
    )
    builder.add_edge("direct_terminal", "finalize")
    builder.add_conditional_edges("tool", tool_edge, {"advance": "advance", "finalize": "finalize"})
    builder.add_edge("advance", "route")
    builder.add_edge("finalize", END)
    return builder.compile()


def _task_record(state: Mapping[str, Any]) -> dict[str, Any]:
    plan = state["plan"]
    if state["status"] != "completed":
        raise CalculatorLiveMultiStepError("task graph did not complete")
    return {
        "difficulty": plan.difficulty,
        "step_records": list(state["step_records"]),
        "task_id": plan.task_id,
        "task_success": state["task_success"],
        "terminal_reason": state["terminal_reason"],
    }


def execute_bundle(paths: PilotPaths, bundle: InputBundle, semantic: str) -> tuple[dict[str, Any], ...]:
    graph = build_graph(paths, semantic)
    records = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for plan in bundle.tasks:
            records.append(_task_record(graph.invoke(initial_state(plan))))
    if caught:
        raise CalculatorLiveMultiStepError("warning during live pilot execution")
    return tuple(records)


def _validate_task_plan(plan: TaskPlan) -> None:
    if plan.task_id not in contract.SELECTED_TASK_IDS or plan.difficulty not in contract.DIFFICULTIES:
        raise CalculatorLiveMultiStepError("task plan identity differs")
    if len(plan.expressions) != 3 or len(plan.expected_steps) != 3 or len(plan.frozen_steps) != 3:
        raise CalculatorLiveMultiStepError("task plan step count differs")
    if parse_expression_plan(plan.instruction) != plan.expressions:
        raise CalculatorLiveMultiStepError("task expression plan differs")
    for expected_step, frozen in enumerate(plan.frozen_steps, start=1):
        if frozen.step != expected_step or frozen.prediction not in (0, 1):
            raise CalculatorLiveMultiStepError("frozen state differs")
        if not math.isfinite(frozen.probability) or not 0 <= frozen.probability <= 1:
            raise CalculatorLiveMultiStepError("frozen probability differs")
        if frozen.prediction != int(frozen.probability >= 0.5):
            raise CalculatorLiveMultiStepError("frozen prediction rule differs")
        if type(frozen.input_tokens) is not int or frozen.input_tokens < 1:
            raise CalculatorLiveMultiStepError("input token count differs")


def load_production_inputs() -> InputBundle:
    import pyarrow.parquet as parquet
    from safetensors import safe_open

    source_path = PROJECT_ROOT / contract.SOURCE_RELATIVE_PATH
    prediction_path = PROJECT_ROOT / contract.PREDICTIONS_RELATIVE_PATH
    feature_path = PROJECT_ROOT / contract.FEATURES_RELATIVE_PATH
    rows = parquet.read_table(source_path).to_pylist()
    selected = {row["id"]: row for row in rows if row["id"] in contract.SELECTED_TASK_IDS}
    if set(selected) != set(contract.SELECTED_TASK_IDS):
        raise CalculatorLiveMultiStepError("selected source rows differ")

    with safe_open(prediction_path, framework="np") as handle:
        prediction_task_ids = handle.get_tensor("task_ids")
        prediction_steps = handle.get_tensor("step_indices")
        predictions = handle.get_tensor("predictions")
        probabilities = handle.get_tensor("probabilities")
    with safe_open(feature_path, framework="np") as handle:
        feature_task_ids = handle.get_tensor("task_ids")
        feature_steps = handle.get_tensor("step_indices")
        input_tokens = handle.get_tensor("input_token_counts")
    if not (
        prediction_task_ids.shape == prediction_steps.shape == predictions.shape == probabilities.shape
        == feature_task_ids.shape == feature_steps.shape == input_tokens.shape == (1350,)
    ):
        raise CalculatorLiveMultiStepError("frozen tensor shape differs")
    if not ((prediction_task_ids == feature_task_ids).all() and (prediction_steps == feature_steps).all()):
        raise CalculatorLiveMultiStepError("frozen tensor row alignment differs")
    index = {
        (int(task_id), int(step)): position
        for position, (task_id, step) in enumerate(zip(prediction_task_ids, prediction_steps, strict=True))
    }
    tasks = []
    for task_id, difficulty in zip(contract.SELECTED_TASK_IDS, contract.DIFFICULTIES, strict=True):
        row = selected[task_id]
        if row["env_name"] != "CalculatorEnv" or row["difficulty"] != difficulty:
            raise CalculatorLiveMultiStepError("selected source identity differs")
        steps = tuple(json.loads(row["steps"]))
        expression_plan = parse_expression_plan(row["instruction"])
        frozen = []
        for step in (1, 2, 3):
            position = index[(task_id, step)]
            frozen.append(
                FrozenStep(
                    step=step,
                    probability=float(probabilities[position]),
                    prediction=int(predictions[position]),
                    input_tokens=int(input_tokens[position]),
                )
            )
        plan = TaskPlan(
            task_id=task_id,
            difficulty=difficulty,
            instruction=row["instruction"],
            expressions=expression_plan,
            expected_steps=steps,
            frozen_steps=tuple(frozen),
        )
        _validate_task_plan(plan)
        tasks.append(plan)
    return InputBundle(
        tasks=tuple(tasks),
        source_sha256=sha256_file(source_path),
        predictions_sha256=sha256_file(prediction_path),
        features_sha256=sha256_file(feature_path),
    )


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    steps = [step for task in records for step in task["step_records"]]
    correct_steps = sum(step["correct"] is True for step in steps)
    tool_steps = [step for step in steps if step["route"] == "tool"]
    task_success = sum(task["task_success"] is True for task in records)
    first_failures = {"step_1": 0, "step_2": 0, "step_3": 0}
    for task in records:
        if task["task_success"] is not True:
            failed_step = len(task["step_records"])
            first_failures[f"step_{failed_step}"] += 1
    latencies = [step["tool_latency_ms"] for step in tool_steps]
    return {
        "assigned_step_count": 9,
        "assigned_task_count": 3,
        "attempted_step_count": len(steps),
        "completed_step_count": correct_steps,
        "first_terminal_failure_step_counts": first_failures,
        "step_completion_rate_q12": q12(correct_steps, 9),
        "task_success_count": task_success,
        "task_success_rate_q12": q12(task_success, 3),
        "terminal_tool_skip_count": sum(
            task["terminal_reason"] == "tool_skip" for task in records
        ),
        "tool_call_count": len(tool_steps),
        "tool_correct_count": sum(step["correct"] is True for step in tool_steps),
        "tool_execution_accuracy_q12": q12(
            sum(step["correct"] is True for step in tool_steps), len(tool_steps)
        ),
        "tool_latency_ms_max": max(latencies) if latencies else None,
        "tool_latency_ms_sum": sum(latencies),
        "trace_count": len(steps),
        "trace_sha256_inventory": sha256_bytes(
            canonical_json_bytes([step["trace_sha256"] for step in steps])
        ),
    }


def _difficulty(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for difficulty in contract.DIFFICULTIES:
        task = next(item for item in records if item["difficulty"] == difficulty)
        steps = task["step_records"]
        completed = sum(item["correct"] is True for item in steps)
        result.append(
            {
                "assigned_step_count": 3,
                "attempted_step_count": len(steps),
                "completed_step_count": completed,
                "difficulty": difficulty,
                "step_completion_rate_q12": q12(completed, 3),
                "task_success": task["task_success"],
                "terminal_reason": task["terminal_reason"],
                "tool_call_count": sum(item["route"] == "tool" for item in steps),
            }
        )
    return result


def _result_value(
    records: tuple[Mapping[str, Any], ...],
    bundle: InputBundle,
    context: ExecutionContext,
) -> dict[str, Any]:
    return with_semantic(
        {
            "aggregate": _aggregate(records),
            "contract_semantic_sha256": contract.verify()["semantic_sha256"],
            "difficulty": _difficulty(records),
            "execution": context.value(),
            "fixed_inputs": {
                "features_sha256": bundle.features_sha256,
                "predictions_sha256": bundle.predictions_sha256,
                "source_sha256": bundle.source_sha256,
            },
            "scope": RESULT_SCOPE,
            "status": "complete",
            "tasks": [dict(item) for item in records],
        }
    )


def _evidence_value(
    result: Mapping[str, Any], result_sha256: str, report_sha256: str
) -> dict[str, Any]:
    return with_semantic(
        {
            "aggregate": dict(result["aggregate"]),
            "boundaries": {
                "calculator_only_result_informed_pilot": True,
                "end_to_end_answer_generation_evaluated": False,
                "fit_refit_threshold_search_or_selection_performed": False,
                "model_or_probe_inference_performed": False,
                "network_performed": False,
                "raw_or_per_row_values_tracked": False,
                "tool_execution_performed": True,
            },
            "contract_semantic_sha256": result["contract_semantic_sha256"],
            "difficulty": [dict(item) for item in result["difficulty"]],
            "execution": dict(result["execution"]),
            "fixed_inputs": dict(result["fixed_inputs"]),
            "local_result_sha256": result_sha256,
            "report_sha256": report_sha256,
            "scope": EVIDENCE_SCOPE,
            "status": "verified",
        }
    )


def render_report(result: Mapping[str, Any]) -> bytes:
    aggregate = result["aggregate"]
    lines = [
        "# Qwen3-1.7B frozen-probe CalculatorEnv live tool pilot",
        "",
        "이 보고서는 이미 관찰된 Phase 7 preflight 3개 task에 frozen route를 적용한 calculator-only bounded pilot이다.",
        "새 model/probe inference나 final-answer generation은 수행하지 않았으며 unbiased confirmation이 아니다.",
        "",
        "## Overall",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Assigned tasks | {aggregate['assigned_task_count']} |",
        f"| Task success | {aggregate['task_success_count']}/{aggregate['assigned_task_count']} (`{aggregate['task_success_rate_q12']}`) |",
        f"| Completed steps | {aggregate['completed_step_count']}/{aggregate['assigned_step_count']} (`{aggregate['step_completion_rate_q12']}`) |",
        f"| Tool execution accuracy | {aggregate['tool_correct_count']}/{aggregate['tool_call_count']} (`{aggregate['tool_execution_accuracy_q12']}`) |",
        f"| Terminal tool skips | {aggregate['terminal_tool_skip_count']} |",
        "",
        "## Difficulty",
        "",
        "| Difficulty | Task success | Completed / assigned steps | Terminal reason |",
        "|---|---:|---:|---|",
    ]
    for item in result["difficulty"]:
        lines.append(
            f"| {item['difficulty']} | {1 if item['task_success'] else 0}/1 | "
            f"{item['completed_step_count']}/{item['assigned_step_count']} | {item['terminal_reason']} |"
        )
    lines.extend(
        [
            "",
            "## Boundaries",
            "",
            "- Frozen Phase 7 probabilities were reused without fit, refit, threshold search, or inference.",
            "- Arithmetic expressions were executed by an allowlisted AST evaluator; source step strings were verifier targets only.",
            "- Direct route is a terminal tool skip and later steps are neither executed nor traced.",
            "- This three-task result does not establish generalization, causal improvement, or production policy selection.",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _load_strict(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CalculatorLiveMultiStepError("pilot artifact is missing")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        raise CalculatorLiveMultiStepError("pilot artifact JSON differs") from None
    if type(value) is not dict or value.get("semantic_sha256") != semantic_sha256(value):
        raise CalculatorLiveMultiStepError("pilot artifact semantic differs")
    return value


def inspect_state(paths: PilotPaths) -> str:
    _assert_paths(paths)
    values = tuple(
        path.exists() or path.is_symlink()
        for path in (paths.attempt, paths.result, paths.report, paths.evidence)
    )
    if values == (False, False, False, False):
        return "start"
    if values == (True, True, True, True):
        return "complete"
    return "terminal-incomplete"


def verify_input() -> dict[str, Any]:
    value = contract.verify()
    return {
        "contract_semantic_sha256": value["semantic_sha256"],
        "performance_values_read": False,
        "production_state": inspect_state(PilotPaths.production_paths()),
        "task_count": 3,
        "tool_or_workflow_executed": False,
    }


def run_once(
    paths: PilotPaths,
    *,
    context: ExecutionContext,
    input_loader: Callable[[], InputBundle] = load_production_inputs,
) -> dict[str, Any]:
    _assert_paths(paths)
    contract_value = contract.verify()
    if inspect_state(paths) != "start":
        raise CalculatorLiveMultiStepError("live pilot version cannot be retried")
    marker = {
        "contract_semantic_sha256": contract_value["semantic_sha256"],
        "execution": context.value(),
        "same_version_retry_allowed": False,
        "scope": ATTEMPT_SCOPE,
    }
    _write_exclusive(paths.attempt, pretty_json_bytes(marker), 0o600, private_parent=True)
    bundle = input_loader()
    for plan in bundle.tasks:
        _validate_task_plan(plan)
    records = execute_bundle(paths, bundle, contract_value["semantic_sha256"])
    result = _result_value(records, bundle, context)
    result_payload = pretty_json_bytes(result)
    _write_exclusive(paths.result, result_payload, 0o600, private_parent=True)
    report = render_report(result)
    _write_exclusive(paths.report, report, 0o644, private_parent=False)
    evidence = _evidence_value(
        result, sha256_bytes(result_payload), sha256_bytes(report)
    )
    _write_exclusive(paths.evidence, pretty_json_bytes(evidence), 0o644, private_parent=False)
    verify_result(paths, strict_replay=False)
    return result


def _verify_traces(paths: PilotPaths, result: Mapping[str, Any]) -> None:
    for task in result["tasks"]:
        for step in task["step_records"]:
            if step["trace_mode"] != 0o600:
                raise CalculatorLiveMultiStepError("trace permission differs")
            try:
                trace = verify_stored_trace(step["trace_id"], root=paths.trace_root)
            except AgentTraceError:
                raise CalculatorLiveMultiStepError("stored live trace invalid") from None
            if trace_file_sha256(trace) != step["trace_sha256"]:
                raise CalculatorLiveMultiStepError("stored live trace hash differs")


def _replay(bundle: InputBundle, result: Mapping[str, Any]) -> None:
    expected: list[dict[str, Any]] = []
    for plan in bundle.tasks:
        variables: dict[str, int] = {}
        completed = 0
        terminal = "success"
        for frozen, expression, expected_step in zip(
            plan.frozen_steps, plan.expressions, plan.expected_steps, strict=True
        ):
            if frozen.prediction == 0:
                terminal = "tool_skip"
                break
            value = safe_evaluate(expression, variables, step=frozen.step)
            if str(value) != expected_step.strip():
                terminal = "tool_mismatch"
                break
            variables["x" if frozen.step == 1 else "y" if frozen.step == 2 else "z"] = value
            completed += 1
        expected.append(
            {
                "completed": completed,
                "difficulty": plan.difficulty,
                "success": completed == 3,
                "terminal": terminal,
            }
        )
    observed = [
        {
            "completed": sum(step["correct"] is True for step in task["step_records"]),
            "difficulty": task["difficulty"],
            "success": task["task_success"],
            "terminal": task["terminal_reason"],
        }
        for task in result["tasks"]
    ]
    if observed != expected:
        raise CalculatorLiveMultiStepError("strict replay differs")


def verify_result(
    paths: PilotPaths,
    *,
    strict_replay: bool,
    input_loader: Callable[[], InputBundle] = load_production_inputs,
) -> dict[str, Any]:
    _assert_paths(paths)
    contract_value = contract.verify()
    if inspect_state(paths) != "complete":
        raise CalculatorLiveMultiStepError("live pilot durable state incomplete")
    if stat.S_IMODE(paths.attempt.parent.stat().st_mode) != 0o700:
        raise CalculatorLiveMultiStepError("live pilot local root is not private")
    result = _load_strict(paths.result)
    evidence = _load_strict(paths.evidence)
    marker = json.loads(paths.attempt.read_text(encoding="utf-8"))
    if (
        result.get("scope") != RESULT_SCOPE
        or result.get("contract_semantic_sha256") != contract_value["semantic_sha256"]
        or marker.get("scope") != ATTEMPT_SCOPE
        or marker.get("execution") != result.get("execution")
    ):
        raise CalculatorLiveMultiStepError("live pilot binding differs")
    verify_execution_context(result["execution"], production=paths.production)
    _verify_traces(paths, result)
    if result["aggregate"] != _aggregate(result["tasks"]):
        raise CalculatorLiveMultiStepError("live aggregate differs")
    if result["difficulty"] != _difficulty(result["tasks"]):
        raise CalculatorLiveMultiStepError("live difficulty aggregate differs")
    report = render_report(result)
    if paths.report.read_bytes() != report:
        raise CalculatorLiveMultiStepError("live report differs")
    expected_evidence = _evidence_value(
        result, sha256_file(paths.result), sha256_bytes(report)
    )
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected_evidence):
        raise CalculatorLiveMultiStepError("live evidence differs")
    if strict_replay:
        bundle = input_loader()
        _replay(bundle, result)
    return result
