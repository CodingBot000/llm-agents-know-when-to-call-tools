from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.agent import calculator_live_multistep as live


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/run_calculator_live_multistep.py"


def frozen(*predictions: int) -> tuple[live.FrozenStep, ...]:
    return tuple(
        live.FrozenStep(
            step=index,
            probability=0.8 if prediction else 0.2,
            prediction=prediction,
            input_tokens=10 + index,
        )
        for index, prediction in enumerate(predictions, start=1)
    )


def plan(
    task_id: int,
    difficulty: str,
    predictions: tuple[int, int, int],
    *,
    mismatch: bool = False,
) -> live.TaskPlan:
    instruction = (
        "Three-step computation: First compute x = 2+3. Then compute y = x*2. "
        "Finally compute z = y-1. Return only z."
    )
    return live.TaskPlan(
        task_id=task_id,
        difficulty=difficulty,
        instruction=instruction,
        expressions=("2+3", "x*2", "y-1"),
        expected_steps=("999" if mismatch else "5", "10", "9"),
        frozen_steps=frozen(*predictions),
    )


def bundle() -> live.InputBundle:
    return live.InputBundle(
        tasks=(
            plan(161501, "easy", (1, 1, 1)),
            plan(162501, "medium", (1, 0, 1)),
            plan(163501, "hard", (1, 1, 1), mismatch=True),
        ),
        source_sha256="a" * 64,
        predictions_sha256="b" * 64,
        features_sha256="c" * 64,
    )


def context() -> live.ExecutionContext:
    return live.ExecutionContext(
        commit="d" * 40,
        tree="e" * 40,
        files={relative: "f" * 64 for relative in live.EXECUTION_RELATIVE_PATHS},
    )


def walk_keys(value: object) -> set[str]:
    result: set[str] = set()
    if type(value) is dict:
        result.update(value)
        for child in value.values():
            result.update(walk_keys(child))
    elif type(value) is list:
        for child in value:
            result.update(walk_keys(child))
    return result


class CalculatorLiveMultiStepTests(unittest.TestCase):
    def test_expression_plan_and_safe_ast_execute_allowed_chain(self) -> None:
        current = plan(161501, "easy", (1, 1, 1))
        self.assertEqual(live.parse_expression_plan(current.instruction), current.expressions)
        x = live.safe_evaluate("2+3", {}, step=1)
        y = live.safe_evaluate("x*2", {"x": x}, step=2)
        z = live.safe_evaluate("y-1", {"y": y}, step=3)
        self.assertEqual((x, y, z), (5, 10, 9))

    def test_safe_ast_rejects_calls_unknown_names_unary_and_large_power(self) -> None:
        for expression, variables, step in (
            ("abs(1)", {}, 1),
            ("x+1", {}, 1),
            ("-1", {}, 1),
            ("2**9", {}, 1),
        ):
            with self.subTest(expression=expression), self.assertRaises(
                live.CalculatorLiveMultiStepError
            ):
                live.safe_evaluate(expression, variables, step=step)

    def test_graph_all_tool_chain_succeeds_with_three_private_traces(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))
            state = live.build_graph(paths, "1" * 64).invoke(
                live.initial_state(plan(161501, "easy", (1, 1, 1)))
            )
            record = live._task_record(state)
            self.assertTrue(record["task_success"])
            self.assertEqual(len(record["step_records"]), 3)
            self.assertTrue(all(item["correct"] for item in record["step_records"]))

    def test_direct_prediction_is_terminal_and_later_steps_have_no_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))
            state = live.build_graph(paths, "2" * 64).invoke(
                live.initial_state(plan(162501, "medium", (1, 0, 1)))
            )
            record = live._task_record(state)
            self.assertFalse(record["task_success"])
            self.assertEqual(record["terminal_reason"], "tool_skip")
            self.assertEqual(len(record["step_records"]), 2)
            self.assertEqual([item["route"] for item in record["step_records"]], ["tool", "direct"])

    def test_tool_mismatch_is_terminal_and_source_is_not_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))
            state = live.build_graph(paths, "3" * 64).invoke(
                live.initial_state(plan(163501, "hard", (1, 1, 1), mismatch=True))
            )
            record = live._task_record(state)
            self.assertEqual(record["terminal_reason"], "tool_mismatch")
            self.assertEqual(len(record["step_records"]), 1)
            self.assertFalse(record["step_records"][0]["correct"])

    def test_fixed_denominator_metrics_include_unattempted_steps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))
            records = live.execute_bundle(paths, bundle(), "4" * 64)
            aggregate = live._aggregate(records)
            self.assertEqual(aggregate["assigned_task_count"], 3)
            self.assertEqual(aggregate["assigned_step_count"], 9)
            self.assertEqual(aggregate["attempted_step_count"], 6)
            self.assertEqual(aggregate["completed_step_count"], 4)
            self.assertEqual(aggregate["task_success_count"], 1)
            self.assertEqual(aggregate["task_success_rate_q12"], "0.333333333333")
            self.assertEqual(aggregate["step_completion_rate_q12"], "0.444444444444")

    def test_full_synthetic_transaction_report_evidence_and_strict_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))
            result = live.run_once(paths, context=context(), input_loader=bundle)
            self.assertEqual(live.verify_result(paths, strict_replay=True, input_loader=bundle), result)
            self.assertIn(b"calculator-only bounded pilot", paths.report.read_bytes())
            evidence = json.loads(paths.evidence.read_text(encoding="utf-8"))
            self.assertFalse(
                walk_keys(evidence)
                & {"instruction", "probability", "probabilities", "task_id", "task_ids", "tool_result", "trace_id"}
            )

    def test_marker_precedes_input_loader_and_failure_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))

            def crash_loader() -> live.InputBundle:
                self.assertTrue(paths.attempt.is_file())
                raise RuntimeError("synthetic loader crash")

            with self.assertRaises(RuntimeError):
                live.run_once(paths, context=context(), input_loader=crash_loader)
            self.assertEqual(live.inspect_state(paths), "terminal-incomplete")
            with self.assertRaisesRegex(live.CalculatorLiveMultiStepError, "cannot be retried"):
                live.run_once(paths, context=context(), input_loader=bundle)

    def test_verify_is_read_only_and_tamper_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = live.PilotPaths.synthetic(Path(directory))
            live.run_once(paths, context=context(), input_loader=bundle)
            inventory = {
                p: (p.stat().st_ino, p.stat().st_mtime_ns, p.stat().st_size)
                for p in (paths.attempt, paths.result, paths.report, paths.evidence)
            }
            live.verify_result(paths, strict_replay=False, input_loader=bundle)
            self.assertEqual(
                inventory,
                {
                    p: (p.stat().st_ino, p.stat().st_mtime_ns, p.stat().st_size)
                    for p in inventory
                },
            )
            paths.report.write_bytes(paths.report.read_bytes() + b"tamper")
            with self.assertRaisesRegex(live.CalculatorLiveMultiStepError, "report differs"):
                live.verify_result(paths, strict_replay=False, input_loader=bundle)

    def test_verify_input_is_value_blind_and_current_state_read_only(self) -> None:
        paths = live.PilotPaths.production_paths()
        before = live.inspect_state(paths)
        value = live.verify_input()
        self.assertFalse(value["performance_values_read"])
        self.assertFalse(value["tool_or_workflow_executed"])
        self.assertEqual(value["production_state"], before)
        self.assertEqual(live.inspect_state(paths), before)

    def test_cli_gates_and_verify_input_summary(self) -> None:
        for arguments in (
            ("verify-input",),
            ("run", "--offline"),
            ("verify", "--offline", "--confirm-live-pilot"),
        ):
            result = subprocess.run(
                [sys.executable, str(SCRIPT), *arguments],
                cwd=PROJECT_ROOT,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-input", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            env={**dict(os.environ), "PYTHONPATH": str(PROJECT_ROOT / "src")},
        )
        summary = json.loads(result.stdout)
        self.assertEqual(summary["action"], "verified-input")
        self.assertFalse(summary["performance_values_read"])
        self.assertFalse(summary["workflow_executed"])

    def test_preregistration_commit_has_no_runner_blobs(self) -> None:
        if not (PROJECT_ROOT / ".git").exists():
            return
        for relative in live.EXECUTION_RELATIVE_PATHS:
            result = subprocess.run(
                ["git", "cat-file", "-e", f"{live.PREREGISTRATION_COMMIT}:{relative}"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
