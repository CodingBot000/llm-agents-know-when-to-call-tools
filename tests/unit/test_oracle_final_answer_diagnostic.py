from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.agent import oracle_final_answer_diagnostic as diagnostic


def task(task_id: int, difficulty: str) -> diagnostic.OracleTask:
    instruction = (
        "Three-step computation: First compute x = 2+3. Then compute y = x*2. "
        "Finally compute z = y-1. Return only z."
    )
    return diagnostic.OracleTask(
        task_id=task_id,
        difficulty=difficulty,
        instruction=instruction,
        expressions=("2+3", "x*2", "y-1"),
        expected_steps=("5", "10", "9"),
    )


def tasks() -> tuple[diagnostic.OracleTask, ...]:
    return (
        task(161501, "easy"),
        task(162501, "medium"),
        task(163501, "hard"),
    )


def observation(output: str) -> diagnostic.GenerationObservation:
    return diagnostic.GenerationObservation(
        decoded_output=output,
        input_tokens=20,
        output_tokens=5,
        input_ids_sha256="a" * 64,
        output_ids_sha256="b" * 64,
        generation_seconds=0.1,
        finish_reason="eos",
    )


def generator(_tasks: object, _observations: object) -> tuple[diagnostic.GenerationObservation, ...]:
    return (
        observation("<final>9</final>"),
        observation("<final>10</final>"),
        observation("not tagged"),
    )


def context() -> diagnostic.ExecutionContext:
    return diagnostic.ExecutionContext(
        commit="c" * 40,
        tree="d" * 40,
        files={relative: "e" * 64 for relative in diagnostic.EXECUTION_RELATIVE_PATHS},
    )


class OracleFinalAnswerDiagnosticTests(unittest.TestCase):
    def test_tool_execution_is_actual_and_matches_three_steps(self) -> None:
        values, latency = diagnostic.execute_oracle_tools(tasks()[0])
        self.assertEqual(values, (5, 10, 9))
        self.assertGreaterEqual(latency, 0)

    def test_classifier_covers_exact_ignore_fabrication_and_format(self) -> None:
        observations = (5, 10, 9)
        self.assertEqual(diagnostic.classify_output("<final>9</final>", observations), ("exact_match", 9))
        self.assertEqual(diagnostic.classify_output("<final>10</final>", observations), ("result_ignore", 10))
        self.assertEqual(diagnostic.classify_output("<final>77</final>", observations), ("output_fabrication", 77))
        self.assertEqual(diagnostic.classify_output("answer 9", observations), ("format_failure", None))

    def test_strict_parser_rejects_multiple_or_decorated_tags(self) -> None:
        for output in ("<final>9</final> extra", "<final>9</final><final>9</final>", "<FINAL>9</FINAL>"):
            self.assertEqual(diagnostic.classify_output(output, (5, 10, 9))[0], "format_failure")

    def test_prompt_contains_verified_observations_and_fixed_policy(self) -> None:
        messages = diagnostic.build_messages(tasks()[0], (5, 10, 9))
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("<final>INTEGER</final>", messages[0]["content"])
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["verified_tool_observations"], ["5", "10", "9"])

    def test_full_synthetic_transaction_and_strict_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = diagnostic.DiagnosticPaths.synthetic(Path(directory))
            result = diagnostic.run_once(paths, context=context(), task_loader=tasks, generator=generator)
            self.assertEqual(result["aggregate"]["category_counts"], {
                "exact_match": 1,
                "result_ignore": 1,
                "output_fabrication": 0,
                "format_failure": 1,
            })
            self.assertEqual(
                diagnostic.verify_result(paths, strict_replay=True, task_loader=tasks), result
            )

    def test_evidence_and_report_are_raw_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = diagnostic.DiagnosticPaths.synthetic(Path(directory))
            diagnostic.run_once(paths, context=context(), task_loader=tasks, generator=generator)
            evidence = paths.evidence.read_text(encoding="utf-8")
            for raw in ("decoded_output", "instruction", "task_id", "trace_id", "tool_result"):
                self.assertNotIn(f'"{raw}"', evidence)
            self.assertNotIn("<final>9</final>", paths.report.read_text(encoding="utf-8"))

    def test_marker_precedes_task_loader_and_failure_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = diagnostic.DiagnosticPaths.synthetic(Path(directory))
            def crash() -> object:
                self.assertTrue(paths.attempt.exists())
                raise RuntimeError("crash")
            with self.assertRaises(RuntimeError):
                diagnostic.run_once(paths, context=context(), task_loader=crash, generator=generator)
            self.assertEqual(diagnostic.inspect_state(paths), "terminal-incomplete")
            with self.assertRaises(diagnostic.OracleFinalAnswerError):
                diagnostic.run_once(paths, context=context(), task_loader=tasks, generator=generator)

    def test_structural_verify_does_not_call_generator(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = diagnostic.DiagnosticPaths.synthetic(Path(directory))
            diagnostic.run_once(paths, context=context(), task_loader=tasks, generator=generator)
            with mock.patch.object(diagnostic, "production_generate", side_effect=AssertionError):
                diagnostic.verify_result(paths, strict_replay=False, task_loader=tasks)

    def test_verify_input_is_runtime_blind_and_read_only(self) -> None:
        paths = diagnostic.DiagnosticPaths.production_paths()
        before = diagnostic.inspect_state(paths)
        value = diagnostic.verify_input()
        self.assertFalse(value["runtime_operation_performed"])
        self.assertEqual(value["production_state"], before)
        self.assertEqual(diagnostic.inspect_state(paths), before)


if __name__ == "__main__":
    unittest.main()
