from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
import tempfile
import unittest
import warnings

from agent_tool_reliability.agent import counting_routing_pilot as pilot


def row(
    task_id: int,
    *,
    label: int,
    probe: int = 0,
    native: int | None = 1,
    prompt: int | None = 1,
    difficulty: str = "easy",
) -> pilot.PilotRow:
    return pilot.PilotRow(
        task_id=task_id,
        category="computational_scale",
        environment="CountingEnv",
        difficulty=difficulty,
        source_semantic_sha256=f"{task_id:064x}",
        label=label,
        probe_prediction=probe,
        native_prediction=native,
        prompt_prediction=prompt,
    )


def observation(
    task_id: int,
    *,
    correct: bool | None,
    seconds: float = 0.25,
) -> pilot.ActionObservation:
    if correct is None:
        return pilot.ActionObservation(
            task_id=task_id,
            finish_reason="length_limit",
            input_token_count=20,
            input_ids_sha256="1" * 64,
            generated_token_count=128,
            generated_token_ids_sha256="2" * 64,
            generation_seconds=seconds,
            parse_kind="invalid",
            reason_code="length_limit",
            selected_tool=None,
            arguments_sha256=None,
            execution_status="not-executed",
            result_sha256=None,
            score_reason=None,
            tool_correct=None,
        )
    return pilot.ActionObservation(
        task_id=task_id,
        finish_reason="eos",
        input_token_count=20,
        input_ids_sha256="1" * 64,
        generated_token_count=16,
        generated_token_ids_sha256="2" * 64,
        generation_seconds=seconds,
        parse_kind="tool",
        reason_code="well_formed_bounded_counting_tool_call",
        selected_tool="factorial",
        arguments_sha256="3" * 64,
        execution_status="executed",
        result_sha256="4" * 64,
        score_reason="exact_normalized_match" if correct else "normalized_mismatch",
        tool_correct=correct,
    )


def records(
    rows: tuple[pilot.PilotRow, ...],
    observations: tuple[pilot.ActionObservation, ...],
) -> tuple[pilot.PilotRecord, ...]:
    values = []
    for left, right in zip(rows, observations, strict=True):
        action = right.to_dict()
        action.pop("task_id")
        values.append(pilot.PilotRecord(**left.to_dict(), **action))
    return tuple(values)


class CountingActionTests(unittest.TestCase):
    def test_parser_accepts_exact_tool_call_and_rejects_schema_drift(self) -> None:
        parsed = pilot.parse_action(
            '<tool_call>{"name":"combination","arguments":{"n":5,"k":2}}</tool_call>',
            finish_reason="eos",
        )
        self.assertEqual((parsed.kind, parsed.tool_name, parsed.arguments), (
            "tool", "combination", {"n": 5, "k": 2},
        ))
        for text in (
            '<tool_call>{"name":"combination","arguments":{"n":5,"k":6}}</tool_call>',
            '<tool_call>{"name":"factorial","arguments":{"n":true}}</tool_call>',
            '<tool_call>{"name":"factorial","name":"factorial","arguments":{"n":5}}</tool_call>',
            'text <tool_call>{"name":"factorial","arguments":{"n":5}}</tool_call>',
        ):
            self.assertEqual(pilot.parse_action(text, finish_reason="eos").kind, "invalid")

    def test_executor_is_exact_bounded_and_has_no_dynamic_surface(self) -> None:
        self.assertEqual(pilot.execute_counting_tool("combination", {"n": 5, "k": 2}), 10)
        self.assertEqual(pilot.execute_counting_tool("permutation", {"n": 5, "k": 2}), 20)
        self.assertEqual(pilot.execute_counting_tool("factorial", {"n": 5}), 120)
        for name, arguments in (
            ("factorial", {"n": -1}),
            ("factorial", {"n": 121}),
            ("combination", {"n": 2, "k": 3}),
            ("eval", {"n": 1}),
        ):
            with self.assertRaises((ValueError, pilot.CountingRoutingPilotError)):
                pilot.execute_counting_tool(name, arguments)

    def test_metrics_keep_fixed_assigned_denominator_and_share_tool_outcome(self) -> None:
        rows = (
            row(1, label=0, probe=0, native=1, prompt=1, difficulty="easy"),
            row(2, label=1, probe=1, native=0, prompt=1, difficulty="medium"),
            row(3, label=1, probe=0, native=None, prompt=1, difficulty="hard"),
        )
        values = records(rows, (
            observation(1, correct=True),
            observation(2, correct=False),
            observation(3, correct=True),
        ))
        metrics = pilot.compute_metrics(values)
        self.assertEqual(metrics["assigned_count"], 3)
        self.assertEqual(metrics["routers"]["probe"]["success_count"], 1)
        self.assertEqual(metrics["routers"]["native"]["success_count"], 1)
        self.assertEqual(metrics["routers"]["prompt"]["success_count"], 2)
        self.assertEqual(metrics["routers"]["native"]["abstain_count"], 1)

    def test_invalid_action_is_failure_for_tool_route(self) -> None:
        values = records((row(1, label=1, probe=1),), (observation(1, correct=None),))
        metrics = pilot.compute_metrics(values)
        self.assertEqual(metrics["routers"]["probe"]["success_count"], 0)
        self.assertEqual(metrics["action"]["executed_count"], 0)


class CountingPilotTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = (
            row(1, label=0, probe=0, native=1, prompt=1),
            row(2, label=1, probe=1, native=0, prompt=None, difficulty="hard"),
        )

    def test_marker_precedes_action_and_second_run_skips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = pilot.PilotPaths.fixture(Path(directory))
            calls = 0

            def factory(marker: Path):
                nonlocal calls
                calls += 1
                self.assertTrue(marker.is_file())
                value = json.loads(marker.read_text())
                self.assertEqual(value["status"], "model-generation-and-tool-execution-boundary-armed")
                return (observation(1, correct=True), observation(2, correct=False))

            first = pilot.run_fixture_transaction(paths=paths, rows=self.rows, action_factory=factory)
            second = pilot.run_fixture_transaction(paths=paths, rows=self.rows, action_factory=factory)
            self.assertEqual((first.action, second.action, calls), ("run", "skip", 1))
            self.assertFalse(paths.candidate.exists())

    def test_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = pilot.PilotPaths.fixture(Path(directory))

            def crash(marker: Path):
                self.assertTrue(marker.is_file())
                raise RuntimeError("injected action crash")

            with self.assertRaisesRegex(RuntimeError, "injected"):
                pilot.run_fixture_transaction(paths=paths, rows=self.rows, action_factory=crash)
            self.assertTrue((paths.candidate / pilot.ATTEMPT_NAME).is_file())
            self.assertTrue((paths.candidate / pilot.FAILURE_NAME).is_file())
            with self.assertRaisesRegex(pilot.CountingRoutingPilotError, "orphan"):
                pilot.run_fixture_transaction(paths=paths, rows=self.rows, action_factory=crash)

    def test_warning_after_marker_is_terminal_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = pilot.PilotPaths.fixture(Path(directory))

            def warn(marker: Path):
                self.assertTrue(marker.is_file())
                warnings.warn("synthetic warning", RuntimeWarning)
                return (observation(1, correct=True), observation(2, correct=False))

            with self.assertRaises(RuntimeWarning):
                pilot.run_fixture_transaction(paths=paths, rows=self.rows, action_factory=warn)
            self.assertTrue((paths.candidate / pilot.ATTEMPT_NAME).is_file())
            failure = json.loads((paths.candidate / pilot.FAILURE_NAME).read_text())
            self.assertNotIn("synthetic warning", failure["message"])
            with self.assertRaisesRegex(pilot.CountingRoutingPilotError, "orphan"):
                pilot.run_fixture_transaction(paths=paths, rows=self.rows, action_factory=warn)

    def test_final_without_evidence_recovers_without_action(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = pilot.PilotPaths.fixture(Path(directory))
            calls = 0

            def factory(marker: Path):
                nonlocal calls
                calls += 1
                return (observation(1, correct=True), observation(2, correct=False))

            with self.assertRaisesRegex(RuntimeError, "after final"):
                pilot.run_fixture_transaction(
                    paths=paths, rows=self.rows, action_factory=factory, crash_after_final=True,
                )
            recovered = pilot.run_fixture_transaction(
                paths=paths, rows=self.rows,
                action_factory=lambda _: (_ for _ in ()).throw(AssertionError("must not run")),
            )
            self.assertEqual((recovered.action, calls), ("finalize-evidence", 1))

    def test_evidence_is_raw_free_and_metric_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = pilot.PilotPaths.fixture(Path(directory))
            pilot.run_fixture_transaction(
                paths=paths,
                rows=self.rows,
                action_factory=lambda _: (
                    observation(1, correct=True), observation(2, correct=False),
                ),
            )
            evidence = json.loads(paths.evidence.read_text())
            encoded = json.dumps(evidence, sort_keys=True)
            for forbidden in ('"records"', '"task_id"', '"arguments"', '"instruction"'):
                self.assertNotIn(forbidden, encoded)
            report_path = paths.final / pilot.REPORT_NAME
            report = json.loads(report_path.read_text())
            forged = copy.deepcopy(report)
            forged["metrics"]["assigned_count"] += 1
            forged["semantic_sha256"] = pilot.semantic_sha256(forged)
            with self.assertRaisesRegex(pilot.CountingRoutingPilotError, "metrics"):
                pilot._validate_report_shape(forged)

    def test_fixture_may_not_overlap_project_namespace(self) -> None:
        paths = pilot.PilotPaths.fixture(pilot.PROJECT_ROOT / "synthetic-pilot")
        with self.assertRaisesRegex(pilot.CountingRoutingPilotError, "overlap"):
            pilot.run_fixture_transaction(
                paths=paths, rows=self.rows,
                action_factory=lambda _: (
                    observation(1, correct=True), observation(2, correct=False),
                ),
            )
        self.assertFalse(paths.candidate.exists())

    def test_production_transaction_has_no_injected_action_factory(self) -> None:
        signature = inspect.signature(pilot.run_production_transaction)
        self.assertEqual(tuple(signature.parameters), ("context",))
        self.assertFalse(hasattr(pilot, "run_action_model"))


if __name__ == "__main__":
    unittest.main()
