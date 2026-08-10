from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
import warnings

from agent_tool_reliability.agent.counting_langgraph_workflow import (
    CountingWorkflowError,
    CountingWorkflowRow,
    build_counting_workflow_graph,
    invoke_counting_workflow,
)
from agent_tool_reliability.evaluation import counting_langgraph_workflow_artifacts as artifacts


def rows() -> tuple[CountingWorkflowRow, ...]:
    return (
        CountingWorkflowRow(1, "easy", 0, 0, True),
        CountingWorkflowRow(2, "medium", 1, 0, True),
        CountingWorkflowRow(3, "hard", 1, 1, True),
        CountingWorkflowRow(4, "hard", 1, 1, False),
    )


class CountingLangGraphWorkflowTests(unittest.TestCase):
    def test_direct_tool_and_fallback_paths_are_exact(self) -> None:
        graph = build_counting_workflow_graph()
        results = [invoke_counting_workflow(graph, row) for row in rows()]
        self.assertEqual(results[0].outcome, "direct-success")
        self.assertEqual(results[0].trace, ("validate_input", "route", "direct_answer", "finalize"))
        self.assertEqual(results[1].outcome, "direct-failure")
        self.assertEqual(results[2].outcome, "tool-success")
        self.assertEqual(results[2].trace, ("validate_input", "route", "tool_result", "finalize"))
        self.assertEqual(results[3].outcome, "tool-failure-abstain")
        self.assertEqual(
            results[3].trace,
            ("validate_input", "route", "tool_result", "fallback_abstain", "finalize"),
        )
        self.assertTrue(all(result.retry_count == 0 for result in results))

    def test_exact_types_and_duplicate_identity_are_rejected(self) -> None:
        graph = build_counting_workflow_graph()
        with self.assertRaisesRegex(CountingWorkflowError, "exact binary"):
            invoke_counting_workflow(graph, CountingWorkflowRow(1, "easy", True, 0, True))
        with self.assertRaisesRegex(CountingWorkflowError, "difficulty"):
            invoke_counting_workflow(graph, CountingWorkflowRow(1, "raw", 0, 0, True))

    def test_marker_exists_before_graph_factory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())

            def factory():
                self.assertTrue(paths.marker.is_file())
                marker = json.loads(paths.marker.read_text())
                self.assertEqual(marker["status"], "graph-invoke-armed")
                return build_counting_workflow_graph()

            summary = artifacts.run_transaction(
                paths, context, production=False, graph_factory=factory
            )
            self.assertEqual(summary.action, "run")
            self.assertTrue(summary.graph_invocation_performed)
            self.assertFalse(paths.candidate.exists())

    def test_graph_warning_is_terminal_and_retry_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())

            def warning_factory():
                warnings.warn("synthetic graph warning", RuntimeWarning)

            with self.assertRaises(RuntimeWarning):
                artifacts.run_transaction(
                    paths, context, production=False, graph_factory=warning_factory
                )
            self.assertTrue(paths.marker.is_file())
            with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "retry forbidden"):
                artifacts.run_transaction(paths, context, production=False)

    def test_final_without_evidence_recovers_without_graph(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            artifacts.run_transaction(paths, context, production=False)
            paths.evidence.unlink()

            def forbidden_factory():
                raise AssertionError("graph must not run during evidence recovery")

            summary = artifacts.run_transaction(
                paths, context, production=False, graph_factory=forbidden_factory
            )
            self.assertEqual(summary.action, "finalize_evidence")
            self.assertFalse(summary.graph_invocation_performed)
            self.assertTrue(paths.evidence.is_file())

    def test_completed_run_skips_without_graph_or_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            artifacts.run_transaction(paths, context, production=False)
            summary = artifacts.run_transaction(
                paths,
                context,
                production=False,
                graph_factory=lambda: (_ for _ in ()).throw(AssertionError("must not run")),
            )
            self.assertEqual(summary.action, "skip")
            self.assertFalse(summary.graph_invocation_performed)
            self.assertFalse(summary.metric_evaluation_performed)

    def test_strict_replay_is_read_only_and_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            artifacts.run_transaction(paths, context, production=False)
            before = {
                path: (path.stat().st_mtime_ns, path.read_bytes())
                for path in (paths.final_report, paths.evidence)
            }
            summary = artifacts.strict_replay(paths, context, production=False)
            self.assertEqual(summary.action, "strict_replay")
            self.assertTrue(summary.graph_invocation_performed)
            for path, state in before.items():
                self.assertEqual((path.stat().st_mtime_ns, path.read_bytes()), state)

    def test_completed_outputs_with_orphan_are_impossible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            artifacts.run_transaction(paths, context, production=False)
            paths.candidate.mkdir()
            with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "retry forbidden"):
                artifacts.strict_replay(paths, context, production=False)

    def test_report_metrics_and_trace_tamper_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            artifacts.run_transaction(paths, context, production=False)
            value = json.loads(paths.final_report.read_text())
            value["metrics"]["success_count"] += 1
            value["semantic_sha256"] = artifacts.semantic_sha256(value)
            paths.final_report.write_bytes(artifacts.pretty_json_bytes(value))
            with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "metrics"):
                artifacts.verify_report(paths.final_report, context)

    def test_evidence_is_raw_free_and_has_no_per_row_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            artifacts.run_transaction(paths, context, production=False)
            evidence = json.loads(paths.evidence.read_text())
            encoded = artifacts.canonical_json_bytes(evidence).decode()
            for forbidden in ('"records"', '"task_id"', '"trace"', '"query"', '"label"'):
                self.assertNotIn(forbidden, encoded)

    def test_forged_context_or_production_path_capability_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            forged = replace(context, rows=context.rows[:-1])
            with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "dataset changed"):
                artifacts.run_transaction(paths, forged, production=False)
        with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "production authorization"):
            artifacts.run_transaction(
                artifacts.WorkflowPaths.production(),
                artifacts.build_fixture_context(rows()),
                production=True,
            )
        with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "factory is fixed"):
            artifacts.run_transaction(
                artifacts.WorkflowPaths.production(),
                artifacts.build_fixture_context(rows()),
                production=True,
                graph_factory=build_counting_workflow_graph,
            )

    def test_symlink_root_and_evidence_orphan_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real = base / "real"
            real.mkdir()
            link = base / "link"
            link.symlink_to(real, target_is_directory=True)
            paths = artifacts.WorkflowPaths.fixture(link)
            with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "symlink"):
                artifacts.run_transaction(
                    paths, artifacts.build_fixture_context(rows()), production=False
                )
        with tempfile.TemporaryDirectory() as directory:
            paths = artifacts.WorkflowPaths.fixture(Path(directory))
            context = artifacts.build_fixture_context(rows())
            paths.evidence_candidate.write_text("orphan")
            with self.assertRaisesRegex(artifacts.CountingLangGraphWorkflowArtifactError, "orphan"):
                artifacts.inspect_state(paths, context)


if __name__ == "__main__":
    unittest.main()
