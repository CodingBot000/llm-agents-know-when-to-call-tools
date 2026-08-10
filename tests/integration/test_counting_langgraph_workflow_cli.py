from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_counting_langgraph_workflow.py"


@dataclass(frozen=True)
class FakeSummary:
    action: str = "run"
    assigned_count: int = 4
    graph_invocation_performed: bool = True
    metric_evaluation_performed: bool = True
    report_file_sha256: str = "1" * 64
    report_semantic_sha256: str = "2" * 64
    evidence_file_sha256: str = "3" * 64
    evidence_semantic_sha256: str = "4" * 64
    model_generation_performed: bool = False
    official_test_rows_accessed: bool = False
    threshold_or_model_selection_performed: bool = False
    tool_execution_performed: bool = False


def load_cli():
    spec = importlib.util.spec_from_file_location("counting_langgraph_workflow_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CountingLangGraphWorkflowCliTests(unittest.TestCase):
    def test_offline_is_required_before_project_import(self) -> None:
        module = load_cli()
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_artifacts"
        with patch.dict(sys.modules, {key: None}), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify-input",))

    def test_run_requires_exclusive_confirmation(self) -> None:
        module = load_cli()
        for argv in (("run", "--offline"), ("verify", "--offline", "--confirm-workflow")):
            with self.subTest(argv=argv), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    module.main(argv)

    def test_path_override_is_not_supported(self) -> None:
        module = load_cli()
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify", "--offline", "--path", "/tmp/x"))

    def test_verify_input_reports_zero_execution(self) -> None:
        module = load_cli()
        fake = SimpleNamespace(
            verify_production_input=lambda: {
                "assigned_count": 55,
                "dataset_fingerprint": "a" * 64,
                "execution_files_sha256": "b" * 64,
                "resume_action": "start",
            }
        )
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_artifacts"
        with patch.dict(sys.modules, {key: fake}), patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(module.main(("verify-input", "--offline")), 0)
        value = json.loads(output.getvalue())
        self.assertFalse(value["graph_invocation_performed"])
        self.assertFalse(value["metric_evaluation_performed"])
        self.assertEqual(value["resume_action"], "start")

    def test_run_dispatches_once_and_reports_actual_summary(self) -> None:
        module = load_cli()
        calls = []
        fake = SimpleNamespace(run_production_transaction=lambda: calls.append("run") or FakeSummary())
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_artifacts"
        with patch.dict(sys.modules, {key: fake}), patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(module.main(("run", "--offline", "--confirm-workflow")), 0)
        self.assertEqual(calls, ["run"])
        value = json.loads(output.getvalue())
        self.assertTrue(value["graph_invocation_performed"])
        self.assertFalse(value["tool_execution_performed"])

    def test_verify_and_strict_replay_are_distinct(self) -> None:
        module = load_cli()
        calls = []
        fake = SimpleNamespace(
            verify_production_outputs=lambda: calls.append("verify") or FakeSummary(
                action="verify", graph_invocation_performed=False, metric_evaluation_performed=False
            ),
            strict_replay_production=lambda: calls.append("strict") or FakeSummary(action="strict_replay"),
        )
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_artifacts"
        with patch.dict(sys.modules, {key: fake}):
            with patch("sys.stdout", new_callable=io.StringIO) as verify_output:
                self.assertEqual(module.main(("verify", "--offline")), 0)
            with patch("sys.stdout", new_callable=io.StringIO) as replay_output:
                self.assertEqual(module.main(("strict-replay", "--offline")), 0)
        self.assertEqual(calls, ["verify", "strict"])
        self.assertFalse(json.loads(verify_output.getvalue())["graph_invocation_performed"])
        self.assertTrue(json.loads(replay_output.getvalue())["graph_invocation_performed"])


if __name__ == "__main__":
    unittest.main()
