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

from agent_tool_reliability import evaluation


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/verify_counting_langgraph_workflow_result_v2.py"


@dataclass(frozen=True)
class Summary:
    action: str
    assigned_count: int = 55
    graph_invocation_performed: bool = False
    metric_evaluation_performed: bool = False
    report_file_sha256: str = "1" * 64
    report_semantic_sha256: str = "2" * 64
    evidence_file_sha256: str = "3" * 64
    evidence_semantic_sha256: str = "4" * 64
    model_generation_performed: bool = False
    official_test_rows_accessed: bool = False
    threshold_or_model_selection_performed: bool = False
    tool_execution_performed: bool = False


def load_cli():
    spec = importlib.util.spec_from_file_location("workflow_result_v2_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CountingLangGraphWorkflowResultVerifierV2CliTests(unittest.TestCase):
    def test_offline_gate_precedes_import(self) -> None:
        module = load_cli()
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_result_verifier_v2"
        with patch.dict(sys.modules, {key: None}), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_structural_and_strict_dispatch_are_distinct(self) -> None:
        module = load_cli()
        calls = []
        fake = SimpleNamespace(
            verify_preserved_result=lambda: calls.append("verify") or Summary("verify-v2"),
            strict_replay_preserved_result=lambda: calls.append("strict") or Summary(
                "strict_replay", graph_invocation_performed=True, metric_evaluation_performed=True
            ),
        )
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_result_verifier_v2"
        with patch.dict(sys.modules, {key: fake}), patch.object(
            evaluation, "counting_langgraph_workflow_result_verifier_v2", fake, create=True
        ):
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(module.main(("verify", "--offline")), 0)
                first = json.loads(output.getvalue())
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(module.main(("strict-replay", "--offline")), 0)
                second = json.loads(output.getvalue())
        self.assertEqual(calls, ["verify", "strict"])
        self.assertFalse(first["graph_invocation_performed"])
        self.assertTrue(second["graph_invocation_performed"])


if __name__ == "__main__":
    unittest.main()
