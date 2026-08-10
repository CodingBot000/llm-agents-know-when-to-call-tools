from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_counting_langgraph_workflow_report.py"


class CountingLangGraphWorkflowReportCliTests(unittest.TestCase):
    def test_offline_gate_precedes_import(self) -> None:
        spec = importlib.util.spec_from_file_location("workflow_report_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        key = "agent_tool_reliability.evaluation.counting_langgraph_workflow_report"
        with patch.dict(sys.modules, {key: None}), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))


if __name__ == "__main__":
    unittest.main()
