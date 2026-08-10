from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_counting_threshold_report.py"
SPEC = importlib.util.spec_from_file_location("counting_threshold_report_cli", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
cli = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cli
SPEC.loader.exec_module(cli)


class CountingThresholdReportCliTests(unittest.TestCase):
    def test_offline_gate_precedes_module_import(self) -> None:
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.counting_threshold_report": None},
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(("verify",))

    def test_build_and_verify_emit_zero_metric_and_selection_boundaries(self) -> None:
        fake = {
            "markdown_file_sha256": "a" * 64,
            "markdown_size_bytes": 1,
            "source_file_sha256": "b" * 64,
            "svg_file_sha256": "c" * 64,
            "svg_size_bytes": 2,
            "threshold_count": 11,
        }
        module = Mock()
        module.build.return_value = fake
        module.verify.return_value = fake
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.counting_threshold_report": module},
        ):
            for command in ("build", "verify"):
                with patch("sys.stdout", new_callable=io.StringIO) as output:
                    self.assertEqual(cli.main((command, "--offline")), 0)
                value = json.loads(output.getvalue())
                self.assertFalse(value["metric_evaluation_performed"])
                self.assertFalse(value["model_operation_performed"])
                self.assertFalse(value["threshold_selection_performed"])

    def test_path_override_is_rejected(self) -> None:
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(("verify", "--offline", "--path", "/tmp/x"))


if __name__ == "__main__":
    unittest.main()
