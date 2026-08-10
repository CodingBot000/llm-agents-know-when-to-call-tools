from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import phase2_baseline_report as report


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_phase2_baseline_report.py"


class Phase2BaselineReportTests(unittest.TestCase):
    def test_result_is_stable_raw_free_and_preserves_denominators(self) -> None:
        value = report.build_result()
        self.assertEqual(value, report.build_result())
        self.assertEqual(value["independent_baselines"]["native"]["evaluable_count"], 157)
        self.assertEqual(value["independent_baselines"]["prompt"]["evaluable_count"], 111)
        self.assertEqual(value["same_row_comparison"]["common_count"], 103)
        encoded = report.canonical_json_bytes(value).decode()
        for forbidden in ('"records"', '"task_ids"', '"predictions"', '"raw_prompt"'):
            self.assertNotIn(forbidden, encoded)

    def test_summary_marks_validation_and_tool_execution_limits(self) -> None:
        text = report.build_summary(report.build_result())
        self.assertIn("두 행 집합은 다르므로", text)
        self.assertIn("Tool을 실제로 실행하지", text)
        self.assertIn("unbiased final evaluation", text)

    def test_evidence_hash_drift_is_rejected(self) -> None:
        forged = dict(report.EXPECTED_EVIDENCE["prompt"])
        forged["file_sha256"] = "0" * 64
        with patch.dict(report.EXPECTED_EVIDENCE, {"prompt": forged}):
            with self.assertRaisesRegex(report.Phase2BaselineReportError, "hash differs"):
                report.build_result()

    def test_arbitrary_paths_are_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "result.json"
            summary = Path(directory) / "summary.md"
            with self.assertRaisesRegex(report.Phase2BaselineReportError, "not fixed"):
                report.author(result, summary)
            self.assertFalse(result.exists())
            self.assertFalse(summary.exists())

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("phase2_report_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules, {"agent_tool_reliability.evaluation.phase2_baseline_report": None}
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_current_files_match_fresh_derivation(self) -> None:
        self.assertEqual(report.verify(), report.build_result())


if __name__ == "__main__":
    unittest.main()
