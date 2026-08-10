from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import phase2_baseline_report_v2 as report


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_phase2_baseline_report_v2.py"


class Phase2BaselineReportV2Tests(unittest.TestCase):
    def test_result_is_stable_raw_free_and_preserves_distinct_populations(self) -> None:
        value = report.build_result()
        self.assertEqual(value, report.build_result())
        self.assertEqual(value["decision_validation"]["same_row_comparison"]["common_count"], 103)
        self.assertEqual(value["counting_success_pilot"]["routers"]["native"]["success_count"], 55)
        self.assertEqual(value["counting_success_pilot"]["routers"]["probe"]["success_count"], 48)
        self.assertEqual(value["counting_success_pilot"]["routers"]["prompt"]["success_count"], 30)
        encoded = report.canonical_json_bytes(value).decode()
        for forbidden in ('"records"', '"task_ids"', '"arguments"', '"raw_prompt"'):
            self.assertNotIn(forbidden, encoded)

    def test_summary_separates_decision_and_bounded_success(self) -> None:
        text = report.build_summary(report.build_result())
        self.assertIn("Same-row decision comparison", text)
        self.assertIn("CountingEnv bounded success pilot", text)
        self.assertIn("tool 사용 비용을 차감하지 않았다", text)
        self.assertIn("unbiased final evaluation", text)

    def test_input_hash_drift_is_rejected(self) -> None:
        forged = dict(report.EXPECTED_INPUTS["counting_pilot_evidence"])
        forged["file_sha256"] = "0" * 64
        with patch.dict(report.EXPECTED_INPUTS, {"counting_pilot_evidence": forged}):
            with self.assertRaisesRegex(report.Phase2BaselineReportV2Error, "hash differs"):
                report.build_result()

    def test_arbitrary_paths_are_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "result.json"
            summary = Path(directory) / "summary.md"
            with self.assertRaisesRegex(report.Phase2BaselineReportV2Error, "not fixed"):
                report.author(result, summary)
            self.assertFalse(result.exists())
            self.assertFalse(summary.exists())

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("phase2_report_v2_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules, {"agent_tool_reliability.evaluation.phase2_baseline_report_v2": None}
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_author_then_verify_is_no_clobber(self) -> None:
        self.assertEqual(report.author(), report.verify())


if __name__ == "__main__":
    unittest.main()
