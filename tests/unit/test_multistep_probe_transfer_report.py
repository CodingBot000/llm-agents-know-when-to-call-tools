from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import multistep_probe_transfer_report as report


class MultiStepProbeTransferReportTests(unittest.TestCase):
    def test_markdown_contains_funnel_subgroups_and_boundaries(self) -> None:
        text = report.build_markdown(report.load_evidence()).decode()
        self.assertIn("12 chain successes", text)
        self.assertIn("| RetrieverEnv | 161/450", text)
        self.assertIn("| easy | 53/450", text)
        self.assertIn("oracle tool name/execution", text)
        self.assertIn("Fit, refit, candidate reselection", text)
        self.assertNotIn("task_id", text)

    def test_source_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / report.INPUT_RELATIVE_PATH
            path.parent.mkdir(parents=True)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                report.MultiStepProbeTransferReportError, "file hash"
            ):
                report.load_evidence(root)

    def test_distinct_existing_output_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / report.INPUT_RELATIVE_PATH
            source.parent.mkdir(parents=True)
            source.write_bytes((report.PROJECT_ROOT / report.INPUT_RELATIVE_PATH).read_bytes())
            output = root / report.OUTPUT_RELATIVE_PATH
            output.write_text("sentinel", encoding="utf-8")
            before = output.read_bytes()
            with self.assertRaisesRegex(
                report.MultiStepProbeTransferReportError, "refusing to overwrite"
            ):
                report.write_report(root)
            self.assertEqual(output.read_bytes(), before)

    def test_current_report_matches_deterministic_render(self) -> None:
        self.assertEqual(
            report.verify_report(), report.PROJECT_ROOT / report.OUTPUT_RELATIVE_PATH
        )


if __name__ == "__main__":
    unittest.main()
