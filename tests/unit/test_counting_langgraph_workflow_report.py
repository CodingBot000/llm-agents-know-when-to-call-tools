from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import counting_langgraph_workflow_report as report


class CountingLangGraphWorkflowReportTests(unittest.TestCase):
    def test_markdown_contains_all_fixed_counts_and_mermaid_paths(self) -> None:
        value = report.load_evidence()
        text = report.build_markdown(value).decode()
        self.assertIn("flowchart TD", text)
        self.assertIn('| 55 | 48 | 7 | 42 | 13 | 0 |', text)
        self.assertIn('| `tool-failure-abstain` | 0 |', text)
        self.assertIn("새 unbiased performance estimate", text)

    def test_source_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / report.INPUT_RELATIVE_PATH
            path.parent.mkdir(parents=True)
            path.write_text("{}")
            with self.assertRaisesRegex(report.CountingLangGraphWorkflowReportError, "file hash"):
                report.load_evidence(root)

    def test_current_report_matches_deterministic_render(self) -> None:
        self.assertEqual(report.verify_report(), report.PROJECT_ROOT / report.OUTPUT_RELATIVE_PATH)


if __name__ == "__main__":
    unittest.main()
