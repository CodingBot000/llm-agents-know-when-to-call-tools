from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import counting_threshold_report as report


class CountingThresholdReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = report.load_result()

    def test_current_result_hash_and_grid_are_exact(self) -> None:
        self.assertEqual(self.value["semantic_sha256"], report.EXPECTED_INPUT_SEMANTIC_SHA256)
        self.assertEqual(
            [point["threshold"] for point in self.value["metrics"]["points"]],
            list(report.THRESHOLDS),
        )
        self.assertFalse(self.value["boundaries"]["winner_threshold_selected"])

    def test_markdown_contains_all_points_and_no_winner_recommendation(self) -> None:
        text = report.render_markdown(self.value).decode()
        for threshold in report.THRESHOLDS:
            self.assertIn(f"| {threshold} |", text)
        self.assertIn("does not select or recommend a winner", text)
        self.assertIn("counterfactual proxies", text)

    def test_svg_is_deterministic_and_contains_two_series(self) -> None:
        first = report.render_svg(self.value)
        second = report.render_svg(self.value)
        self.assertEqual(first, second)
        text = first.decode()
        self.assertEqual(text.count("<polyline"), 2)
        self.assertEqual(text.count("<circle"), 22)
        self.assertIn("No winner is selected", text)

    def test_point_algebra_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = report.PROJECT_ROOT / report.INPUT_RELATIVE_PATH
            target = root / report.INPUT_RELATIVE_PATH
            target.parent.mkdir(parents=True)
            target.write_bytes(source.read_bytes())
            forged = copy.deepcopy(self.value)
            forged["metrics"]["points"][0]["success_count"] -= 1
            payload = report.canonical_json_bytes(forged)
            target.write_bytes(payload)
            with self.assertRaisesRegex(report.CountingThresholdReportError, "identity differs"):
                report.load_result(root)

    def test_writer_is_idempotent_and_refuses_partial_output(self) -> None:
        markdown = report.render_markdown(self.value)
        svg = report.render_svg(self.value)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = report.write_outputs(markdown, svg, root)
            second = report.write_outputs(markdown, svg, root)
            self.assertEqual(first, second)
            first[0].write_bytes(b"different")
            with self.assertRaisesRegex(report.CountingThresholdReportError, "overwrite"):
                report.write_outputs(markdown, svg, root)

    def test_rendered_outputs_contain_no_row_level_fields(self) -> None:
        encoded = (report.render_markdown(self.value) + report.render_svg(self.value)).decode()
        for forbidden in ("task_id", "class_one_probability", "records", "instructions"):
            self.assertNotIn(forbidden, encoded)


if __name__ == "__main__":
    unittest.main()
