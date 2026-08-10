from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import toolfailbench_failure_analysis as analysis


class ToolFailBenchFailureAnalysisTests(unittest.TestCase):
    def test_current_analysis_has_24_raw_free_cases_and_exact_decomposition(self) -> None:
        value = analysis.load_analysis()
        self.assertEqual(len(value["representative_cases"]), 24)
        self.assertEqual(value["probe_vs_risk_same_row"], {
            "both_correct": 731,
            "both_wrong": 59,
            "probe_only_correct": 121,
            "risk_aware_only_correct": 48,
        })
        self.assertEqual(value["categories"][0]["population_count"], 113)
        encoded = analysis._canonical_json_bytes(value)
        for forbidden in (b'"task_id":', b'"probability":', b'"logit":', b"RI-FIN"):
            self.assertNotIn(forbidden, encoded)

    def test_markdown_is_explicitly_posthoc_and_does_not_adopt_fix(self) -> None:
        text = analysis.render_markdown(analysis.load_analysis()).decode("utf-8")
        self.assertIn("post-hoc descriptive report", text)
        self.assertIn("Probe-only correct는 121행", text)
        self.assertIn("98×4−25=367", text)
        self.assertIn("not adopted fixes", text)
        self.assertNotIn("task_id", text)
        self.assertNotIn("probe_probability", text)

    def test_rehashed_count_case_and_raw_field_tamper_are_rejected(self) -> None:
        value = analysis.load_analysis()
        forged = deepcopy(value)
        forged["risk_error_reason_counts"]["uncertainty_prompt_secondary"] += 1
        forged["semantic_sha256"] = analysis._semantic_sha256(forged)
        with self.assertRaisesRegex(analysis.ToolFailBenchFailureAnalysisError, "count"):
            analysis._validate_analysis(forged)
        forged = deepcopy(value)
        forged["representative_cases"][0]["target_route"] = "maybe"
        forged["semantic_sha256"] = analysis._semantic_sha256(forged)
        with self.assertRaisesRegex(analysis.ToolFailBenchFailureAnalysisError, "case"):
            analysis._validate_analysis(forged)
        forged = deepcopy(value)
        forged["representative_cases"][0]["task_id"] = "secret"
        forged["semantic_sha256"] = analysis._semantic_sha256(forged)
        with self.assertRaisesRegex(analysis.ToolFailBenchFailureAnalysisError, "case"):
            analysis._validate_analysis(forged)

    def test_local_result_tamper_and_distinct_outputs_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / analysis.LOCAL_RESULT_RELATIVE_PATH
            local.parent.mkdir(parents=True)
            local.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(analysis.ToolFailBenchFailureAnalysisError, "file hash"):
                analysis.load_local_rows(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "sentinel.json"
            output.write_bytes(b"sentinel")
            before = output.read_bytes()
            with self.assertRaisesRegex(analysis.ToolFailBenchFailureAnalysisError, "overwrite"):
                analysis._publish_no_clobber(output, b"other", root)
            self.assertEqual(output.read_bytes(), before)

    def test_current_markdown_matches_analysis(self) -> None:
        _, markdown = analysis.verify_outputs()
        self.assertEqual(markdown, analysis.PROJECT_ROOT / analysis.MARKDOWN_RELATIVE_PATH)


if __name__ == "__main__":
    unittest.main()
