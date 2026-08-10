from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import toolfailbench_risk_aware_holdout_report as report


class ToolFailBenchRiskAwareHoldoutReportTests(unittest.TestCase):
    def test_markdown_contains_result_subgroups_and_boundaries(self) -> None:
        text = report.build_markdown(report.load_evidence()).decode("utf-8")
        self.assertIn("`0.812304483837`", text)
        self.assertIn("`0.299270072993`", text)
        self.assertIn("| finance |", text)
        self.assertIn("| tool_skip |", text)
        self.assertIn("probe-only correct는 121", text)
        self.assertIn("dual-threshold extension은 채택하지 않는다", text)
        self.assertNotIn("task_id", text)
        self.assertNotIn("probe_probability", text)

    def test_metric_pairwise_and_band_tamper_are_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["metrics"]["overall"]["risk_aware_router"]["false_negative"] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "algebra"):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["pairwise_same_row_correctness"][2]["left_only_correct"] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "pairwise"):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["uncertainty_band_counts"]["low_probability_direct"] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "band"):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_group_aggregate_raw_field_and_exact_types_are_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["metrics"]["subgroups"]["domain"][0]["value"] = "raw prompt secret"
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "subgroup"):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["execution"]["prompt"] = "secret"
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "raw field"):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["overall"]["probe_router"]["assigned"] = True
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "type"):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_source_tamper_and_distinct_output_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / report.INPUT_RELATIVE_PATH
            source.parent.mkdir(parents=True)
            source.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "file hash"):
                report.load_evidence(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / report.INPUT_RELATIVE_PATH
            source.parent.mkdir(parents=True)
            source.write_bytes((report.PROJECT_ROOT / report.INPUT_RELATIVE_PATH).read_bytes())
            output = root / report.OUTPUT_RELATIVE_PATH
            output.parent.mkdir(parents=True)
            output.write_text("sentinel", encoding="utf-8")
            before = output.read_bytes()
            with self.assertRaisesRegex(report.ToolFailBenchRiskAwareReportError, "overwrite"):
                report.write_report(root)
            self.assertEqual(output.read_bytes(), before)

    def test_current_report_matches_deterministic_render(self) -> None:
        self.assertEqual(
            report.verify_report(), report.PROJECT_ROOT / report.OUTPUT_RELATIVE_PATH
        )


if __name__ == "__main__":
    unittest.main()
