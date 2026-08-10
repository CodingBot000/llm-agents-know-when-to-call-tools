from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    bfcl_failure_aware_confirmation_report as report,
)


class BFCLFailureAwareConfirmationReportTests(unittest.TestCase):
    def test_markdown_contains_results_subgroups_and_boundaries(self) -> None:
        text = report.build_markdown(report.load_evidence()).decode("utf-8")
        self.assertIn("`0.716075156576`", text)
        self.assertIn("`0.327766179541`", text)
        self.assertIn("| irrelevance |", text)
        self.assertIn("| parallel_multiple |", text)
        self.assertIn("risk-aware-only correct는 86", text)
        self.assertIn("winner를 선택하지 않는다", text)
        self.assertNotIn("task_id", text)
        self.assertNotIn("probe_probability", text)

    def test_metric_pairwise_and_band_tamper_are_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["metrics"]["overall"]["risk_aware_router"]["false_negative"] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "algebra"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["pairwise_same_row_correctness"][0][
            "left_only_correct"
        ] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "pairwise"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["uncertainty_band_counts"][
            "low_probability_direct"
        ] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "band"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_group_raw_field_and_exact_types_are_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["metrics"]["subgroups"]["category"][0]["value"] = (
            "raw prompt secret"
        )
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "subgroup"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)

        forged = deepcopy(value)
        forged["execution"]["files_sha256"] = "0" * 64
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "envelope"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["execution"]["prompt"] = "secret"
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError,
            "envelope|raw field",
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["overall"]["probe_router"]["assigned"] = True
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "type"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_subgroup_aggregate_and_fixed_policy_tamper_are_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["metrics"]["subgroups"]["category"][1]["routers"][
            "probe_router"
        ]["correct"] += 1
        forged["metrics"]["subgroups"]["category"][1]["routers"][
            "probe_router"
        ]["incorrect"] -= 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError,
            "algebra|aggregate",
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["risk_policy"]["high_threshold_inclusive"] = 0.79
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.BFCLFailureAwareConfirmationReportError, "envelope"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_source_tamper_and_distinct_output_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / report.INPUT_RELATIVE_PATH
            source.parent.mkdir(parents=True)
            source.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                report.BFCLFailureAwareConfirmationReportError, "file hash"
            ):
                report.load_evidence(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / report.INPUT_RELATIVE_PATH
            source.parent.mkdir(parents=True)
            source.write_bytes(
                (report.PROJECT_ROOT / report.INPUT_RELATIVE_PATH).read_bytes()
            )
            output = root / report.OUTPUT_RELATIVE_PATH
            output.parent.mkdir(parents=True)
            output.write_text("sentinel", encoding="utf-8")
            before = output.read_bytes()
            with self.assertRaisesRegex(
                report.BFCLFailureAwareConfirmationReportError, "overwrite"
            ):
                report.write_report(root)
            self.assertEqual(output.read_bytes(), before)

    def test_current_report_matches_deterministic_render(self) -> None:
        self.assertEqual(
            report.verify_report(), report.PROJECT_ROOT / report.OUTPUT_RELATIVE_PATH
        )


if __name__ == "__main__":
    unittest.main()
