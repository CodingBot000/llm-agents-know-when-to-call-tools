from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import toolfailbench_routing_pilot_report as report


class ToolFailBenchRoutingPilotReportTests(unittest.TestCase):
    def test_markdown_contains_metrics_flow_and_boundaries(self) -> None:
        text = report.build_markdown(report.load_evidence()).decode("utf-8")
        self.assertIn("35/40 (`0.875000000000`)", text)
        self.assertIn("Recovered 40-row materialization", text)
        self.assertIn("| tool_skip | 2/10 (`0.200000000000`)", text)
        self.assertIn("full 999-row", text)
        self.assertNotIn("task_id", text)
        self.assertNotIn("probe_probability", text)

    def test_metric_and_pairwise_algebra_tamper_is_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["metrics"]["overall"]["probe_router"]["correct"] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.ToolFailBenchRoutingPilotReportError, "algebra"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["pairwise_same_row_correctness"][0]["right_only_correct"] += 1
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.ToolFailBenchRoutingPilotReportError, "pairwise"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_raw_field_and_subgroup_identity_are_rejected(self) -> None:
        value = report.load_evidence()
        forged = deepcopy(value)
        forged["execution"]["prompt"] = "secret"
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(report.ToolFailBenchRoutingPilotReportError, "raw field"):
            report._validate_evidence(forged, require_fixed_semantic=False)
        forged = deepcopy(value)
        forged["metrics"]["subgroups"]["domain"][0]["value"] = "raw secret"
        forged["semantic_sha256"] = report._semantic_sha256(forged)
        with self.assertRaisesRegex(
            report.ToolFailBenchRoutingPilotReportError, "subgroup"
        ):
            report._validate_evidence(forged, require_fixed_semantic=False)

    def test_source_tamper_and_distinct_output_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / report.INPUT_RELATIVE_PATH
            source.parent.mkdir(parents=True)
            source.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                report.ToolFailBenchRoutingPilotReportError, "file hash"
            ):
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
            with self.assertRaisesRegex(
                report.ToolFailBenchRoutingPilotReportError, "refusing to overwrite"
            ):
                report.write_report(root)
            self.assertEqual(output.read_bytes(), before)

    def test_current_report_matches_deterministic_render(self) -> None:
        self.assertEqual(
            report.verify_report(), report.PROJECT_ROOT / report.OUTPUT_RELATIVE_PATH
        )


if __name__ == "__main__":
    unittest.main()
