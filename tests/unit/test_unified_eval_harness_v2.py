from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import unified_eval_harness as v1
from agent_tool_reliability.evaluation import unified_eval_harness_v2 as harness


class UnifiedEvalHarnessV2Tests(unittest.TestCase):
    def test_v1_is_immutable_and_v2_has_ten_scientifically_typed_sources(self) -> None:
        self.assertEqual(
            v1._sha256_file(v1.PROJECT_ROOT / v1.CATALOG_RELATIVE_PATH),
            harness.PREDECESSOR_CATALOG_JSON_SHA256,
        )
        self.assertEqual(
            v1._sha256_file(v1.PROJECT_ROOT / v1.MARKDOWN_RELATIVE_PATH),
            harness.PREDECESSOR_CATALOG_MARKDOWN_SHA256,
        )
        catalog = harness.build_catalog(harness.load_sources())
        self.assertEqual(catalog["source_count"], 10)
        self.assertEqual(len(catalog["experiments"]), 10)
        self.assertEqual(catalog["catalog_version"], 2)
        self.assertEqual(
            catalog["experiments"][-1]["scientific_role"],
            "one_shot_cross_benchmark_confirmation",
        )
        self.assertFalse(catalog["boundaries"]["cross_population_ranking_performed"])

    def test_bfcl_metrics_denominator_and_claim_boundary_are_preserved(self) -> None:
        catalog = harness.build_catalog(harness.load_sources())
        bfcl = catalog["experiments"][-1]
        self.assertEqual(bfcl["experiment_id"], "bfcl_failure_aware_confirmation")
        self.assertTrue(bfcl["independent_evaluation"])
        self.assertIn("no_tool_or_answer_correctness", bfcl["claim_boundary"])
        self.assertEqual({item["population"] for item in bfcl["metrics"]}, {479})
        by_system_metric = {
            (item["system"], item["metric"]): item["value"]
            for item in bfcl["metrics"]
        }
        self.assertEqual(
            by_system_metric[("probe_router", "risk_cost_per_assigned")],
            "0.638830897704",
        )
        self.assertEqual(
            by_system_metric[("risk_aware_router", "route_accuracy")],
            "0.716075156576",
        )

    def test_catalog_and_markdown_are_raw_free_and_no_selection(self) -> None:
        catalog = harness.build_catalog(harness.load_sources())
        encoded = v1._canonical_json_bytes(catalog)
        for forbidden in (
            b'"task_id":',
            b'"prediction":',
            b'"prompt":',
            b'"records":',
        ):
            self.assertNotIn(forbidden, encoded)
        text = harness.render_markdown(catalog).decode("utf-8")
        self.assertIn("BFCL Phase 11", text)
        self.assertIn("cross-population winner를 고르지 않는다", text)
        self.assertIn("사후 policy winner를 선택하지 않는다", text)

    def test_bfcl_source_hash_and_adapter_drift_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / harness.BFCL_SOURCE_SPEC["path"]
            path.parent.mkdir(parents=True)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                harness.UnifiedEvalHarnessV2Error, "file hash"
            ):
                harness._load_bfcl_source(root)
        source = harness._load_bfcl_source()
        forged = deepcopy(source)
        forged["row_count"] = 478
        with self.assertRaisesRegex(
            harness.UnifiedEvalHarnessV2Error, "BFCL adapter"
        ):
            harness._adapt_bfcl(forged)

    def test_distinct_output_is_preserved_and_current_catalog_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "sentinel.json"
            output.write_bytes(b"sentinel")
            with self.assertRaisesRegex(
                harness.UnifiedEvalHarnessV2Error, "overwrite"
            ):
                v1._publish_no_clobber(output, b"other", root)
            self.assertEqual(output.read_bytes(), b"sentinel")
        self.assertEqual(
            harness.verify_catalog(),
            (
                harness.PROJECT_ROOT / harness.CATALOG_RELATIVE_PATH,
                harness.PROJECT_ROOT / harness.MARKDOWN_RELATIVE_PATH,
            ),
        )


if __name__ == "__main__":
    unittest.main()
