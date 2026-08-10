from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import unified_eval_harness as harness


class UnifiedEvalHarnessTests(unittest.TestCase):
    def test_catalog_has_nine_exact_sources_and_scientific_roles(self) -> None:
        catalog = harness.build_catalog(harness.load_sources())
        self.assertEqual(catalog["source_count"], 9)
        self.assertEqual(len(catalog["experiments"]), 9)
        roles = {item["scientific_role"] for item in catalog["experiments"]}
        self.assertIn("model_selection_validation", roles)
        self.assertIn("one_shot_independent_test", roles)
        self.assertIn("one_shot_external_holdout", roles)
        self.assertFalse(catalog["boundaries"]["cross_population_ranking_performed"])

    def test_key_metrics_and_denominators_are_preserved(self) -> None:
        catalog = harness.build_catalog(harness.load_sources())
        by_id = {item["experiment_id"]: item for item in catalog["experiments"]}
        official = by_id["linear_probe_official_test"]["metrics"]
        self.assertIn("0.918069930256", {item["value"] for item in official})
        self.assertEqual({item["population"] for item in official}, {1959, 2250})
        phase9 = by_id["toolfailbench_risk_aware_holdout"]["metrics"]
        self.assertIn("0.299270072993", {item["value"] for item in phase9})
        threshold = by_id["counting_threshold_sweep"]["metrics"]
        self.assertEqual(len(threshold), 22)
        self.assertEqual({item["context"]["threshold"] for item in threshold}, {
            f"{index / 10:.1f}" for index in range(11)
        })

    def test_catalog_and_markdown_are_raw_free_and_selection_free(self) -> None:
        catalog = harness.build_catalog(harness.load_sources())
        encoded = harness._canonical_json_bytes(catalog)
        for forbidden in (b'"task_id":', b'"prediction":', b'"prompt":', b'"records":'):
            self.assertNotIn(forbidden, encoded)
        text = harness.render_markdown(catalog).decode("utf-8")
        self.assertIn("Metric을 다시 계산", text)
        self.assertIn("winner를 선택하지 않는다", text)

    def test_source_hash_tamper_and_adapter_population_drift_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = harness.SOURCE_SPECS[0]
            path = root / spec["path"]
            path.parent.mkdir(parents=True)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(harness.UnifiedEvalHarnessError, "file hash"):
                harness.load_sources(root)
        sources = harness.load_sources()
        forged = deepcopy(sources["linear_probe_official_test"])
        forged["metrics"]["overall"]["assigned_count"] = 2249
        with self.assertRaisesRegex(harness.UnifiedEvalHarnessError, "official-test"):
            harness._adapt_official_test(forged)

    def test_distinct_output_is_preserved_and_current_catalog_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "sentinel.json"
            output.write_bytes(b"sentinel")
            with self.assertRaisesRegex(harness.UnifiedEvalHarnessError, "overwrite"):
                harness._publish_no_clobber(output, b"other", root)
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
