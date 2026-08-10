from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import three_router_comparison as comparison


def _rows() -> tuple[comparison.ComparisonRow, ...]:
    specs = (
        (1, 0, 0, 1, 0),
        (2, 0, 0, 0, 1),
        (3, 1, 1, 1, 1),
        (4, 1, 0, 1, 0),
        (5, 0, 0, None, 0),
        (6, 1, 1, 1, None),
        (7, 1, 1, None, None),
    )
    return tuple(
        comparison.ComparisonRow(
            task_id=task_id,
            category="computational_scale",
            environment="CountingEnv",
            difficulty="easy",
            label=label,
            probe_prediction=probe,
            native_prediction=native,
            prompt_prediction=prompt,
        )
        for task_id, label, probe, native, prompt in specs
    )


class ThreeRouterMetricTests(unittest.TestCase):
    def test_common_population_pairwise_and_availability_are_exact(self) -> None:
        value = comparison.compute_comparison(_rows())
        common = value["common_primary"]
        self.assertEqual(common["common_count"], 4)
        self.assertEqual(common["routers"]["probe"]["confusion_tn_fp_fn_tp"], [2, 0, 1, 1])
        self.assertEqual(common["routers"]["native"]["confusion_tn_fp_fn_tp"], [1, 1, 0, 2])
        self.assertEqual(common["routers"]["prompt"]["confusion_tn_fp_fn_tp"], [1, 1, 1, 1])
        self.assertEqual(
            {name: item["count"] for name, item in value["availability_slices"].items()},
            {
                "native-binary-prompt-binary": 4,
                "native-binary-prompt-null": 1,
                "native-null-prompt-binary": 1,
                "native-null-prompt-null": 1,
            },
        )

    def test_mcnemar_and_one_class_balanced_accuracy(self) -> None:
        self.assertEqual(comparison.exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertEqual(comparison.exact_mcnemar_two_sided(3, 0), 0.25)
        one_class = tuple(row for row in _rows() if row.label == 1)
        self.assertIsNone(
            comparison.compute_comparison(one_class)["common_primary"]["routers"]["probe"]["balanced_accuracy"]
        )

    def test_bool_prediction_is_rejected(self) -> None:
        forged = list(_rows())
        forged[0] = comparison.ComparisonRow(**{**forged[0].to_dict(), "prompt_prediction": True})
        with self.assertRaises(comparison.ThreeRouterComparisonError):
            comparison.compute_comparison(forged)


class ThreeRouterTransactionTests(unittest.TestCase):
    def test_marker_precedes_join_and_second_run_skips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = comparison.ComparisonPaths.fixture(Path(directory))
            calls = 0

            def factory(marker: Path):
                nonlocal calls
                calls += 1
                self.assertTrue(marker.is_file())
                return _rows()

            first = comparison.run_fixture_transaction(paths=paths, rows_factory=factory)
            second = comparison.run_fixture_transaction(paths=paths, rows_factory=factory)
            self.assertEqual((first.action, second.action, calls), ("run", "skip", 1))

    def test_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = comparison.ComparisonPaths.fixture(Path(directory))

            def fail(marker: Path):
                self.assertTrue(marker.is_file())
                raise RuntimeError("injected")

            with self.assertRaisesRegex(RuntimeError, "injected"):
                comparison.run_fixture_transaction(paths=paths, rows_factory=fail)
            self.assertTrue(paths.candidate.is_dir())
            with self.assertRaisesRegex(comparison.ThreeRouterComparisonError, "orphan"):
                comparison.run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())

    def test_final_without_evidence_recovers_without_join(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = comparison.ComparisonPaths.fixture(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "after final"):
                comparison.run_fixture_transaction(
                    paths=paths, rows_factory=lambda _: _rows(), crash_after_final=True
                )
            calls = 0

            def forbidden(_: Path):
                nonlocal calls
                calls += 1
                return _rows()

            recovered = comparison.run_fixture_transaction(paths=paths, rows_factory=forbidden)
            self.assertEqual((recovered.action, calls), ("finalize-evidence", 0))

    def test_competing_final_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = comparison.ComparisonPaths.fixture(Path(directory))
            paths.final.mkdir()
            sentinel = paths.final / "sentinel"
            sentinel.write_bytes(b"keep")
            with self.assertRaises(comparison.ThreeRouterComparisonError):
                comparison.run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())
            self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_fixture_may_not_overlap_project_namespace(self) -> None:
        paths = comparison.ComparisonPaths.fixture(comparison.PROJECT_ROOT / "tmp-forged")
        with self.assertRaisesRegex(comparison.ThreeRouterComparisonError, "overlap"):
            comparison.run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())
        self.assertFalse(paths.candidate.exists())

    def test_evidence_is_raw_free_and_report_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = comparison.ComparisonPaths.fixture(Path(directory))
            comparison.run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())
            evidence = json.loads(paths.evidence.read_text())
            encoded = comparison.canonical_json_bytes(evidence).decode()
            for forbidden in ('"records"', '"task_id"', '"predictions"', '"raw_prompt"'):
                self.assertNotIn(forbidden, encoded)
            report = json.loads((paths.final / comparison.REPORT_NAME).read_text())
            forged = copy.deepcopy(report)
            forged["metrics"]["binary_label_count"] += 1
            forged["semantic_sha256"] = comparison.semantic_sha256(forged)
            with self.assertRaisesRegex(comparison.ThreeRouterComparisonError, "metrics"):
                comparison._validate_report_shape(forged)


if __name__ == "__main__":
    unittest.main()
