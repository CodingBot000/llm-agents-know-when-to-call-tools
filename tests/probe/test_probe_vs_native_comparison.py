from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation.probe_vs_native_comparison import (
    ATTEMPT_NAME,
    ComparisonPaths,
    ComparisonRow,
    ProbeVsNativeComparisonError,
    compute_comparison,
    exact_mcnemar_two_sided,
    run_fixture_transaction,
)


def _rows() -> tuple[ComparisonRow, ...]:
    return (
        ComparisonRow(1, "A", "E1", "easy", 0, 0, 1),
        ComparisonRow(2, "A", "E1", "easy", 1, 1, 1),
        ComparisonRow(3, "B", "E2", "hard", 0, 0, 0),
        ComparisonRow(4, "B", "E2", "hard", 1, 0, 1),
        ComparisonRow(5, "B", "E2", "hard", 1, 1, None),
    )


class ProbeVsNativeComparisonTests(unittest.TestCase):
    def test_paired_cells_difference_and_null_slice(self) -> None:
        metrics = compute_comparison(_rows())
        primary = metrics["common_primary"]
        self.assertEqual(primary["common_count"], 4)
        self.assertEqual(primary["probe"]["confusion_tn_fp_fn_tp"], [2, 0, 1, 1])
        self.assertEqual(primary["native"]["confusion_tn_fp_fn_tp"], [1, 1, 0, 2])
        self.assertEqual(primary["correctness_cells"]["probe_correct_native_wrong"], 1)
        self.assertEqual(primary["correctness_cells"]["probe_wrong_native_correct"], 1)
        self.assertEqual(metrics["native_null_binary_label_slice"]["probe_correct_count"], 1)

    def test_exact_mcnemar_is_two_sided_and_bounded(self) -> None:
        self.assertEqual(exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_two_sided(1, 1), 1.0)
        self.assertAlmostEqual(exact_mcnemar_two_sided(10, 0), 2 / 1024)

    def test_marker_precedes_fixture_rows_and_completed_run_skips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = ComparisonPaths.fixture(Path(directory))
            calls = 0

            def factory(marker: Path):
                nonlocal calls
                calls += 1
                self.assertEqual(marker.name, ATTEMPT_NAME)
                self.assertTrue(marker.is_file())
                return _rows()

            first = run_fixture_transaction(paths=paths, rows_factory=factory)
            second = run_fixture_transaction(paths=paths, rows_factory=factory)
            self.assertEqual((first.action, second.action, calls), ("run", "skip", 1))

    def test_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = ComparisonPaths.fixture(Path(directory))

            def crash(marker: Path):
                self.assertTrue(marker.is_file())
                raise RuntimeError("injected")

            with self.assertRaisesRegex(RuntimeError, "injected"):
                run_fixture_transaction(paths=paths, rows_factory=crash)
            self.assertTrue((paths.candidate / ATTEMPT_NAME).is_file())
            with self.assertRaisesRegex(ProbeVsNativeComparisonError, "blocks retry"):
                run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())

    def test_final_without_evidence_recovers_without_factory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = ComparisonPaths.fixture(Path(directory))
            run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())
            paths.evidence.unlink()
            called = False

            def forbidden(_: Path):
                nonlocal called
                called = True
                raise AssertionError

            result = run_fixture_transaction(paths=paths, rows_factory=forbidden)
            self.assertEqual(result.action, "finalize-evidence")
            self.assertFalse(called)

    def test_project_namespace_is_rejected_before_write(self) -> None:
        from agent_tool_reliability.evaluation.probe_vs_native_comparison import PROJECT_ROOT

        paths = ComparisonPaths.fixture(PROJECT_ROOT / "experiments/local/forged")
        with self.assertRaisesRegex(ProbeVsNativeComparisonError, "project namespace"):
            run_fixture_transaction(paths=paths, rows_factory=lambda _: _rows())
        self.assertFalse(paths.candidate.exists())


if __name__ == "__main__":
    unittest.main()
