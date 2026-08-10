from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import counting_threshold_sweep as sweep


def rows() -> tuple[sweep.SweepRow, ...]:
    values = []
    for index in range(55):
        label = 1 if index >= 40 else 0
        probability = (index + 1) / 56
        values.append(sweep.SweepRow(
            task_id=1000 + index, label=label,
            difficulty="easy" if index < 20 else "medium" if index < 40 else "hard",
            frozen_probe_prediction=int(probability >= 0.5), tool_correct=True,
            input_token_count=100 + index, generated_token_count=10 + index,
            generation_seconds=float(index + 1) / 10, class_one_probability=probability,
        ))
    return tuple(values)


class CountingThresholdMetricTests(unittest.TestCase):
    def test_dataset_anchor_reuses_preregistered_id_label_pair_encoding(self) -> None:
        input_rows = tuple(
            sweep.SweepInputRow(
                task_id=row.task_id,
                label=row.label,
                difficulty=row.difficulty,
                probe_prediction=row.frozen_probe_prediction,
                tool_correct=row.tool_correct,
                input_token_count=row.input_token_count,
                generated_token_count=row.generated_token_count,
                generation_seconds=row.generation_seconds,
            )
            for row in rows()
        )
        expected = sweep.hashlib.sha256(
            sweep.canonical_json_bytes(
                [[row.task_id, row.label] for row in input_rows]
            )
        ).hexdigest()
        self.assertEqual(sweep._dataset_anchor(input_rows)["id_label_pairs_sha256"], expected)

    def test_fixed_grid_and_threshold_half_equality_route_tool(self) -> None:
        result = sweep.compute_sweep(rows())
        self.assertEqual([item["threshold"] for item in result["points"]], list(sweep.THRESHOLDS))
        half = result["points"][5]
        self.assertEqual(half["tool_call_count"], 28)
        equal = dataclasses.replace(rows()[0], class_one_probability=0.5, frozen_probe_prediction=1)
        modified = (equal,) + rows()[1:]
        self.assertGreaterEqual(sweep.compute_sweep(modified)["points"][5]["tool_call_count"], 1)

    def test_endpoints_and_success_cost_algebra(self) -> None:
        result = sweep.compute_sweep(rows())
        first, last = result["points"][0], result["points"][-1]
        self.assertEqual(first["tool_call_count"], 55)
        self.assertEqual(first["success_count"], 55)
        self.assertEqual(last["tool_call_count"], 0)
        self.assertEqual(last["success_count"], 40)
        self.assertEqual(first["selected_action_input_tokens"], sum(row.input_token_count for row in rows()))
        self.assertEqual(last["selected_action_input_tokens"], 0)

    def test_threshold_half_drift_is_rejected(self) -> None:
        forged = dataclasses.replace(rows()[0], frozen_probe_prediction=1)
        with self.assertRaisesRegex(sweep.CountingThresholdSweepError, "0.5"):
            sweep.compute_sweep((forged,) + rows()[1:])

    def test_undefined_precision_is_null_with_reason(self) -> None:
        last = sweep.compute_sweep(rows())["points"][-1]["decision_metrics"]
        self.assertIsNone(last["precision"])
        self.assertEqual(last["undefined_reasons"]["precision"], "zero_predicted_positive")


class CountingThresholdPersistenceTests(unittest.TestCase):
    def test_marker_then_success_and_skip_are_action_aware(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            first = sweep.run_fixture_transaction(paths, rows())
            second = sweep.run_fixture_transaction(paths, rows())
            self.assertEqual(first.action, "sweep")
            self.assertTrue(first.prediction_replay_performed)
            self.assertEqual(second.action, "skip")
            self.assertFalse(second.prediction_replay_performed)

    def test_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            with self.assertRaisesRegex(sweep.CountingThresholdSweepError, "injected"):
                sweep.run_fixture_transaction(paths, rows(), crash_after_marker=True)
            self.assertTrue((paths.candidate / sweep.ATTEMPT_NAME).is_file())
            with self.assertRaisesRegex(sweep.CountingThresholdSweepError, "blocks retry"):
                sweep.run_fixture_transaction(paths, rows())

    def test_final_without_tracked_result_recovers_without_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            sweep.run_fixture_transaction(paths, rows())
            paths.tracked_result.unlink()
            recovered = sweep.run_fixture_transaction(paths, ())
            self.assertEqual(recovered.action, "finalize-result")
            self.assertFalse(recovered.prediction_replay_performed)

    def test_tracked_result_is_raw_free_and_tamper_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            sweep.run_fixture_transaction(paths, rows())
            tracked = json.loads(paths.tracked_result.read_text())
            encoded = sweep.canonical_json_bytes(tracked).decode()
            for forbidden in ('"records"', '"task_ids"', '"class_one_probability"'):
                self.assertNotIn(forbidden, encoded)
            tracked["metrics"]["points"][0]["success_count"] -= 1
            with self.assertRaisesRegex(sweep.CountingThresholdSweepError, "differs"):
                sweep.validate_tracked_result(
                    tracked, sweep._load_final(paths), paths.final / sweep.REPORT_NAME, paths.root
                )

    def test_fixture_namespace_may_not_overlap_project(self) -> None:
        paths = sweep.SweepPaths.fixture(sweep.PROJECT_ROOT / "tmp-threshold-fixture")
        with self.assertRaisesRegex(sweep.CountingThresholdSweepError, "overlaps"):
            sweep.run_fixture_transaction(paths, rows())

    def test_production_numeric_function_rejects_forged_authorization(self) -> None:
        fake = sweep.SweepMetadata({}, {}, {}, "0" * 64)
        with self.assertRaisesRegex(sweep.CountingThresholdSweepError, "authorization"):
            sweep._evaluate_production_rows(fake, (), object())


if __name__ == "__main__":
    unittest.main()
