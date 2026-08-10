from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import warnings

from agent_tool_reliability.evaluation import counting_threshold_sweep_v2 as sweep


def rows() -> tuple[sweep.SweepRow, ...]:
    values = []
    for index in range(55):
        label = 1 if index >= 40 else 0
        probability = (index + 1) / 56
        values.append(sweep.SweepRow(
            task_id=1000 + index,
            label=label,
            difficulty="easy" if index < 20 else "medium" if index < 40 else "hard",
            frozen_probe_prediction=int(probability >= 0.5),
            tool_correct=True,
            input_token_count=100 + index,
            generated_token_count=10 + index,
            generation_seconds=float(index + 1) / 10,
            class_one_probability=probability,
        ))
    return tuple(values)


class CountingThresholdSweepV2Tests(unittest.TestCase):
    def test_exact_grid_and_threshold_half_are_inherited(self) -> None:
        result = sweep.compute_sweep(rows())
        self.assertEqual([item["threshold"] for item in result["points"]], list(sweep.THRESHOLDS))
        forged = dataclasses.replace(rows()[0], frozen_probe_prediction=1)
        with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "0.5"):
            sweep.compute_sweep((forged,) + rows()[1:])

    def test_structural_verifier_receives_execution_anchor_mapping(self) -> None:
        verification = SimpleNamespace(execution_anchors={"fixed": "anchors"})
        artifacts = SimpleNamespace(
            build_probe_v2_training_verification_context=Mock(return_value=verification),
            verify_probe_training_evidence_structural=Mock(),
            ProbeTrainingArtifactPaths=SimpleNamespace(production=Mock(return_value="paths")),
            PRODUCTION_ARTIFACT_POLICY="policy",
        )
        context = SimpleNamespace(dataset="dataset")
        self.assertIs(sweep._verify_probe_handoff(context, artifacts), verification)
        artifacts.verify_probe_training_evidence_structural.assert_called_once_with(
            paths="paths", dataset="dataset", anchors={"fixed": "anchors"}, policy="policy"
        )

    def test_metric_warning_is_fatal_after_marker(self) -> None:
        metadata = sweep.SweepMetadata(
            {"semantic_sha256": "0" * 64}, {}, {"fixture": True}, "0" * 64
        )

        def warn(_: object) -> object:
            warnings.warn("synthetic metric warning", RuntimeWarning)
            raise AssertionError("warning must stop the operation")

        with patch.object(sweep, "compute_sweep", side_effect=warn):
            with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "fatal RuntimeWarning"):
                sweep._fatal_build_report(rows(), metadata, {"fixture": True})

    def test_marker_success_skip_and_final_recovery_are_action_aware(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            first = sweep.run_fixture_transaction(paths, rows())
            second = sweep.run_fixture_transaction(paths, rows())
            self.assertEqual(first.action, "sweep")
            self.assertTrue(first.prediction_replay_performed)
            self.assertEqual(second.action, "skip")
            self.assertFalse(second.prediction_replay_performed)
            paths.tracked_result.unlink()
            recovered = sweep.run_fixture_transaction(paths, ())
            self.assertEqual(recovered.action, "finalize-result")
            self.assertFalse(recovered.prediction_replay_performed)

    def test_crash_preserves_candidate_and_blocks_same_v2_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "injected"):
                sweep.run_fixture_transaction(paths, rows(), crash_after_marker=True)
            self.assertTrue((paths.candidate / sweep.ATTEMPT_NAME).is_file())
            with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "blocks retry"):
                sweep.run_fixture_transaction(paths, rows())

    def test_tracked_result_is_raw_free_and_metric_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = sweep.SweepPaths.fixture(Path(directory))
            sweep.run_fixture_transaction(paths, rows())
            tracked = json.loads(paths.tracked_result.read_text())
            encoded = sweep.canonical_json_bytes(tracked).decode()
            for forbidden in ('"records"', '"task_ids"', '"class_one_probability"'):
                self.assertNotIn(forbidden, encoded)
            tracked["metrics"]["points"][0]["success_count"] -= 1
            with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "differs"):
                sweep.validate_tracked_result(
                    tracked, sweep._load_final(paths), paths.final / sweep.REPORT_NAME, paths.root
                )

    def test_fixture_namespace_and_forged_numeric_authorization_are_rejected(self) -> None:
        paths = sweep.SweepPaths.fixture(sweep.PROJECT_ROOT / "tmp-threshold-v2-fixture")
        with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "overlaps"):
            sweep.run_fixture_transaction(paths, rows())
        fake = sweep.SweepMetadata({}, {}, {}, "0" * 64)
        with self.assertRaisesRegex(sweep.CountingThresholdSweepV2Error, "authorization"):
            sweep._evaluate_rows(fake, (), object())

    def test_v1_failure_bytes_are_unchanged_by_fixture_run(self) -> None:
        references = (
            sweep.contract.EXPECTED_PREDECESSORS["v1_attempt_marker"],
            sweep.contract.EXPECTED_PREDECESSORS["v1_failure_record"],
        )
        before = []
        for reference in references:
            path = sweep.PROJECT_ROOT / reference["relative_path"]
            before.append((path, hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_ino))
        with tempfile.TemporaryDirectory() as directory:
            sweep.run_fixture_transaction(sweep.SweepPaths.fixture(Path(directory)), rows())
        for path, digest, inode in before:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            self.assertEqual(path.stat().st_ino, inode)

    def test_v2_production_paths_are_fixed_and_disjoint_from_v1(self) -> None:
        paths = sweep.SweepPaths.production()
        self.assertEqual(
            paths.candidate.relative_to(paths.root).as_posix(),
            sweep.CANDIDATE_RELATIVE_PATH,
        )
        self.assertEqual(
            paths.final.relative_to(paths.root).as_posix(),
            sweep.FINAL_RELATIVE_PATH,
        )
        self.assertEqual(
            paths.tracked_result.relative_to(paths.root).as_posix(),
            sweep.TRACKED_RESULT_RELATIVE_PATH,
        )
        self.assertNotIn("sweep_v1", paths.candidate.as_posix())


if __name__ == "__main__":
    unittest.main()
