from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import probe_official_test_v2 as evaluation


class OfficialTestEvaluationV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.row_count = 8
        self.feature_shape = (2, 3)
        self.records = [
            {
                "category": "category-a",
                "derived_tool_necessary": index % 2,
                "difficulty": "easy",
                "environment": "EnvA",
                "source_semantic_sha256": f"{index + 1:064x}",
                "status": "correct" if index % 2 == 0 else "wrong_value",
                "task_id": 1000 + index,
            }
            for index in range(self.row_count)
        ]
        rng = np.random.default_rng(17)
        self.hidden = rng.normal(size=(self.row_count, *self.feature_shape)).astype(np.float32)
        self.task_ids = np.asarray([item["task_id"] for item in self.records], dtype=np.int64)
        feature_count = int(np.prod(self.feature_shape))
        coefficients = np.zeros((6, feature_count), dtype=np.float64)
        coefficients[4, 0] = 0.75
        self.checkpoint = {
            "candidate_coefficients": coefficients,
            "candidate_intercepts": np.zeros(6, dtype=np.float64),
            "candidate_n_iter": np.ones(6, dtype=np.int64),
            "classes": np.asarray([0, 1], dtype=np.int64),
            "scaler_mean": np.zeros(feature_count, dtype=np.float64),
            "scaler_n_samples_seen": np.asarray(602, dtype=np.int64),
            "scaler_scale": np.ones(feature_count, dtype=np.float64),
            "scaler_var": np.ones(feature_count, dtype=np.float64),
        }
        self.execution = evaluation.ExecutionContext(
            commit="1" * 40,
            tree="2" * 40,
            runner_files={},
            runner_files_sha256="3" * 64,
        )
        self.runtime = {"fixture": "probe-v2"}

    def patches(self):
        return mock.patch.multiple(
            evaluation,
            EXPECTED_ROW_COUNT=self.row_count,
            FEATURE_SHAPE=self.feature_shape,
            _load_evaluation_inputs=mock.DEFAULT,
            _load_checkpoint=mock.DEFAULT,
            _load_label_records_for_validation=mock.DEFAULT,
            _input_references=mock.DEFAULT,
            _validate_execution_value=mock.DEFAULT,
            verify_runtime_identity=mock.DEFAULT,
        )

    def configured_patches(self):
        manager = self.patches()
        mocks = manager.start()
        self.addCleanup(manager.stop)
        mocks["_load_evaluation_inputs"].return_value = (self.hidden, self.task_ids, self.records)
        mocks["_load_checkpoint"].return_value = self.checkpoint
        mocks["_load_label_records_for_validation"].return_value = self.records
        mocks["_input_references"].return_value = {"fixture": {"file_sha256": "4" * 64}}
        mocks["verify_runtime_identity"].return_value = self.runtime
        return mocks

    def run_once(self, root: Path, callback=None):
        paths = evaluation.EvaluationPaths.synthetic(root)
        summary = evaluation._run_evaluation_transaction(
            paths=paths,
            execution=self.execution,
            runtime_identity=self.runtime,
            production=False,
            before_prediction=callback,
        )
        return paths, summary

    def test_marker_is_durable_before_prediction_and_success_is_one_shot(self) -> None:
        self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observed = []

            def boundary() -> None:
                marker = root / "local/.evaluation-v2.candidate/attempt.v2.json"
                observed.append(marker.is_file())

            paths, summary = self.run_once(root, boundary)
            self.assertEqual(observed, [True])
            self.assertEqual(summary.action, "run")
            self.assertTrue(summary.metric_evaluation_performed)
            self.assertFalse(paths.candidate.exists())
            self.assertEqual({item.name for item in paths.final.iterdir()}, {evaluation.REPORT_NAME, evaluation.PREDICTIONS_NAME})
            skipped = evaluation._run_evaluation_transaction(
                paths=paths,
                execution=self.execution,
                runtime_identity=self.runtime,
                production=False,
            )
            self.assertEqual(skipped.action, "skip")
            self.assertFalse(skipped.metric_evaluation_performed)

    def test_first_warning_is_terminal_and_retry_is_blocked(self) -> None:
        self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(RuntimeWarning):
                self.run_once(root, lambda: warnings.warn("synthetic", RuntimeWarning))
            paths = evaluation.EvaluationPaths.synthetic(root)
            self.assertTrue((paths.candidate / evaluation.ATTEMPT_NAME).is_file())
            with self.assertRaises(evaluation.OfficialTestEvaluationV2Error):
                evaluation._run_evaluation_transaction(
                    paths=paths,
                    execution=self.execution,
                    runtime_identity=self.runtime,
                    production=False,
                )

    def test_crash_after_marker_is_preserved(self) -> None:
        self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "crash"):
                self.run_once(root, lambda: (_ for _ in ()).throw(RuntimeError("crash")))
            paths = evaluation.EvaluationPaths.synthetic(root)
            self.assertTrue(paths.candidate.is_dir())
            self.assertFalse(paths.final.exists())
            self.assertFalse(paths.evidence.exists())

    def test_final_without_evidence_is_nonnumeric_finalize(self) -> None:
        mocks = self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            paths, _ = self.run_once(Path(directory))
            paths.evidence.unlink()
            mocks["_load_evaluation_inputs"].side_effect = AssertionError("numeric input reload")
            summary = evaluation._run_evaluation_transaction(
                paths=paths,
                execution=self.execution,
                runtime_identity=self.runtime,
                production=False,
            )
            self.assertEqual(summary.action, "finalize-evidence")
            self.assertFalse(summary.metric_evaluation_performed)

    def test_rehashed_metric_count_and_raw_evidence_tamper_reject(self) -> None:
        self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            paths, _ = self.run_once(Path(directory))
            evidence = json.loads(paths.evidence.read_text())
            evidence["metrics"]["overall"]["assigned_count"] += 1
            evidence["semantic_sha256"] = evaluation.semantic_sha256(evidence)
            paths.evidence.write_bytes(evaluation.legacy.pretty_json_bytes(evidence))
            with self.assertRaises(evaluation.OfficialTestEvaluationV2Error):
                evaluation.verify_evidence(paths)
            evidence["metrics"]["overall"]["assigned_count"] -= 1
            evidence["labels"] = [0, 1]
            evidence["semantic_sha256"] = evaluation.semantic_sha256(evidence)
            paths.evidence.write_bytes(evaluation.legacy.pretty_json_bytes(evidence))
            with self.assertRaises(evaluation.OfficialTestEvaluationV2Error):
                evaluation.verify_evidence(paths)

    def test_strict_replay_uses_saved_parameters_without_fit(self) -> None:
        self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            paths, _ = self.run_once(Path(directory))
            with mock.patch("sklearn.linear_model.LogisticRegression.fit", side_effect=AssertionError("fit called")):
                report = evaluation.strict_replay(paths)
            self.assertEqual(report["model"]["candidate_index"], 4)

    def test_synthetic_namespace_cannot_overlap_repository(self) -> None:
        paths = evaluation.EvaluationPaths.synthetic(PROJECT_ROOT)
        with self.assertRaises(evaluation.OfficialTestEvaluationV2Error):
            evaluation.validate_paths(paths, production=False)

    def test_competing_final_and_evidence_are_preserved(self) -> None:
        self.configured_patches()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = evaluation.EvaluationPaths.synthetic(root)
            paths.final.parent.mkdir(parents=True)
            paths.final.write_text("unrelated")
            before = paths.final.read_bytes()
            with self.assertRaises(Exception):
                evaluation._run_evaluation_transaction(
                    paths=paths,
                    execution=self.execution,
                    runtime_identity=self.runtime,
                    production=False,
                )
            self.assertEqual(paths.final.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
