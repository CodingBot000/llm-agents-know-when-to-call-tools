from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

from agent_tool_reliability.evaluation import multistep_probe_features as feature
from agent_tool_reliability.evaluation import multistep_probe_transfer as transfer
from agent_tool_reliability.evaluation import multistep_probe_transfer_contract as contract


class MultiStepProbeTransferRunnerTests(unittest.TestCase):
    def _feature_result(self, count: int = 27):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is required for feature artifact tests")
        hidden = torch.arange(count * 29 * 2048, dtype=torch.float32).reshape(
            count, 29, 2048
        )
        task_ids = torch.tensor(
            [100 + index // 3 for index in range(count)], dtype=torch.int64
        )
        steps = torch.tensor(
            [1 + index % 3 for index in range(count)], dtype=torch.int64
        )
        environments = contract.ENVIRONMENT_ORDER
        difficulties = contract.DIFFICULTY_ORDER
        records = []
        for index in range(count):
            row = hidden[index].contiguous().numpy().tobytes(order="C")
            task_offset = index // 3
            environment = environments[task_offset // 3]
            difficulty = difficulties[task_offset % 3]
            records.append(
                {
                    "all_finite": True,
                    "any_nonzero": True,
                    "difficulty": difficulty,
                    "environment": environment,
                    "feature_values_sha256": hashlib.sha256(row).hexdigest(),
                    "forward_seconds": float(0.01 + index / 10_000),
                    "input_ids_sha256": hashlib.sha256(f"i{index}".encode()).hexdigest(),
                    "input_token_count": 100 + index,
                    "last_token_id": 1,
                    "last_token_index": 99 + index,
                    "source_semantic_sha256": hashlib.sha256(f"s{task_offset}".encode()).hexdigest(),
                    "state_semantic_sha256": hashlib.sha256(f"x{index}".encode()).hexdigest(),
                    "step_index": 1 + index % 3,
                    "task_id": 100 + task_offset,
                    "user_content_sha256": hashlib.sha256(f"u{index}".encode()).hexdigest(),
                }
            )
        return feature.FeatureOperationResult(
            hidden_states=hidden,
            task_ids=task_ids,
            step_indices=steps,
            input_token_counts=torch.tensor(
                [100 + index for index in range(count)], dtype=torch.int64
            ),
            layer_indices=torch.arange(29, dtype=torch.int64),
            forward_seconds=torch.tensor(
                [0.01 + index / 10_000 for index in range(count)],
                dtype=torch.float64,
            ),
            records=tuple(records),
            batch_runtime=({"batch_index": 1, "model": {}, "state_count": count},),
        )

    def _prepare_preflight(self, root: Path):
        paths = feature.FeaturePaths.synthetic(root)
        result = self._feature_result()
        marker_seen = []

        def operation(_states):
            marker_seen.append((paths.preflight_candidate / feature.ATTEMPT_NAME).is_file())
            return result

        summary = feature.run_feature_transaction(
            paths=paths,
            stage="preflight",
            execution={"synthetic": True},
            states=tuple(range(27)),
            operation=operation,
            production=False,
        )
        self.assertEqual(marker_seen, [True])
        self.assertEqual(summary.action, "prepared")
        return paths

    def test_prompt_state_contains_only_completed_prior_results(self):
        class Task:
            instruction = "Do three things"
            steps = ("first", "second", "third")

        self.assertEqual(feature.build_state_user_content(Task(), 1), "Do three things")
        second = feature.build_state_user_content(Task(), 2)
        self.assertIn('"result":"first"', second)
        self.assertNotIn("second", second)
        third = feature.build_state_user_content(Task(), 3)
        self.assertIn('"result":"first"', third)
        self.assertIn('"result":"second"', third)
        self.assertNotIn("third", third)

    def test_preflight_marker_precedes_feature_and_score_and_publishes_raw_free(self):
        import numpy as np

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            feature_paths = self._prepare_preflight(root)
            paths = transfer.EvaluationPaths(
                root,
                feature_paths,
                root / "local/.evaluation.candidate",
                root / "local/evaluation",
                root / "tracked/evaluation.json",
            )
            score_marker_seen = []

            def score_factory(_path):
                score_marker_seen.append(
                    (feature_paths.preflight_candidate / feature.SCORE_ATTEMPT_NAME).is_file()
                )
                logits = np.linspace(-1.0, 1.0, 27, dtype=np.float64)
                probabilities = 1.0 / (1.0 + np.exp(-logits))
                predictions = (probabilities >= 0.5).astype(np.int64)
                return transfer.ScoreOutput(logits, probabilities, predictions, 0.1)

            summary = transfer.complete_preflight_transaction(
                paths=paths,
                execution={"synthetic": True},
                runtime={"numpy": "synthetic"},
                score_factory=score_factory,
                production=False,
            )
            self.assertEqual(score_marker_seen, [True])
            self.assertEqual(summary.action, "run")
            self.assertFalse(feature_paths.preflight_candidate.exists())
            payload = transfer.verify_completed_preflight(paths)
            self.assertEqual(payload["score_report"]["status"], "passed")
            evidence_text = feature_paths.preflight_evidence.read_text()
            for forbidden in ("predictions", "probabilities", "task_ids", "records"):
                self.assertNotIn(f'"{forbidden}"', evidence_text)

    def test_feature_warning_preserves_candidate_and_blocks_retry(self):
        with TemporaryDirectory() as directory:
            paths = feature.FeaturePaths.synthetic(Path(directory))

            def warning_operation(_states):
                warnings.warn("synthetic", RuntimeWarning)
                return self._feature_result()

            with self.assertRaises(feature.MultiStepFeatureError):
                feature.run_feature_transaction(
                    paths=paths,
                    stage="preflight",
                    execution={"synthetic": True},
                    states=tuple(range(27)),
                    operation=warning_operation,
                    production=False,
                )
            self.assertTrue((paths.preflight_candidate / feature.ATTEMPT_NAME).is_file())
            calls = []
            with self.assertRaises(feature.MultiStepFeatureError):
                feature.run_feature_transaction(
                    paths=paths,
                    stage="preflight",
                    execution={"synthetic": True},
                    states=tuple(range(27)),
                    operation=lambda values: calls.append(values),
                    production=False,
                )
            self.assertEqual(calls, [])

    def test_score_nan_is_rejected_after_durable_marker(self):
        import numpy as np

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            feature_paths = self._prepare_preflight(root)
            paths = transfer.EvaluationPaths.synthetic(root)
            paths = transfer.EvaluationPaths(
                root,
                feature_paths,
                paths.candidate,
                paths.final,
                paths.evidence,
            )
            logits = np.zeros(27, dtype=np.float64)
            probabilities = np.zeros(27, dtype=np.float64)
            probabilities[0] = np.nan
            with self.assertRaises(transfer.MultiStepTransferError):
                transfer.complete_preflight_transaction(
                    paths=paths,
                    execution={"synthetic": True},
                    runtime={},
                    score_factory=lambda _path: transfer.ScoreOutput(
                        logits, probabilities, np.zeros(27, dtype=np.int64), 0.1
                    ),
                    production=False,
                )
            self.assertTrue(
                (feature_paths.preflight_candidate / feature.SCORE_ATTEMPT_NAME).is_file()
            )

    def _metric_rows(self):
        rows = []
        for task in range(450):
            environment = contract.ENVIRONMENT_ORDER[task // 150]
            difficulty = contract.DIFFICULTY_ORDER[(task // 50) % 3]
            for step in contract.STEP_ORDER:
                prediction = 0 if task % 10 == 0 and step == 2 else 1
                rows.append(
                    {
                        "difficulty": difficulty,
                        "environment": environment,
                        "forward_seconds": float(0.1 * step),
                        "input_token_count": 100,
                        "logit": 1.0 if prediction else -1.0,
                        "prediction": prediction,
                        "probability": 0.75 if prediction else 0.25,
                        "source_semantic_sha256": "a" * 64,
                        "state_semantic_sha256": "b" * 64,
                        "step_index": step,
                        "task_id": 10_000 + task,
                    }
                )
        return rows

    def test_metric_chain_accumulation_and_failure_review_are_fixed(self):
        rows = self._metric_rows()
        metrics = transfer.compute_transfer_metrics(rows)
        self.assertEqual(metrics["overall"]["false_negative_count"], 45)
        self.assertEqual(metrics["chain"]["chain_success"]["count"], 405)
        self.assertEqual(metrics["chain"]["first_false_negative_counts"]["step_2"], 45)
        self.assertEqual(metrics["chain"]["survival"]["after_step_1"]["count"], 450)
        self.assertEqual(metrics["chain"]["survival"]["after_step_2"]["count"], 405)
        review = transfer._failure_review(rows)
        self.assertEqual(len(review), 10)
        self.assertEqual(len({item["task_id"] for item in review}), 10)

    def test_result_schema_rejects_raw_row_extension(self):
        import numpy as np

        rows = self._metric_rows()
        feature_report = {
            "records": [
                {
                    "difficulty": item["difficulty"],
                    "environment": item["environment"],
                    "forward_seconds": item["forward_seconds"],
                    "input_token_count": item["input_token_count"],
                    "source_semantic_sha256": item["source_semantic_sha256"],
                    "state_semantic_sha256": item["state_semantic_sha256"],
                    "step_index": item["step_index"],
                    "task_id": item["task_id"],
                }
                for item in rows
            ]
        }
        score = transfer.ScoreOutput(
            np.asarray([item["logit"] for item in rows], dtype=np.float64),
            np.asarray([item["probability"] for item in rows], dtype=np.float64),
            np.asarray([item["prediction"] for item in rows], dtype=np.int64),
            0.1,
        )
        result = transfer._build_result(
            feature_report=feature_report,
            score=score,
            execution={"synthetic": True},
            prediction_reference={"file_sha256": "c" * 64},
            runtime={"numpy": "synthetic"},
        )
        transfer._validate_result_envelope(result)
        result["records"][0]["instruction"] = "RAW SECRET"
        result["semantic_sha256"] = transfer._semantic(result)
        with self.assertRaises(transfer.MultiStepTransferError):
            transfer._validate_result_envelope(result)

    def test_preflight_boundary_bool_alias_is_rejected(self):
        import numpy as np

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report_path = root / "feature.json"
            tensor_path = root / "feature.safetensors"
            report_path.write_bytes(b"{}")
            tensor_path.write_bytes(b"tensor")
            score = transfer.ScoreOutput(
                np.zeros(27, dtype=np.float64),
                np.full(27, 0.5, dtype=np.float64),
                np.ones(27, dtype=np.int64),
                0.1,
            )
            value = transfer._preflight_score_report(
                execution={"synthetic": True},
                runtime={},
                feature_report_path=report_path,
                feature_tensor_path=tensor_path,
                score=score,
                reference_root=root,
                published_directory=root,
            )
            value["checks"]["warning_count_is_zero"] = 1
            value["semantic_sha256"] = transfer._semantic(value)
            with self.assertRaises(transfer.MultiStepTransferError):
                transfer.verify_preflight_score_report(
                    value,
                    feature_report_path=report_path,
                    feature_tensor_path=tensor_path,
                    reference_root=root,
                    published_directory=root,
                )

    def test_q12_is_half_even_and_probability_half_routes_tool(self):
        self.assertEqual(transfer._q12(0.1234567890125), "0.123456789012")
        import numpy as np

        score = transfer.ScoreOutput(
            np.asarray([0.0], dtype=np.float64),
            np.asarray([0.5], dtype=np.float64),
            np.asarray([1], dtype=np.int64),
            0.0,
        )
        transfer._validate_score_output(score, state_count=1)

    def test_synthetic_root_cannot_overlap_repository(self):
        with self.assertRaises(feature.MultiStepFeatureError):
            feature._assert_paths(
                feature.FeaturePaths.synthetic(feature.PROJECT_ROOT), production=False
            )


if __name__ == "__main__":
    unittest.main()
