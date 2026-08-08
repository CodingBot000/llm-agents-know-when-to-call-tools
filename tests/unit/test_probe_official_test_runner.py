from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.evaluation import probe_official_test as runner


def _tasks() -> tuple[When2ToolTask, ...]:
    result = []
    for environment_index, environment in enumerate(runner.EXPECTED_ENVIRONMENTS):
        for difficulty_index, difficulty in enumerate(runner.DIFFICULTIES):
            for row_index in range(50):
                task_id = 1_000_000 + environment_index * 10_000 + difficulty_index * 100 + row_index
                result.append(
                    When2ToolTask(
                        id=task_id,
                        difficulty=difficulty,
                        multi_step=False,
                        instruction=f"synthetic secret instruction {task_id}",
                        env_name=environment,
                        tools=("synthetic_tool",),
                        parameters={"value": row_index},
                        answer=f"answer {task_id}",
                        steps=(),
                        tags=("synthetic",),
                    )
                )
    return tuple(result)


def _execution() -> runner.ExecutionContext:
    return runner.ExecutionContext(
        contract={},
        git={
            "execution_commit": "1" * 40,
            "execution_tree": "2" * 40,
            "preregistration_commit": runner.PREREGISTRATION_COMMIT,
            "preregistration_tree": runner.PREREGISTRATION_TREE,
            "runner_files": {},
            "runner_files_sha256": "a" * 64,
            "tracked_worktree_clean_before_attempt": True,
        },
        files_sha256="a" * 64,
    )


def _source_reference() -> dict[str, object]:
    return {
        "git_blob_sha1": "1" * 40,
        "lfs_sha256": "2" * 64,
        "local_file_sha256": "2" * 64,
        "metadata_verified_online": True,
        "path": runner.SOURCE_FILE,
        "repo_id": runner.SOURCE_REPO_ID,
        "repo_type": "dataset",
        "repository_tree_file_count": 6,
        "revision": runner.SOURCE_REVISION,
        "size_bytes": 123,
    }


def _fake_preflight_operation(
    tasks: list[When2ToolTask] | tuple[When2ToolTask, ...],
    shard: runner.OfficialShard,
    directory: Path,
) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    assert (directory / "attempt.v1.json").is_file()
    observations = [
        {
            "ambiguous_actions": 0,
            "category": row.category,
            "derived_tool_necessary": index % 2,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "executed_tool_calls": 0,
            "format_failures": 0,
            "rejected_tool_call_attempts": 0,
            "rounds": [{}],
            "source_semantic_sha256": row.source_semantic_sha256,
            "status": "correct" if index % 2 == 0 else "wrong_value",
            "task_id": row.task_id,
            "terminal_failures": 0,
            "terminal_reason": "synthetic",
        }
        for index, row in enumerate(shard.rows)
    ]
    label = runner.with_semantic(
        {
            "inputs": {
                "kind": "label",
                "selected": [{"task_id": row.task_id} for row in shard.rows],
            },
            "observations": observations,
            "runtime": {
                "model": {},
                "tasks": [{"task_id": row.task_id} for row in shard.rows],
            },
            "scope": "phase1h-official-test-label-shard-v1",
            "shard": shard.to_json_value(include_ids=True),
            "status": "complete",
            "summary": runner._summary_counts(observations),
        }
    )
    hidden = np.ones((len(shard.rows), *runner.FEATURE_SHAPE), dtype=np.float32)
    input_counts = np.ones(len(shard.rows), dtype=np.int64)
    layer_indices = np.arange(runner.FEATURE_SHAPE[0], dtype=np.int64)
    task_ids = np.asarray([row.task_id for row in shard.rows], dtype=np.int64)
    arrays = {
        "hidden_states": hidden,
        "input_token_counts": input_counts,
        "layer_indices": layer_indices,
        "task_ids": task_ids,
    }
    tensor = directory / "features.v1.safetensors"
    save_file(arrays, str(tensor), metadata=None)
    inventory = {
        name: {
            "dtype": str(value.dtype),
            "payload_sha256": runner.sha256_bytes(value.tobytes(order="C")),
            "shape": list(value.shape),
        }
        for name, value in sorted(arrays.items())
    }
    feature_observations = [
        {
            "all_finite": True,
            "any_nonzero": True,
            "category": row.category,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "feature_shape": list(runner.FEATURE_SHAPE),
            "feature_values_sha256": runner.sha256_bytes(hidden[index].tobytes(order="C")),
            "input_ids_sha256": "a" * 64,
            "input_token_count": 1,
            "last_token_id": 1,
            "last_token_index": 0,
            "source_semantic_sha256": row.source_semantic_sha256,
            "task_id": row.task_id,
        }
        for index, row in enumerate(shard.rows)
    ]
    feature = runner.with_semantic(
        {
            "artifact": {
                "file_sha256": runner.sha256_file(tensor),
                "inventory": inventory,
                "relative_path": "local/preflight/features.v1.safetensors",
                "semantic_sha256": runner.sha256_bytes(runner.canonical_json_bytes(inventory)),
                "size_bytes": tensor.stat().st_size,
            },
            "inputs": {
                "kind": "feature",
                "selected": [{"task_id": row.task_id} for row in shard.rows],
            },
            "observations": feature_observations,
            "runtime": {
                "model": {},
                "tasks": [{"task_id": row.task_id} for row in shard.rows],
            },
            "scope": "phase1h-official-test-feature-shard-v1",
            "shard": shard.to_json_value(include_ids=True),
            "status": "complete",
            "summary": {
                "all_finite": True,
                "all_rows_nonzero": True,
                "row_count": len(shard.rows),
            },
        }
    )
    (directory / "labels.v1.json").write_bytes(runner.pretty_json_bytes(label))
    (directory / "features.v1.json").write_bytes(runner.pretty_json_bytes(feature))


def _fake_label_operation(tasks, current, candidate) -> None:
    observations = [
        {
            "ambiguous_actions": 0,
            "category": row.category,
            "derived_tool_necessary": 0,
            "difficulty": row.difficulty,
            "environment": row.environment,
            "executed_tool_calls": 0,
            "format_failures": 0,
            "rejected_tool_call_attempts": 0,
            "rounds": [{}],
            "source_semantic_sha256": row.source_semantic_sha256,
            "status": "correct",
            "task_id": row.task_id,
            "terminal_failures": 0,
            "terminal_reason": "synthetic",
        }
        for row in current.rows
    ]
    report = runner.with_semantic(
        {
            "inputs": {
                "kind": "label",
                "selected": [{"task_id": row.task_id} for row in current.rows],
            },
            "observations": observations,
            "runtime": {
                "model": {},
                "tasks": [{"task_id": row.task_id} for row in current.rows],
            },
            "scope": "phase1h-official-test-label-shard-v1",
            "shard": current.to_json_value(include_ids=True),
            "status": "complete",
            "summary": runner._summary_counts(observations),
        }
    )
    (candidate / "report.v1.json").write_bytes(runner.pretty_json_bytes(report))


class ProbeOfficialTestRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = _tasks()
        cls.plan = runner.build_plan(cls.tasks)

    def _indexed(self, root: Path) -> runner.OfficialTestPaths:
        paths = runner.OfficialTestPaths.synthetic(root)
        runner.run_source_index_transaction(
            acquire=lambda: (self.tasks, _source_reference()),
            paths=paths,
            execution=_execution(),
            production=False,
        )
        return paths

    def test_plan_is_exact_2250_and_partial_last_shards(self) -> None:
        self.assertEqual(len(self.plan.rows), 2_250)
        self.assertEqual(len(self.plan.shards), 135)
        self.assertEqual({len(item.rows) for item in self.plan.shards}, {10, 20})
        keys = [
            (item.category, item.environment, item.difficulty, item.shard_id)
            for item in self.plan.shards
        ]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(runner.select_preflight_rows(self.plan)), 15)

    def test_source_marker_precedes_access_and_tracked_evidence_is_raw_free(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = runner.OfficialTestPaths.synthetic(root)
            calls = 0

            def acquire():
                nonlocal calls
                calls += 1
                marker = paths.source_index.parent / ".when2tool_single_hop_official_test_source.v1.candidate/attempt.v1.json"
                self.assertTrue(marker.is_file())
                return self.tasks, _source_reference()

            result = runner.run_source_index_transaction(
                acquire=acquire,
                paths=paths,
                execution=_execution(),
                production=False,
            )
            self.assertEqual(calls, 1)
            self.assertEqual(result["summary"]["row_count"], 2_250)
            tracked = paths.source_manifest.read_text(encoding="utf-8")
            self.assertNotIn("synthetic secret", tracked)
            self.assertNotIn('"task_id"', tracked)
            runner.run_source_index_transaction(
                acquire=lambda: self.fail("verified source must not rerun"),
                paths=paths,
                execution=_execution(),
                production=False,
            )

    def test_source_crash_preserves_no_retry_marker(self) -> None:
        with TemporaryDirectory() as directory:
            paths = runner.OfficialTestPaths.synthetic(Path(directory))

            def fail():
                raise RuntimeError("synthetic crash")

            with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
                runner.run_source_index_transaction(
                    acquire=fail,
                    paths=paths,
                    execution=_execution(),
                    production=False,
                )
            with self.assertRaisesRegex(runner.ProbeOfficialTestError, "orphan marker"):
                runner.run_source_index_transaction(
                    acquire=lambda: (self.tasks, _source_reference()),
                    paths=paths,
                    execution=_execution(),
                    production=False,
                )

    def test_preflight_is_exact15_marker_first_and_one_shot(self) -> None:
        with TemporaryDirectory() as directory:
            paths = self._indexed(Path(directory))
            tasks_by_id = {task.id: task for task in self.tasks}
            result = runner.run_preflight_transaction(
                paths=paths,
                tasks_by_id=tasks_by_id,
                plan=self.plan,
                execution=_execution(),
                operation=_fake_preflight_operation,
                production=False,
            )
            self.assertTrue(result["infrastructure_pass"])
            self.assertEqual(result["summary"]["row_count"], 15)
            self.assertFalse(runner._stage_candidate(paths.preflight_final).exists())
            runner.run_preflight_transaction(
                paths=paths,
                tasks_by_id=tasks_by_id,
                plan=self.plan,
                execution=_execution(),
                operation=lambda *_: self.fail("final preflight must not rerun"),
                production=False,
            )

    def test_preflight_final_without_evidence_recovers_without_numeric_rerun(self) -> None:
        with TemporaryDirectory() as directory:
            paths = self._indexed(Path(directory))
            tasks_by_id = {task.id: task for task in self.tasks}
            runner.run_preflight_transaction(
                paths=paths,
                tasks_by_id=tasks_by_id,
                plan=self.plan,
                execution=_execution(),
                operation=_fake_preflight_operation,
                production=False,
            )
            paths.evidence["preflight"].unlink()
            result = runner.run_preflight_transaction(
                paths=paths,
                tasks_by_id=tasks_by_id,
                plan=self.plan,
                execution=_execution(),
                operation=lambda *_: self.fail("evidence recovery must not rerun"),
                production=False,
            )
            self.assertTrue(result["infrastructure_pass"])
            self.assertTrue(paths.evidence["preflight"].is_file())

    def test_warning_after_preflight_marker_is_terminal(self) -> None:
        with TemporaryDirectory() as directory:
            paths = self._indexed(Path(directory))

            def warn(*_):
                warnings.warn("synthetic warning", RuntimeWarning)

            with self.assertRaises(RuntimeWarning):
                runner.run_preflight_transaction(
                    paths=paths,
                    tasks_by_id={task.id: task for task in self.tasks},
                    plan=self.plan,
                    execution=_execution(),
                    operation=warn,
                    production=False,
                )
            self.assertTrue(runner._stage_candidate(paths.preflight_final).is_dir())
            self.assertFalse(paths.evidence["preflight"].exists())

    def test_complete_label_shard_skips_without_operation(self) -> None:
        with TemporaryDirectory() as directory:
            paths = runner.OfficialTestPaths.synthetic(Path(directory))
            shard = self.plan.shards[0]

            first = runner.run_materialization_shard(
                kind="labels",
                shard=shard,
                tasks_by_id={task.id: task for task in self.tasks},
                paths=paths,
                execution=_execution(),
                operation=_fake_label_operation,
                production=False,
            )
            second = runner.run_materialization_shard(
                kind="labels",
                shard=shard,
                tasks_by_id={task.id: task for task in self.tasks},
                paths=paths,
                execution=_execution(),
                operation=lambda *_: self.fail("complete shard must skip"),
                production=False,
            )
            self.assertEqual(first, second)

    def test_attempt_marker_tamper_is_rejected_and_preserved(self) -> None:
        with TemporaryDirectory() as directory:
            paths = runner.OfficialTestPaths.synthetic(Path(directory))
            shard = self.plan.shards[0]

            def tamper(tasks, current, candidate):
                _fake_label_operation(tasks, current, candidate)
                marker = json.loads((candidate / "attempt.v1.json").read_text())
                marker["status"] = "tampered"
                marker["semantic_sha256"] = runner.semantic_sha256(marker)
                (candidate / "attempt.v1.json").write_bytes(
                    runner.pretty_json_bytes(marker)
                )

            with self.assertRaisesRegex(
                runner.ProbeOfficialTestError, "marker changed"
            ):
                runner.run_materialization_shard(
                    kind="labels",
                    shard=shard,
                    tasks_by_id={task.id: task for task in self.tasks},
                    paths=paths,
                    execution=_execution(),
                    operation=tamper,
                    production=False,
                )
            self.assertTrue(
                runner._stage_candidate(
                    runner.shard_directory(paths.labels_root, shard)
                ).is_dir()
            )

    def test_competing_final_directory_is_not_replaced(self) -> None:
        with TemporaryDirectory() as directory:
            paths = runner.OfficialTestPaths.synthetic(Path(directory))
            shard = self.plan.shards[0]
            final = runner.shard_directory(paths.labels_root, shard)

            def race(tasks, current, candidate):
                _fake_label_operation(tasks, current, candidate)
                final.mkdir(parents=True)
                (final / "competitor").write_text("preserve", encoding="utf-8")

            with self.assertRaisesRegex(
                runner.ProbeOfficialTestError, "competing final"
            ):
                runner.run_materialization_shard(
                    kind="labels",
                    shard=shard,
                    tasks_by_id={task.id: task for task in self.tasks},
                    paths=paths,
                    execution=_execution(),
                    operation=race,
                    production=False,
                )
            self.assertEqual((final / "competitor").read_text(), "preserve")
            self.assertTrue(runner._stage_candidate(final).is_dir())

    def test_shard_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths = runner.OfficialTestPaths.synthetic(Path(directory))
            shard = self.plan.shards[0]
            with self.assertRaisesRegex(RuntimeError, "boom"):
                runner.run_materialization_shard(
                    kind="labels",
                    shard=shard,
                    tasks_by_id={task.id: task for task in self.tasks},
                    paths=paths,
                    execution=_execution(),
                    operation=lambda *_: (_ for _ in ()).throw(RuntimeError("boom")),
                    production=False,
                )
            with self.assertRaisesRegex(runner.ProbeOfficialTestError, "orphan"):
                runner.run_materialization_shard(
                    kind="labels",
                    shard=shard,
                    tasks_by_id={task.id: task for task in self.tasks},
                    paths=paths,
                    execution=_execution(),
                    operation=lambda *_: None,
                    production=False,
                )

    def test_tracked_raw_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(runner.ProbeOfficialTestError, "forbidden"):
            runner._walk_raw_free({"nested": {"labels": [0, 1]}})

    def test_synthetic_paths_cannot_overlap_repository(self) -> None:
        paths = runner.OfficialTestPaths.synthetic(runner.PROJECT_ROOT / "temp")
        with self.assertRaisesRegex(runner.ProbeOfficialTestError, "overlap"):
            runner.validate_paths(paths, production=False)

    def test_bool_and_nonfinite_json_are_rejected(self) -> None:
        with self.assertRaises(runner.ProbeOfficialTestError):
            runner.canonical_json_bytes({"value": float("nan")})
        # bool remains a distinct canonical JSON type, never silently int-cast.
        self.assertNotEqual(
            runner.canonical_json_bytes({"value": True}),
            runner.canonical_json_bytes({"value": 1}),
        )

    def test_metric_validator_rejects_type_aliases_and_extra_reasons(self) -> None:
        metric = {
            "accuracy": 1.0,
            "assigned_count": 1,
            "auroc": None,
            "balanced_accuracy": None,
            "binary_coverage": 1.0,
            "binary_valid_count": 1,
            "confusion_tn_fp_fn_tp": [1, 0, 0, 0],
            "f1": None,
            "log_loss": 0.1,
            "majority_class_accuracy_baseline": 1.0,
            "precision": None,
            "prevalence": 0.0,
            "q12": {"auroc": None, "log_loss": "0.100000000000"},
            "recall": None,
            "specificity": 1.0,
            "undefined_reasons": {
                "auroc": "undefined-one-class-subgroup",
                "balanced_accuracy": "undefined-zero-denominator",
                "f1": "undefined-zero-denominator",
                "precision": "undefined-zero-denominator",
                "recall": "undefined-zero-denominator",
            },
        }
        runner._validate_metric_value(
            metric, assigned_count=1, label_zero_count=1, label_one_count=0
        )

        assigned_bool = deepcopy(metric)
        assigned_bool["assigned_count"] = True
        with self.assertRaisesRegex(
            runner.ProbeOfficialTestError, "population counts"
        ):
            runner._validate_metric_value(
                assigned_bool,
                assigned_count=1,
                label_zero_count=1,
                label_one_count=0,
            )

        accuracy_bool = deepcopy(metric)
        accuracy_bool["accuracy"] = True
        with self.assertRaisesRegex(
            runner.ProbeOfficialTestError, "derived metric"
        ):
            runner._validate_metric_value(
                accuracy_bool,
                assigned_count=1,
                label_zero_count=1,
                label_one_count=0,
            )

        extra_reason = deepcopy(metric)
        extra_reason["undefined_reasons"]["raw_prompt"] = (
            "undefined-zero-denominator"
        )
        with self.assertRaisesRegex(
            runner.ProbeOfficialTestError, "undefined-reason mapping"
        ):
            runner._validate_metric_value(
                extra_reason,
                assigned_count=1,
                label_zero_count=1,
                label_one_count=0,
            )


if __name__ == "__main__":
    unittest.main()
