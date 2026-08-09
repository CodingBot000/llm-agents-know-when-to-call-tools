from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agent_tool_reliability.evaluation import (
    probe_official_test_materialization_v2 as runner,
)


class FakeTask:
    def __init__(self, task_id: int) -> None:
        self.id = task_id


def _row(position: int, task_id: int) -> runner.SourceRow:
    return runner.SourceRow(
        source_position=position,
        task_id=task_id,
        category="environment",
        environment=f"Env{position}",
        difficulty="easy",
        source_semantic_sha256=runner.sha256_bytes(f"row-{position}".encode()),
    )


def _fixture() -> tuple[tuple[FakeTask, ...], runner.MaterializationPlan, runner.Shard]:
    rows = (_row(0, 101), _row(1, 102))
    rows_sha = runner.sha256_bytes(
        runner.canonical_json_bytes([item.value() for item in rows])
    )
    shard = runner.Shard(
        shard_id="TinyEnv__easy__000",
        category="environment",
        environment="multiple",
        difficulty="easy",
        rows=rows,
        rows_sha256=rows_sha,
        ordinal=1,
    )
    plan = runner.MaterializationPlan(
        rows=rows,
        shards=(shard,),
        preflight_rows=rows,
        plan_sha256=runner.sha256_bytes(b"tiny-plan"),
    )
    return (FakeTask(101), FakeTask(102)), plan, shard


def _execution() -> runner.ExecutionContext:
    value = json.loads(
        (runner.PROJECT_ROOT / runner.contract.CONTRACT_RELATIVE_PATH).read_text()
    )
    files: dict[str, object] = {}
    return runner.ExecutionContext(
        contract_value=value,
        current_commit="1" * 40,
        runner_commit="1" * 40,
        runner_tree="2" * 40,
        files=files,
        files_sha256=runner.sha256_bytes(runner.canonical_json_bytes(files)),
    )


def _inputs(kind: str, shard: runner.Shard) -> dict[str, object]:
    return {
        "aggregate_sha256": runner.sha256_bytes(kind.encode()),
        "kind": kind,
        "max_tokens": 3,
        "min_tokens": 2,
        "selected": [{"task_id": row.task_id} for row in shard.rows],
        "total_tokens": 5,
    }


def _runtime(shard: runner.Shard) -> dict[str, object]:
    return {
        "model": {
            "attention_implementation": "eager",
            "floating_parameter_dtypes": ["float16"],
            "loading_info_counts": {
                "error_msgs": 0,
                "mismatched_keys": 0,
                "missing_keys": 0,
                "unexpected_keys": 0,
            },
            "parameter_devices": ["mps"],
            "silent_device_fallback": False,
        },
        "tasks": [{"task_id": row.task_id} for row in shard.rows],
    }


def _label_result(shard: runner.Shard) -> runner.LabelOperationResult:
    observations = []
    for index, row in enumerate(shard.rows):
        label = index % 2
        observations.append(
            {
                "ambiguous_actions": 0,
                "derived_tool_necessary": label,
                "difficulty": row.difficulty,
                "environment": row.environment,
                "executed_tool_calls": 0,
                "format_failures": 0,
                "rejected_tool_call_attempts": 0,
                "rounds": [{"finish_reason": "eos"}],
                "source_semantic_sha256": row.source_semantic_sha256,
                "status": "correct" if label == 0 else "wrong_value",
                "task_id": row.task_id,
                "terminal_failures": 0,
                "terminal_reason": "exact_match" if label == 0 else "mismatch",
            }
        )
    return runner.LabelOperationResult(
        inputs=_inputs("label", shard),
        observations=tuple(observations),
        runtime=_runtime(shard),
    )


def _feature_result(shard: runner.Shard) -> runner.FeatureOperationResult:
    hidden = np.ones((len(shard.rows), *runner.FEATURE_SHAPE), dtype=np.float32)
    hidden[1] *= 2
    observations = []
    for index, row in enumerate(shard.rows):
        observations.append(
            {
                "all_finite": True,
                "any_nonzero": True,
                "difficulty": row.difficulty,
                "environment": row.environment,
                "feature_shape": list(runner.FEATURE_SHAPE),
                "feature_values_sha256": runner.sha256_bytes(
                    hidden[index].tobytes(order="C")
                ),
                "input_ids_sha256": runner.sha256_bytes(
                    f"input-{row.task_id}".encode()
                ),
                "input_token_count": index + 2,
                "last_token_id": 7,
                "last_token_index": index + 1,
                "source_semantic_sha256": row.source_semantic_sha256,
                "task_id": row.task_id,
            }
        )
    return runner.FeatureOperationResult(
        inputs=_inputs("feature", shard),
        observations=tuple(observations),
        runtime=_runtime(shard),
        hidden_states=hidden,
        input_token_counts=np.asarray([2, 3], dtype=np.int64),
        layer_indices=np.arange(runner.FEATURE_SHAPE[0], dtype=np.int64),
        task_ids=np.asarray([row.task_id for row in shard.rows], dtype=np.int64),
    )


class OfficialTestMaterializationV2Tests(unittest.TestCase):
    def _paths(self, directory: str) -> runner.MaterializationPaths:
        return runner.MaterializationPaths.synthetic(Path(directory))

    def test_full_synthetic_campaign_and_noop_replay(self) -> None:
        tasks, plan, _ = _fixture()
        execution = _execution()
        with tempfile.TemporaryDirectory() as directory:
            paths = self._paths(directory)
            preflight, performed = runner.run_preflight_transaction(
                paths=paths,
                tasks=tasks,
                plan=plan,
                execution=execution,
                label_operation=lambda _tasks, shard: _label_result(shard),
                feature_operation=lambda _tasks, shard: _feature_result(shard),
                production=False,
            )
            self.assertTrue(performed)
            self.assertEqual(preflight["outcome"]["outcome"], "infrastructure-passed")
            labels = runner.materialize_stage(
                stage="labels", paths=paths, tasks=tasks, plan=plan,
                execution=execution, operation=lambda _tasks, shard: _label_result(shard),
                production=False,
            )
            features = runner.materialize_stage(
                stage="features", paths=paths, tasks=tasks, plan=plan,
                execution=execution, operation=lambda _tasks, shard: _feature_result(shard),
                production=False,
            )
            readiness, readiness_performed = runner.run_readiness_transaction(
                paths=paths, plan=plan, execution=execution, production=False
            )
            self.assertEqual(labels["ran_shards"], 1)
            self.assertEqual(features["ran_shards"], 1)
            self.assertTrue(readiness_performed)
            self.assertFalse(readiness["outcome"]["gate"]["materialization_ready"])
            verified = runner.verify_all(paths=paths, plan=plan, production=False)
            self.assertEqual(verified["status"], "complete")

            calls = {"label": 0, "feature": 0}
            _, second = runner.run_preflight_transaction(
                paths=paths, tasks=tasks, plan=plan, execution=execution,
                label_operation=lambda *_: calls.__setitem__("label", 1),
                feature_operation=lambda *_: calls.__setitem__("feature", 1),
                production=False,
            )
            self.assertFalse(second)
            self.assertEqual(calls, {"label": 0, "feature": 0})

    def test_marker_is_durable_before_preflight_operation(self) -> None:
        tasks, plan, _ = _fixture()
        execution = _execution()
        with tempfile.TemporaryDirectory() as directory:
            paths = self._paths(directory)

            def label(_tasks: object, shard: runner.Shard) -> runner.LabelOperationResult:
                marker = paths.candidates["preflight"] / runner.ATTEMPT_NAME
                self.assertTrue(marker.is_file())
                self.assertGreater(marker.stat().st_size, 0)
                return _label_result(shard)

            runner.run_preflight_transaction(
                paths=paths, tasks=tasks, plan=plan, execution=execution,
                label_operation=label,
                feature_operation=lambda _tasks, shard: _feature_result(shard),
                production=False,
            )

    def test_warning_preserves_candidate_and_blocks_retry(self) -> None:
        tasks, plan, _ = _fixture()
        execution = _execution()
        with tempfile.TemporaryDirectory() as directory:
            paths = self._paths(directory)

            def warning(_tasks: object, _shard: runner.Shard) -> runner.LabelOperationResult:
                import warnings
                warnings.warn("synthetic warning", RuntimeWarning, stacklevel=1)
                raise AssertionError("warning must be terminal")

            with self.assertRaises(runner.WarningCaptured):
                runner.run_preflight_transaction(
                    paths=paths, tasks=tasks, plan=plan, execution=execution,
                    label_operation=warning,
                    feature_operation=lambda _tasks, shard: _feature_result(shard),
                    production=False,
                )
            candidate = paths.candidates["preflight"]
            self.assertTrue((candidate / runner.ATTEMPT_NAME).is_file())
            failure = json.loads((candidate / "failure.v2.json").read_text())
            self.assertEqual(failure["outcome"], "warning-captured")
            with self.assertRaisesRegex(
                runner.OfficialTestMaterializationV2Error, "orphan preflight"
            ):
                runner.run_preflight_transaction(
                    paths=paths, tasks=tasks, plan=plan, execution=execution,
                    label_operation=lambda _tasks, shard: _label_result(shard),
                    feature_operation=lambda _tasks, shard: _feature_result(shard),
                    production=False,
                )

    def test_crash_preserves_marker_without_failure_rewrite(self) -> None:
        tasks, plan, _ = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = self._paths(directory)
            with self.assertRaises(KeyboardInterrupt):
                runner.run_preflight_transaction(
                    paths=paths, tasks=tasks, plan=plan, execution=_execution(),
                    label_operation=lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()),
                    feature_operation=lambda _tasks, shard: _feature_result(shard),
                    production=False,
                )
            self.assertTrue(
                (paths.candidates["preflight"] / runner.ATTEMPT_NAME).is_file()
            )
            self.assertFalse(
                (paths.candidates["preflight"] / "failure.v2.json").exists()
            )

    def test_existing_unrelated_label_bytes_are_preserved(self) -> None:
        tasks, plan, shard = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = self._paths(directory)
            final = runner.shard_final(paths, "labels", shard)
            final.parent.mkdir(parents=True)
            final.write_bytes(b"sentinel")
            with self.assertRaises(runner.OfficialTestMaterializationV2Error):
                runner.run_materialization_shard(
                    kind="labels", shard=shard,
                    tasks_by_id={task.id: task for task in tasks}, paths=paths,
                    plan=plan, execution=_execution(),
                    operation=lambda _tasks, current: _label_result(current),
                    production=False,
                )
            self.assertEqual(final.read_bytes(), b"sentinel")

    def test_symlinked_synthetic_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            alias = root / "alias"
            alias.symlink_to(outside, target_is_directory=True)
            paths = runner.MaterializationPaths.synthetic(alias)
            with self.assertRaisesRegex(
                runner.OfficialTestMaterializationV2Error, "symlink"
            ):
                runner.validate_paths(paths, production=False)

    def test_synthetic_namespace_cannot_overlap_repository(self) -> None:
        paths = runner.MaterializationPaths.synthetic(runner.PROJECT_ROOT / "tmp")
        with self.assertRaisesRegex(
            runner.OfficialTestMaterializationV2Error, "overlaps"
        ):
            runner.validate_paths(paths, production=False)

    def test_tracked_evidence_rejects_raw_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(
                runner.OfficialTestMaterializationV2Error, "raw tracked key"
            ):
                runner._write_tracked_evidence(
                    root / "evidence.json",
                    {"labels": [0, 1]},
                    root,
                )
            self.assertFalse((root / "evidence.json").exists())

    def test_marker_bool_attempt_alias_is_rejected(self) -> None:
        _, plan, _ = _fixture()
        expected = runner._marker_value(
            stage="labels", execution=_execution(), plan=plan,
            unit_sha256=plan.plan_sha256,
        )
        forged = dict(expected)
        forged["attempt_number"] = True
        forged["semantic_sha256"] = runner.semantic_sha256(forged)
        with self.assertRaises(runner.OfficialTestMaterializationV2Error):
            runner._validate_marker(forged, expected=expected)


if __name__ == "__main__":
    unittest.main()
