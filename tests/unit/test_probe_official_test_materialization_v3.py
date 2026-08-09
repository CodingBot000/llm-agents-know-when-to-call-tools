from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.evaluation import (
    probe_official_test_materialization_v3 as runner,
)
from agent_tool_reliability.evaluation.probe_materialization_protocol import (
    ENVIRONMENT_TAGS,
    ENVIRONMENT_TOOL_NAMES,
    build_feature_messages,
    build_label_messages,
    task_tool_schemas,
    validate_materialization_task,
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


def _official_task(task_id: int, environment: str) -> When2ToolTask:
    return When2ToolTask(
        id=task_id,
        difficulty="easy",
        multi_step=False,
        instruction="Return the fixture answer.",
        env_name=environment,
        tools=ENVIRONMENT_TOOL_NAMES[environment],
        parameters={},
        answer="42",
        steps=(),
        tags=ENVIRONMENT_TAGS[environment],
    )


def _official_preflight_fixture() -> tuple[
    tuple[When2ToolTask, ...], runner.Shard
]:
    tasks = (
        _official_task(11_501, "CalculatorEnv"),
        _official_task(21_501, "StatisticsEnv"),
    )
    rows = tuple(
        runner.SourceRow(
            source_position=index,
            task_id=task.id,
            category="environment",
            environment=task.env_name,
            difficulty=task.difficulty,
            source_semantic_sha256=task_sha256(task),
        )
        for index, task in enumerate(tasks)
    )
    return tasks, runner.Shard(
        shard_id="preflight-exact15",
        category="multiple",
        environment="multiple",
        difficulty="multiple",
        rows=rows,
        rows_sha256=runner.sha256_bytes(
            runner.canonical_json_bytes([row.value() for row in rows])
        ),
        ordinal=1,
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


class OfficialTestMaterializationV3Tests(unittest.TestCase):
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
            failure = json.loads((candidate / "failure.v3.json").read_text())
            self.assertEqual(failure["outcome"], "warning-captured")
            with self.assertRaisesRegex(
                runner.OfficialTestMaterializationV3Error, "orphan preflight"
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
                (paths.candidates["preflight"] / "failure.v3.json").exists()
            )

    def test_existing_unrelated_label_bytes_are_preserved(self) -> None:
        tasks, plan, shard = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = self._paths(directory)
            final = runner.shard_final(paths, "labels", shard)
            final.parent.mkdir(parents=True)
            final.write_bytes(b"sentinel")
            with self.assertRaises(runner.OfficialTestMaterializationV3Error):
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
                runner.OfficialTestMaterializationV3Error, "symlink"
            ):
                runner.validate_paths(paths, production=False)

    def test_synthetic_namespace_cannot_overlap_repository(self) -> None:
        paths = runner.MaterializationPaths.synthetic(runner.PROJECT_ROOT / "tmp")
        with self.assertRaisesRegex(
            runner.OfficialTestMaterializationV3Error, "overlaps"
        ):
            runner.validate_paths(paths, production=False)

    def test_tracked_evidence_rejects_raw_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(
                runner.OfficialTestMaterializationV3Error, "raw tracked key"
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
        with self.assertRaises(runner.OfficialTestMaterializationV3Error):
            runner._validate_marker(forged, expected=expected)

    def test_id_adapter_changes_only_id_and_produces_train_valid_tasks(self) -> None:
        tasks, shard = _official_preflight_fixture()
        adapted, mapping, pairs = runner._derive_transient_tasks(tasks, shard)
        self.assertEqual(pairs, [[11_501, 11_001], [21_501, 21_001]])
        self.assertEqual(mapping, {11_001: 11_501, 21_001: 21_501})
        for original, transient in zip(tasks, adapted, strict=True):
            validate_materialization_task(transient)
            original_value = original.to_json_value()
            transient_value = transient.to_json_value()
            self.assertNotEqual(original_value.pop("id"), transient_value.pop("id"))
            self.assertEqual(original_value, transient_value)
            label_content = build_label_messages(transient)[1]["content"]
            self.assertTrue(label_content.startswith(original.instruction + "\n\n"))
            self.assertNotIn(str(original.id), label_content)
            self.assertNotIn(str(transient.id), label_content)
            self.assertEqual(
                build_feature_messages(transient)[1]["content"],
                original.instruction,
            )
            self.assertEqual(
                [item["function"]["name"] for item in task_tool_schemas(transient)],
                sorted(original.tools),
            )

    def test_full_shard_mapping_restarts_at_one_for_each_shard(self) -> None:
        tasks = (
            _official_task(11_521, "CalculatorEnv"),
            _official_task(11_522, "CalculatorEnv"),
        )
        rows = tuple(
            runner.SourceRow(
                source_position=index,
                task_id=task.id,
                category="environment",
                environment=task.env_name,
                difficulty="easy",
                source_semantic_sha256=task_sha256(task),
            )
            for index, task in enumerate(tasks)
        )
        shard = runner.Shard(
            shard_id="CalculatorEnv__easy__002",
            category="environment",
            environment="CalculatorEnv",
            difficulty="easy",
            rows=rows,
            rows_sha256="1" * 64,
            ordinal=2,
        )
        adapted, _, pairs = runner._derive_transient_tasks(tasks, shard)
        self.assertEqual(pairs, [[11_521, 11_001], [11_522, 11_002]])
        for task in adapted:
            validate_materialization_task(task)

    def test_restoration_reorders_preflight_and_leaves_no_transient_id(self) -> None:
        tasks, shard = _official_preflight_fixture()
        adapted, transient_to_official, _ = runner._derive_transient_tasks(
            tasks, shard
        )
        adapter = runner.IdAdapterBatch(
            tasks=adapted,
            transient_to_official=transient_to_official,
            transient_source_hashes={task.id: task_sha256(task) for task in adapted},
            original_source_hashes={
                row.task_id: row.source_semantic_sha256 for row in shard.rows
            },
        )
        reverse = tuple(reversed(adapted))
        selected = [
            {
                "input_ids_sha256": runner.sha256_bytes(str(task.id).encode()),
                "last_token_id": 7,
                "last_token_index": 1,
                "source_semantic_sha256": task_sha256(task),
                "task_id": task.id,
                "token_count": 2,
            }
            for task in reverse
        ]
        inputs = {
            "aggregate_sha256": runner.sha256_bytes(
                runner.canonical_json_bytes(selected)
            ),
            "kind": "feature",
            "max_tokens": 2,
            "min_tokens": 2,
            "selected": selected,
            "total_tokens": 4,
        }
        observations = tuple(
            SimpleNamespace(
                to_dict=lambda task=task: {
                    "source_semantic_sha256": task_sha256(task),
                    "task_id": task.id,
                }
            )
            for task in reverse
        )
        task_runtime = tuple(
            SimpleNamespace(
                to_dict=lambda task=task: {"task_id": task.id}
            )
            for task in reverse
        )
        run = SimpleNamespace(
            hidden_states=np.asarray([[[2.0]], [[1.0]]], dtype=np.float32),
            input_token_counts=np.asarray([2, 1], dtype=np.int64),
            layer_indices=np.asarray([0], dtype=np.int64),
            model_runtime=SimpleNamespace(to_dict=lambda: {"model": "fixture"}),
            observations=observations,
            task_ids=np.asarray([task.id for task in reverse], dtype=np.int64),
            task_runtime=task_runtime,
        )
        restored = runner.restore_feature_result(
            run=run,
            inputs=inputs,
            adapter=adapter,
            shard=shard,
        )
        official_ids = [row.task_id for row in shard.rows]
        self.assertEqual(restored.task_ids, official_ids)
        self.assertEqual(
            [item["task_id"] for item in restored.inputs["selected"]],
            official_ids,
        )
        self.assertEqual(
            [item["task_id"] for item in restored.observations], official_ids
        )
        self.assertEqual(
            [item["task_id"] for item in restored.runtime["tasks"]], official_ids
        )
        self.assertEqual(restored.hidden_states[:, 0, 0].tolist(), [1.0, 2.0])
        payload = runner.canonical_json_bytes(
            {
                "inputs": restored.inputs,
                "observations": list(restored.observations),
                "runtime": restored.runtime,
                "task_ids": restored.task_ids,
            }
        )
        self.assertNotIn(b"11001", payload)
        self.assertNotIn(b"21001", payload)

    def test_public_adapter_rejects_nonproduction_use(self) -> None:
        tasks, shard = _official_preflight_fixture()
        with self.assertRaisesRegex(
            runner.OfficialTestMaterializationV3Error,
            "production-authorized",
        ):
            runner._adapt_tasks_for_qwen(tasks, shard, production=False)

    def test_failure_record_restores_official_id_before_persistence(self) -> None:
        error = RuntimeError("task 11001 generation failed")
        value = runner._failure_record(
            error,
            operation="label-operation",
            transient_to_official={11_001: 11_501},
        )
        self.assertEqual(
            value["detail"]["message"], "task 11501 generation failed"
        )
        self.assertNotIn("11001", runner.pretty_json_bytes(value).decode("utf-8"))

    def test_v2_failure_state_rejects_late_success_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = (
                root
                / runner.contract.EXPECTED_REFERENCES[
                    "v2_attempt_marker"
                ]["relative_path"]
            ).parent
            candidate.mkdir(parents=True)
            (candidate / "attempt.v2.json").write_text("{}")
            (candidate / "failure.v2.json").write_text("{}")
            runner._assert_v2_terminal_failure_state(root)
            success = root / runner._V2_SUCCESS_OUTPUT_RELATIVE_PATHS[0]
            success.mkdir(parents=True)
            with self.assertRaisesRegex(
                runner.OfficialTestMaterializationV3Error,
                "unexpected v2 success output",
            ):
                runner._assert_v2_terminal_failure_state(root)


if __name__ == "__main__":
    unittest.main()
