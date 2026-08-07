from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import inspect
import random
import unittest

from agent_tool_reliability.datasets.probe_materialization import (
    EXPECTED_FEATURE_SHAPE,
    EXPECTED_MATERIALIZATION_ROWS,
    EXPECTED_MATERIALIZATION_SHARDS,
    EXPECTED_ROWS_PER_SHARD,
    MATERIALIZATION_PLAN_VERSION,
    MATERIALIZATION_SCOPE,
    ProbeMaterializationError,
    ProbeMaterializationPlan,
    ProbeMaterializationReadiness,
    build_probe_materialization_plan,
    compute_probe_materialization_readiness,
)
from agent_tool_reliability.datasets.probe_split import (
    CATEGORY_ENVIRONMENTS,
    DEVELOPMENT_SMOKE_IDS,
    DEVELOPMENT_SMOKE_SPLIT,
    EXPECTED_ASSIGNMENT_SHA256,
    EXPECTED_FULL_ROWS_SEMANTIC_SHA256,
    ProbeSplitPolicy,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    build_prepared_probe_split,
)
from agent_tool_reliability.datasets.when2tool import (
    DIFFICULTY_ORDER,
    When2ToolTask,
    canonical_json_bytes,
    sha256_bytes,
    task_sha256,
)


SYNTHETIC_POLICY = ProbeSplitPolicy(source_test_rows_card_reported=2_249)


def _synthetic_tasks() -> tuple[When2ToolTask, ...]:
    tasks: list[When2ToolTask] = []
    environments = [
        environment
        for _, category_environments in CATEGORY_ENVIRONMENTS
        for environment in category_environments
    ]
    for environment_index, environment in enumerate(environments, start=1):
        for difficulty_code, difficulty in enumerate(DIFFICULTY_ORDER, start=1):
            for ordinal in range(1, 21):
                task_id = (
                    environment_index * 10_000
                    + difficulty_code * 1_000
                    + ordinal
                )
                tasks.append(
                    When2ToolTask(
                        id=task_id,
                        difficulty=difficulty,
                        multi_step=False,
                        instruction=f"synthetic materialization input {task_id}",
                        env_name=environment,
                        tools=("synthetic_tool",),
                        parameters={"synthetic_id": task_id},
                        answer=f"synthetic materialization target {task_id}",
                        steps=(),
                        tags=("synthetic",),
                    )
                )
    return tuple(tasks)


def _smoke_hashes(tasks: tuple[When2ToolTask, ...]) -> dict[int, str]:
    by_id = {task.id: task for task in tasks}
    return {
        task_id: task_sha256(by_id[task_id])
        for task_id in DEVELOPMENT_SMOKE_IDS
    }


def _label_record(row: object, value: int | None) -> dict[str, object]:
    return {
        "category": row.category,
        "derived_tool_necessary": value,
        "difficulty": row.difficulty,
        "environment": row.environment,
        "source_semantic_sha256": row.source_semantic_sha256,
        "split": row.split,
        "status": {
            0: "correct",
            1: "wrong_value",
            None: "unresolved",
        }[value],
        "task_id": row.task_id,
    }


def _feature_record(row: object) -> dict[str, object]:
    return {
        "all_finite": True,
        "any_nonzero": True,
        "category": row.category,
        "difficulty": row.difficulty,
        "environment": row.environment,
        "feature_shape": list(EXPECTED_FEATURE_SHAPE),
        "feature_values_sha256": sha256_bytes(
            canonical_json_bytes({"task_id": row.task_id})
        ),
        "source_semantic_sha256": row.source_semantic_sha256,
        "split": row.split,
        "task_id": row.task_id,
    }


def _pin_test_plan_source(
    plan: ProbeMaterializationPlan,
) -> ProbeMaterializationPlan:
    """Bind a synthetic no-network plan to the fixed readiness source anchor."""

    source_pinned = replace(
        plan,
        source_rows_sha256=EXPECTED_FULL_ROWS_SEMANTIC_SHA256,
    )
    payload = {
        "assignment_sha256": source_pinned.assignment_sha256,
        "plan_version": MATERIALIZATION_PLAN_VERSION,
        "scope": MATERIALIZATION_SCOPE,
        "shards": [shard.to_json_value() for shard in source_pinned.shards],
        "source_rows_sha256": source_pinned.source_rows_sha256,
    }
    return replace(
        source_pinned,
        plan_sha256=sha256_bytes(canonical_json_bytes(payload)),
    )


class ProbeMaterializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = _synthetic_tasks()
        cls.prepared_split = build_prepared_probe_split(
            cls.tasks,
            smoke_hashes=_smoke_hashes(cls.tasks),
            predecessor_manifest_sha256="a" * 64,
            policy=SYNTHETIC_POLICY,
        )
        cls.built_plan = build_probe_materialization_plan(
            cls.tasks,
            cls.prepared_split.index_value,
            policy=SYNTHETIC_POLICY,
        )
        cls.plan = _pin_test_plan_source(cls.built_plan)
        cls.labels = [
            _label_record(
                row,
                (
                    None
                    if row.split == DEVELOPMENT_SMOKE_SPLIT
                    or row.task_id % 19 == 0
                    else row.task_id % 2
                ),
            )
            for row in cls.plan.rows
        ]
        cls.features = [_feature_record(row) for row in cls.plan.rows]

    def test_plan_has_exact_deterministic_45_by_20_partition(self) -> None:
        self.assertEqual(len(self.built_plan.rows), EXPECTED_MATERIALIZATION_ROWS)
        self.assertEqual(len(self.built_plan.shards), EXPECTED_MATERIALIZATION_SHARDS)
        self.assertEqual(self.built_plan.assignment_sha256, EXPECTED_ASSIGNMENT_SHA256)
        self.assertRegex(self.built_plan.source_rows_sha256, r"^[0-9a-f]{64}$")
        self.assertRegex(self.built_plan.plan_sha256, r"^[0-9a-f]{64}$")

        expected_shard_ids = [
            f"{environment}__{difficulty}"
            for _, environments in CATEGORY_ENVIRONMENTS
            for environment in environments
            for difficulty in DIFFICULTY_ORDER
        ]
        self.assertEqual(
            [shard.shard_id for shard in self.built_plan.shards],
            expected_shard_ids,
        )
        flattened: list[int] = []
        for shard in self.built_plan.shards:
            self.assertEqual(len(shard.rows), EXPECTED_ROWS_PER_SHARD)
            self.assertEqual(shard.task_ids, tuple(sorted(shard.task_ids)))
            self.assertEqual(sum(shard.split_counts.values()), 20)
            flattened.extend(shard.task_ids)
        self.assertEqual(len(flattened), 900)
        self.assertEqual(set(flattened), set(self.built_plan.task_ids))

    def test_plan_is_stable_under_source_row_shuffle(self) -> None:
        shuffled = list(self.tasks)
        random.Random(23).shuffle(shuffled)
        observed = build_probe_materialization_plan(
            shuffled,
            self.prepared_split.index_value,
            policy=SYNTHETIC_POLICY,
        )
        self.assertEqual(observed, self.built_plan)

    def test_plan_rejects_source_or_split_index_drift(self) -> None:
        changed_tasks = list(self.tasks)
        changed_tasks[0] = replace(
            changed_tasks[0], instruction="changed synthetic materialization input"
        )
        with self.assertRaisesRegex(
            ProbeMaterializationError, "source/split-index join"
        ):
            build_probe_materialization_plan(
                changed_tasks,
                self.prepared_split.index_value,
                policy=SYNTHETIC_POLICY,
            )

        changed_index = deepcopy(self.prepared_split.index_value)
        changed_index["assignments"][0]["split"] = VALIDATION_SPLIT
        with self.assertRaises(ProbeMaterializationError):
            build_probe_materialization_plan(
                self.tasks,
                changed_index,
                policy=SYNTHETIC_POLICY,
            )

    def test_complete_valid_metadata_computes_ready_and_excludes_smoke(self) -> None:
        readiness = compute_probe_materialization_readiness(
            self.plan, self.labels, self.features
        )
        self.assertTrue(readiness.label_ids_complete)
        self.assertTrue(readiness.feature_ids_complete)
        self.assertTrue(readiness.label_feature_ids_equal)
        self.assertTrue(readiness.feature_rows_valid)
        self.assertTrue(readiness.primary_splits_have_both_binary_classes)
        self.assertTrue(readiness.probe_training_allowed)
        self.assertEqual(
            readiness.source_rows_sha256,
            EXPECTED_FULL_ROWS_SEMANTIC_SHA256,
        )
        self.assertEqual(readiness.assignment_sha256, EXPECTED_ASSIGNMENT_SHA256)
        self.assertEqual(readiness.plan_sha256, self.plan.plan_sha256)

        split = readiness.coverage_by_split
        self.assertEqual(split[TRAIN_SPLIT].assigned_count, 708)
        self.assertEqual(split[VALIDATION_SPLIT].assigned_count, 180)
        self.assertEqual(split[DEVELOPMENT_SMOKE_SPLIT].assigned_count, 12)
        self.assertEqual(
            split[DEVELOPMENT_SMOKE_SPLIT].unresolved_null_count, 12
        )
        self.assertFalse(
            split[DEVELOPMENT_SMOKE_SPLIT].both_binary_classes_present
        )
        self.assertEqual(readiness.to_json_value()["probe_training_allowed"], True)
        self.assertIs(
            readiness.to_json_value()[
                "development_smoke_excluded_from_fit_selection_and_metrics"
            ],
            True,
        )
        self.assertEqual(
            readiness.to_json_value()["source"],
            {
                "assignment_sha256": EXPECTED_ASSIGNMENT_SHA256,
                "plan_sha256": self.plan.plan_sha256,
                "source_rows_sha256": EXPECTED_FULL_ROWS_SEMANTIC_SHA256,
            },
        )

    def test_coverage_is_reported_by_environment_and_difficulty(self) -> None:
        readiness = compute_probe_materialization_readiness(
            self.plan, self.labels, self.features
        )
        self.assertEqual(len(readiness.coverage_by_environment), 15)
        self.assertEqual(
            {value.assigned_count for value in readiness.coverage_by_environment.values()},
            {60},
        )
        self.assertEqual(
            set(readiness.coverage_by_difficulty), set(DIFFICULTY_ORDER)
        )
        self.assertEqual(
            {value.assigned_count for value in readiness.coverage_by_difficulty.values()},
            {300},
        )
        for value in readiness.coverage_by_split.values():
            self.assertEqual(
                value.materialized_count,
                value.label_zero_count
                + value.label_one_count
                + value.unresolved_null_count,
            )
            self.assertEqual(
                value.binary_coverage,
                value.binary_valid_count / value.assigned_count,
            )

    def test_primary_split_without_both_classes_is_not_ready(self) -> None:
        labels = deepcopy(self.labels)
        for record in labels:
            if record["split"] == VALIDATION_SPLIT:
                record["derived_tool_necessary"] = 0
                record["status"] = "correct"
        readiness = compute_probe_materialization_readiness(
            self.plan, labels, self.features
        )
        self.assertFalse(
            readiness.coverage_by_split[
                VALIDATION_SPLIT
            ].both_binary_classes_present
        )
        self.assertFalse(readiness.primary_splits_have_both_binary_classes)
        self.assertFalse(readiness.probe_training_allowed)

    def test_missing_records_are_incomplete_without_becoming_join_errors(self) -> None:
        missing_label = compute_probe_materialization_readiness(
            self.plan, self.labels[:-1], self.features
        )
        self.assertFalse(missing_label.label_ids_complete)
        self.assertFalse(missing_label.label_feature_ids_equal)
        self.assertFalse(missing_label.probe_training_allowed)

        both_missing = compute_probe_materialization_readiness(
            self.plan, self.labels[:-1], self.features[:-1]
        )
        self.assertTrue(both_missing.label_feature_ids_equal)
        self.assertFalse(both_missing.label_ids_complete)
        self.assertFalse(both_missing.feature_ids_complete)
        self.assertFalse(both_missing.probe_training_allowed)

    def test_invalid_feature_facts_make_readiness_false(self) -> None:
        for mutation in ("shape", "finite", "nonzero"):
            features = deepcopy(self.features)
            if mutation == "shape":
                features[0]["feature_shape"] = [28, 2_048]
            elif mutation == "finite":
                features[0]["all_finite"] = False
            else:
                features[0]["any_nonzero"] = False
            with self.subTest(mutation=mutation):
                readiness = compute_probe_materialization_readiness(
                    self.plan, self.labels, features
                )
                self.assertFalse(readiness.feature_rows_valid)
                self.assertFalse(readiness.full_split_features_materialized)
                self.assertFalse(readiness.probe_training_allowed)

    def test_record_schema_types_and_duplicates_are_fail_closed(self) -> None:
        cases: list[tuple[str, list[dict[str, object]], list[dict[str, object]]]] = []

        extra_label = deepcopy(self.labels)
        extra_label[0]["unexpected"] = 1
        cases.append(("label schema", extra_label, self.features))

        bool_label = deepcopy(self.labels)
        bool_label[20]["derived_tool_necessary"] = True
        cases.append(("exact label", bool_label, self.features))

        wrong_status = deepcopy(self.labels)
        wrong_status[0]["status"] = "wrong_value"
        cases.append(("status/derived value", wrong_status, self.features))

        duplicate_label = deepcopy(self.labels)
        duplicate_label.append(deepcopy(duplicate_label[0]))
        cases.append(("duplicate label", duplicate_label, self.features))

        tuple_shape = deepcopy(self.features)
        tuple_shape[0]["feature_shape"] = EXPECTED_FEATURE_SHAPE
        cases.append(("shape schema", self.labels, tuple_shape))

        bool_shape = deepcopy(self.features)
        bool_shape[0]["feature_shape"] = [True, 2_048]
        cases.append(("shape integer", self.labels, bool_shape))

        bool_flag = deepcopy(self.features)
        bool_flag[0]["all_finite"] = 1
        cases.append(("exact boolean", self.labels, bool_flag))

        invalid_feature_hash = deepcopy(self.features)
        invalid_feature_hash[0]["feature_values_sha256"] = "F" * 64
        cases.append(("feature value SHA-256", self.labels, invalid_feature_hash))

        for name, labels, features in cases:
            with self.subTest(name=name):
                with self.assertRaises(ProbeMaterializationError):
                    compute_probe_materialization_readiness(
                        self.plan, labels, features
                    )

    def test_source_and_split_join_drift_is_rejected_for_both_artifacts(self) -> None:
        for artifact in ("label", "feature"):
            for field, changed in (
                ("source_semantic_sha256", "f" * 64),
                ("split", VALIDATION_SPLIT),
                ("environment", "StatisticsEnv"),
                ("difficulty", "hard"),
                ("category", "wrong-category"),
            ):
                labels = deepcopy(self.labels)
                features = deepcopy(self.features)
                records = labels if artifact == "label" else features
                records[0][field] = changed
                with self.subTest(artifact=artifact, field=field):
                    with self.assertRaisesRegex(
                        ProbeMaterializationError, "source/split join"
                    ):
                        compute_probe_materialization_readiness(
                            self.plan, labels, features
                        )

    def test_unknown_ids_and_tampered_plan_are_rejected(self) -> None:
        labels = deepcopy(self.labels)
        labels[0]["task_id"] = 999_999
        with self.assertRaisesRegex(ProbeMaterializationError, "task ID"):
            compute_probe_materialization_readiness(
                self.plan, labels, self.features
            )

        tampered_shard = replace(self.plan.shards[0], rows_sha256="f" * 64)
        tampered_plan = replace(
            self.plan,
            shards=(tampered_shard, *self.plan.shards[1:]),
        )
        with self.assertRaisesRegex(ProbeMaterializationError, "shard contract"):
            compute_probe_materialization_readiness(
                tampered_plan, self.labels, self.features
            )

        tampered_digest = replace(self.plan, plan_sha256="f" * 64)
        with self.assertRaisesRegex(ProbeMaterializationError, "plan digest"):
            compute_probe_materialization_readiness(
                tampered_digest, self.labels, self.features
            )

        unpinned_source = replace(
            self.plan,
            source_rows_sha256=self.built_plan.source_rows_sha256,
        )
        with self.assertRaisesRegex(
            ProbeMaterializationError, "plan contract"
        ):
            compute_probe_materialization_readiness(
                unpinned_source, self.labels, self.features
            )

    def test_readiness_has_no_manual_override_parameter_or_mutation(self) -> None:
        signature = inspect.signature(ProbeMaterializationReadiness)
        self.assertNotIn("probe_training_allowed", signature.parameters)
        readiness = compute_probe_materialization_readiness(
            self.plan, self.labels, self.features
        )
        with self.assertRaises((FrozenInstanceError, AttributeError, TypeError)):
            readiness.probe_training_allowed = False
        with self.assertRaises(TypeError):
            readiness.coverage_by_split[TRAIN_SPLIT] = readiness.coverage_by_split[
                DEVELOPMENT_SMOKE_SPLIT
            ]


if __name__ == "__main__":
    unittest.main()
