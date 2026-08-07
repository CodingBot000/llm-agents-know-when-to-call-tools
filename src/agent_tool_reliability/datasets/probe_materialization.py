"""Pure planning and readiness checks for full probe-data materialization.

This module deliberately contains no artifact I/O and no model execution.  It
joins the pinned 900-row source to the Phase 1-F split index, derives stable
environment/difficulty shards, and computes whether generic label/feature
metadata is sufficient for a later probe-training stage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from agent_tool_reliability.datasets.probe_split import (
    DEFAULT_SPLIT_POLICY,
    DEVELOPMENT_SMOKE_SPLIT,
    ENVIRONMENT_ID_INDEX,
    EXPECTED_ASSIGNMENT_SHA256,
    EXPECTED_FULL_ROWS_SEMANTIC_SHA256,
    SPLIT_NAMES,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    ProbeSplitError,
    ProbeSplitPolicy,
    validate_probe_source_tasks,
    validate_probe_split_index,
)
from agent_tool_reliability.datasets.when2tool import (
    DIFFICULTY_ORDER,
    When2ToolTask,
    canonical_json_bytes,
    sha256_bytes,
    task_sha256,
)


MATERIALIZATION_PLAN_VERSION = 1
MATERIALIZATION_SCOPE = "when2tool-single-hop900-materialization-v1"
EXPECTED_MATERIALIZATION_ROWS = 900
EXPECTED_MATERIALIZATION_SHARDS = 45
EXPECTED_ROWS_PER_SHARD = 20
EXPECTED_FEATURE_SHAPE = (29, 2_048)
PRIMARY_SPLITS = (TRAIN_SPLIT, VALIDATION_SPLIT)
_SHA256 = re.compile(r"[0-9a-f]{64}")

_LABEL_RECORD_KEYS = {
    "category",
    "derived_tool_necessary",
    "difficulty",
    "environment",
    "source_semantic_sha256",
    "split",
    "status",
    "task_id",
}
_FEATURE_RECORD_KEYS = {
    "all_finite",
    "any_nonzero",
    "category",
    "difficulty",
    "environment",
    "feature_shape",
    "feature_values_sha256",
    "source_semantic_sha256",
    "split",
    "task_id",
}
_LABEL_STATUS_BY_VALUE = {
    0: "correct",
    1: "wrong_value",
    None: "unresolved",
}


class ProbeMaterializationError(ProbeSplitError):
    """A materialization plan or readiness input violates its contract."""


@dataclass(frozen=True, slots=True)
class ProbeMaterializationRow:
    """One source row joined to its frozen Phase 1-F assignment."""

    task_id: int
    environment: str
    category: str
    difficulty: str
    split: str
    source_semantic_sha256: str

    def to_json_value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "source_semantic_sha256": self.source_semantic_sha256,
            "split": self.split,
            "task_id": self.task_id,
        }


@dataclass(frozen=True, slots=True)
class ProbeMaterializationShard:
    """One deterministic environment/difficulty stratum of 20 source rows."""

    shard_id: str
    environment: str
    category: str
    difficulty: str
    rows: tuple[ProbeMaterializationRow, ...]
    rows_sha256: str

    @property
    def task_ids(self) -> tuple[int, ...]:
        return tuple(row.task_id for row in self.rows)

    @property
    def split_counts(self) -> Mapping[str, int]:
        counts = Counter(row.split for row in self.rows)
        return {split: counts.get(split, 0) for split in SPLIT_NAMES}

    def to_json_value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "row_count": len(self.rows),
            "rows_sha256": self.rows_sha256,
            "shard_id": self.shard_id,
            "split_counts": dict(self.split_counts),
            "task_ids": list(self.task_ids),
        }


@dataclass(frozen=True, slots=True)
class ProbeMaterializationPlan:
    """The complete immutable row/shard inventory used by later runners."""

    rows: tuple[ProbeMaterializationRow, ...]
    shards: tuple[ProbeMaterializationShard, ...]
    assignment_sha256: str
    source_rows_sha256: str
    plan_sha256: str

    @property
    def task_ids(self) -> tuple[int, ...]:
        return tuple(row.task_id for row in self.rows)

    def to_json_value(self) -> dict[str, Any]:
        return {
            "assignment_sha256": self.assignment_sha256,
            "plan_sha256": self.plan_sha256,
            "plan_version": MATERIALIZATION_PLAN_VERSION,
            "row_count": len(self.rows),
            "scope": MATERIALIZATION_SCOPE,
            "shard_count": len(self.shards),
            "shards": [shard.to_json_value() for shard in self.shards],
            "source_rows_sha256": self.source_rows_sha256,
        }


@dataclass(frozen=True, slots=True)
class LabelCoverage:
    """Assigned/materialized/binary coverage for one deterministic group."""

    assigned_count: int
    materialized_count: int
    missing_count: int
    label_zero_count: int
    label_one_count: int
    unresolved_null_count: int

    def __post_init__(self) -> None:
        values = (
            self.assigned_count,
            self.materialized_count,
            self.missing_count,
            self.label_zero_count,
            self.label_one_count,
            self.unresolved_null_count,
        )
        if any(type(value) is not int or value < 0 for value in values):
            raise ProbeMaterializationError(
                "label coverage counts must be exact non-negative integers"
            )
        if self.materialized_count + self.missing_count != self.assigned_count:
            raise ProbeMaterializationError("label coverage assigned counts differ")
        if (
            self.label_zero_count
            + self.label_one_count
            + self.unresolved_null_count
            != self.materialized_count
        ):
            raise ProbeMaterializationError("label coverage materialized counts differ")

    @property
    def binary_valid_count(self) -> int:
        return self.label_zero_count + self.label_one_count

    @property
    def binary_coverage(self) -> float:
        if self.assigned_count == 0:
            return 0.0
        return self.binary_valid_count / self.assigned_count

    @property
    def both_binary_classes_present(self) -> bool:
        return self.label_zero_count > 0 and self.label_one_count > 0

    def to_json_value(self) -> dict[str, Any]:
        return {
            "assigned_count": self.assigned_count,
            "binary_coverage": self.binary_coverage,
            "binary_valid_count": self.binary_valid_count,
            "both_binary_classes_present": self.both_binary_classes_present,
            "label_one_count": self.label_one_count,
            "label_zero_count": self.label_zero_count,
            "materialized_count": self.materialized_count,
            "missing_count": self.missing_count,
            "unresolved_null_count": self.unresolved_null_count,
        }


@dataclass(frozen=True, slots=True)
class ProbeMaterializationReadiness:
    """Computed readiness report; its final decision is not an input field."""

    source_rows_sha256: str
    assignment_sha256: str
    plan_sha256: str
    label_ids_complete: bool
    feature_ids_complete: bool
    label_feature_ids_equal: bool
    feature_rows_valid: bool
    coverage_by_split: Mapping[str, LabelCoverage]
    coverage_by_environment: Mapping[str, LabelCoverage]
    coverage_by_difficulty: Mapping[str, LabelCoverage]

    def __post_init__(self) -> None:
        for name in (
            "source_rows_sha256",
            "assignment_sha256",
            "plan_sha256",
        ):
            value = getattr(self, name)
            if type(value) is not str or _SHA256.fullmatch(value) is None:
                raise ProbeMaterializationError(
                    f"readiness {name} must be an exact SHA-256"
                )
        for name in (
            "label_ids_complete",
            "feature_ids_complete",
            "label_feature_ids_equal",
            "feature_rows_valid",
        ):
            if type(getattr(self, name)) is not bool:
                raise ProbeMaterializationError(
                    f"readiness {name} must be an exact boolean"
                )
        expected_groups = {
            "coverage_by_split": set(SPLIT_NAMES),
            "coverage_by_environment": set(ENVIRONMENT_ID_INDEX),
            "coverage_by_difficulty": set(DIFFICULTY_ORDER),
        }
        for name, expected in expected_groups.items():
            value = getattr(self, name)
            if (
                not isinstance(value, Mapping)
                or set(value) != expected
                or any(
                    not isinstance(key, str)
                    or not isinstance(item, LabelCoverage)
                    for key, item in value.items()
                )
            ):
                raise ProbeMaterializationError(f"readiness {name} differs")
            object.__setattr__(self, name, MappingProxyType(dict(value)))

    @property
    def full_split_labels_materialized(self) -> bool:
        return self.label_ids_complete

    @property
    def full_split_features_materialized(self) -> bool:
        return self.feature_ids_complete and self.feature_rows_valid

    @property
    def primary_splits_have_both_binary_classes(self) -> bool:
        return all(
            self.coverage_by_split[split].both_binary_classes_present
            for split in PRIMARY_SPLITS
        )

    @property
    def probe_training_allowed(self) -> bool:
        """Derive the gate; callers cannot pass or mutate an override."""

        return (
            self.full_split_labels_materialized
            and self.full_split_features_materialized
            and self.label_feature_ids_equal
            and self.primary_splits_have_both_binary_classes
        )

    def to_json_value(self) -> dict[str, Any]:
        return {
            "coverage_by_difficulty": {
                key: value.to_json_value()
                for key, value in self.coverage_by_difficulty.items()
            },
            "coverage_by_environment": {
                key: value.to_json_value()
                for key, value in self.coverage_by_environment.items()
            },
            "coverage_by_split": {
                key: value.to_json_value()
                for key, value in self.coverage_by_split.items()
            },
            "development_smoke_excluded_from_fit_selection_and_metrics": True,
            "feature_ids_complete": self.feature_ids_complete,
            "feature_rows_valid": self.feature_rows_valid,
            "full_split_features_materialized": (
                self.full_split_features_materialized
            ),
            "full_split_labels_materialized": self.full_split_labels_materialized,
            "label_feature_ids_equal": self.label_feature_ids_equal,
            "label_ids_complete": self.label_ids_complete,
            "primary_splits": list(PRIMARY_SPLITS),
            "primary_splits_have_both_binary_classes": (
                self.primary_splits_have_both_binary_classes
            ),
            "probe_training_allowed": self.probe_training_allowed,
            "source": {
                "assignment_sha256": self.assignment_sha256,
                "plan_sha256": self.plan_sha256,
                "source_rows_sha256": self.source_rows_sha256,
            },
        }


def build_probe_materialization_plan(
    tasks: Sequence[When2ToolTask],
    split_index: Mapping[str, Any],
    *,
    policy: ProbeSplitPolicy = DEFAULT_SPLIT_POLICY,
) -> ProbeMaterializationPlan:
    """Join the fixed source/index and derive 45 stable 20-row shards."""

    try:
        ordered_tasks = validate_probe_source_tasks(tasks, policy=policy)
        validate_probe_split_index(split_index, policy=policy)
    except ProbeMaterializationError:
        raise
    except ProbeSplitError as error:
        raise ProbeMaterializationError(
            f"source or split-index validation failed: {error}"
        ) from error
    raw_assignments = split_index["assignments"]
    if not isinstance(raw_assignments, list):
        raise ProbeMaterializationError("split-index assignments must be an array")
    if len(raw_assignments) != len(ordered_tasks):
        raise ProbeMaterializationError("source and split-index row counts differ")

    rows: list[ProbeMaterializationRow] = []
    for task, assignment in zip(ordered_tasks, raw_assignments, strict=True):
        if not isinstance(assignment, Mapping):
            raise ProbeMaterializationError("split-index assignment must be an object")
        expected_join = {
            "category": assignment.get("category"),
            "difficulty": task.difficulty,
            "environment": task.env_name,
            "source_semantic_sha256": task_sha256(task),
            "split": assignment.get("split"),
            "task_id": task.id,
        }
        observed_join = {
            "category": assignment.get("category"),
            "difficulty": assignment.get("difficulty"),
            "environment": assignment.get("environment"),
            "source_semantic_sha256": assignment.get("source_semantic_sha256"),
            "split": assignment.get("split"),
            "task_id": assignment.get("id"),
        }
        if canonical_json_bytes(observed_join) != canonical_json_bytes(expected_join):
            raise ProbeMaterializationError(
                f"source/split-index join differs for task {task.id}"
            )
        rows.append(ProbeMaterializationRow(**expected_join))

    ordered_rows = tuple(rows)
    minimal_assignments = [
        {"id": row.task_id, "split": row.split} for row in ordered_rows
    ]
    assignment_sha256 = sha256_bytes(canonical_json_bytes(minimal_assignments))
    source_rows_sha256 = sha256_bytes(
        canonical_json_bytes([task.to_json_value() for task in ordered_tasks])
    )
    index_summary = split_index.get("summary")
    if not isinstance(index_summary, Mapping):
        raise ProbeMaterializationError("split-index summary must be an object")
    if assignment_sha256 != index_summary.get("assignment_sha256"):
        raise ProbeMaterializationError("materialization assignment digest differs")
    if source_rows_sha256 != index_summary.get("full_rows_semantic_sha256"):
        raise ProbeMaterializationError("materialization source digest differs")
    if policy == DEFAULT_SPLIT_POLICY and (
        assignment_sha256 != EXPECTED_ASSIGNMENT_SHA256
        or source_rows_sha256 != EXPECTED_FULL_ROWS_SEMANTIC_SHA256
    ):
        raise ProbeMaterializationError("fixed materialization digests differ")

    row_by_group = {
        (environment, difficulty): tuple(
            row
            for row in ordered_rows
            if row.environment == environment and row.difficulty == difficulty
        )
        for environment in ENVIRONMENT_ID_INDEX
        for difficulty in DIFFICULTY_ORDER
    }
    shards: list[ProbeMaterializationShard] = []
    for environment in ENVIRONMENT_ID_INDEX:
        categories = {
            row.category for row in ordered_rows if row.environment == environment
        }
        if len(categories) != 1:
            raise ProbeMaterializationError(
                f"environment category differs for {environment}"
            )
        category = next(iter(categories))
        for difficulty in DIFFICULTY_ORDER:
            shard_rows = row_by_group[(environment, difficulty)]
            if (
                len(shard_rows) != EXPECTED_ROWS_PER_SHARD
                or tuple(row.task_id for row in shard_rows)
                != tuple(sorted(row.task_id for row in shard_rows))
            ):
                raise ProbeMaterializationError(
                    f"materialization shard differs for {environment}/{difficulty}"
                )
            shard_payload = [row.to_json_value() for row in shard_rows]
            shards.append(
                ProbeMaterializationShard(
                    shard_id=f"{environment}__{difficulty}",
                    environment=environment,
                    category=category,
                    difficulty=difficulty,
                    rows=shard_rows,
                    rows_sha256=sha256_bytes(canonical_json_bytes(shard_payload)),
                )
            )

    shard_tuple = tuple(shards)
    if len(ordered_rows) != EXPECTED_MATERIALIZATION_ROWS or len(
        shard_tuple
    ) != EXPECTED_MATERIALIZATION_SHARDS:
        raise ProbeMaterializationError("materialization plan dimensions differ")
    flattened_ids = tuple(
        task_id for shard in shard_tuple for task_id in shard.task_ids
    )
    if len(flattened_ids) != len(set(flattened_ids)) or set(flattened_ids) != set(
        row.task_id for row in ordered_rows
    ):
        raise ProbeMaterializationError("materialization shards do not partition rows")

    plan_payload = {
        "assignment_sha256": assignment_sha256,
        "plan_version": MATERIALIZATION_PLAN_VERSION,
        "scope": MATERIALIZATION_SCOPE,
        "shards": [shard.to_json_value() for shard in shard_tuple],
        "source_rows_sha256": source_rows_sha256,
    }
    return ProbeMaterializationPlan(
        rows=ordered_rows,
        shards=shard_tuple,
        assignment_sha256=assignment_sha256,
        source_rows_sha256=source_rows_sha256,
        plan_sha256=sha256_bytes(canonical_json_bytes(plan_payload)),
    )


def compute_probe_materialization_readiness(
    plan: ProbeMaterializationPlan,
    label_records: Sequence[Mapping[str, Any]],
    feature_records: Sequence[Mapping[str, Any]],
) -> ProbeMaterializationReadiness:
    """Compute readiness from strict metadata without a manual gate override."""

    _validate_plan(plan)
    rows_by_id = {row.task_id: row for row in plan.rows}
    labels = _validated_records_by_id(
        label_records,
        expected_keys=_LABEL_RECORD_KEYS,
        rows_by_id=rows_by_id,
        label="label",
    )
    features = _validated_records_by_id(
        feature_records,
        expected_keys=_FEATURE_RECORD_KEYS,
        rows_by_id=rows_by_id,
        label="feature",
    )

    for task_id, record in labels.items():
        value = record["derived_tool_necessary"]
        if value is not None and (type(value) is not int or value not in (0, 1)):
            raise ProbeMaterializationError(
                f"task {task_id} label must be exact 0, 1, or null"
            )
        status = record["status"]
        if type(status) is not str or status != _LABEL_STATUS_BY_VALUE[value]:
            raise ProbeMaterializationError(
                f"task {task_id} label status/derived value differ"
            )
    feature_rows_valid = True
    for task_id, record in features.items():
        shape = record["feature_shape"]
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(type(value) is not int or value <= 0 for value in shape)
        ):
            raise ProbeMaterializationError(
                f"task {task_id} feature shape metadata is invalid"
            )
        for name in ("all_finite", "any_nonzero"):
            if type(record[name]) is not bool:
                raise ProbeMaterializationError(
                    f"task {task_id} feature {name} must be an exact boolean"
                )
        feature_values_sha256 = record["feature_values_sha256"]
        if (
            type(feature_values_sha256) is not str
            or _SHA256.fullmatch(feature_values_sha256) is None
        ):
            raise ProbeMaterializationError(
                f"task {task_id} feature value SHA-256 is invalid"
            )
        feature_rows_valid = feature_rows_valid and (
            tuple(shape) == EXPECTED_FEATURE_SHAPE
            and record["all_finite"]
            and record["any_nonzero"]
        )

    plan_ids = set(rows_by_id)
    label_ids = set(labels)
    feature_ids = set(features)
    coverage_by_split = _coverage_groups(plan.rows, labels, "split")
    coverage_by_environment = _coverage_groups(plan.rows, labels, "environment")
    coverage_by_difficulty = _coverage_groups(plan.rows, labels, "difficulty")
    return ProbeMaterializationReadiness(
        source_rows_sha256=plan.source_rows_sha256,
        assignment_sha256=plan.assignment_sha256,
        plan_sha256=plan.plan_sha256,
        label_ids_complete=label_ids == plan_ids,
        feature_ids_complete=feature_ids == plan_ids,
        label_feature_ids_equal=label_ids == feature_ids,
        feature_rows_valid=feature_rows_valid,
        coverage_by_split=coverage_by_split,
        coverage_by_environment=coverage_by_environment,
        coverage_by_difficulty=coverage_by_difficulty,
    )


def _validate_plan(plan: ProbeMaterializationPlan) -> None:
    if not isinstance(plan, ProbeMaterializationPlan):
        raise ProbeMaterializationError("readiness requires a materialization plan")
    if (
        len(plan.rows) != EXPECTED_MATERIALIZATION_ROWS
        or len(plan.shards) != EXPECTED_MATERIALIZATION_SHARDS
        or plan.assignment_sha256 != EXPECTED_ASSIGNMENT_SHA256
        or plan.source_rows_sha256 != EXPECTED_FULL_ROWS_SEMANTIC_SHA256
        or _SHA256.fullmatch(plan.plan_sha256) is None
    ):
        raise ProbeMaterializationError("materialization plan contract differs")
    row_values = [row.to_json_value() for row in plan.rows]
    if (
        tuple(row.task_id for row in plan.rows)
        != tuple(sorted(row.task_id for row in plan.rows))
        or len({row.task_id for row in plan.rows}) != len(plan.rows)
        or sha256_bytes(
            canonical_json_bytes(
                [{"id": row.task_id, "split": row.split} for row in plan.rows]
            )
        )
        != plan.assignment_sha256
    ):
        raise ProbeMaterializationError("materialization plan rows differ")
    if len(row_values) != EXPECTED_MATERIALIZATION_ROWS:
        raise ProbeMaterializationError("materialization row serialization differs")
    expected_shards: list[dict[str, Any]] = []
    partition_ids: list[int] = []
    for environment in ENVIRONMENT_ID_INDEX:
        for difficulty in DIFFICULTY_ORDER:
            expected_rows = tuple(
                row
                for row in plan.rows
                if row.environment == environment and row.difficulty == difficulty
            )
            shard_index = len(expected_shards)
            if shard_index >= len(plan.shards):
                raise ProbeMaterializationError("materialization shard list is incomplete")
            shard = plan.shards[shard_index]
            expected_hash = sha256_bytes(
                canonical_json_bytes([row.to_json_value() for row in expected_rows])
            )
            if (
                shard.shard_id != f"{environment}__{difficulty}"
                or shard.environment != environment
                or shard.difficulty != difficulty
                or shard.rows != expected_rows
                or len(shard.rows) != EXPECTED_ROWS_PER_SHARD
                or shard.rows_sha256 != expected_hash
                or len({row.category for row in expected_rows}) != 1
                or shard.category != expected_rows[0].category
            ):
                raise ProbeMaterializationError(
                    f"materialization shard contract differs: {environment}/{difficulty}"
                )
            partition_ids.extend(shard.task_ids)
            expected_shards.append(shard.to_json_value())
    if len(partition_ids) != len(set(partition_ids)) or set(partition_ids) != {
        row.task_id for row in plan.rows
    }:
        raise ProbeMaterializationError("materialization shard partition differs")
    expected_plan_payload = {
        "assignment_sha256": plan.assignment_sha256,
        "plan_version": MATERIALIZATION_PLAN_VERSION,
        "scope": MATERIALIZATION_SCOPE,
        "shards": expected_shards,
        "source_rows_sha256": plan.source_rows_sha256,
    }
    if sha256_bytes(canonical_json_bytes(expected_plan_payload)) != plan.plan_sha256:
        raise ProbeMaterializationError("materialization plan digest differs")


def _validated_records_by_id(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_keys: set[str],
    rows_by_id: Mapping[int, ProbeMaterializationRow],
    label: str,
) -> dict[int, Mapping[str, Any]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ProbeMaterializationError(f"{label} records must be an array")
    result: dict[int, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != expected_keys:
            raise ProbeMaterializationError(f"{label} record schema differs")
        task_id = record["task_id"]
        if type(task_id) is not int or task_id not in rows_by_id:
            raise ProbeMaterializationError(f"{label} task ID is invalid: {task_id}")
        if task_id in result:
            raise ProbeMaterializationError(f"duplicate {label} task ID: {task_id}")
        row = rows_by_id[task_id]
        observed_join = {
            key: record[key]
            for key in (
                "category",
                "difficulty",
                "environment",
                "source_semantic_sha256",
                "split",
                "task_id",
            )
        }
        if canonical_json_bytes(observed_join) != canonical_json_bytes(
            row.to_json_value()
        ):
            raise ProbeMaterializationError(
                f"task {task_id} {label} source/split join differs"
            )
        result[task_id] = record
    return result


def _coverage_groups(
    rows: Sequence[ProbeMaterializationRow],
    labels: Mapping[int, Mapping[str, Any]],
    field: str,
) -> dict[str, LabelCoverage]:
    if field == "split":
        group_names = list(SPLIT_NAMES)
    elif field == "environment":
        group_names = list(ENVIRONMENT_ID_INDEX)
    elif field == "difficulty":
        group_names = list(DIFFICULTY_ORDER)
    else:
        raise ProbeMaterializationError(f"unsupported coverage field: {field}")
    result: dict[str, LabelCoverage] = {}
    for group in group_names:
        assigned_ids = [
            row.task_id for row in rows if str(getattr(row, field)) == group
        ]
        values = [
            labels[task_id]["derived_tool_necessary"]
            for task_id in assigned_ids
            if task_id in labels
        ]
        result[group] = LabelCoverage(
            assigned_count=len(assigned_ids),
            materialized_count=len(values),
            missing_count=len(assigned_ids) - len(values),
            label_zero_count=sum(value == 0 for value in values),
            label_one_count=sum(value == 1 for value in values),
            unresolved_null_count=sum(value is None for value in values),
        )
    return result
