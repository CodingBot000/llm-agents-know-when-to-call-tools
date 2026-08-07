"""Label-blind probe split planning for the pinned When2Tool train source."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from agent_tool_reliability.datasets.preparation import (
    DEFAULT_PROJECT_POLICY,
    DEFAULT_SOURCE,
    sha256_file,
    write_manifest_atomic,
)
from agent_tool_reliability.datasets.when2tool import (
    CANONICALIZATION_NAME,
    DIFFICULTY_ORDER,
    When2ToolTask,
    canonical_json_bytes,
    sha256_bytes,
    strict_json_loads,
    task_sha256,
)


MANIFEST_VERSION = 1
INDEX_VERSION = 1
SPLIT_PROTOCOL = "when2tool-single-hop-environment-holdout-v1"
SPLIT_SALT = "when2tool-phase1f-env-holdout-v1"
REFERENCE_CODE_REVISION = "66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c"
REFERENCE_ARTIFACT_NAMESPACE = "official_as_coded"
INDEPENDENT_ARTIFACT_NAMESPACE = "project_independent_validation_v1"
DEFAULT_INDEX_RELATIVE_PATH = (
    "data/processed/when2tool/single_hop_probe_split_index.v1.json"
)
DEFAULT_PREDECESSOR_MANIFEST_RELATIVE_PATH = (
    "data/manifests/when2tool_calculator_train_12.v1.json"
)

TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
DEVELOPMENT_SMOKE_SPLIT = "development_smoke"
SPLIT_NAMES = (TRAIN_SPLIT, VALIDATION_SPLIT, DEVELOPMENT_SMOKE_SPLIT)

CATEGORY_ENVIRONMENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "computational_scale",
        (
            "CalculatorEnv",
            "StatisticsEnv",
            "CountingEnv",
            "MatrixEnv",
            "PrimeEnv",
        ),
    ),
    (
        "knowledge_boundaries",
        (
            "RetrieverEnv",
            "HistoricalYearEnv",
            "GameRuleEnv",
            "HashEnv",
            "DecodingEnv",
        ),
    ),
    (
        "execution_reliability",
        (
            "ListManipulationEnv",
            "DateTimeEnv",
            "CodeExecutorEnv",
            "ScheduleEnv",
            "RegexMatchEnv",
        ),
    ),
)

ENVIRONMENT_ID_INDEX = {
    "CalculatorEnv": 1,
    "StatisticsEnv": 2,
    "CountingEnv": 3,
    "MatrixEnv": 4,
    "PrimeEnv": 5,
    "RetrieverEnv": 6,
    "HistoricalYearEnv": 7,
    "GameRuleEnv": 8,
    "HashEnv": 9,
    "DecodingEnv": 10,
    "ListManipulationEnv": 11,
    "DateTimeEnv": 12,
    "CodeExecutorEnv": 13,
    "ScheduleEnv": 14,
    "RegexMatchEnv": 15,
}
DIFFICULTY_ID_CODE = {"easy": 1, "medium": 2, "hard": 3}

DEVELOPMENT_SMOKE_IDS = (
    11001,
    11002,
    11003,
    11004,
    12001,
    12002,
    12003,
    12004,
    13001,
    13002,
    13003,
    13004,
)

EXPECTED_FULL_ROWS_SEMANTIC_SHA256 = (
    "5b633a7d16ed76acb1ae8cc902760995bc99f13c135deefa79a22bc12ccc2e74"
)
EXPECTED_ASSIGNMENT_SHA256 = (
    "4a5da37ba7b3723745819f35ddb0945ead8009657a918cde3dca5b5ed40c52b5"
)
EXPECTED_SPLIT_ID_SHA256 = {
    DEVELOPMENT_SMOKE_SPLIT: (
        "764b78ea258e93612b73ea36cc8abe59c67dc3c8885cdabd53fba9e7cbc7ea3d"
    ),
    VALIDATION_SPLIT: (
        "3a4237bde768e26c4d77324103611f1597a4d3b995327807fcb152ced444e077"
    ),
    TRAIN_SPLIT: (
        "d30f86bf90b827fb228c90fc95f8b7766f943d78711202591e4c1a00cb6aa07b"
    ),
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_PERSISTED_KEYS = {
    "answer",
    "decoded_output",
    "generated_token_ids",
    "hidden_states",
    "instruction",
    "parameters",
    "prompt",
    "steps",
    "tags",
    "tools",
}


class ProbeSplitError(RuntimeError):
    """The probe split cannot be derived or verified safely."""


class ProbeSourceContractError(ProbeSplitError):
    """The pinned 900-row inventory differs from the split source contract."""


class ProbeSplitManifestError(ProbeSplitError):
    """A tracked split manifest or ignored index is invalid or stale."""


@dataclass(frozen=True, slots=True)
class ProbeSplitPolicy:
    """Project choices for a label-blind environment holdout."""

    salt: str = SPLIT_SALT
    selected_validation_fold: int = 0
    expected_rows: int = 900
    expected_rows_per_environment: int = 60
    expected_rows_per_environment_difficulty: int = 20
    source_test_rows_card_reported: int = 2_250

    def __post_init__(self) -> None:
        if not isinstance(self.salt, str) or not self.salt:
            raise ProbeSourceContractError("split salt must be a non-empty string")
        for field_name in (
            "selected_validation_fold",
            "expected_rows",
            "expected_rows_per_environment",
            "expected_rows_per_environment_difficulty",
            "source_test_rows_card_reported",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ProbeSourceContractError(
                    f"{field_name} must be an exact non-negative integer"
                )


DEFAULT_SPLIT_POLICY = ProbeSplitPolicy()


@dataclass(frozen=True, slots=True)
class ProbeSplitAssignment:
    task_id: int
    environment: str
    category: str
    difficulty: str
    environment_fold: int
    source_semantic_sha256: str
    split: str

    def minimal_json_value(self) -> dict[str, Any]:
        return {"id": self.task_id, "split": self.split}

    def to_json_value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "environment": self.environment,
            "environment_fold": self.environment_fold,
            "id": self.task_id,
            "source_semantic_sha256": self.source_semantic_sha256,
            "split": self.split,
        }


@dataclass(frozen=True, slots=True)
class PreparedProbeSplit:
    manifest: Mapping[str, Any]
    index_value: Mapping[str, Any]
    index_bytes: bytes
    assignments: tuple[ProbeSplitAssignment, ...]


def _pretty_json_bytes(value: Any) -> bytes:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ProbeSplitManifestError(f"value is not strict JSON: {error}") from error
    return (payload + "\n").encode("utf-8")


def environment_rank_sha256(
    category: str,
    environment: str,
    *,
    revision: str = DEFAULT_SOURCE.revision,
    salt: str = SPLIT_SALT,
) -> str:
    """Hash one environment without using labels, answers, or row contents."""

    preimage = f"{salt}\0{revision}\0{category}\0{environment}".encode("utf-8")
    return hashlib.sha256(preimage).hexdigest()


def build_environment_folds(
    *,
    revision: str = DEFAULT_SOURCE.revision,
    policy: ProbeSplitPolicy = DEFAULT_SPLIT_POLICY,
) -> tuple[tuple[str, ...], ...]:
    """Pair equal category-local hash ranks into five environment folds."""

    ranked_categories: list[tuple[str, ...]] = []
    for category, environments in CATEGORY_ENVIRONMENTS:
        ranked = tuple(
            sorted(
                environments,
                key=lambda environment: (
                    environment_rank_sha256(
                        category,
                        environment,
                        revision=revision,
                        salt=policy.salt,
                    ),
                    environment,
                ),
            )
        )
        ranked_categories.append(ranked)

    fold_count = len(ranked_categories[0])
    if any(len(environments) != fold_count for environments in ranked_categories):
        raise ProbeSourceContractError("category environment counts differ")
    return tuple(
        tuple(environments[index] for environments in ranked_categories)
        for index in range(fold_count)
    )


def validate_probe_source_tasks(
    tasks: Sequence[When2ToolTask],
    *,
    policy: ProbeSplitPolicy = DEFAULT_SPLIT_POLICY,
) -> tuple[When2ToolTask, ...]:
    """Validate source-derived invariants needed by the split contract."""

    ordered = tuple(sorted(tasks, key=lambda task: task.id))
    if len(ordered) != policy.expected_rows:
        raise ProbeSourceContractError(
            f"row count mismatch: expected={policy.expected_rows}, observed={len(ordered)}"
        )

    ids = [task.id for task in ordered]
    if len(ids) != len(set(ids)):
        raise ProbeSourceContractError("task IDs must be unique")
    semantic_hashes = [task_sha256(task) for task in ordered]
    if len(semantic_hashes) != len(set(semantic_hashes)):
        raise ProbeSourceContractError("source semantic rows must be unique")
    content_hashes: list[str] = []
    for task in ordered:
        content_value = task.to_json_value()
        del content_value["id"]
        content_hashes.append(sha256_bytes(canonical_json_bytes(content_value)))
    if len(content_hashes) != len(set(content_hashes)):
        raise ProbeSourceContractError(
            "source task contents must be unique even when IDs are ignored"
        )
    if any(task.multi_step for task in ordered):
        raise ProbeSourceContractError("single-hop split contains multi-step tasks")

    expected_environments = set(ENVIRONMENT_ID_INDEX)
    observed_environments = {task.env_name for task in ordered}
    if observed_environments != expected_environments:
        raise ProbeSourceContractError(
            "environment set mismatch: "
            f"expected={sorted(expected_environments)}, "
            f"observed={sorted(observed_environments)}"
        )

    grouped: dict[tuple[str, str], list[When2ToolTask]] = defaultdict(list)
    for task in ordered:
        grouped[(task.env_name, task.difficulty)].append(task)

    for environment, environment_index in ENVIRONMENT_ID_INDEX.items():
        environment_count = sum(
            len(grouped[(environment, difficulty)]) for difficulty in DIFFICULTY_ORDER
        )
        if environment_count != policy.expected_rows_per_environment:
            raise ProbeSourceContractError(
                f"environment row count mismatch for {environment}: "
                f"expected={policy.expected_rows_per_environment}, "
                f"observed={environment_count}"
            )
        for difficulty in DIFFICULTY_ORDER:
            rows = grouped[(environment, difficulty)]
            if len(rows) != policy.expected_rows_per_environment_difficulty:
                raise ProbeSourceContractError(
                    f"stratum count mismatch for {environment}/{difficulty}: "
                    f"expected={policy.expected_rows_per_environment_difficulty}, "
                    f"observed={len(rows)}"
                )
            difficulty_code = DIFFICULTY_ID_CODE[difficulty]
            expected_ids = {
                environment_index * 10_000 + difficulty_code * 1_000 + ordinal
                for ordinal in range(
                    1,
                    policy.expected_rows_per_environment_difficulty + 1,
                )
            }
            observed_ids = {task.id for task in rows}
            if observed_ids != expected_ids:
                raise ProbeSourceContractError(
                    f"ID grammar mismatch for {environment}/{difficulty}"
                )

    full_semantic_sha256 = sha256_bytes(
        canonical_json_bytes([task.to_json_value() for task in ordered])
    )
    if (
        policy == DEFAULT_SPLIT_POLICY
        and full_semantic_sha256 != EXPECTED_FULL_ROWS_SEMANTIC_SHA256
    ):
        raise ProbeSourceContractError(
            "full source semantic digest differs: "
            f"expected={EXPECTED_FULL_ROWS_SEMANTIC_SHA256}, "
            f"observed={full_semantic_sha256}"
        )
    return ordered


def load_and_verify_smoke_rows(
    path: Path,
    tasks: Sequence[When2ToolTask],
) -> tuple[dict[int, str], str]:
    """Read the tracked 12-row predecessor and join its IDs/hashes to source."""

    if not path.is_file():
        raise ProbeSourceContractError(f"smoke predecessor manifest is missing: {path}")
    try:
        value = strict_json_loads(path.read_text(encoding="utf-8"), context=str(path))
    except Exception as error:
        raise ProbeSourceContractError(
            f"smoke predecessor manifest is invalid: {error}"
        ) from error
    if not isinstance(value, dict):
        raise ProbeSourceContractError("smoke predecessor root must be an object")

    source = value.get("source")
    selection = value.get("selection")
    if not isinstance(source, dict) or not isinstance(selection, dict):
        raise ProbeSourceContractError("smoke predecessor source/selection is missing")
    expected_source = {
        "repo_id": DEFAULT_SOURCE.repo_id,
        "revision": DEFAULT_SOURCE.revision,
        "config": DEFAULT_SOURCE.config,
        "split": DEFAULT_SOURCE.split,
    }
    observed_source = {key: source.get(key) for key in expected_source}
    if canonical_json_bytes(observed_source) != canonical_json_bytes(expected_source):
        raise ProbeSourceContractError("smoke predecessor source identity differs")

    selected_ids = selection.get("selected_ids")
    selected_rows = selection.get("selected_rows")
    if (
        not isinstance(selected_ids, list)
        or any(type(task_id) is not int for task_id in selected_ids)
        or tuple(selected_ids) != DEVELOPMENT_SMOKE_IDS
    ):
        raise ProbeSourceContractError("development smoke IDs differ")
    if not isinstance(selected_rows, list) or len(selected_rows) != len(selected_ids):
        raise ProbeSourceContractError("development smoke rows differ")

    by_id = {task.id: task for task in tasks}
    smoke_hashes: dict[int, str] = {}
    for row in selected_rows:
        if not isinstance(row, dict) or set(row) != {
            "id",
            "difficulty",
            "semantic_sha256",
        }:
            raise ProbeSourceContractError("development smoke row schema differs")
        task_id = row["id"]
        difficulty = row["difficulty"]
        semantic_sha256 = row["semantic_sha256"]
        if type(task_id) is not int or task_id not in DEVELOPMENT_SMOKE_IDS:
            raise ProbeSourceContractError("development smoke row ID differs")
        if difficulty not in DIFFICULTY_ORDER:
            raise ProbeSourceContractError("development smoke difficulty differs")
        if not isinstance(semantic_sha256, str) or _SHA256.fullmatch(semantic_sha256) is None:
            raise ProbeSourceContractError("development smoke hash is invalid")
        task = by_id.get(task_id)
        if task is None or task.env_name != "CalculatorEnv":
            raise ProbeSourceContractError("development smoke source row is missing")
        if task.difficulty != difficulty or task_sha256(task) != semantic_sha256:
            raise ProbeSourceContractError(
                f"development smoke semantic join differs for task {task_id}"
            )
        if task_id in smoke_hashes:
            raise ProbeSourceContractError("duplicate development smoke row")
        smoke_hashes[task_id] = semantic_sha256

    if set(smoke_hashes) != set(DEVELOPMENT_SMOKE_IDS):
        raise ProbeSourceContractError("development smoke row set differs")
    return smoke_hashes, sha256_file(path)


def _category_by_environment() -> dict[str, str]:
    result: dict[str, str] = {}
    for category, environments in CATEGORY_ENVIRONMENTS:
        for environment in environments:
            if environment in result:
                raise ProbeSourceContractError(
                    f"environment belongs to multiple categories: {environment}"
                )
            result[environment] = category
    if set(result) != set(ENVIRONMENT_ID_INDEX):
        raise ProbeSourceContractError("category environment coverage differs")
    return result


def build_probe_split_assignments(
    tasks: Sequence[When2ToolTask],
    *,
    smoke_hashes: Mapping[int, str],
    policy: ProbeSplitPolicy = DEFAULT_SPLIT_POLICY,
) -> tuple[ProbeSplitAssignment, ...]:
    """Assign roles without reading any model-derived label or feature."""

    ordered = validate_probe_source_tasks(tasks, policy=policy)
    if set(smoke_hashes) != set(DEVELOPMENT_SMOKE_IDS):
        raise ProbeSourceContractError("smoke hash key set differs")
    by_id = {task.id: task for task in ordered}
    for task_id, expected_hash in smoke_hashes.items():
        if not isinstance(expected_hash, str) or _SHA256.fullmatch(expected_hash) is None:
            raise ProbeSourceContractError("smoke semantic hash is invalid")
        task = by_id.get(task_id)
        if task is None or task_sha256(task) != expected_hash:
            raise ProbeSourceContractError(f"smoke semantic hash differs for task {task_id}")

    folds = build_environment_folds(revision=DEFAULT_SOURCE.revision, policy=policy)
    if not 0 <= policy.selected_validation_fold < len(folds):
        raise ProbeSourceContractError("selected validation fold is out of range")
    fold_by_environment = {
        environment: fold_index
        for fold_index, fold in enumerate(folds)
        for environment in fold
    }
    validation_environments = set(folds[policy.selected_validation_fold])
    category_by_environment = _category_by_environment()

    assignments: list[ProbeSplitAssignment] = []
    for task in ordered:
        if task.id in smoke_hashes:
            split = DEVELOPMENT_SMOKE_SPLIT
        elif task.env_name in validation_environments:
            split = VALIDATION_SPLIT
        else:
            split = TRAIN_SPLIT
        assignments.append(
            ProbeSplitAssignment(
                task_id=task.id,
                environment=task.env_name,
                category=category_by_environment[task.env_name],
                difficulty=task.difficulty,
                environment_fold=fold_by_environment[task.env_name],
                source_semantic_sha256=task_sha256(task),
                split=split,
            )
        )

    result = tuple(assignments)
    _validate_assignment_contract(result, policy=policy)
    return result


def _validate_assignment_contract(
    assignments: Sequence[ProbeSplitAssignment],
    *,
    policy: ProbeSplitPolicy,
) -> None:
    if len(assignments) != policy.expected_rows:
        raise ProbeSourceContractError("assignment row count differs")
    ids = [assignment.task_id for assignment in assignments]
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise ProbeSourceContractError("assignments must use unique ascending IDs")
    if any(assignment.split not in SPLIT_NAMES for assignment in assignments):
        raise ProbeSourceContractError("assignment contains an unknown split")

    counts = Counter(assignment.split for assignment in assignments)
    folds = build_environment_folds(revision=DEFAULT_SOURCE.revision, policy=policy)
    if not 0 <= policy.selected_validation_fold < len(folds):
        raise ProbeSourceContractError("selected validation fold is out of range")
    validation_environments = set(folds[policy.selected_validation_fold])
    smoke_in_validation = sum(
        assignment.task_id in DEVELOPMENT_SMOKE_IDS
        and assignment.environment in validation_environments
        for assignment in assignments
    )
    expected_validation = (
        len(validation_environments) * policy.expected_rows_per_environment
        - smoke_in_validation
    )
    expected_counts = {
        TRAIN_SPLIT: policy.expected_rows
        - len(DEVELOPMENT_SMOKE_IDS)
        - expected_validation,
        VALIDATION_SPLIT: expected_validation,
        DEVELOPMENT_SMOKE_SPLIT: len(DEVELOPMENT_SMOKE_IDS),
    }
    if dict(counts) != expected_counts:
        raise ProbeSourceContractError(
            f"split counts differ: expected={expected_counts}, observed={dict(counts)}"
        )

    minimal = [assignment.minimal_json_value() for assignment in assignments]
    assignment_sha256 = sha256_bytes(canonical_json_bytes(minimal))
    if policy == DEFAULT_SPLIT_POLICY and assignment_sha256 != EXPECTED_ASSIGNMENT_SHA256:
        raise ProbeSourceContractError(
            "assignment digest differs: "
            f"expected={EXPECTED_ASSIGNMENT_SHA256}, observed={assignment_sha256}"
        )
    for split, expected_sha256 in EXPECTED_SPLIT_ID_SHA256.items():
        split_ids = [
            assignment.task_id for assignment in assignments if assignment.split == split
        ]
        observed_sha256 = sha256_bytes(canonical_json_bytes(split_ids))
        if policy == DEFAULT_SPLIT_POLICY and observed_sha256 != expected_sha256:
            raise ProbeSourceContractError(
                f"{split} ID digest differs: "
                f"expected={expected_sha256}, observed={observed_sha256}"
            )


def _split_counts(
    assignments: Sequence[ProbeSplitAssignment],
    field: str,
) -> dict[str, dict[str, int]]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for assignment in assignments:
        grouped[getattr(assignment, field)][assignment.split] += 1
    return {
        key: {
            split: grouped[key].get(split, 0)
            for split in (TRAIN_SPLIT, VALIDATION_SPLIT, DEVELOPMENT_SMOKE_SPLIT)
        }
        for key in sorted(grouped)
    }


def build_prepared_probe_split(
    tasks: Sequence[When2ToolTask],
    *,
    smoke_hashes: Mapping[int, str],
    predecessor_manifest_sha256: str,
    policy: ProbeSplitPolicy = DEFAULT_SPLIT_POLICY,
) -> PreparedProbeSplit:
    """Build a tracked contract and a raw-free ignored assignment index."""

    if _SHA256.fullmatch(predecessor_manifest_sha256) is None:
        raise ProbeSourceContractError("predecessor manifest SHA-256 is invalid")
    assignments = build_probe_split_assignments(
        tasks,
        smoke_hashes=smoke_hashes,
        policy=policy,
    )
    folds = build_environment_folds(revision=DEFAULT_SOURCE.revision, policy=policy)
    category_by_environment = _category_by_environment()
    ordered_tasks = tuple(sorted(tasks, key=lambda task: task.id))
    full_semantic_sha256 = sha256_bytes(
        canonical_json_bytes([task.to_json_value() for task in ordered_tasks])
    )
    minimal_assignments = [assignment.minimal_json_value() for assignment in assignments]
    assignment_sha256 = sha256_bytes(canonical_json_bytes(minimal_assignments))
    split_counts = Counter(assignment.split for assignment in assignments)
    split_id_sha256 = {
        split: sha256_bytes(
            canonical_json_bytes(
                [
                    assignment.task_id
                    for assignment in assignments
                    if assignment.split == split
                ]
            )
        )
        for split in SPLIT_NAMES
    }

    index_value: dict[str, Any] = {
        "assignments": [assignment.to_json_value() for assignment in assignments],
        "canonicalization": CANONICALIZATION_NAME,
        "index_version": INDEX_VERSION,
        "persistence": {
            "contains_answer": False,
            "contains_hidden_values": False,
            "contains_instruction": False,
            "contains_model_labels": False,
            "contains_prompt_or_token_arrays": False,
            "tracked_by_git": False,
        },
        "scope": SPLIT_PROTOCOL,
        "source": {
            "config": DEFAULT_SOURCE.config,
            "repo_id": DEFAULT_SOURCE.repo_id,
            "revision": DEFAULT_SOURCE.revision,
            "split": DEFAULT_SOURCE.split,
        },
        "summary": {
            "assignment_sha256": assignment_sha256,
            "full_rows_semantic_sha256": full_semantic_sha256,
            "row_count": len(assignments),
            "split_counts": {split: split_counts[split] for split in SPLIT_NAMES},
            "split_id_sha256": split_id_sha256,
        },
    }
    validate_probe_split_index(index_value, policy=policy)
    index_bytes = _pretty_json_bytes(index_value)

    ranking_by_category = {
        category: [
            {
                "environment": environment,
                "rank_sha256": environment_rank_sha256(
                    category,
                    environment,
                    revision=DEFAULT_SOURCE.revision,
                    salt=policy.salt,
                ),
            }
            for environment in sorted(
                environments,
                key=lambda item: (
                    environment_rank_sha256(
                        category,
                        item,
                        revision=DEFAULT_SOURCE.revision,
                        salt=policy.salt,
                    ),
                    item,
                ),
            )
        ]
        for category, environments in CATEGORY_ENVIRONMENTS
    }
    fold_values = [
        {
            "environments": list(fold),
            "fold_index": fold_index,
            "selected_for_validation": fold_index == policy.selected_validation_fold,
        }
        for fold_index, fold in enumerate(folds)
    ]

    manifest: dict[str, Any] = {
        "canonicalization": {
            "encoding": "UTF-8",
            "name": CANONICALIZATION_NAME,
            "terminal_lf_for_files": True,
        },
        "independent_track": {
            "artifact_namespace": INDEPENDENT_ARTIFACT_NAMESPACE,
            "development_smoke_artifacts_may_not_substitute_for_full_split": True,
            "full_900_label_and_feature_protocol_status": "not-authored",
            "assignment": {
                "assignment_sha256": assignment_sha256,
                "by_category": _split_counts(assignments, "category"),
                "by_difficulty": _split_counts(assignments, "difficulty"),
                "by_environment": _split_counts(assignments, "environment"),
                "split_counts": {split: split_counts[split] for split in SPLIT_NAMES},
                "split_id_sha256": split_id_sha256,
            },
            "environment_holdout": {
                "category_environment_map": {
                    category: list(environments)
                    for category, environments in CATEGORY_ENVIRONMENTS
                },
                "category_local_ranking": ranking_by_category,
                "delimiter": "NUL (0x00)",
                "encoding": "UTF-8",
                "folds": fold_values,
                "ordering": "ascending-lowercase-hex-digest-then-environment",
                "preimage_fields": ["salt", "revision", "category", "environment"],
                "salt": policy.salt,
                "selected_validation_fold": policy.selected_validation_fold,
            },
            "materialization_gate": {
                "binary_class_presence_required_per_fit_or_metric_split": True,
                "feature_rows_must_be_finite_and_shape_consistent": True,
                "label_and_feature_ids_must_exactly_equal_assigned_ids": True,
                "null_coverage_must_be_reported_by_split_environment_and_difficulty": True,
                "readiness_must_be_computed_not_manually_overridden": True,
            },
            "label_blind": True,
            "label_blind_definition": (
                "role assignment does not use model-derived label values; 12 rows "
                "whose labels were previously observed are quarantined as development_smoke"
            ),
            "null_policy": {
                "exclude_from_binary_fit_and_metrics": True,
                "preserve_original_split": True,
                "reassign_or_backfill": False,
                "report_coverage_after_materialization": True,
            },
            "purpose": "environment-generalization validation, not IID validation",
            "selection_role": {
                "not_an_unbiased_ood_evaluation": True,
                "reason": (
                    "validation environments may influence model and threshold selection"
                ),
                "used_for_model_selection": True,
            },
            "smoke_precedence": {
                "ids": list(DEVELOPMENT_SMOKE_IDS),
                "predecessor_manifest": {
                    "relative_path": DEFAULT_PREDECESSOR_MANIFEST_RELATIVE_PATH,
                    "sha256": predecessor_manifest_sha256,
                },
                "role": DEVELOPMENT_SMOKE_SPLIT,
                "use_for_fit_selection_or_metrics": False,
            },
        },
        "license_and_persistence": {
            "dataset_card_declaration": DEFAULT_SOURCE.declared_license,
            "project_notice": {
                "relative_path": DEFAULT_PROJECT_POLICY.notice_relative_path,
                "sha256": DEFAULT_PROJECT_POLICY.notice_sha256,
                "size_bytes": DEFAULT_PROJECT_POLICY.notice_size_bytes,
            },
            "tracked_content": "metadata-counts-hashes-and-policy-only",
            "upstream_row_tracking_policy": (
                DEFAULT_PROJECT_POLICY.upstream_row_tracking_policy
            ),
        },
        "manifest_version": MANIFEST_VERSION,
        "processed_index": {
            "default_relative_path": DEFAULT_INDEX_RELATIVE_PATH,
            "format": "pretty-json-with-terminal-lf",
            "sha256": sha256_bytes(index_bytes),
            "size_bytes": len(index_bytes),
            "tracking_policy": "forbidden",
        },
        "readiness": {
            "full_split_features_materialized": False,
            "full_split_labels_materialized": False,
            "probe_training_allowed": False,
            "reason": (
                "split assignment only; labels and features for all 900 assigned "
                "source rows are not materialized"
            ),
        },
        "reference_track": {
            "artifact_namespace": REFERENCE_ARTIFACT_NAMESPACE,
            "fixed_code_revision": REFERENCE_CODE_REVISION,
            "fixed_code_repository": "Trustworthy-ML-Lab/when2tool",
            "governed_by_this_assignment": False,
            "known_upstream_all_layer_scaler_contract_issue": True,
            "label_contract": {
                "explicit_generation_seed_in_fixed_runner": False,
                "label_generation_passes_per_split_in_fixed_pipeline": 1,
                "missing_or_backend_failed_output_is_not_a_valid_label_row": True,
                "null_label_representable": False,
                "scored_correct_direct_no_tool_answer": 0,
                "scored_non_correct_output": 1,
            },
            "name": "official_as_coded",
            "card_reported_source_test_rows": policy.source_test_rows_card_reported,
            "locally_verified_source_train_rows": policy.expected_rows,
            "validation_split": "none",
        },
        "scope": SPLIT_PROTOCOL,
        "source": {
            "card_category_evidence": {
                "path": "README.md",
                "sha256": DEFAULT_SOURCE.file("README.md").sha256,
            },
            "config": DEFAULT_SOURCE.config,
            "full_rows_semantic_sha256": full_semantic_sha256,
            "repo_id": DEFAULT_SOURCE.repo_id,
            "repo_type": DEFAULT_SOURCE.repo_type,
            "revision": DEFAULT_SOURCE.revision,
            "split": DEFAULT_SOURCE.split,
            "train_file": {
                "path": DEFAULT_SOURCE.file(
                    "single_hop/train-00000-of-00001.parquet"
                ).path,
                "sha256": DEFAULT_SOURCE.file(
                    "single_hop/train-00000-of-00001.parquet"
                ).sha256,
                "size_bytes": DEFAULT_SOURCE.file(
                    "single_hop/train-00000-of-00001.parquet"
                ).size_bytes,
            },
            "train_rows": policy.expected_rows,
        },
        "test_holdout_policy": {
            "applies_to_artifact_namespace": INDEPENDENT_ARTIFACT_NAMESPACE,
            "access_prerequisites_required": [
                "freeze-final-refit-policy",
                "freeze-layer-regularization-epoch-and-seed-policy",
                "freeze-null-and-coverage-policy",
                "freeze-temperature-and-threshold-from-validation-only",
                "author-single-controlled-test-access-protocol",
            ],
            "access_prerequisites_satisfied_in_this_stage": False,
            "card_reported_rows": policy.source_test_rows_card_reported,
            "descriptive_test_threshold_curve_must_not_select_deployment_threshold": True,
            "local_row_bytes_verified_in_this_stage": False,
            "rows_used_by_this_stage": False,
            "source_split": "test",
            "use": (
                "final evaluation only after a separate source-preparation stage and "
                "a frozen probe/evaluation protocol"
            ),
        },
        "toolchain": {
            "huggingface_hub": metadata.version("huggingface-hub"),
            "pyarrow": metadata.version("pyarrow"),
            "python_compatibility": "==3.11.*",
        },
    }
    validate_probe_split_manifest_safety(manifest)
    return PreparedProbeSplit(
        manifest=manifest,
        index_value=index_value,
        index_bytes=index_bytes,
        assignments=assignments,
    )


def validate_probe_split_index(
    value: Mapping[str, Any],
    *,
    policy: ProbeSplitPolicy = DEFAULT_SPLIT_POLICY,
) -> None:
    """Require the exact raw-free index schema and fixed-source summary."""

    if not isinstance(value, dict) or set(value) != {
        "assignments",
        "canonicalization",
        "index_version",
        "persistence",
        "scope",
        "source",
        "summary",
    }:
        raise ProbeSplitManifestError("probe split index top-level schema differs")
    if type(value["index_version"]) is not int or value["index_version"] != INDEX_VERSION:
        raise ProbeSplitManifestError("probe split index version differs")
    if value["scope"] != SPLIT_PROTOCOL or value["canonicalization"] != CANONICALIZATION_NAME:
        raise ProbeSplitManifestError("probe split index identity differs")
    persistence = value["persistence"]
    expected_persistence = {
        "contains_answer": False,
        "contains_hidden_values": False,
        "contains_instruction": False,
        "contains_model_labels": False,
        "contains_prompt_or_token_arrays": False,
        "tracked_by_git": False,
    }
    if canonical_json_bytes(persistence) != canonical_json_bytes(expected_persistence):
        raise ProbeSplitManifestError("probe split persistence contract differs")
    expected_source = {
        "config": DEFAULT_SOURCE.config,
        "repo_id": DEFAULT_SOURCE.repo_id,
        "revision": DEFAULT_SOURCE.revision,
        "split": DEFAULT_SOURCE.split,
    }
    if canonical_json_bytes(value["source"]) != canonical_json_bytes(expected_source):
        raise ProbeSplitManifestError("probe split index source identity differs")

    assignments = value["assignments"]
    if not isinstance(assignments, list) or len(assignments) != policy.expected_rows:
        raise ProbeSplitManifestError("probe split assignment rows differ")
    previous_id: int | None = None
    minimal: list[dict[str, Any]] = []
    split_ids: dict[str, list[int]] = {split: [] for split in SPLIT_NAMES}
    semantic_hashes: set[str] = set()
    folds = build_environment_folds(revision=DEFAULT_SOURCE.revision, policy=policy)
    if not 0 <= policy.selected_validation_fold < len(folds):
        raise ProbeSplitManifestError("selected validation fold is out of range")
    fold_by_environment = {
        environment: fold_index
        for fold_index, fold_environments in enumerate(folds)
        for environment in fold_environments
    }
    validation_environments = set(folds[policy.selected_validation_fold])
    for row in assignments:
        if not isinstance(row, dict) or set(row) != {
            "category",
            "difficulty",
            "environment",
            "environment_fold",
            "id",
            "source_semantic_sha256",
            "split",
        }:
            raise ProbeSplitManifestError("probe split assignment schema differs")
        task_id = row["id"]
        fold = row["environment_fold"]
        split = row["split"]
        if type(task_id) is not int or type(fold) is not int:
            raise ProbeSplitManifestError("assignment ID/fold must be exact integers")
        if previous_id is not None and task_id <= previous_id:
            raise ProbeSplitManifestError("assignment IDs must be strictly ascending")
        previous_id = task_id
        if split not in SPLIT_NAMES:
            raise ProbeSplitManifestError("assignment split differs")
        if row["difficulty"] not in DIFFICULTY_ORDER:
            raise ProbeSplitManifestError("assignment difficulty differs")
        if row["environment"] not in ENVIRONMENT_ID_INDEX:
            raise ProbeSplitManifestError("assignment environment differs")
        if row["category"] != _category_by_environment()[row["environment"]]:
            raise ProbeSplitManifestError("assignment category differs")
        if fold != fold_by_environment[row["environment"]]:
            raise ProbeSplitManifestError("assignment environment fold differs")
        expected_split = (
            DEVELOPMENT_SMOKE_SPLIT
            if task_id in DEVELOPMENT_SMOKE_IDS
            else (
                VALIDATION_SPLIT
                if row["environment"] in validation_environments
                else TRAIN_SPLIT
            )
        )
        if split != expected_split:
            raise ProbeSplitManifestError("assignment role differs from split policy")
        environment_index = ENVIRONMENT_ID_INDEX[row["environment"]]
        difficulty_code = DIFFICULTY_ID_CODE[row["difficulty"]]
        ordinal = task_id - environment_index * 10_000 - difficulty_code * 1_000
        if not 1 <= ordinal <= policy.expected_rows_per_environment_difficulty:
            raise ProbeSplitManifestError("assignment ID grammar differs")
        semantic_sha256 = row["source_semantic_sha256"]
        if not isinstance(semantic_sha256, str) or _SHA256.fullmatch(semantic_sha256) is None:
            raise ProbeSplitManifestError("assignment source hash is invalid")
        if semantic_sha256 in semantic_hashes:
            raise ProbeSplitManifestError("assignment source hashes must be unique")
        semantic_hashes.add(semantic_sha256)
        minimal.append({"id": task_id, "split": split})
        split_ids[split].append(task_id)

    summary = value["summary"]
    if not isinstance(summary, dict) or set(summary) != {
        "assignment_sha256",
        "full_rows_semantic_sha256",
        "row_count",
        "split_counts",
        "split_id_sha256",
    }:
        raise ProbeSplitManifestError("probe split summary differs")
    expected_assignment_sha256 = sha256_bytes(canonical_json_bytes(minimal))
    if summary.get("assignment_sha256") != expected_assignment_sha256:
        raise ProbeSplitManifestError("probe split assignment summary differs")
    expected_split_id_sha256 = {
        split: sha256_bytes(canonical_json_bytes(split_ids[split]))
        for split in SPLIT_NAMES
    }
    if canonical_json_bytes(summary.get("split_id_sha256")) != canonical_json_bytes(
        expected_split_id_sha256
    ):
        raise ProbeSplitManifestError("probe split ID summary differs")
    expected_split_counts = {split: len(split_ids[split]) for split in SPLIT_NAMES}
    if canonical_json_bytes(summary.get("split_counts")) != canonical_json_bytes(
        expected_split_counts
    ):
        raise ProbeSplitManifestError("probe split count summary differs")
    if type(summary.get("row_count")) is not int or summary["row_count"] != len(assignments):
        raise ProbeSplitManifestError("probe split row count differs")
    full_digest = summary.get("full_rows_semantic_sha256")
    if not isinstance(full_digest, str) or _SHA256.fullmatch(full_digest) is None:
        raise ProbeSplitManifestError("full source semantic digest is invalid")
    if policy == DEFAULT_SPLIT_POLICY:
        if expected_assignment_sha256 != EXPECTED_ASSIGNMENT_SHA256:
            raise ProbeSplitManifestError("fixed assignment digest differs")
        if full_digest != EXPECTED_FULL_ROWS_SEMANTIC_SHA256:
            raise ProbeSplitManifestError("fixed source semantic digest differs")
        if expected_split_id_sha256 != EXPECTED_SPLIT_ID_SHA256:
            raise ProbeSplitManifestError("fixed split ID digests differ")


def validate_probe_split_manifest_safety(value: Mapping[str, Any]) -> None:
    """Reject raw task/model fields from the tracked metadata manifest."""

    expected_top_level = {
        "canonicalization",
        "independent_track",
        "license_and_persistence",
        "manifest_version",
        "processed_index",
        "readiness",
        "reference_track",
        "scope",
        "source",
        "test_holdout_policy",
        "toolchain",
    }
    if not isinstance(value, dict) or set(value) != expected_top_level:
        raise ProbeSplitManifestError("probe split manifest top-level schema differs")

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            for key, nested in item.items():
                if key in _FORBIDDEN_PERSISTED_KEYS:
                    raise ProbeSplitManifestError(
                        f"forbidden raw field in probe split manifest: {key}"
                    )
                walk(nested)
        elif isinstance(item, list):
            for nested in item:
                walk(nested)

    walk(value)
    if (
        type(value.get("manifest_version")) is not int
        or value["manifest_version"] != MANIFEST_VERSION
    ):
        raise ProbeSplitManifestError("probe split manifest version differs")
    if value.get("scope") != SPLIT_PROTOCOL:
        raise ProbeSplitManifestError("probe split manifest scope differs")
    independent = value.get("independent_track")
    reference = value.get("reference_track")
    readiness = value.get("readiness")
    processed_index = value.get("processed_index")
    test_policy = value.get("test_holdout_policy")
    if not all(
        isinstance(item, dict)
        for item in (independent, reference, readiness, processed_index, test_policy)
    ):
        raise ProbeSplitManifestError("probe split manifest contract sections differ")
    if independent.get("artifact_namespace") != INDEPENDENT_ARTIFACT_NAMESPACE:
        raise ProbeSplitManifestError("independent artifact namespace differs")
    if reference.get("artifact_namespace") != REFERENCE_ARTIFACT_NAMESPACE:
        raise ProbeSplitManifestError("reference artifact namespace differs")
    if reference.get("fixed_code_revision") != REFERENCE_CODE_REVISION:
        raise ProbeSplitManifestError("reference code revision differs")
    if type(readiness.get("probe_training_allowed")) is not bool:
        raise ProbeSplitManifestError("probe readiness must be an exact boolean")
    if readiness["probe_training_allowed"]:
        raise ProbeSplitManifestError("split-only manifest cannot allow probe training")
    if processed_index.get("tracking_policy") != "forbidden":
        raise ProbeSplitManifestError("processed index tracking policy differs")
    if type(test_policy.get("rows_used_by_this_stage")) is not bool:
        raise ProbeSplitManifestError("test-row usage must be an exact boolean")
    if test_policy["rows_used_by_this_stage"]:
        raise ProbeSplitManifestError("split authoring must not use test rows")


def assert_probe_split_manifest_matches(
    path: Path,
    actual: Mapping[str, Any],
) -> None:
    """Compare canonical bytes so JSON bool/int drift cannot compare equal."""

    if not path.is_file():
        raise ProbeSplitManifestError(f"tracked probe split manifest is missing: {path}")
    try:
        expected = strict_json_loads(path.read_text(encoding="utf-8"), context=str(path))
    except Exception as error:
        raise ProbeSplitManifestError(f"tracked probe split manifest is invalid: {error}") from error
    if canonical_json_bytes(expected) != canonical_json_bytes(actual):
        raise ProbeSplitManifestError(
            "tracked probe split manifest differs: "
            f"expected={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual={sha256_bytes(canonical_json_bytes(actual))}"
        )


def write_probe_split_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    validate_probe_split_manifest_safety(manifest)
    write_manifest_atomic(path, manifest)


def _require_distinct_manifest_and_index_paths(
    manifest_path: Path,
    index_path: Path,
) -> None:
    if manifest_path.resolve() == index_path.resolve():
        raise ProbeSplitManifestError(
            "tracked manifest and ignored index paths must be distinct"
        )


def prepare_probe_split_index(
    prepared: PreparedProbeSplit,
    *,
    manifest_path: Path,
    index_path: Path,
) -> None:
    """Verify the tracked contract before atomically writing the ignored index."""

    _require_distinct_manifest_and_index_paths(manifest_path, index_path)
    assert_probe_split_manifest_matches(manifest_path, prepared.manifest)
    write_manifest_atomic(index_path, prepared.index_value)
    if index_path.read_bytes() != prepared.index_bytes:
        raise ProbeSplitManifestError("written probe split index bytes differ")


def verify_probe_split_index_file(
    prepared: PreparedProbeSplit,
    *,
    manifest_path: Path,
    index_path: Path,
) -> None:
    """Verify source-derived contract and ignored index without mutating them."""

    _require_distinct_manifest_and_index_paths(manifest_path, index_path)
    assert_probe_split_manifest_matches(manifest_path, prepared.manifest)
    if not index_path.is_file():
        raise ProbeSplitManifestError(f"probe split index is missing: {index_path}")
    observed = index_path.read_bytes()
    if observed != prepared.index_bytes:
        raise ProbeSplitManifestError(
            "probe split index differs: "
            f"expected={sha256_bytes(prepared.index_bytes)}, "
            f"observed={sha256_bytes(observed)}"
        )
