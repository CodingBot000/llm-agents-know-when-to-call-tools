"""Strict local parsing and deterministic selection for When2Tool."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


DIFFICULTY_ORDER = ("easy", "medium", "hard")
EXPECTED_ARROW_SCHEMA = (
    ("id", "int64"),
    ("difficulty", "string"),
    ("multi_step", "bool"),
    ("instruction", "string"),
    ("env_name", "string"),
    ("tools", "string"),
    ("parameters", "string"),
    ("answer", "string"),
    ("steps", "string"),
    ("tags", "string"),
)
JSON_STRING_COLUMNS = ("tools", "parameters", "steps", "tags")
CALCULATOR_ENVIRONMENT = "CalculatorEnv"
CALCULATOR_TOOLS = (
    "evaluate_expression",
    "get_last_result",
    "clear_last_result",
)
CALCULATOR_TAGS = ("calculator", "single_round")
CANONICALIZATION_NAME = "project-json-v1"


class DatasetValidationError(ValueError):
    """Base error for source rows that violate the dataset contract."""


class SchemaValidationError(DatasetValidationError):
    """The Arrow table shape, field types, or nullability is invalid."""


class RowValidationError(DatasetValidationError):
    """A row cannot be decoded into the strict task representation."""


class SelectionValidationError(DatasetValidationError):
    """The deterministic smoke selection cannot be produced safely."""


@dataclass(frozen=True, slots=True)
class When2ToolTask:
    """A decoded When2Tool row with JSON-string columns made explicit."""

    id: int
    difficulty: str
    multi_step: bool
    instruction: str
    env_name: str
    tools: tuple[str, ...]
    parameters: Mapping[str, Any]
    answer: str
    steps: tuple[Any, ...]
    tags: tuple[str, ...]

    def to_json_value(self) -> dict[str, Any]:
        """Return the normalized JSON value used by downstream artifacts."""

        return {
            "id": self.id,
            "difficulty": self.difficulty,
            "multi_step": self.multi_step,
            "instruction": self.instruction,
            "env_name": self.env_name,
            "tools": list(self.tools),
            "parameters": dict(self.parameters),
            "answer": self.answer,
            "steps": list(self.steps),
            "tags": list(self.tags),
        }


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize a JSON-compatible value with the project v1 contract."""

    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise DatasetValidationError(f"value is not canonical JSON: {error}") from error
    return text.encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def task_sha256(task: When2ToolTask) -> str:
    return sha256_bytes(canonical_json_bytes(task.to_json_value()))


def strict_json_loads(value: str, *, context: str) -> Any:
    """Decode JSON while rejecting duplicate keys and non-finite numbers."""

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        decoded: dict[str, Any] = {}
        for key, item in pairs:
            if key in decoded:
                raise ValueError(f"duplicate object key: {key}")
            decoded[key] = item
        return decoded

    def reject_constant(constant: str) -> Any:
        raise ValueError(f"non-finite constant: {constant}")

    def finite_float(raw: str) -> float:
        decoded = float(raw)
        if not math.isfinite(decoded):
            raise ValueError(f"non-finite float: {raw}")
        return decoded

    try:
        return json.loads(
            value,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
            parse_float=finite_float,
        )
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise RowValidationError(f"{context} is not strict JSON: {error}") from error


def decode_row(raw: Mapping[str, Any], *, row_index: int) -> When2ToolTask:
    """Decode one row without executing or evaluating any source string."""

    context = f"row {row_index}"
    expected_names = tuple(name for name, _ in EXPECTED_ARROW_SCHEMA)
    if set(raw) != set(expected_names):
        missing = sorted(set(expected_names) - set(raw))
        extra = sorted(set(raw) - set(expected_names))
        raise RowValidationError(
            f"{context} fields mismatch: missing={missing}, extra={extra}"
        )

    task_id = raw["id"]
    if type(task_id) is not int:
        raise RowValidationError(f"{context}.id must be an int, not {type(task_id).__name__}")

    difficulty = raw["difficulty"]
    if difficulty not in DIFFICULTY_ORDER:
        raise RowValidationError(
            f"{context}.difficulty must be one of {DIFFICULTY_ORDER}, got {difficulty!r}"
        )

    multi_step = raw["multi_step"]
    if type(multi_step) is not bool:
        raise RowValidationError(
            f"{context}.multi_step must be a bool, not {type(multi_step).__name__}"
        )

    string_values: dict[str, str] = {}
    for name in ("instruction", "env_name", "answer"):
        value = raw[name]
        if not isinstance(value, str) or not value:
            raise RowValidationError(f"{context}.{name} must be a non-empty string")
        string_values[name] = value

    decoded_json: dict[str, Any] = {}
    for name in JSON_STRING_COLUMNS:
        encoded = raw[name]
        if not isinstance(encoded, str):
            raise RowValidationError(f"{context}.{name} must be a JSON string column")
        decoded_json[name] = strict_json_loads(
            encoded,
            context=f"{context}.{name}",
        )

    tools = decoded_json["tools"]
    if not isinstance(tools, list) or not all(isinstance(item, str) for item in tools):
        raise RowValidationError(f"{context}.tools must decode to a list of strings")

    parameters = decoded_json["parameters"]
    if not isinstance(parameters, dict):
        raise RowValidationError(f"{context}.parameters must decode to an object")

    steps = decoded_json["steps"]
    if not isinstance(steps, list):
        raise RowValidationError(f"{context}.steps must decode to a list")

    tags = decoded_json["tags"]
    if not isinstance(tags, list) or not all(isinstance(item, str) for item in tags):
        raise RowValidationError(f"{context}.tags must decode to a list of strings")

    return When2ToolTask(
        id=task_id,
        difficulty=difficulty,
        multi_step=multi_step,
        instruction=string_values["instruction"],
        env_name=string_values["env_name"],
        tools=tuple(tools),
        parameters=parameters,
        answer=string_values["answer"],
        steps=tuple(steps),
        tags=tuple(tags),
    )


def validate_arrow_schema(schema: Any) -> None:
    """Require the exact ten ordered Arrow fields used by the pinned shard."""

    observed = tuple((field.name, str(field.type)) for field in schema)
    if observed != EXPECTED_ARROW_SCHEMA:
        raise SchemaValidationError(
            f"Arrow schema mismatch: expected={EXPECTED_ARROW_SCHEMA}, observed={observed}"
        )


def validate_source_tasks(
    tasks: Sequence[When2ToolTask],
    *,
    expected_rows: int,
) -> None:
    """Validate dataset-wide invariants before selecting a subset."""

    if len(tasks) != expected_rows:
        raise RowValidationError(
            f"row count mismatch: expected={expected_rows}, observed={len(tasks)}"
        )

    ids = [task.id for task in tasks]
    if len(ids) != len(set(ids)):
        duplicates = sorted(
            task_id for task_id, count in Counter(ids).items() if count > 1
        )
        raise RowValidationError(f"duplicate task IDs: {duplicates}")

    multi_step_ids = [task.id for task in tasks if task.multi_step]
    if multi_step_ids:
        raise RowValidationError(
            f"single_hop source contains multi_step rows: {multi_step_ids[:10]}"
        )

    expected_per_difficulty, remainder = divmod(expected_rows, len(DIFFICULTY_ORDER))
    if remainder:
        raise RowValidationError(
            f"expected_rows must divide evenly across difficulties: {expected_rows}"
        )
    observed_difficulties = Counter(task.difficulty for task in tasks)
    expected_difficulties = {
        difficulty: expected_per_difficulty for difficulty in DIFFICULTY_ORDER
    }
    if dict(observed_difficulties) != expected_difficulties:
        raise RowValidationError(
            "difficulty distribution mismatch: "
            f"expected={expected_difficulties}, observed={dict(observed_difficulties)}"
        )


def load_tasks_from_parquet(
    path: Path,
    *,
    expected_rows: int,
) -> tuple[When2ToolTask, ...]:
    """Read a local Parquet shard and validate every row."""

    import pyarrow.parquet as parquet

    table = parquet.read_table(path)
    validate_arrow_schema(table.schema)
    if table.num_columns != len(EXPECTED_ARROW_SCHEMA):
        raise SchemaValidationError(
            f"column count mismatch: expected={len(EXPECTED_ARROW_SCHEMA)}, "
            f"observed={table.num_columns}"
        )

    null_counts = {
        name: table.column(name).null_count for name, _ in EXPECTED_ARROW_SCHEMA
    }
    if any(null_counts.values()):
        raise SchemaValidationError(f"null values are not allowed: {null_counts}")

    tasks = tuple(
        decode_row(raw, row_index=index)
        for index, raw in enumerate(table.to_pylist())
    )
    validate_source_tasks(tasks, expected_rows=expected_rows)
    return tasks


def select_calculator_smoke(
    tasks: Sequence[When2ToolTask],
    *,
    expected_per_difficulty: int,
    selected_per_difficulty: int,
) -> tuple[When2ToolTask, ...]:
    """Select the first numeric IDs per difficulty, independent of row order."""

    grouped: dict[str, list[When2ToolTask]] = defaultdict(list)
    for task in tasks:
        if task.env_name == CALCULATOR_ENVIRONMENT:
            grouped[task.difficulty].append(task)

    observed_counts = {
        difficulty: len(grouped[difficulty]) for difficulty in DIFFICULTY_ORDER
    }
    expected_counts = {
        difficulty: expected_per_difficulty for difficulty in DIFFICULTY_ORDER
    }
    if observed_counts != expected_counts:
        raise SelectionValidationError(
            "Calculator difficulty distribution mismatch: "
            f"expected={expected_counts}, observed={observed_counts}"
        )

    for task in (task for group in grouped.values() for task in group):
        if task.multi_step:
            raise SelectionValidationError(f"Calculator task {task.id} is multi_step")
        if task.tools != CALCULATOR_TOOLS:
            raise SelectionValidationError(
                f"Calculator task {task.id} has unexpected tools: {task.tools}"
            )
        if dict(task.parameters) != {}:
            raise SelectionValidationError(
                f"Calculator task {task.id} has unexpected parameters"
            )
        if task.steps != ():
            raise SelectionValidationError(
                f"Calculator task {task.id} has unexpected steps"
            )
        if task.tags != CALCULATOR_TAGS:
            raise SelectionValidationError(
                f"Calculator task {task.id} has unexpected tags: {task.tags}"
            )

    selected: list[When2ToolTask] = []
    for difficulty in DIFFICULTY_ORDER:
        ordered = sorted(grouped[difficulty], key=lambda task: task.id)
        selected.extend(ordered[:selected_per_difficulty])

    selected.sort(key=lambda task: task.id)
    expected_total = selected_per_difficulty * len(DIFFICULTY_ORDER)
    if len(selected) != expected_total:
        raise SelectionValidationError(
            f"selection count mismatch: expected={expected_total}, observed={len(selected)}"
        )
    return tuple(selected)
