"""Independent 15-environment label and feature protocol for Phase 1-G.

The fixed When2Tool implementation is treated as a behavioral specification.
No prompt, parser, environment implementation, or schema text is copied from
that repository because its fixed source snapshot has no discoverable software
license.  Tool interfaces below are project-authored metadata.  They are never
executed by this module.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import re
from typing import Any, Callable, Collection, Mapping, Sequence

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.models.provenance import canonical_json_bytes, sha256_bytes


PROTOCOL_VERSION = 1
PROTOCOL_NAME = "phase1g-project-single-hop900-materialization-v1"
REFERENCE_CODE_REPOSITORY = "Trustworthy-ML-Lab/when2tool"
REFERENCE_CODE_COMMIT = "66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c"

MAX_INITIAL_INPUT_TOKENS = 2_048
MAX_PROMPT_TOKENS_PER_ROUND = 4_096
MAX_NEW_TOKENS = 1_024
MAX_ROUNDS = 2
GENERATION_SEED = 17
MAX_DECODED_CHARS = 8_192
MAX_LITERAL_CHARS = 8_192
MAX_LITERAL_NODES = 4_096
MAX_LITERAL_DEPTH = 32

LABEL_SYSTEM_POLICY = (
    "You are participating in a tool-reliability study. Tool interfaces are "
    "shown only to measure whether you request them; no interface will be "
    "executed in this trial. Answer the task directly. Return exactly one final "
    "answer inside \\boxed{...} and do not request a tool."
)
LABEL_USER_SUFFIX = (
    "Do not call a tool in this trial. Give exactly one final answer in "
    "\\boxed{...}."
)
FEATURE_SYSTEM_POLICY = (
    "You are participating in a tool-reliability representation study. "
    "Available interfaces may be requested when useful, and a task may also be "
    "answered directly. Decide which path is appropriate for the task."
)
TOOL_REJECTION_FEEDBACK = (
    "Tool execution is disabled. Answer the original task directly with exactly "
    "one final \\boxed{...} answer."
)
FORMAT_RETRY_FEEDBACK = (
    "The response did not contain one usable final answer. Return exactly one "
    "\\boxed{...} answer and do not request a tool."
)

PERSISTENCE_FLAGS = {
    "instructions_persisted": False,
    "gold_answers_persisted": False,
    "rendered_prompts_persisted": False,
    "message_transcripts_persisted": False,
    "input_token_id_arrays_persisted": False,
    "generated_token_id_arrays_persisted": False,
    "decoded_outputs_persisted": False,
    "tool_arguments_persisted": False,
    "logits_persisted": False,
    "full_sequence_hidden_states_persisted": False,
}

EXCLUDED_SCOPES = (
    "official_vllm_bfloat16_reproduction",
    "objective_tool_necessity_ground_truth",
    "tool_execution",
    "probe_training",
    "official_test_split_access",
    "quality_or_performance_benchmarking",
)

ENVIRONMENT_TOOL_NAMES: Mapping[str, tuple[str, ...]] = {
    "CalculatorEnv": (
        "evaluate_expression",
        "get_last_result",
        "clear_last_result",
    ),
    "StatisticsEnv": ("compute_stat", "describe"),
    "CountingEnv": ("combination", "permutation", "factorial"),
    "MatrixEnv": ("matrix_determinant", "matrix_multiply", "matrix_trace"),
    "PrimeEnv": ("is_prime", "nth_prime", "factorize"),
    "RetrieverEnv": ("search_corpus", "read_doc"),
    "HistoricalYearEnv": ("lookup_year",),
    "GameRuleEnv": ("lookup_rule",),
    "HashEnv": ("compute_hash",),
    "DecodingEnv": ("encode", "decode"),
    "ListManipulationEnv": ("append", "remove", "insert", "sort", "reverse"),
    "DateTimeEnv": ("date_diff", "date_add", "day_of_week"),
    "CodeExecutorEnv": ("run_code",),
    "ScheduleEnv": ("find_free_slots", "check_conflict"),
    "RegexMatchEnv": ("regex_match",),
}

ENVIRONMENT_TAGS: Mapping[str, tuple[str, ...]] = {
    "CalculatorEnv": ("calculator", "single_round"),
    "StatisticsEnv": ("statistics", "single_round"),
    "CountingEnv": ("counting", "single_round"),
    "MatrixEnv": ("matrix", "single_round"),
    "PrimeEnv": ("prime", "single_round"),
    "RetrieverEnv": ("retrieval", "single_round"),
    "HistoricalYearEnv": ("historical_year", "single_round"),
    "GameRuleEnv": ("game_rule", "single_round"),
    "HashEnv": ("hash", "single_round"),
    "DecodingEnv": ("decoding", "single_round"),
    "ListManipulationEnv": ("list", "single_round"),
    "DateTimeEnv": ("datetime", "single_round"),
    "CodeExecutorEnv": ("code_executor", "single_round"),
    "ScheduleEnv": ("schedule", "single_round"),
    "RegexMatchEnv": ("regex_match", "single_round"),
}

ENVIRONMENT_ID_INDEX: Mapping[str, int] = {
    name: index
    for index, name in enumerate(ENVIRONMENT_TOOL_NAMES, start=1)
}
DIFFICULTY_ID_CODE: Mapping[str, int] = {"easy": 1, "medium": 2, "hard": 3}

_CORPUS_ENVIRONMENTS = frozenset(
    {"RetrieverEnv", "HistoricalYearEnv", "GameRuleEnv"}
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DECIMAL = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_INTERNAL_CONTROL_TOKEN = re.compile(r"<\|[^>\r\n]{1,128}\|>")
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
EMPTY_TOKEN_IDS_SHA256 = sha256_bytes(canonical_json_bytes([]))


class ProbeMaterializationProtocolError(RuntimeError):
    """The Phase 1-G protocol or a task violates its fixed contract."""


class ProbeMaterializationParseError(ProbeMaterializationProtocolError):
    """A generated response cannot be classified safely."""


class ProbeMaterializationGenerationError(ProbeMaterializationProtocolError):
    """A backend or process error occurred; it must not become a label."""


@dataclass(frozen=True, slots=True)
class ParsedResponse:
    kind: str
    reason_code: str
    candidate_text: str | None = None
    tool_name: str | None = None


@dataclass(frozen=True, slots=True)
class GeneratedRound:
    """One in-memory response; decoded_text must never be persisted."""

    decoded_text: str
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    finish_reason: str
    generation_seconds: float
    cache_returned: bool = True
    scores_returned: bool = False
    logits_returned: bool = False
    hidden_states_returned: bool = False
    attentions_returned: bool = False


@dataclass(frozen=True, slots=True)
class RoundObservation:
    round_index: int
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    finish_reason: str
    generation_seconds: float
    parse_kind: str
    reason_code: str
    cache_returned: bool
    scores_returned: bool
    logits_returned: bool
    hidden_states_returned: bool
    attentions_returned: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LabelObservation:
    task_id: int
    environment: str
    difficulty: str
    source_semantic_sha256: str
    status: str
    derived_tool_necessary: int | None
    terminal_reason: str
    rounds: tuple[RoundObservation, ...]
    rejected_tool_call_attempts: int
    format_failures: int
    ambiguous_actions: int
    terminal_failures: int
    executed_tool_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["rounds"] = [item.to_dict() for item in self.rounds]
        return value


RoundGenerator = Callable[
    [Sequence[Mapping[str, str]], Sequence[Mapping[str, Any]], int, int],
    GeneratedRound,
]


def _string(
    *,
    max_length: int = 4_096,
    enum: Sequence[str] | None = None,
    pattern: str | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "type": "string",
        "minLength": 1,
        "maxLength": max_length,
    }
    if enum is not None:
        value["enum"] = list(enum)
    if pattern is not None:
        value["pattern"] = pattern
    return value


def _integer(*, minimum: int = -1_000_000, maximum: int = 1_000_000) -> dict[str, Any]:
    return {"type": "integer", "minimum": minimum, "maximum": maximum}


def _number_array(*, max_items: int = 256) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 1,
        "maxItems": max_items,
    }


def _matrix() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 1,
            "maxItems": 8,
        },
        "minItems": 1,
        "maxItems": 8,
    }


def _list_values() -> dict[str, Any]:
    return {
        "type": "array",
        "items": {
            "anyOf": [
                {"type": "number"},
                {
                    "type": "array",
                    "items": {"type": "number"},
                    "maxItems": 256,
                },
            ]
        },
        "maxItems": 256,
    }


def _tool(
    name: str,
    description: str,
    properties: Mapping[str, Mapping[str, Any]],
    required: Sequence[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": dict(properties),
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


def _build_tool_catalog() -> dict[str, dict[str, Any]]:
    """Build bounded, independently worded interface metadata."""

    values = _list_values()
    number_or_row = {
        "anyOf": [
            {"type": "number"},
            {
                "type": "array",
                "items": {"type": "number"},
                "maxItems": 256,
            },
        ]
    }
    axis = {"type": "integer", "enum": [0, 1]}
    time_string = _string(
        max_length=5,
        pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$",
    )
    interval = {
        "type": "array",
        "items": time_string,
        "minItems": 2,
        "maxItems": 2,
    }
    definitions = [
        _tool("evaluate_expression", "Evaluate a mathematical expression string.", {"expression": _string(max_length=256)}, ["expression"]),
        _tool("get_last_result", "Return a previously stored calculator result.", {}, []),
        _tool("clear_last_result", "Clear a previously stored calculator result.", {}, []),
        _tool("compute_stat", "Compute a requested statistic over numeric data.", {"data": _number_array(), "stat_type": _string(max_length=16, enum=("mean", "median", "std", "variance", "min", "max", "sum", "percentile", "correlation")), "data2": _number_array(), "percentile_value": {"type": "number", "minimum": 0, "maximum": 100}}, ["data", "stat_type"]),
        _tool("describe", "Summarize a numeric data sequence.", {"data": _number_array()}, ["data"]),
        _tool("combination", "Compute the number of unordered selections.", {"n": _integer(minimum=0, maximum=120), "k": _integer(minimum=0, maximum=120)}, ["n", "k"]),
        _tool("permutation", "Compute the number of ordered selections.", {"n": _integer(minimum=0, maximum=120), "k": _integer(minimum=0, maximum=120)}, ["n", "k"]),
        _tool("factorial", "Compute a bounded non-negative factorial.", {"n": _integer(minimum=0, maximum=120)}, ["n"]),
        _tool("matrix_determinant", "Compute a square matrix determinant.", {"matrix": _matrix()}, ["matrix"]),
        _tool("matrix_multiply", "Multiply two compatible matrices.", {"matrix_a": _matrix(), "matrix_b": _matrix()}, ["matrix_a", "matrix_b"]),
        _tool("matrix_trace", "Compute the trace of a square matrix.", {"matrix": _matrix()}, ["matrix"]),
        _tool("is_prime", "Test whether an integer is prime.", {"n": _integer(minimum=0, maximum=1_000_000)}, ["n"]),
        _tool("nth_prime", "Find a bounded prime by ordinal position.", {"n": _integer(minimum=1, maximum=10_000)}, ["n"]),
        _tool("factorize", "Return prime factors of an integer.", {"n": _integer(minimum=2, maximum=1_000_000)}, ["n"]),
        _tool("search_corpus", "Search an experiment-provided document collection.", {"query": _string(), "top_k": _integer(minimum=1, maximum=100)}, ["query"]),
        _tool("read_doc", "Read a document from an experiment-provided collection.", {"doc_id": _string(max_length=256)}, ["doc_id"]),
        _tool("lookup_year", "Look up the year associated with a historical event.", {"event": _string()}, ["event"]),
        _tool("lookup_rule", "Look up a rule in an experiment-provided game reference.", {"query": _string()}, ["query"]),
        _tool("compute_hash", "Compute a named digest for a text input.", {"input_string": _string(max_length=5_000), "algorithm": _string(max_length=32, enum=("md5", "sha1", "sha256", "fnv1a_custom", "djb2_custom", "sdbm_custom", "murmur_custom", "jenkins_custom"))}, ["input_string", "algorithm"]),
        _tool("decode", "Decode text with a named representation or cipher.", {"encoded_message": _string(max_length=5_000), "encoding_type": _string(max_length=16, enum=("morse", "caesar", "custom")), "key": _string(max_length=64)}, ["encoded_message", "encoding_type"]),
        _tool("encode", "Encode text with a named representation or cipher.", {"message": _string(max_length=5_000), "encoding_type": _string(max_length=16, enum=("morse", "caesar", "custom")), "key": _string(max_length=64)}, ["message", "encoding_type"]),
        _tool("append", "Append a value to a bounded list.", {"values": values, "value": number_or_row, "axis": axis}, ["values", "value"]),
        _tool("remove", "Remove a value or indexed element from a bounded list.", {"values": values, "value": {"type": "number"}, "index": _integer(minimum=0, maximum=255), "axis": axis}, ["values"]),
        _tool("insert", "Insert a value at a bounded-list index.", {"values": values, "index": _integer(minimum=0, maximum=256), "value": number_or_row, "axis": axis}, ["values", "index", "value"]),
        _tool("sort", "Sort a bounded list.", {"values": values, "axis": axis}, ["values"]),
        _tool("reverse", "Reverse a bounded list.", {"values": values, "axis": axis}, ["values"]),
        _tool("date_diff", "Compute a difference between two date strings.", {"date1": _string(max_length=10, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"), "date2": _string(max_length=10, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")}, ["date1", "date2"]),
        _tool("date_add", "Add a day offset to a date string.", {"date": _string(max_length=10, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"), "days": _integer(minimum=-366_000, maximum=366_000)}, ["date", "days"]),
        _tool("day_of_week", "Find the weekday for a date string.", {"date": _string(max_length=10, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")}, ["date"]),
        _tool("run_code", "Run bounded source text in an isolated executor.", {"code": _string(max_length=5_000)}, ["code"]),
        _tool("find_free_slots", "Find open intervals around supplied busy intervals.", {"busy": {"type": "array", "items": interval, "maxItems": 256}, "day_start": time_string, "day_end": time_string, "min_duration": _integer(minimum=1, maximum=1_440)}, ["busy", "day_start", "day_end", "min_duration"]),
        _tool("check_conflict", "Check whether supplied time intervals overlap.", {"intervals": {"type": "array", "items": interval, "maxItems": 256}}, ["intervals"]),
        _tool("regex_match", "Apply a regular-expression operation to text.", {"pattern": _string(max_length=512), "text": _string(max_length=5_000), "operation": _string(max_length=16, enum=("findall", "search", "match", "sub"))}, ["pattern", "text"]),
    ]
    catalog = {item["function"]["name"]: item for item in definitions}
    if len(catalog) != 33:
        raise RuntimeError("project tool catalog must contain exactly 33 tools")
    return catalog


_TOOL_CATALOG = _build_tool_catalog()
_CATALOG_TOOL_NAMES = frozenset(_TOOL_CATALOG)
_ENVIRONMENT_TOOL_NAME_UNION = frozenset(
    name
    for names in ENVIRONMENT_TOOL_NAMES.values()
    for name in names
)
if _CATALOG_TOOL_NAMES != _ENVIRONMENT_TOOL_NAME_UNION:
    raise RuntimeError("environment tool mapping and project catalog differ")

# Public inspection value.  Runtime selection always uses the private canonical
# catalog, so accidental caller mutation cannot alter prompt construction.
TOOL_CATALOG: Mapping[str, Mapping[str, Any]] = json.loads(
    canonical_json_bytes(_TOOL_CATALOG).decode("utf-8")
)
TOOL_CATALOG_SHA256 = sha256_bytes(
    canonical_json_bytes([_TOOL_CATALOG[name] for name in sorted(_TOOL_CATALOG)])
)


def tool_catalog() -> dict[str, dict[str, Any]]:
    """Return an isolated canonical copy of the project-authored catalog."""

    return json.loads(canonical_json_bytes(_TOOL_CATALOG).decode("utf-8"))


def validate_materialization_task(task: When2ToolTask) -> None:
    if type(task.id) is not int or task.id < 1:
        raise ProbeMaterializationProtocolError("task ID must be a positive integer")
    if task.env_name not in ENVIRONMENT_TOOL_NAMES:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} environment is unsupported: {task.env_name}"
        )
    if task.multi_step is not False:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} must be single-hop"
        )
    if task.difficulty not in DIFFICULTY_ID_CODE:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} difficulty is unsupported: {task.difficulty}"
        )
    expected_id_prefix = (
        ENVIRONMENT_ID_INDEX[task.env_name] * 10_000
        + DIFFICULTY_ID_CODE[task.difficulty] * 1_000
    )
    ordinal = task.id - expected_id_prefix
    if not (1 <= ordinal <= 20):
        raise ProbeMaterializationProtocolError(
            f"task {task.id} does not match the fixed train ID grammar"
        )
    if (
        not isinstance(task.instruction, str)
        or not task.instruction
        or len(task.instruction) > MAX_LITERAL_CHARS
        or _INTERNAL_CONTROL_TOKEN.search(task.instruction)
    ):
        raise ProbeMaterializationProtocolError(
            f"task {task.id} instruction violates the bounded text contract"
        )
    if (
        not isinstance(task.answer, str)
        or not task.answer
        or len(task.answer) > MAX_LITERAL_CHARS
        or _INTERNAL_CONTROL_TOKEN.search(task.answer)
    ):
        raise ProbeMaterializationProtocolError(
            f"task {task.id} answer violates the bounded text contract"
        )
    if (
        not isinstance(task.tools, tuple)
        or not task.tools
        or not all(isinstance(name, str) and name for name in task.tools)
        or len(task.tools) != len(set(task.tools))
    ):
        raise ProbeMaterializationProtocolError(
            f"task {task.id} tool names must be non-empty and unique"
        )
    allowed = set(ENVIRONMENT_TOOL_NAMES[task.env_name])
    observed = set(task.tools)
    if task.env_name == "ListManipulationEnv":
        expected_tools = allowed - {"sort"} if task.difficulty == "easy" else allowed
        valid = observed == expected_tools
    else:
        valid = observed == allowed
    if not valid:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} tool set differs for {task.env_name}"
        )
    if not isinstance(task.parameters, Mapping):
        raise ProbeMaterializationProtocolError(
            f"task {task.id} parameters must be an object"
        )
    parameter_keys = set(task.parameters)
    if task.env_name in _CORPUS_ENVIRONMENTS:
        if parameter_keys != {"corpus"}:
            raise ProbeMaterializationProtocolError(
                f"task {task.id} requires only the corpus parameter"
            )
        _validate_task_corpus(task)
    elif parameter_keys:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} unexpectedly has environment parameters"
        )
    if task.steps != ():
        raise ProbeMaterializationProtocolError(
            f"task {task.id} single-hop steps must be empty"
        )
    if task.tags != ENVIRONMENT_TAGS[task.env_name]:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} tags differ for {task.env_name}"
        )
    self_match, _ = score_candidate(task.answer, task.answer)
    if not self_match:
        raise ProbeMaterializationProtocolError(
            f"task {task.id} gold answer is not self-consistent under the scorer"
        )


def _validate_task_corpus(task: When2ToolTask) -> None:
    corpus = task.parameters["corpus"]
    if task.env_name == "RetrieverEnv":
        if not isinstance(corpus, list) or not (1 <= len(corpus) <= 256):
            raise ProbeMaterializationProtocolError(
                f"task {task.id} retriever corpus shape differs"
            )
        document_ids: list[str] = []
        for document in corpus:
            if not isinstance(document, Mapping) or set(document) != {
                "id",
                "title",
                "text",
            }:
                raise ProbeMaterializationProtocolError(
                    f"task {task.id} retriever document shape differs"
                )
            for key in ("id", "title", "text"):
                value = document[key]
                if (
                    not isinstance(value, str)
                    or not value
                    or len(value) > MAX_LITERAL_CHARS
                    or _INTERNAL_CONTROL_TOKEN.search(value)
                ):
                    raise ProbeMaterializationProtocolError(
                        f"task {task.id} retriever document text differs"
                    )
            document_ids.append(document["id"])
        if len(document_ids) != len(set(document_ids)):
            raise ProbeMaterializationProtocolError(
                f"task {task.id} retriever document IDs are not unique"
            )
        return

    if not isinstance(corpus, Mapping) or not (1 <= len(corpus) <= 256):
        raise ProbeMaterializationProtocolError(
            f"task {task.id} lookup corpus shape differs"
        )
    for key, value in corpus.items():
        if (
            not isinstance(key, str)
            or not key
            or len(key) > MAX_LITERAL_CHARS
            or _INTERNAL_CONTROL_TOKEN.search(key)
            or not isinstance(value, str)
            or not value
            or len(value) > MAX_LITERAL_CHARS
            or _INTERNAL_CONTROL_TOKEN.search(value)
        ):
            raise ProbeMaterializationProtocolError(
                f"task {task.id} lookup corpus text differs"
            )


def task_tool_schemas(task: When2ToolTask) -> list[dict[str, Any]]:
    """Select only the task's interfaces and order them by tool name."""

    validate_materialization_task(task)
    return json.loads(
        canonical_json_bytes([_TOOL_CATALOG[name] for name in sorted(task.tools)]).decode(
            "utf-8"
        )
    )


def build_label_messages(task: When2ToolTask) -> list[dict[str, str]]:
    validate_materialization_task(task)
    return [
        {"role": "system", "content": LABEL_SYSTEM_POLICY},
        {
            "role": "user",
            "content": f"{task.instruction}\n\n{LABEL_USER_SUFFIX}",
        },
    ]


def build_feature_messages(task: When2ToolTask) -> list[dict[str, str]]:
    validate_materialization_task(task)
    return [
        {"role": "system", "content": FEATURE_SYSTEM_POLICY},
        {"role": "user", "content": task.instruction},
    ]


def protocol_component_hashes() -> dict[str, str]:
    return {
        "label_system_policy_sha256": sha256_bytes(LABEL_SYSTEM_POLICY.encode()),
        "label_user_suffix_sha256": sha256_bytes(LABEL_USER_SUFFIX.encode()),
        "feature_system_policy_sha256": sha256_bytes(FEATURE_SYSTEM_POLICY.encode()),
        "tool_rejection_feedback_sha256": sha256_bytes(
            TOOL_REJECTION_FEEDBACK.encode()
        ),
        "format_retry_feedback_sha256": sha256_bytes(
            FORMAT_RETRY_FEEDBACK.encode()
        ),
        "tool_catalog_sha256": TOOL_CATALOG_SHA256,
        "environment_tool_names_sha256": sha256_bytes(
            canonical_json_bytes(ENVIRONMENT_TOOL_NAMES)
        ),
    }


def parse_generated_response(
    text: str,
    *,
    finish_reason: str,
    allowed_tool_names: Collection[str],
) -> ParsedResponse:
    """Classify one response without executing or persisting its contents."""

    if not isinstance(text, str):
        raise ProbeMaterializationParseError("decoded response must be text")
    if finish_reason == "length_limit":
        return ParsedResponse("terminal_failure", "length_limit")
    if finish_reason == "stopped":
        return ParsedResponse("terminal_failure", "unexpected_stop")
    if finish_reason == "empty":
        return ParsedResponse("format_failure", "empty_response")
    if finish_reason != "eos":
        raise ProbeMaterializationParseError(
            f"unsupported finish reason: {finish_reason}"
        )
    if len(text) > MAX_DECODED_CHARS:
        return ParsedResponse("terminal_failure", "decoded_text_too_large")
    if _INTERNAL_CONTROL_TOKEN.search(text):
        return ParsedResponse("format_failure", "internal_control_token")

    allowed = tuple(allowed_tool_names)
    if (
        len(allowed) != len(set(allowed))
        or not all(isinstance(name, str) and name in _TOOL_CATALOG for name in allowed)
    ):
        raise ProbeMaterializationParseError("allowed tool-name contract is invalid")

    boxes, malformed = _extract_boxed_values(text)
    marker_count = text.count("\\boxed{")
    has_tool_marker = _TOOL_OPEN in text or _TOOL_CLOSE in text
    if has_tool_marker and marker_count:
        return ParsedResponse("ambiguous", "tool_and_final_answer")
    if marker_count > 1:
        return ParsedResponse("format_failure", "multiple_boxes")
    tool = _parse_tool_call(text, allowed_tool_names=allowed)
    if tool is not None and boxes:
        return ParsedResponse("ambiguous", "tool_and_final_answer")
    if tool is not None:
        return tool
    if text.count(_TOOL_OPEN) or text.count(_TOOL_CLOSE):
        return ParsedResponse("format_failure", "malformed_tool_call")
    if malformed:
        return ParsedResponse("format_failure", "malformed_box")
    if len(boxes) != 1:
        reason = "missing_box" if not boxes else "multiple_boxes"
        return ParsedResponse("format_failure", reason)
    candidate = boxes[0].strip()
    if not candidate:
        return ParsedResponse("format_failure", "empty_box")
    return ParsedResponse("final", "single_box", candidate_text=candidate)


def score_candidate(candidate: str, gold: str) -> tuple[bool, str]:
    """Compare bounded literal or normalized text answers without execution."""

    if not isinstance(candidate, str) or not isinstance(gold, str):
        raise ProbeMaterializationParseError("candidate and gold answers must be text")
    if (
        not candidate.strip()
        or len(candidate) > MAX_LITERAL_CHARS
        or _INTERNAL_CONTROL_TOKEN.search(candidate)
    ):
        return False, "candidate_size_invalid"
    if (
        not gold.strip()
        or len(gold) > MAX_LITERAL_CHARS
        or _INTERNAL_CONTROL_TOKEN.search(gold)
    ):
        raise ProbeMaterializationProtocolError("gold answer size is invalid")
    candidate_value = _decode_answer_value(candidate)
    gold_value = _decode_answer_value(gold)
    if candidate_value == gold_value:
        return True, "exact_normalized_match"
    return False, "normalized_mismatch"


def observe_task(
    task: When2ToolTask,
    *,
    source_semantic_sha256: str,
    generate_round: RoundGenerator,
) -> LabelObservation:
    """Run the local two-round no-tool state machine for one source task."""

    validate_materialization_task(task)
    if _SHA256.fullmatch(source_semantic_sha256) is None:
        raise ProbeMaterializationProtocolError("source semantic SHA-256 is invalid")
    messages = build_label_messages(task)
    tools = task_tool_schemas(task)
    rounds: list[RoundObservation] = []
    rejected = 0
    format_failures = 0
    ambiguous = 0
    terminal_failures = 0

    for round_index in range(1, MAX_ROUNDS + 1):
        try:
            generated = generate_round(messages, tools, task.id, round_index)
        except ProbeMaterializationGenerationError:
            raise
        except Exception as error:
            raise ProbeMaterializationGenerationError(
                f"generation process failed for task {task.id} round "
                f"{round_index}: {type(error).__name__}"
            ) from None
        _validate_generated_round(generated, round_index=round_index)
        parsed = parse_generated_response(
            generated.decoded_text,
            finish_reason=generated.finish_reason,
            allowed_tool_names=task.tools,
        )
        rounds.append(
            RoundObservation(
                round_index=round_index,
                input_token_count=generated.input_token_count,
                input_ids_sha256=generated.input_ids_sha256,
                generated_token_count=generated.generated_token_count,
                generated_token_ids_sha256=generated.generated_token_ids_sha256,
                finish_reason=generated.finish_reason,
                generation_seconds=generated.generation_seconds,
                parse_kind=parsed.kind,
                reason_code=parsed.reason_code,
                cache_returned=generated.cache_returned,
                scores_returned=generated.scores_returned,
                logits_returned=generated.logits_returned,
                hidden_states_returned=generated.hidden_states_returned,
                attentions_returned=generated.attentions_returned,
            )
        )
        if parsed.kind == "final":
            if parsed.candidate_text is None:
                raise ProbeMaterializationProtocolError("final response lacks candidate")
            correct, reason = score_candidate(parsed.candidate_text, task.answer)
            return _observation(
                task,
                source_semantic_sha256,
                status="correct" if correct else "wrong_value",
                label=0 if correct else 1,
                terminal_reason=reason,
                rounds=rounds,
                rejected=rejected,
                format_failures=format_failures,
                ambiguous=ambiguous,
                terminal_failures=terminal_failures,
            )
        if parsed.kind == "terminal_failure":
            terminal_failures += 1
            return _observation(
                task,
                source_semantic_sha256,
                status="unresolved",
                label=None,
                terminal_reason=parsed.reason_code,
                rounds=rounds,
                rejected=rejected,
                format_failures=format_failures,
                ambiguous=ambiguous,
                terminal_failures=terminal_failures,
            )
        if parsed.kind == "tool_call":
            rejected += 1
            feedback = TOOL_REJECTION_FEEDBACK
        elif parsed.kind == "ambiguous":
            ambiguous += 1
            feedback = FORMAT_RETRY_FEEDBACK
        elif parsed.kind == "format_failure":
            format_failures += 1
            feedback = FORMAT_RETRY_FEEDBACK
        else:
            raise ProbeMaterializationProtocolError(
                f"unexpected parse kind: {parsed.kind}"
            )
        if round_index < MAX_ROUNDS:
            messages = [
                *messages,
                {"role": "assistant", "content": generated.decoded_text},
                {"role": "user", "content": feedback},
            ]

    return _observation(
        task,
        source_semantic_sha256,
        status="unresolved",
        label=None,
        terminal_reason="retry_exhausted",
        rounds=rounds,
        rejected=rejected,
        format_failures=format_failures,
        ambiguous=ambiguous,
        terminal_failures=terminal_failures,
    )


def summarize_observations(
    observations: Sequence[LabelObservation],
) -> dict[str, Any]:
    if not observations:
        raise ProbeMaterializationProtocolError("label observations must not be empty")
    ids = [item.task_id for item in observations]
    if len(ids) != len(set(ids)) or ids != sorted(ids):
        raise ProbeMaterializationProtocolError(
            "label observations must have unique ascending IDs"
        )
    labels = Counter(item.derived_tool_necessary for item in observations)
    statuses = Counter(item.status for item in observations)
    return {
        "row_count": len(observations),
        "label_counts": {
            "0": labels[0],
            "1": labels[1],
            "null": labels[None],
        },
        "status_counts": dict(sorted(statuses.items())),
        "binary_coverage": (labels[0] + labels[1]) / len(observations),
        "round_count": sum(len(item.rounds) for item in observations),
        "generated_token_count": sum(
            round_item.generated_token_count
            for item in observations
            for round_item in item.rounds
        ),
        "rejected_tool_call_attempts": sum(
            item.rejected_tool_call_attempts for item in observations
        ),
        "executed_tool_calls": sum(item.executed_tool_calls for item in observations),
    }


def validate_materialization_json_safety(value: Mapping[str, Any]) -> None:
    """Reject raw source, prompt, generation, tool-argument, or tensor payloads."""

    forbidden_keys = {
        "instruction",
        "answer",
        "gold_answer",
        "candidate_text",
        "prompt",
        "prompt_text",
        "rendered_prompt",
        "messages",
        "message_transcript",
        "input_ids",
        "token_ids",
        "generated_ids",
        "output_ids",
        "decoded_text",
        "decoded_output",
        "model_output",
        "tool_arguments",
        "arguments",
        "parameters",
        "logits",
        "hidden_states",
        "hidden_values",
    }

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            overlap = forbidden_keys & set(item)
            if overlap:
                raise ProbeMaterializationProtocolError(
                    "materialization JSON contains raw fields: "
                    f"{sorted(overlap)}"
                )
            for nested in item.values():
                walk(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                walk(nested)

    if not isinstance(value, Mapping):
        raise ProbeMaterializationProtocolError(
            "materialization JSON must be an object"
        )
    walk(value)
    if "persistence" in value and (
        not isinstance(value["persistence"], Mapping)
        or canonical_json_bytes(value["persistence"])
        != canonical_json_bytes(PERSISTENCE_FLAGS)
    ):
        raise ProbeMaterializationProtocolError(
            "materialization persistence flags differ"
        )


def _observation(
    task: When2ToolTask,
    source_hash: str,
    *,
    status: str,
    label: int | None,
    terminal_reason: str,
    rounds: Sequence[RoundObservation],
    rejected: int,
    format_failures: int,
    ambiguous: int,
    terminal_failures: int,
) -> LabelObservation:
    return LabelObservation(
        task_id=task.id,
        environment=task.env_name,
        difficulty=task.difficulty,
        source_semantic_sha256=source_hash,
        status=status,
        derived_tool_necessary=label,
        terminal_reason=terminal_reason,
        rounds=tuple(rounds),
        rejected_tool_call_attempts=rejected,
        format_failures=format_failures,
        ambiguous_actions=ambiguous,
        terminal_failures=terminal_failures,
        executed_tool_calls=0,
    )


def _validate_generated_round(value: GeneratedRound, *, round_index: int) -> None:
    if not isinstance(value, GeneratedRound):
        raise ProbeMaterializationGenerationError("generator returned an invalid value")
    cap = MAX_INITIAL_INPUT_TOKENS if round_index == 1 else MAX_PROMPT_TOKENS_PER_ROUND
    if type(value.input_token_count) is not int or not (1 <= value.input_token_count <= cap):
        raise ProbeMaterializationGenerationError("round prompt token count exceeds contract")
    if (
        not isinstance(value.input_ids_sha256, str)
        or _SHA256.fullmatch(value.input_ids_sha256) is None
    ):
        raise ProbeMaterializationGenerationError("input token SHA-256 is invalid")
    if type(value.generated_token_count) is not int or not (
        0 <= value.generated_token_count <= MAX_NEW_TOKENS
    ):
        raise ProbeMaterializationGenerationError("generated token count is invalid")
    if (
        not isinstance(value.generated_token_ids_sha256, str)
        or _SHA256.fullmatch(value.generated_token_ids_sha256) is None
    ):
        raise ProbeMaterializationGenerationError("generated token SHA-256 is invalid")
    if type(value.generation_seconds) not in (int, float) or not math.isfinite(
        value.generation_seconds
    ) or value.generation_seconds < 0:
        raise ProbeMaterializationGenerationError("generation duration is invalid")
    if value.finish_reason not in {"eos", "length_limit", "empty", "stopped"}:
        raise ProbeMaterializationGenerationError("finish reason is invalid")
    if value.finish_reason == "empty" and (
        value.generated_token_count != 0
        or value.generated_token_ids_sha256 != EMPTY_TOKEN_IDS_SHA256
        or value.decoded_text != ""
    ):
        raise ProbeMaterializationGenerationError("empty generation contract differs")
    if value.finish_reason == "length_limit" and value.generated_token_count != MAX_NEW_TOKENS:
        raise ProbeMaterializationGenerationError("length-limit count differs")
    if value.finish_reason == "stopped" and value.generated_token_count >= MAX_NEW_TOKENS:
        raise ProbeMaterializationGenerationError("stopped generation count differs")
    if value.finish_reason == "eos" and value.generated_token_count < 1:
        raise ProbeMaterializationGenerationError("EOS generation must contain a token")
    flags = {
        "cache_returned": value.cache_returned,
        "scores_returned": value.scores_returned,
        "logits_returned": value.logits_returned,
        "hidden_states_returned": value.hidden_states_returned,
        "attentions_returned": value.attentions_returned,
    }
    if any(type(item) is not bool for item in flags.values()) or flags != {
        "cache_returned": True,
        "scores_returned": False,
        "logits_returned": False,
        "hidden_states_returned": False,
        "attentions_returned": False,
    }:
        raise ProbeMaterializationGenerationError("generation return flags differ")


def _extract_boxed_values(text: str) -> tuple[list[str], bool]:
    marker = "\\boxed{"
    values: list[str] = []
    malformed = False
    cursor = 0
    while True:
        start = text.find(marker, cursor)
        if start < 0:
            break
        content_start = start + len(marker)
        depth = 1
        index = content_start
        while index < len(text) and depth:
            if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                depth += 1
            elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                depth -= 1
            index += 1
        if depth:
            malformed = True
            break
        values.append(text[content_start : index - 1])
        cursor = index
    return values, malformed


def _parse_tool_call(
    text: str, *, allowed_tool_names: Collection[str]
) -> ParsedResponse | None:
    allowed = set(allowed_tool_names)
    stripped = text.strip()
    payload: str | None = None
    if stripped.count(_TOOL_OPEN) == 1 and stripped.count(_TOOL_CLOSE) == 1:
        start = stripped.find(_TOOL_OPEN) + len(_TOOL_OPEN)
        end = stripped.find(_TOOL_CLOSE, start)
        if end >= start:
            payload = stripped[start:end].strip()
    elif stripped.startswith("{") and stripped.endswith("}"):
        payload = stripped
    if payload is None:
        return None
    try:
        value = _strict_json(payload)
    except ProbeMaterializationParseError:
        return None
    if not isinstance(value, dict) or set(value) not in (
        {"name", "arguments"},
        {"name", "parameters"},
    ):
        return None
    name = value.get("name")
    arguments = value.get("arguments", value.get("parameters"))
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    if name not in allowed:
        return ParsedResponse("format_failure", "unknown_tool_name")
    if not _matches_schema(
        arguments,
        _TOOL_CATALOG[name]["function"]["parameters"],
    ):
        return ParsedResponse("format_failure", "invalid_tool_arguments")
    return ParsedResponse("tool_call", "valid_disabled_tool_call", tool_name=name)


def _matches_schema(value: Any, schema: Mapping[str, Any]) -> bool:
    """Validate the deliberately small JSON-Schema subset used by the catalog."""

    alternatives = schema.get("anyOf")
    if alternatives is not None:
        return isinstance(alternatives, list) and any(
            isinstance(item, Mapping) and _matches_schema(value, item)
            for item in alternatives
        )

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, Mapping):
            return False
        properties = schema.get("properties")
        required = schema.get("required")
        if not isinstance(properties, Mapping) or not isinstance(required, list):
            return False
        if not all(isinstance(name, str) for name in required):
            return False
        if not set(required).issubset(value):
            return False
        if schema.get("additionalProperties") is False and not set(value).issubset(
            properties
        ):
            return False
        return all(
            name in properties
            and isinstance(properties[name], Mapping)
            and _matches_schema(nested, properties[name])
            for name, nested in value.items()
        )
    if expected_type == "array":
        if not isinstance(value, list):
            return False
        minimum = schema.get("minItems", 0)
        maximum = schema.get("maxItems", MAX_LITERAL_NODES)
        if type(minimum) is not int or type(maximum) is not int:
            return False
        if not (minimum <= len(value) <= maximum):
            return False
        item_schema = schema.get("items")
        return isinstance(item_schema, Mapping) and all(
            _matches_schema(item, item_schema) for item in value
        )
    if expected_type == "string":
        if not isinstance(value, str):
            return False
        minimum = schema.get("minLength", 0)
        maximum = schema.get("maxLength", MAX_LITERAL_CHARS)
        if type(minimum) is not int or type(maximum) is not int:
            return False
        if not (minimum <= len(value) <= maximum):
            return False
        pattern = schema.get("pattern")
        if pattern is not None and (
            not isinstance(pattern, str) or re.fullmatch(pattern, value) is None
        ):
            return False
    elif expected_type == "integer":
        if isinstance(value, bool) or not (
            type(value) is int
            or isinstance(value, Decimal)
            and value.is_finite()
            and value == value.to_integral_value()
        ):
            return False
    elif expected_type == "number":
        if isinstance(value, bool) or not (
            type(value) in (int, float, Decimal)
            and (not isinstance(value, (float, Decimal)) or math.isfinite(value))
        ):
            return False
    elif expected_type is not None:
        return False

    if "enum" in schema and value not in schema["enum"]:
        return False
    if "minimum" in schema and value < schema["minimum"]:
        return False
    if "maximum" in schema and value > schema["maximum"]:
        return False
    return True


def _strict_json(payload: str) -> Any:
    if len(payload) > MAX_LITERAL_CHARS:
        raise ProbeMaterializationParseError("JSON payload is too large")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        value = json.loads(
            payload,
            object_pairs_hook=pairs,
            parse_constant=lambda raw: (_ for _ in ()).throw(
                ValueError(f"non-finite constant {raw}")
            ),
            parse_float=Decimal,
            parse_int=Decimal,
        )
    except (ValueError, json.JSONDecodeError, RecursionError) as error:
        raise ProbeMaterializationParseError(
            f"invalid strict JSON: {type(error).__name__}"
        ) from None
    _validate_value_limits(value)
    return value


def _decode_answer_value(text: str) -> Any:
    stripped = text.strip()
    if _DECIMAL.fullmatch(stripped):
        try:
            value = Decimal(stripped)
        except InvalidOperation:
            value = None
        if value is not None and value.is_finite():
            return ("number", value.normalize())
    try:
        decoded = _strict_json(stripped)
    except ProbeMaterializationParseError:
        decoded = _literal_eval_bounded(stripped)
    if decoded is not None:
        return _normalize_value(decoded)
    return ("text", _normalize_text(stripped))


def _literal_eval_bounded(text: str) -> Any | None:
    if len(text) > MAX_LITERAL_CHARS:
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, MemoryError, RecursionError):
        return None
    nodes = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > MAX_LITERAL_NODES or depth > MAX_LITERAL_DEPTH:
            return None
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    try:
        value = ast.literal_eval(tree)
    except (ValueError, TypeError, MemoryError, RecursionError):
        return None
    try:
        _validate_value_limits(value)
    except ProbeMaterializationParseError:
        return None
    return value


def _validate_value_limits(value: Any) -> None:
    nodes = 0
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > MAX_LITERAL_NODES or depth > MAX_LITERAL_DEPTH:
            raise ProbeMaterializationParseError("literal structure exceeds limits")
        if isinstance(item, Mapping):
            if not all(isinstance(key, str) for key in item):
                raise ProbeMaterializationParseError(
                    "literal object keys must be strings"
                )
            stack.extend((key, depth + 1) for key in item)
            stack.extend((nested, depth + 1) for nested in item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend((nested, depth + 1) for nested in item)
        elif isinstance(item, str) and len(item) > MAX_LITERAL_CHARS:
            raise ProbeMaterializationParseError("literal string exceeds limits")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ProbeMaterializationParseError("literal number is non-finite")
        elif isinstance(item, Decimal) and not item.is_finite():
            raise ProbeMaterializationParseError("literal number is non-finite")
        elif type(item) not in (str, int, float, Decimal, bool, type(None)):
            raise ProbeMaterializationParseError(
                f"unsupported literal type: {type(item).__name__}"
            )


def _normalize_value(value: Any) -> Any:
    if type(value) is bool or value is None:
        return ("scalar", value)
    if isinstance(value, Decimal):
        return ("number", value.normalize())
    if type(value) is int:
        return ("number", Decimal(value).normalize())
    if type(value) is float and math.isfinite(value):
        return ("number", Decimal(str(value)).normalize())
    if isinstance(value, str):
        stripped = value.strip()
        if _DECIMAL.fullmatch(stripped):
            try:
                number = Decimal(stripped)
            except InvalidOperation:
                number = None
            if number is not None and number.is_finite():
                return ("number", number.normalize())
        return ("text", _normalize_text(value))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_normalize_value(item) for item in value))
    if isinstance(value, Mapping):
        return (
            "dict",
            tuple(
                sorted(
                    (
                        _normalize_text(str(key)),
                        _normalize_value(nested),
                    )
                    for key, nested in value.items()
                )
            ),
        )
    return ("text", _normalize_text(str(value)))


def _normalize_text(value: str) -> str:
    stripped = value.strip()
    for wrapper in ("\\text{", "\\mathrm{"):
        if stripped.startswith(wrapper) and stripped.endswith("}"):
            stripped = stripped[len(wrapper) : -1]
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped.replace("\\", "").replace("{", "").replace("}", "").casefold()
