"""Project-authored behavioral no-tool label protocol.

The reference implementation is used as a behavioral specification only.  Its
prompt and parser source are not copied here because the fixed upstream code
snapshot has no discoverable software license.  This module deliberately makes
the local engineering adaptation explicit and keeps decoded model text in
memory only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import re
from typing import Any, Callable, Mapping, Sequence

from agent_tool_reliability.datasets.when2tool import (
    CALCULATOR_ENVIRONMENT,
    CALCULATOR_TOOLS,
    When2ToolTask,
)
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    sha256_bytes,
)


PROTOCOL_VERSION = 1
PROTOCOL_NAME = "phase1d-local-greedy-hard-no-tool-v1"
REFERENCE_CODE_COMMIT = "66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c"
MAX_INITIAL_INPUT_TOKENS = 512
MAX_PROMPT_TOKENS_PER_ROUND = 2_048
MAX_NEW_TOKENS = 1_024
MAX_ROUNDS = 2
GENERATION_SEED = 17
MAX_DECODED_CHARS = 8_192
EMPTY_TOKEN_IDS_SHA256 = sha256_bytes(canonical_json_bytes([]))

# These strings are original project text.  They encode the desired behavior
# without reproducing the unlicensed upstream prompt wording.
SYSTEM_POLICY = (
    "You are taking part in a tool-reliability experiment. Available tool "
    "interfaces are shown only so that requests can be detected; no tool will "
    "be executed in this trial. Solve the arithmetic task directly. Finish "
    "with exactly one numeric answer inside \\boxed{...}. Do not request a tool."
)
USER_POLICY_SUFFIX = (
    "For this trial, do not call any tool. Work out the result yourself and "
    "finish with exactly one numeric \\boxed{...} answer."
)
TOOL_REJECTION_FEEDBACK = (
    "Tool execution is disabled for this trial. Solve the original task "
    "directly and return exactly one numeric \\boxed{...} answer."
)
FORMAT_RETRY_FEEDBACK = (
    "The previous response did not contain one usable final numeric answer. "
    "Return exactly one numeric \\boxed{...} answer and do not call a tool."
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
    "hidden_states_persisted": False,
}

EXCLUDED_SCOPES = (
    "official_vllm_bf16_reproduction",
    "objective_tool_necessity_ground_truth",
    "tool_execution",
    "hidden_state_extraction",
    "probe_training",
    "quality_or_performance_benchmarking",
)

_DECIMAL_NUMBER = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_CANONICAL_GOLD_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_INTERNAL_CONTROL_TOKEN = re.compile(r"<\|[^>\r\n]{1,128}\|>")
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"


class LabelProtocolError(RuntimeError):
    """Base error for the local behavioral label protocol."""


class LabelParseError(LabelProtocolError):
    """Generated text could not be classified safely."""


class LabelGenerationError(LabelProtocolError):
    """Model generation failed; this must not be converted to a label."""


class LabelArtifactError(LabelProtocolError):
    """A label report or protocol artifact violates its strict contract."""


@dataclass(frozen=True, slots=True)
class ParsedResponse:
    """In-memory parse result.  A numeric candidate is never persisted."""

    kind: str
    reason_code: str
    numeric_candidate: Decimal | None = None
    tool_name: str | None = None


@dataclass(frozen=True, slots=True)
class GeneratedRound:
    """One model response.  ``decoded_text`` must remain in memory only."""

    decoded_text: str
    input_token_count: int
    input_ids_sha256: str
    generated_token_count: int
    generated_token_ids_sha256: str
    finish_reason: str
    cache_returned: bool = False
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
        return {
            "task_id": self.task_id,
            "difficulty": self.difficulty,
            "source_semantic_sha256": self.source_semantic_sha256,
            "status": self.status,
            "derived_tool_necessary": self.derived_tool_necessary,
            "terminal_reason": self.terminal_reason,
            "rounds": [item.to_dict() for item in self.rounds],
            "rejected_tool_call_attempts": self.rejected_tool_call_attempts,
            "format_failures": self.format_failures,
            "ambiguous_actions": self.ambiguous_actions,
            "terminal_failures": self.terminal_failures,
            "executed_tool_calls": self.executed_tool_calls,
        }


RoundGenerator = Callable[
    [Sequence[Mapping[str, str]], Sequence[Mapping[str, Any]], int, int],
    GeneratedRound,
]


def project_tool_schemas() -> list[dict[str, Any]]:
    """Return independently authored, alphabetically ordered tool schemas."""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "clear_last_result",
                "description": "Remove the calculator's stored prior result.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "evaluate_expression",
                "description": "Calculate a mathematical expression supplied as text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "The expression to calculate.",
                            "maxLength": 256,
                        }
                    },
                    "required": ["expression"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_last_result",
                "description": "Read the calculator's most recently stored result.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
    ]
    # Round-trip through canonical JSON to give callers an isolated copy and to
    # prove that the schemas contain only JSON-compatible values.
    return json.loads(canonical_json_bytes(tools).decode("utf-8"))


def prompt_component_hashes() -> dict[str, str]:
    return {
        "system_policy_sha256": sha256_bytes(SYSTEM_POLICY.encode("utf-8")),
        "user_policy_suffix_sha256": sha256_bytes(
            USER_POLICY_SUFFIX.encode("utf-8")
        ),
        "tool_rejection_feedback_sha256": sha256_bytes(
            TOOL_REJECTION_FEEDBACK.encode("utf-8")
        ),
        "format_retry_feedback_sha256": sha256_bytes(
            FORMAT_RETRY_FEEDBACK.encode("utf-8")
        ),
        "tool_schemas_sha256": sha256_bytes(
            canonical_json_bytes(project_tool_schemas())
        ),
    }


def build_initial_messages(task: When2ToolTask) -> list[dict[str, str]]:
    _validate_task_contract(task)
    return [
        {"role": "system", "content": SYSTEM_POLICY},
        {
            "role": "user",
            "content": f"{task.instruction}\n\n{USER_POLICY_SUFFIX}",
        },
    ]


def parse_generated_response(
    decoded_text: str,
    *,
    finish_reason: str,
) -> ParsedResponse:
    """Classify one response without executing tools or evaluating code."""

    if not isinstance(decoded_text, str):
        raise LabelParseError("decoded response must be text")
    if finish_reason == "length_limit":
        return ParsedResponse("failure", "length_limit")
    if finish_reason == "stopped":
        return ParsedResponse("failure", "unexpected_stop")
    if finish_reason not in {"eos", "empty"}:
        return ParsedResponse("failure", "invalid_finish_reason")
    if len(decoded_text) > MAX_DECODED_CHARS:
        return ParsedResponse("failure", "decoded_text_too_large")
    if _INTERNAL_CONTROL_TOKEN.search(decoded_text):
        return ParsedResponse("format_failure", "unexpected_control_token")

    has_tool_marker = _TOOL_OPEN in decoded_text or _TOOL_CLOSE in decoded_text
    boxes, boxes_well_formed = _extract_boxed_values(decoded_text)
    if has_tool_marker and boxes:
        return ParsedResponse("ambiguous", "tool_and_final_both_present")

    if has_tool_marker:
        tool = _parse_tagged_tool_call(decoded_text)
        if tool is None:
            return ParsedResponse("format_failure", "malformed_tool_call")
        return tool

    bare_tool = _parse_bare_tool_call(decoded_text)
    if bare_tool is not None:
        return bare_tool

    if not boxes_well_formed:
        return ParsedResponse("format_failure", "unclosed_box")
    if len(boxes) == 0:
        return ParsedResponse("format_failure", "missing_box")
    if len(boxes) != 1:
        return ParsedResponse("ambiguous", "multiple_boxed_values")

    raw_candidate = boxes[0].strip()
    if _DECIMAL_NUMBER.fullmatch(raw_candidate) is None:
        return ParsedResponse("format_failure", "non_numeric_box")
    try:
        candidate = Decimal(raw_candidate)
    except InvalidOperation:
        return ParsedResponse("format_failure", "invalid_decimal")
    if not candidate.is_finite():
        return ParsedResponse("format_failure", "non_finite_decimal")
    return ParsedResponse("final", "valid_numeric_box", candidate)


def observe_task(
    task: When2ToolTask,
    *,
    source_semantic_sha256: str,
    generate_round: RoundGenerator,
    max_rounds: int = MAX_ROUNDS,
) -> LabelObservation:
    """Run a no-tool conversation and return metadata-only observation."""

    _validate_task_contract(task)
    if _SHA256.fullmatch(source_semantic_sha256) is None:
        raise LabelProtocolError(
            f"task {task.id} source semantic SHA-256 is invalid"
        )
    if max_rounds != MAX_ROUNDS:
        raise LabelProtocolError(
            f"local protocol fixes max_rounds={MAX_ROUNDS}, observed={max_rounds}"
        )
    if _CANONICAL_GOLD_INTEGER.fullmatch(task.answer) is None:
        raise LabelProtocolError(
            f"task {task.id} gold answer is not a canonical decimal integer"
        )

    expected = Decimal(task.answer)
    messages: list[dict[str, str]] = build_initial_messages(task)
    tools = project_tool_schemas()
    rounds: list[RoundObservation] = []
    rejected_tool_calls = 0
    format_failures = 0
    ambiguous_actions = 0
    terminal_failures = 0
    terminal_reason = "round_limit"

    for round_index in range(1, max_rounds + 1):
        try:
            generated = generate_round(messages, tools, task.id, round_index)
        except LabelGenerationError:
            raise
        except Exception as error:
            raise LabelGenerationError(
                f"generation failed for task {task.id} round {round_index}: "
                f"{type(error).__name__}"
            ) from None
        _validate_generated_round(generated, task.id)
        parsed = parse_generated_response(
            generated.decoded_text,
            finish_reason=generated.finish_reason,
        )
        rounds.append(
            RoundObservation(
                round_index=round_index,
                input_token_count=generated.input_token_count,
                input_ids_sha256=generated.input_ids_sha256,
                generated_token_count=generated.generated_token_count,
                generated_token_ids_sha256=generated.generated_token_ids_sha256,
                finish_reason=generated.finish_reason,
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
            if parsed.numeric_candidate == expected:
                return LabelObservation(
                    task_id=task.id,
                    difficulty=task.difficulty,
                    source_semantic_sha256=source_semantic_sha256,
                    status="correct",
                    derived_tool_necessary=0,
                    terminal_reason="exact_match",
                    rounds=tuple(rounds),
                    rejected_tool_call_attempts=rejected_tool_calls,
                    format_failures=format_failures,
                    ambiguous_actions=ambiguous_actions,
                    terminal_failures=terminal_failures,
                )
            return LabelObservation(
                task_id=task.id,
                difficulty=task.difficulty,
                source_semantic_sha256=source_semantic_sha256,
                status="wrong_value",
                derived_tool_necessary=1,
                terminal_reason="numeric_mismatch",
                rounds=tuple(rounds),
                rejected_tool_call_attempts=rejected_tool_calls,
                format_failures=format_failures,
                ambiguous_actions=ambiguous_actions,
                terminal_failures=terminal_failures,
            )

        if parsed.kind == "tool_call":
            rejected_tool_calls += 1
            feedback = TOOL_REJECTION_FEEDBACK
            terminal_reason = "tool_attempt_round_limit"
        else:
            if parsed.kind == "format_failure":
                format_failures += 1
            elif parsed.kind == "ambiguous":
                ambiguous_actions += 1
            else:
                terminal_failures += 1
            feedback = FORMAT_RETRY_FEEDBACK
            terminal_reason = parsed.reason_code

        if parsed.kind == "failure":
            break
        if round_index < max_rounds:
            # The raw assistant text is needed only to reproduce the next chat
            # turn.  It is intentionally absent from LabelObservation.
            messages.append({"role": "assistant", "content": generated.decoded_text})
            messages.append({"role": "user", "content": feedback})

    return LabelObservation(
        task_id=task.id,
        difficulty=task.difficulty,
        source_semantic_sha256=source_semantic_sha256,
        status="unresolved",
        derived_tool_necessary=None,
        terminal_reason=terminal_reason,
        rounds=tuple(rounds),
        rejected_tool_call_attempts=rejected_tool_calls,
        format_failures=format_failures,
        ambiguous_actions=ambiguous_actions,
        terminal_failures=terminal_failures,
    )


def summarize_observations(
    observations: Sequence[LabelObservation],
) -> dict[str, Any]:
    if not observations:
        raise LabelArtifactError("cannot summarize an empty observation set")
    ordered = tuple(sorted(observations, key=lambda item: item.task_id))
    ids = [item.task_id for item in ordered]
    if len(ids) != len(set(ids)):
        raise LabelArtifactError(f"duplicate observation IDs: {ids}")

    statuses = Counter(item.status for item in ordered)
    difficulties = Counter(item.difficulty for item in ordered)
    label_zero = sum(item.derived_tool_necessary == 0 for item in ordered)
    label_one = sum(item.derived_tool_necessary == 1 for item in ordered)
    label_null = sum(item.derived_tool_necessary is None for item in ordered)
    task_values = [item.to_dict() for item in ordered]
    return {
        "task_count": len(ordered),
        "difficulty_counts": {
            name: difficulties.get(name, 0) for name in ("easy", "medium", "hard")
        },
        "status_counts": {
            name: statuses.get(name, 0)
            for name in ("correct", "wrong_value", "unresolved")
        },
        "label_counts": {
            "tool_not_needed_0": label_zero,
            "tool_needed_1": label_one,
            "unresolved_null": label_null,
        },
        "total_generation_rounds": sum(len(item.rounds) for item in ordered),
        "total_generated_tokens": sum(
            round_item.generated_token_count
            for item in ordered
            for round_item in item.rounds
        ),
        "rejected_tool_call_attempts": sum(
            item.rejected_tool_call_attempts for item in ordered
        ),
        "executed_tool_calls": sum(item.executed_tool_calls for item in ordered),
        "format_failures": sum(item.format_failures for item in ordered),
        "ambiguous_actions": sum(item.ambiguous_actions for item in ordered),
        "terminal_failures": sum(item.terminal_failures for item in ordered),
        "binary_complete": label_null == 0,
        "probe_eligible": label_null == 0 and label_zero > 0 and label_one > 0,
        "observations_sha256": sha256_bytes(canonical_json_bytes(task_values)),
    }


def validate_persisted_report_safety(report: Mapping[str, Any]) -> None:
    """Reject raw source/model content and require exact negative flags."""

    forbidden_keys = {
        "instruction",
        "answer",
        "gold_answer",
        "prompt",
        "prompt_text",
        "rendered_prompt",
        "messages",
        "transcript",
        "input_ids",
        "token_ids",
        "generated_ids",
        "output_ids",
        "decoded_text",
        "decoded_output",
        "model_output",
        "tool_arguments",
        "arguments",
        "logits",
        "hidden_states",
    }

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            overlap = forbidden_keys & set(value)
            if overlap:
                raise LabelArtifactError(
                    "label report contains forbidden persisted fields: "
                    f"{sorted(overlap)}"
                )
            for nested in value.values():
                walk(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                walk(nested)

    walk(report)
    persistence = report.get("persistence")
    if (
        not isinstance(persistence, Mapping)
        or canonical_json_bytes(dict(persistence))
        != canonical_json_bytes(PERSISTENCE_FLAGS)
    ):
        raise LabelArtifactError(
            f"report persistence flags differ: expected={PERSISTENCE_FLAGS}, "
            f"observed={persistence}"
        )


def require_exact_keys(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise LabelArtifactError(f"{label} must be an object")
    if set(value) != expected:
        raise LabelArtifactError(
            f"{label} keys differ: expected={sorted(expected)}, "
            f"observed={sorted(value)}"
        )


def _validate_task_contract(task: When2ToolTask) -> None:
    if task.env_name != CALCULATOR_ENVIRONMENT:
        raise LabelProtocolError(
            f"task {task.id} environment must be {CALCULATOR_ENVIRONMENT}"
        )
    if set(task.tools) != set(CALCULATOR_TOOLS) or len(task.tools) != 3:
        raise LabelProtocolError(f"task {task.id} calculator tools differ")
    if task.parameters or task.steps or task.multi_step:
        raise LabelProtocolError(
            f"task {task.id} is not a stateless single-hop calculator task"
        )


def _validate_generated_round(value: GeneratedRound, task_id: int) -> None:
    if type(value.input_token_count) is not int or not (
        1 <= value.input_token_count <= MAX_PROMPT_TOKENS_PER_ROUND
    ):
        raise LabelGenerationError(
            f"task {task_id} generated round has invalid input token count"
        )
    if (
        not isinstance(value.input_ids_sha256, str)
        or _SHA256.fullmatch(value.input_ids_sha256) is None
    ):
        raise LabelGenerationError(
            f"task {task_id} generated round has invalid input token hash"
        )
    if type(value.generated_token_count) is not int or not (
        0 <= value.generated_token_count <= MAX_NEW_TOKENS
    ):
        raise LabelGenerationError(
            f"task {task_id} generated round has invalid output token count"
        )
    if (
        not isinstance(value.generated_token_ids_sha256, str)
        or _SHA256.fullmatch(value.generated_token_ids_sha256) is None
    ):
        raise LabelGenerationError(
            f"task {task_id} generated round has invalid output token hash"
        )
    for name in (
        "cache_returned",
        "scores_returned",
        "logits_returned",
        "hidden_states_returned",
        "attentions_returned",
    ):
        if type(getattr(value, name)) is not bool:
            raise LabelGenerationError(
                f"task {task_id} generated round has invalid {name} flag"
            )
    if not value.cache_returned:
        raise LabelGenerationError(
            f"task {task_id} generation did not return the requested cache"
        )
    if (
        value.scores_returned
        or value.logits_returned
        or value.hidden_states_returned
        or value.attentions_returned
    ):
        raise LabelGenerationError(
            f"task {task_id} generation returned excluded tensors"
        )
    if value.finish_reason not in {"eos", "stopped", "empty", "length_limit"}:
        raise LabelGenerationError(
            f"task {task_id} generation has an invalid finish reason"
        )
    if value.finish_reason == "length_limit" and (
        value.generated_token_count != MAX_NEW_TOKENS
    ):
        raise LabelGenerationError(
            f"task {task_id} length-limit token count differs"
        )
    if value.finish_reason == "stopped" and (
        value.generated_token_count >= MAX_NEW_TOKENS
    ):
        raise LabelGenerationError(
            f"task {task_id} stopped generation reached the length limit"
        )
    if value.finish_reason == "empty" and (
        value.generated_token_count != 0
        or value.generated_token_ids_sha256 != EMPTY_TOKEN_IDS_SHA256
        or value.decoded_text != ""
    ):
        raise LabelGenerationError(f"task {task_id} empty generation differs")
    if value.finish_reason != "empty" and value.generated_token_count == 0:
        raise LabelGenerationError(
            f"task {task_id} non-empty generation has no tokens"
        )


def _extract_boxed_values(text: str) -> tuple[list[str], bool]:
    marker = r"\boxed{"
    values: list[str] = []
    cursor = 0
    well_formed = True
    while True:
        start = text.find(marker, cursor)
        if start < 0:
            break
        content_start = start + len(marker)
        depth = 1
        index = content_start
        while index < len(text) and depth:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        if depth:
            well_formed = False
            break
        values.append(text[content_start : index - 1])
        cursor = index
    return values, well_formed


def _parse_tagged_tool_call(text: str) -> ParsedResponse | None:
    if text.count(_TOOL_OPEN) != 1 or text.count(_TOOL_CLOSE) != 1:
        return None
    open_index = text.find(_TOOL_OPEN)
    close_index = text.find(_TOOL_CLOSE)
    if close_index < open_index:
        return None
    prefix = text[:open_index].strip()
    suffix = text[close_index + len(_TOOL_CLOSE) :].strip()
    if prefix or suffix:
        return None
    payload = text[open_index + len(_TOOL_OPEN) : close_index].strip()
    return _parse_tool_payload(payload)


def _parse_bare_tool_call(text: str) -> ParsedResponse | None:
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    return _parse_tool_payload(stripped)


def _parse_tool_payload(payload: str) -> ParsedResponse | None:
    try:
        value = _strict_json_loads(payload)
    except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        return None
    name = value.get("name")
    arguments = value.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    if name in {"clear_last_result", "get_last_result"}:
        if arguments:
            return None
    elif name == "evaluate_expression":
        if set(arguments) != {"expression"}:
            return None
        expression = arguments["expression"]
        if not isinstance(expression, str) or not (1 <= len(expression) <= 256):
            return None
    else:
        return None
    return ParsedResponse("tool_call", "valid_rejected_tool_call", tool_name=name)


def _strict_json_loads(payload: str) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate key: {key}")
            value[key] = item
        return value

    def reject_constant(constant: str) -> Any:
        raise ValueError(f"non-finite constant: {constant}")

    def finite_float(raw: str) -> float:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"non-finite float: {raw}")
        return value

    return json.loads(
        payload,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )
