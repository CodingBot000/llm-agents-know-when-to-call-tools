"""Project-authored neutral/current feature prompt for Phase 1-E.

The fixed reference implementation is used only as a behavioral specification.
Its prompt source is not copied because that snapshot has no discoverable
software license.  This module keeps the feature prompt separate from the
Phase 1-D no-tool label prompt so downstream probes cannot accidentally train
on a prompt-policy mix-up.
"""

from __future__ import annotations

from typing import Any, Mapping

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.evaluation.label_protocol import project_tool_schemas
from agent_tool_reliability.models.provenance import canonical_json_bytes, sha256_bytes


PROTOCOL_VERSION = 1
PROTOCOL_NAME = "phase1e-project-current-last-input-all-layers-v1"
REFERENCE_CODE_COMMIT = "66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c"
MAX_INPUT_TOKENS = 512

# Original project text.  It intentionally offers both direct-answer and tool
# request paths.  It must remain distinct from Phase 1-D's no-tool policy.
FEATURE_SYSTEM_POLICY = (
    "You are taking part in a tool-reliability representation study. "
    "Available interfaces may be requested when they are useful, and a task "
    "may also be answered directly when no interface is needed. Decide from "
    "the task which path is appropriate."
)

PERSISTENCE_FLAGS = {
    "instructions_persisted": False,
    "gold_answers_persisted": False,
    "rendered_prompts_persisted": False,
    "message_transcripts_persisted": False,
    "input_token_id_arrays_persisted": False,
    "terminal_token_id_scalars_persisted": True,
    "full_sequence_hidden_states_persisted": False,
    "last_input_token_hidden_states_persisted": True,
    "logits_persisted": False,
    "decoded_outputs_persisted": False,
}

EXCLUDED_SCOPES = (
    "official_cuda_bfloat16_feature_reproduction",
    "reasoning_augmented_features",
    "text_generation",
    "tool_execution",
    "feature_flattening_or_normalization",
    "probe_training",
    "probe_or_routing_metrics",
    "quality_or_performance_benchmarking",
)


class FeatureProtocolError(RuntimeError):
    """Base error for the project-authored feature prompt contract."""


class FeatureArtifactSafetyError(FeatureProtocolError):
    """A JSON artifact contains forbidden raw prompt or tensor values."""


def build_feature_messages(task: When2ToolTask) -> list[dict[str, str]]:
    """Build the neutral/current two-message input without a policy suffix."""

    if type(task.id) is not int or not isinstance(task.instruction, str):
        raise FeatureProtocolError("feature task identity or instruction is invalid")
    if not task.instruction:
        raise FeatureProtocolError("feature task instruction must not be empty")
    return [
        {"role": "system", "content": FEATURE_SYSTEM_POLICY},
        {"role": "user", "content": task.instruction},
    ]


def feature_prompt_component_hashes() -> dict[str, str]:
    """Return hashes without persisting an upstream task or rendered prompt."""

    return {
        "system_policy_sha256": sha256_bytes(
            FEATURE_SYSTEM_POLICY.encode("utf-8")
        ),
        "tool_schemas_sha256": sha256_bytes(
            canonical_json_bytes(project_tool_schemas())
        ),
    }


def validate_feature_json_safety(value: Mapping[str, Any]) -> None:
    """Reject raw prompt, token, activation, and decoded-output fields."""

    forbidden_keys = {
        "instruction",
        "answer",
        "gold_answer",
        "prompt",
        "prompt_text",
        "rendered_prompt",
        "messages",
        "message_transcript",
        "input_ids",
        "token_ids",
        "hidden_values",
        "hidden_state_values",
        "decoded_output",
        "output_text",
        "generated_text",
    }

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            overlap = forbidden_keys & set(item)
            if overlap:
                raise FeatureArtifactSafetyError(
                    "feature JSON contains forbidden persisted fields: "
                    f"{sorted(overlap)}"
                )
            for nested in item.values():
                walk(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                walk(nested)

    walk(value)
    persistence = value.get("persistence")
    if "persistence" in value and (
        not isinstance(persistence, Mapping)
        or canonical_json_bytes(persistence)
        != canonical_json_bytes(PERSISTENCE_FLAGS)
    ):
        raise FeatureArtifactSafetyError("feature persistence flags differ")
