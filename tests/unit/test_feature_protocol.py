from dataclasses import replace
import unittest

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.evaluation.feature_protocol import (
    FEATURE_SYSTEM_POLICY,
    PERSISTENCE_FLAGS,
    FeatureArtifactSafetyError,
    FeatureProtocolError,
    build_feature_messages,
    feature_prompt_component_hashes,
    validate_feature_json_safety,
)
from agent_tool_reliability.evaluation.label_protocol import (
    SYSTEM_POLICY as LABEL_SYSTEM_POLICY,
    USER_POLICY_SUFFIX as LABEL_USER_POLICY_SUFFIX,
    project_tool_schemas,
)
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    sha256_bytes,
)


def synthetic_task() -> When2ToolTask:
    return When2ToolTask(
        id=11001,
        difficulty="easy",
        multi_step=False,
        instruction="Synthetic arithmetic instruction.",
        env_name="CalculatorEnv",
        tools=(
            "evaluate_expression",
            "get_last_result",
            "clear_last_result",
        ),
        parameters={},
        answer="40",
        steps=(),
        tags=("calculator", "single_round"),
    )


class FeaturePromptContractTest(unittest.TestCase):
    def test_feature_prompt_is_distinct_from_no_tool_label_prompt(self) -> None:
        task = synthetic_task()
        messages = build_feature_messages(task)

        self.assertNotEqual(FEATURE_SYSTEM_POLICY, LABEL_SYSTEM_POLICY)
        self.assertNotIn(LABEL_USER_POLICY_SUFFIX, FEATURE_SYSTEM_POLICY)
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": FEATURE_SYSTEM_POLICY},
                {"role": "user", "content": task.instruction},
            ],
        )
        self.assertNotIn(LABEL_USER_POLICY_SUFFIX, messages[1]["content"])
        self.assertIn("may be requested", FEATURE_SYSTEM_POLICY)
        self.assertIn("answered directly", FEATURE_SYSTEM_POLICY)

    def test_tool_schema_visibility_is_bound_by_the_component_hash(self) -> None:
        schemas = project_tool_schemas()
        hashes = feature_prompt_component_hashes()

        self.assertTrue(schemas)
        self.assertEqual({schema["type"] for schema in schemas}, {"function"})
        self.assertEqual(
            {
                schema["function"]["name"]
                for schema in schemas
            },
            {
                "clear_last_result",
                "evaluate_expression",
                "get_last_result",
            },
        )
        self.assertEqual(
            hashes,
            {
                "system_policy_sha256": sha256_bytes(
                    FEATURE_SYSTEM_POLICY.encode("utf-8")
                ),
                "tool_schemas_sha256": sha256_bytes(
                    canonical_json_bytes(schemas)
                ),
            },
        )
        self.assertNotEqual(
            hashes["tool_schemas_sha256"],
            sha256_bytes(canonical_json_bytes([])),
        )

    def test_bool_float_ids_and_empty_instruction_fail_closed(self) -> None:
        invalid_tasks = (
            replace(synthetic_task(), id=True),
            replace(synthetic_task(), id=11001.0),
            replace(synthetic_task(), instruction=""),
        )
        for task in invalid_tasks:
            with self.subTest(task_id=task.id, instruction=task.instruction):
                with self.assertRaises(FeatureProtocolError):
                    build_feature_messages(task)


class FeatureJsonSafetyTest(unittest.TestCase):
    def test_hash_only_metadata_and_exact_persistence_are_safe(self) -> None:
        validate_feature_json_safety(
            {
                "status": "success",
                "input_ids_sha256": "a" * 64,
                "feature_values_sha256": "b" * 64,
                "persistence": dict(PERSISTENCE_FLAGS),
            }
        )

    def test_raw_prompt_token_activation_and_output_fields_are_rejected(self) -> None:
        forbidden_fields = (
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
        )
        for forbidden in forbidden_fields:
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(FeatureArtifactSafetyError):
                    validate_feature_json_safety(
                        {
                            "persistence": dict(PERSISTENCE_FLAGS),
                            "nested": [{forbidden: "raw-value"}],
                        }
                    )

    def test_persistence_mapping_must_match_exactly(self) -> None:
        missing = dict(PERSISTENCE_FLAGS)
        missing.pop("decoded_outputs_persisted")

        extra = dict(PERSISTENCE_FLAGS)
        extra["unknown_payload_persisted"] = False

        changed = dict(PERSISTENCE_FLAGS)
        changed["input_token_id_arrays_persisted"] = True

        type_changed = dict(PERSISTENCE_FLAGS)
        type_changed["last_input_token_hidden_states_persisted"] = 1

        for persistence in (
            missing,
            extra,
            changed,
            type_changed,
            "not-a-mapping",
            None,
        ):
            with self.subTest(persistence=persistence):
                with self.assertRaises(FeatureArtifactSafetyError):
                    validate_feature_json_safety(
                        {"persistence": persistence}
                    )


if __name__ == "__main__":
    unittest.main()
