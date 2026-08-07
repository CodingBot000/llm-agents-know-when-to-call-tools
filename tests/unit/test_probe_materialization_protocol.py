from __future__ import annotations

from dataclasses import replace
import unittest

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.evaluation.probe_materialization_protocol import (
    EMPTY_TOKEN_IDS_SHA256,
    ENVIRONMENT_ID_INDEX,
    ENVIRONMENT_TAGS,
    ENVIRONMENT_TOOL_NAMES,
    GeneratedRound,
    ProbeMaterializationGenerationError,
    ProbeMaterializationProtocolError,
    TOOL_CATALOG_SHA256,
    build_feature_messages,
    build_label_messages,
    observe_task,
    parse_generated_response,
    protocol_component_hashes,
    score_candidate,
    summarize_observations,
    task_tool_schemas,
    tool_catalog,
    validate_materialization_task,
)
from agent_tool_reliability.models.provenance import canonical_json_bytes, sha256_bytes


def make_task(
    *,
    environment: str = "CalculatorEnv",
    tools: tuple[str, ...] | None = None,
    answer: str = "42",
    parameters: dict[str, object] | None = None,
    task_id: int | None = None,
) -> When2ToolTask:
    if tools is None:
        tools = ENVIRONMENT_TOOL_NAMES[environment]
        if environment == "ListManipulationEnv":
            tools = tuple(name for name in tools if name != "sort")
    if task_id is None:
        task_id = ENVIRONMENT_ID_INDEX[environment] * 10_000 + 1_001
    if parameters is None:
        if environment == "RetrieverEnv":
            parameters = {
                "corpus": [
                    {"id": "doc-1", "title": "Fixture", "text": "Fixture text"}
                ]
            }
        elif environment in {"HistoricalYearEnv", "GameRuleEnv"}:
            parameters = {"corpus": {"fixture": "value"}}
        else:
            parameters = {}
    return When2ToolTask(
        id=task_id,
        difficulty="easy",
        multi_step=False,
        instruction="Return the fixture answer.",
        env_name=environment,
        tools=tools,
        parameters=parameters,
        answer=answer,
        steps=(),
        tags=ENVIRONMENT_TAGS[environment],
    )


def generated(
    text: str,
    *,
    finish_reason: str = "eos",
    generated_count: int = 1,
) -> GeneratedRound:
    token_values = [] if generated_count == 0 else list(range(generated_count))
    return GeneratedRound(
        decoded_text=text,
        input_token_count=300,
        input_ids_sha256="1" * 64,
        generated_token_count=generated_count,
        generated_token_ids_sha256=(
            EMPTY_TOKEN_IDS_SHA256
            if not token_values
            else sha256_bytes(canonical_json_bytes(token_values))
        ),
        finish_reason=finish_reason,
        generation_seconds=0.25,
    )


class ProbeMaterializationProtocolTests(unittest.TestCase):
    def test_catalog_covers_exact_15_environments_and_33_tools(self) -> None:
        catalog = tool_catalog()
        names = {name for tools in ENVIRONMENT_TOOL_NAMES.values() for name in tools}
        self.assertEqual(len(ENVIRONMENT_TOOL_NAMES), 15)
        self.assertEqual(len(names), 33)
        self.assertEqual(set(catalog), names)
        self.assertEqual(
            protocol_component_hashes()["tool_catalog_sha256"],
            TOOL_CATALOG_SHA256,
        )
        for name, schema in catalog.items():
            self.assertEqual(schema["function"]["name"], name)
            parameters = schema["function"]["parameters"]
            self.assertIs(parameters["additionalProperties"], False)
            self.assertIsInstance(parameters["required"], list)
        catalog["run_code"]["function"]["name"] = "mutated"
        self.assertIn("run_code", tool_catalog())

    def test_every_environment_task_selects_only_sorted_task_tools(self) -> None:
        for environment, names in ENVIRONMENT_TOOL_NAMES.items():
            task = make_task(environment=environment)
            validate_materialization_task(task)
            rendered = task_tool_schemas(task)
            self.assertEqual(
                [item["function"]["name"] for item in rendered], sorted(task.tools)
            )

        list_names = tuple(
            name for name in ENVIRONMENT_TOOL_NAMES["ListManipulationEnv"] if name != "sort"
        )
        validate_materialization_task(
            make_task(environment="ListManipulationEnv", tools=list_names)
        )

    def test_invalid_environment_tool_parameter_and_multistep_are_rejected(self) -> None:
        base = make_task()
        cases = (
            replace(base, env_name="UnknownEnv"),
            replace(base, tools=("evaluate_expression",)),
            replace(base, parameters={"corpus": {}}),
            replace(base, multi_step=True),
        )
        for task in cases:
            with self.subTest(task=task):
                with self.assertRaises(ProbeMaterializationProtocolError):
                    validate_materialization_task(task)

    def test_label_and_feature_messages_are_separate_and_raw_only_in_memory(self) -> None:
        task = make_task()
        label = build_label_messages(task)
        feature = build_feature_messages(task)
        self.assertNotEqual(label, feature)
        self.assertIn(task.instruction, label[-1]["content"])
        self.assertEqual(feature[-1]["content"], task.instruction)
        self.assertNotIn("Do not call", feature[-1]["content"])

    def test_typed_scorer_supports_all_source_answer_families(self) -> None:
        matches = (
            ("42.0", "42"),
            ("true", "True"),
            ("[1, 'A']", "(1, 'a')"),
            ('{"x": 2.0}', "{'x': 2}"),
            (r"\text{Monday}", "monday"),
            ("abc   def", "ABC DEF"),
        )
        for candidate, gold in matches:
            with self.subTest(candidate=candidate, gold=gold):
                self.assertEqual(score_candidate(candidate, gold)[0], True)
        self.assertEqual(score_candidate("41", "42")[0], False)
        self.assertEqual(score_candidate("[1, 2]", "[2, 1]")[0], False)

    def test_parser_classifies_box_tool_ambiguity_and_terminal_precedence(self) -> None:
        allowed = ENVIRONMENT_TOOL_NAMES["CalculatorEnv"]
        parsed = parse_generated_response(
            r"work \boxed{[1, {'x': 2}]}",
            finish_reason="eos",
            allowed_tool_names=allowed,
        )
        self.assertEqual((parsed.kind, parsed.candidate_text), ("final", "[1, {'x': 2}]"))
        self.assertEqual(
            parse_generated_response(
                r"\boxed{1} and \boxed{2}",
                finish_reason="eos",
                allowed_tool_names=allowed,
            ).reason_code,
            "multiple_boxes",
        )
        tool_text = '<tool_call>{"name":"get_last_result","arguments":{}}</tool_call>'
        self.assertEqual(
            parse_generated_response(
                tool_text, finish_reason="eos", allowed_tool_names=allowed
            ).kind,
            "tool_call",
        )
        self.assertEqual(
            parse_generated_response(
                tool_text + r" \boxed{42}",
                finish_reason="eos",
                allowed_tool_names=allowed,
            ).kind,
            "ambiguous",
        )
        oversized = "x" * 20_000
        terminal = parse_generated_response(
            oversized,
            finish_reason="length_limit",
            allowed_tool_names=allowed,
        )
        self.assertEqual(terminal.reason_code, "length_limit")

    def test_state_machine_scores_correct_and_wrong_boxed_answers(self) -> None:
        task = make_task(answer="42")
        source = "a" * 64
        correct = observe_task(
            task,
            source_semantic_sha256=source,
            generate_round=lambda *_: generated(r"\boxed{42}"),
        )
        wrong = observe_task(
            task,
            source_semantic_sha256=source,
            generate_round=lambda *_: generated(r"\boxed{41}"),
        )
        self.assertEqual((correct.status, correct.derived_tool_necessary), ("correct", 0))
        self.assertEqual((wrong.status, wrong.derived_tool_necessary), ("wrong_value", 1))
        self.assertEqual(correct.executed_tool_calls, 0)

    def test_tool_attempt_is_rejected_then_second_round_can_finish(self) -> None:
        task = make_task(answer="42")
        calls: list[tuple[int, list[dict[str, str]]]] = []

        def callback(messages, _tools, _task_id, round_index):
            calls.append((round_index, list(messages)))
            if round_index == 1:
                return generated(
                    '<tool_call>{"name":"get_last_result","arguments":{}}</tool_call>'
                )
            return generated(r"\boxed{42}")

        result = observe_task(
            task,
            source_semantic_sha256="b" * 64,
            generate_round=callback,
        )
        self.assertEqual(result.derived_tool_necessary, 0)
        self.assertEqual(result.rejected_tool_call_attempts, 1)
        self.assertEqual(result.executed_tool_calls, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1][-1]["content"].startswith("Tool execution"), True)

    def test_retry_exhaustion_and_length_limit_remain_null(self) -> None:
        task = make_task()
        exhausted = observe_task(
            task,
            source_semantic_sha256="c" * 64,
            generate_round=lambda *_: generated("no boxed answer"),
        )
        self.assertEqual(exhausted.derived_tool_necessary, None)
        self.assertEqual(exhausted.terminal_reason, "retry_exhausted")
        self.assertEqual(exhausted.format_failures, 2)
        length = observe_task(
            task,
            source_semantic_sha256="d" * 64,
            generate_round=lambda *_: generated(
                "truncated",
                finish_reason="length_limit",
                generated_count=1024,
            ),
        )
        self.assertEqual(length.derived_tool_necessary, None)
        self.assertEqual(length.terminal_reason, "length_limit")

    def test_backend_error_aborts_without_becoming_a_label(self) -> None:
        def fail(*_args):
            raise RuntimeError("backend detail must not become label one")

        with self.assertRaisesRegex(
            ProbeMaterializationGenerationError, "RuntimeError"
        ):
            observe_task(
                make_task(),
                source_semantic_sha256="e" * 64,
                generate_round=fail,
            )

    def test_summary_preserves_zero_one_null_and_no_execution(self) -> None:
        task = make_task(answer="42")
        observations = []
        for task_id, text, finish, count in (
            (11001, r"\boxed{42}", "eos", 1),
            (11002, r"\boxed{41}", "eos", 1),
            (11003, "truncated", "length_limit", 1024),
        ):
            current = replace(task, id=task_id)
            observations.append(
                observe_task(
                    current,
                    source_semantic_sha256=str(task_id % 10) * 64,
                    generate_round=lambda *_, text=text, finish=finish, count=count: generated(
                        text, finish_reason=finish, generated_count=count
                    ),
                )
            )
        summary = summarize_observations(observations)
        self.assertEqual(summary["label_counts"], {"0": 1, "1": 1, "null": 1})
        self.assertEqual(summary["executed_tool_calls"], 0)


if __name__ == "__main__":
    unittest.main()
