from copy import deepcopy
from decimal import Decimal
import unittest

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.evaluation.label_protocol import (
    EMPTY_TOKEN_IDS_SHA256,
    PERSISTENCE_FLAGS,
    FORMAT_RETRY_FEEDBACK,
    MAX_DECODED_CHARS,
    MAX_NEW_TOKENS,
    TOOL_REJECTION_FEEDBACK,
    GeneratedRound,
    LabelArtifactError,
    LabelGenerationError,
    observe_task,
    parse_generated_response,
    summarize_observations,
    validate_persisted_report_safety,
)


def synthetic_task(answer: str = "40") -> When2ToolTask:
    return When2ToolTask(
        id=11001,
        difficulty="easy",
        multi_step=False,
        instruction="Synthetic arithmetic instruction.",
        env_name="CalculatorEnv",
        tools=("evaluate_expression", "get_last_result", "clear_last_result"),
        parameters={},
        answer=answer,
        steps=(),
        tags=("calculator", "single_round"),
    )


def generated(text: str, *, finish_reason: str = "eos") -> GeneratedRound:
    return GeneratedRound(
        decoded_text=text,
        input_token_count=32,
        input_ids_sha256="a" * 64,
        generated_token_count=8,
        generated_token_ids_sha256="d" * 64,
        finish_reason=finish_reason,
        cache_returned=True,
    )


class LabelParserTest(unittest.TestCase):
    def test_single_boxed_decimal_is_parsed_exactly(self) -> None:
        parsed = parse_generated_response(
            "The result is \\boxed{4e1}.", finish_reason="eos"
        )
        self.assertEqual(parsed.kind, "final")
        self.assertEqual(parsed.numeric_candidate, Decimal("40"))

    def test_large_integer_does_not_pass_through_float(self) -> None:
        parsed = parse_generated_response(
            r"\boxed{12345678901234567890123}", finish_reason="eos"
        )
        self.assertEqual(
            parsed.numeric_candidate, Decimal("12345678901234567890123")
        )

    def test_missing_multiple_unclosed_and_non_numeric_boxes_are_not_final(self) -> None:
        cases = {
            "plain answer": ("format_failure", "missing_box"),
            r"\boxed{1} and \boxed{2}": ("ambiguous", "multiple_boxed_values"),
            r"\boxed{1": ("format_failure", "unclosed_box"),
            r"\boxed{1,000}": ("format_failure", "non_numeric_box"),
            r"\boxed{NaN}": ("format_failure", "non_numeric_box"),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                parsed = parse_generated_response(text, finish_reason="eos")
                self.assertEqual((parsed.kind, parsed.reason_code), expected)

    def test_length_limit_wins_even_when_text_looks_complete(self) -> None:
        parsed = parse_generated_response(r"\boxed{40}", finish_reason="length_limit")
        self.assertEqual((parsed.kind, parsed.reason_code), ("failure", "length_limit"))

    def test_unexpected_stop_control_token_and_size_cap_fail_closed(self) -> None:
        stopped = parse_generated_response(r"\boxed{40}", finish_reason="stopped")
        control = parse_generated_response(
            r"\boxed{40}<|unexpected_control|>", finish_reason="eos"
        )
        oversized = parse_generated_response(
            "x" * (MAX_DECODED_CHARS + 1), finish_reason="eos"
        )
        oversized_length = parse_generated_response(
            "x" * (MAX_DECODED_CHARS + 1), finish_reason="length_limit"
        )
        oversized_stopped = parse_generated_response(
            "x" * (MAX_DECODED_CHARS + 1), finish_reason="stopped"
        )
        self.assertEqual((stopped.kind, stopped.reason_code), ("failure", "unexpected_stop"))
        self.assertEqual(
            (control.kind, control.reason_code),
            ("format_failure", "unexpected_control_token"),
        )
        self.assertEqual(
            (oversized.kind, oversized.reason_code),
            ("failure", "decoded_text_too_large"),
        )
        self.assertEqual(
            (oversized_length.kind, oversized_length.reason_code),
            ("failure", "length_limit"),
        )
        self.assertEqual(
            (oversized_stopped.kind, oversized_stopped.reason_code),
            ("failure", "unexpected_stop"),
        )

    def test_strict_tagged_and_bare_tool_calls_are_detected(self) -> None:
        tagged = parse_generated_response(
            '<tool_call>{"name":"evaluate_expression","arguments":'
            '{"expression":"(2+3)*8"}}</tool_call>',
            finish_reason="eos",
        )
        bare = parse_generated_response(
            '{"name":"get_last_result","arguments":{}}', finish_reason="eos"
        )
        self.assertEqual((tagged.kind, tagged.tool_name), ("tool_call", "evaluate_expression"))
        self.assertEqual((bare.kind, bare.tool_name), ("tool_call", "get_last_result"))

    def test_tool_parser_rejects_unknown_extra_duplicate_and_mixed_actions(self) -> None:
        cases = [
            '<tool_call>{"name":"unknown","arguments":{}}</tool_call>',
            '<tool_call>{"name":"get_last_result","arguments":{"x":1}}</tool_call>',
            '<tool_call>{"name":"get_last_result","name":"clear_last_result",'
            '"arguments":{}}</tool_call>',
        ]
        for text in cases:
            with self.subTest(text=text):
                parsed = parse_generated_response(text, finish_reason="eos")
                self.assertEqual(parsed.kind, "format_failure")
        mixed = parse_generated_response(
            '<tool_call>{"name":"get_last_result","arguments":{}}</tool_call>'
            r"\boxed{40}",
            finish_reason="eos",
        )
        self.assertEqual(mixed.kind, "ambiguous")

    def test_deeply_nested_tool_json_does_not_escape_as_recursion_error(self) -> None:
        nested = "[" * 1_100 + "]" * 1_100
        parsed = parse_generated_response(
            '{"name":"evaluate_expression","arguments":{"expression":'
            + nested
            + "}}",
            finish_reason="eos",
        )
        self.assertEqual(parsed.kind, "format_failure")


class LabelStateMachineTest(unittest.TestCase):
    def test_direct_correct_and_wrong_values_map_to_zero_and_one(self) -> None:
        correct = observe_task(
            synthetic_task(),
            source_semantic_sha256="b" * 64,
            generate_round=lambda *args: generated(r"\boxed{40}"),
        )
        wrong = observe_task(
            synthetic_task(),
            source_semantic_sha256="b" * 64,
            generate_round=lambda *args: generated(r"\boxed{41}"),
        )
        self.assertEqual((correct.status, correct.derived_tool_necessary), ("correct", 0))
        self.assertEqual((wrong.status, wrong.derived_tool_necessary), ("wrong_value", 1))

    def test_tool_attempt_is_rejected_then_model_can_recover(self) -> None:
        calls = []

        def scripted(messages, tools, task_id, round_index):
            calls.append((deepcopy(messages), deepcopy(tools), task_id, round_index))
            if round_index == 1:
                return generated(
                    '<tool_call>{"name":"evaluate_expression","arguments":'
                    '{"expression":"5*8"}}</tool_call>'
                )
            return generated(r"\boxed{40}")

        observation = observe_task(
            synthetic_task(),
            source_semantic_sha256="b" * 64,
            generate_round=scripted,
        )
        self.assertEqual(observation.derived_tool_necessary, 0)
        self.assertEqual(observation.rejected_tool_call_attempts, 1)
        self.assertEqual(observation.executed_tool_calls, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0][-1]["content"], TOOL_REJECTION_FEEDBACK)
        self.assertEqual([item.parse_kind for item in observation.rounds], ["tool_call", "final"])

    def test_format_retry_exhaustion_stays_null(self) -> None:
        calls = []

        def scripted(messages, tools, task_id, round_index):
            calls.append(deepcopy(messages))
            return generated("no usable final action")

        observation = observe_task(
            synthetic_task(),
            source_semantic_sha256="b" * 64,
            generate_round=scripted,
        )
        self.assertEqual(observation.status, "unresolved")
        self.assertIsNone(observation.derived_tool_necessary)
        self.assertEqual(observation.format_failures, 2)
        self.assertEqual(calls[1][-1]["content"], FORMAT_RETRY_FEEDBACK)

    def test_generation_error_aborts_instead_of_becoming_positive(self) -> None:
        def failing(*args):
            raise RuntimeError("synthetic backend failure")

        with self.assertRaises(LabelGenerationError):
            observe_task(
                synthetic_task(),
                source_semantic_sha256="b" * 64,
                generate_round=failing,
            )

    def test_impossible_stop_and_empty_metadata_abort_generation(self) -> None:
        impossible = (
            GeneratedRound(
                decoded_text="partial",
                input_token_count=32,
                input_ids_sha256="a" * 64,
                generated_token_count=MAX_NEW_TOKENS,
                generated_token_ids_sha256="d" * 64,
                finish_reason="stopped",
                cache_returned=True,
            ),
            GeneratedRound(
                decoded_text="",
                input_token_count=32,
                input_ids_sha256="a" * 64,
                generated_token_count=0,
                generated_token_ids_sha256="d" * 64,
                finish_reason="empty",
                cache_returned=True,
            ),
        )
        self.assertNotEqual(EMPTY_TOKEN_IDS_SHA256, "d" * 64)
        for value in impossible:
            with self.subTest(finish_reason=value.finish_reason), self.assertRaises(
                LabelGenerationError
            ):
                observe_task(
                    synthetic_task(),
                    source_semantic_sha256="b" * 64,
                    generate_round=lambda *args, _value=value: _value,
                )

    def test_excluded_attention_output_aborts_instead_of_becoming_a_label(self) -> None:
        with self.assertRaisesRegex(LabelGenerationError, "excluded tensors"):
            observe_task(
                synthetic_task(),
                source_semantic_sha256="b" * 64,
                generate_round=lambda *args: GeneratedRound(
                    decoded_text=r"\boxed{40}",
                    input_token_count=32,
                    input_ids_sha256="a" * 64,
                    generated_token_count=8,
                    generated_token_ids_sha256="d" * 64,
                    finish_reason="eos",
                    cache_returned=True,
                    attentions_returned=True,
                ),
            )

    def test_summary_preserves_null_and_probe_eligibility(self) -> None:
        correct = observe_task(
            synthetic_task(),
            source_semantic_sha256="b" * 64,
            generate_round=lambda *args: generated(r"\boxed{40}"),
        )
        wrong = observe_task(
            synthetic_task(),
            source_semantic_sha256="c" * 64,
            generate_round=lambda *args: generated(r"\boxed{41}"),
        )
        # Use distinct IDs for an aggregate without mutating the frozen records.
        wrong = type(wrong)(
            task_id=11002,
            difficulty=wrong.difficulty,
            source_semantic_sha256=wrong.source_semantic_sha256,
            status=wrong.status,
            derived_tool_necessary=wrong.derived_tool_necessary,
            terminal_reason=wrong.terminal_reason,
            rounds=wrong.rounds,
            rejected_tool_call_attempts=wrong.rejected_tool_call_attempts,
            format_failures=wrong.format_failures,
            ambiguous_actions=wrong.ambiguous_actions,
            terminal_failures=wrong.terminal_failures,
        )
        summary = summarize_observations((correct, wrong))
        self.assertEqual(summary["label_counts"]["tool_not_needed_0"], 1)
        self.assertEqual(summary["label_counts"]["tool_needed_1"], 1)
        self.assertTrue(summary["binary_complete"])
        self.assertTrue(summary["probe_eligible"])

    def test_report_safety_rejects_raw_content_and_positive_flags(self) -> None:
        safe = {"persistence": dict(PERSISTENCE_FLAGS), "status": "success"}
        validate_persisted_report_safety(safe)
        for forbidden in ("instruction", "answer", "decoded_text", "input_ids"):
            with self.subTest(forbidden=forbidden), self.assertRaises(LabelArtifactError):
                validate_persisted_report_safety(
                    {
                        "persistence": dict(PERSISTENCE_FLAGS),
                        forbidden: "raw",
                    }
                )
        unsafe_flags = dict(PERSISTENCE_FLAGS)
        unsafe_flags["decoded_outputs_persisted"] = True
        with self.assertRaises(LabelArtifactError):
            validate_persisted_report_safety({"persistence": unsafe_flags})


if __name__ == "__main__":
    unittest.main()
