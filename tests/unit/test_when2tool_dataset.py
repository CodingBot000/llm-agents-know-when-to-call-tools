from dataclasses import replace
import json
import random
import unittest

from agent_tool_reliability.datasets.when2tool import (
    DatasetValidationError,
    RowValidationError,
    SelectionValidationError,
    canonical_json_bytes,
    decode_row,
    select_calculator_smoke,
    strict_json_loads,
    validate_source_tasks,
)


def synthetic_raw_row(task_id: int, difficulty: str) -> dict[str, object]:
    return {
        "id": task_id,
        "difficulty": difficulty,
        "multi_step": False,
        "instruction": f"Synthetic arithmetic prompt {task_id}",
        "env_name": "CalculatorEnv",
        "tools": json.dumps(
            [
                "evaluate_expression",
                "get_last_result",
                "clear_last_result",
            ]
        ),
        "parameters": "{}",
        "answer": str(task_id),
        "steps": "[]",
        "tags": json.dumps(["calculator", "single_round"]),
    }


def synthetic_calculator_tasks():
    tasks = []
    for difficulty, base in (("easy", 1000), ("medium", 2000), ("hard", 3000)):
        for offset in range(20):
            tasks.append(
                decode_row(
                    synthetic_raw_row(base + offset, difficulty),
                    row_index=len(tasks),
                )
            )
    return tasks


class CanonicalJsonTest(unittest.TestCase):
    def test_mapping_order_does_not_change_canonical_bytes(self) -> None:
        left = {"message": "한글", "nested": {"b": 2, "a": 1}}
        right = {"nested": {"a": 1, "b": 2}, "message": "한글"}

        self.assertEqual(canonical_json_bytes(left), canonical_json_bytes(right))
        self.assertIn("한글".encode(), canonical_json_bytes(left))

    def test_non_finite_numbers_and_duplicate_keys_are_rejected(self) -> None:
        with self.assertRaises(DatasetValidationError):
            canonical_json_bytes({"value": float("nan")})
        with self.assertRaises(RowValidationError):
            strict_json_loads('{"value": 1, "value": 2}', context="duplicate")
        with self.assertRaises(RowValidationError):
            strict_json_loads('{"value": 1e999}', context="infinite")


class RowDecodingTest(unittest.TestCase):
    def test_json_string_columns_are_decoded_without_eval(self) -> None:
        task = decode_row(synthetic_raw_row(1000, "easy"), row_index=0)

        self.assertEqual(task.id, 1000)
        self.assertEqual(task.tools[0], "evaluate_expression")
        self.assertEqual(task.parameters, {})
        self.assertEqual(task.steps, ())
        self.assertEqual(task.tags, ("calculator", "single_round"))

    def test_bool_id_and_extra_field_are_rejected(self) -> None:
        bool_id = synthetic_raw_row(1000, "easy")
        bool_id["id"] = True
        extra = synthetic_raw_row(1000, "easy")
        extra["unexpected"] = "value"

        with self.assertRaises(RowValidationError):
            decode_row(bool_id, row_index=0)
        with self.assertRaises(RowValidationError):
            decode_row(extra, row_index=0)

    def test_malformed_or_wrong_json_field_type_is_rejected(self) -> None:
        malformed = synthetic_raw_row(1000, "easy")
        malformed["tools"] = "["
        wrong_type = synthetic_raw_row(1000, "easy")
        wrong_type["parameters"] = "[]"

        with self.assertRaises(RowValidationError):
            decode_row(malformed, row_index=0)
        with self.assertRaises(RowValidationError):
            decode_row(wrong_type, row_index=0)


class SourceAndSelectionTest(unittest.TestCase):
    def test_selection_is_stable_after_input_shuffle(self) -> None:
        tasks = synthetic_calculator_tasks()
        random.Random(17).shuffle(tasks)

        validate_source_tasks(tasks, expected_rows=60)
        selected = select_calculator_smoke(
            tasks,
            expected_per_difficulty=20,
            selected_per_difficulty=4,
        )

        self.assertEqual(
            [task.id for task in selected],
            [1000, 1001, 1002, 1003, 2000, 2001, 2002, 2003, 3000, 3001, 3002, 3003],
        )

    def test_duplicate_ids_are_rejected(self) -> None:
        tasks = synthetic_calculator_tasks()
        tasks[-1] = replace(tasks[-1], id=tasks[0].id)

        with self.assertRaises(RowValidationError):
            validate_source_tasks(tasks, expected_rows=60)

    def test_calculator_contract_and_distribution_are_fail_closed(self) -> None:
        tasks = synthetic_calculator_tasks()
        wrong_tags = list(tasks)
        wrong_tags[0] = replace(wrong_tags[0], tags=("synthetic",))

        with self.assertRaises(SelectionValidationError):
            select_calculator_smoke(
                wrong_tags,
                expected_per_difficulty=20,
                selected_per_difficulty=4,
            )
        with self.assertRaises(SelectionValidationError):
            select_calculator_smoke(
                tasks[:-1],
                expected_per_difficulty=20,
                selected_per_difficulty=4,
            )


if __name__ == "__main__":
    unittest.main()
