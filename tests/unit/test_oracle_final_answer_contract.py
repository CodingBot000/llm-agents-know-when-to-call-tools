from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

from agent_tool_reliability.evaluation import oracle_final_answer_contract as contract


class OracleFinalAnswerContractTests(unittest.TestCase):
    def test_population_and_oracle_role_are_fixed(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["population"]["task_ids"], list(contract.SELECTED_TASK_IDS))
        self.assertTrue(value["population"]["oracle_route_executes_all_three_bounded_tools"])
        self.assertTrue(value["interpretation"]["diagnostic_control_not_routing_policy"])
        self.assertFalse(value["interpretation"]["generalization_or_unbiased_claim_allowed"])

    def test_generation_and_strict_parser_are_fixed(self) -> None:
        generation = contract.build_contract()["generation"]
        self.assertFalse(generation["do_sample"])
        self.assertFalse(generation["enable_thinking"])
        self.assertEqual(generation["max_new_tokens"], 32)
        self.assertEqual(generation["output_parser_regex"], "^<final>([-+]?\\d+)</final>$")

    def test_failure_categories_are_exact_and_fixed_denominator(self) -> None:
        value = contract.build_contract()
        self.assertEqual(
            value["metrics"]["category_counts"],
            ["exact_match", "result_ignore", "output_fabrication", "format_failure"],
        )
        self.assertEqual(value["metrics"]["assigned_denominator"], 3)
        self.assertTrue(value["metrics"]["fixed_denominator_includes_null_or_format_failure"])

    def test_marker_and_no_retry_precede_operations(self) -> None:
        execution = contract.build_contract()["execution"]
        self.assertTrue(execution["attempt_marker_before_source_model_or_tool_operation"])
        self.assertFalse(execution["same_version_retry_after_marker"])
        self.assertFalse(execution["network_allowed"])

    def test_tracked_outputs_forbid_raw_values(self) -> None:
        forbidden = contract.build_contract()["persistence"]["tracked_forbidden"]
        for key in ("decoded_output", "instruction", "prompt", "tool_results", "trace_ids"):
            self.assertIn(key, forbidden)

    def test_authoring_is_runtime_and_value_blind(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        self.assertEqual(boundary["source_row_values_read_for_this_contract"], 0)
        self.assertFalse(boundary["model_or_tokenizer_loaded"])
        self.assertFalse(boundary["final_answer_generation_performed"])
        self.assertFalse(boundary["tool_executed"])

    def test_anchors_match_and_runner_absent(self) -> None:
        contract.verify_anchors()
        for relative in contract.PLANNED_IMPLEMENTATION_FILES:
            self.assertFalse((contract.PROJECT_ROOT / relative).exists())

    def test_tamper_rejected_after_rehash(self) -> None:
        forged = deepcopy(contract.build_contract())
        forged["generation"]["max_new_tokens"] = 64
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(contract.OracleFinalAnswerContractError, "contract differs"):
            contract.validate_contract(forged)

    def test_writer_rejects_arbitrary_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(contract.OracleFinalAnswerContractError, "path is not fixed"):
                contract.write_contract(contract.build_contract(), Path(directory) / "x.json")

    def test_build_imports_no_numeric_or_model_runtime(self) -> None:
        roots = {"torch", "transformers", "numpy", "pyarrow", "safetensors"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_committed_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
