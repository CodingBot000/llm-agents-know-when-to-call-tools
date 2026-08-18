from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

from agent_tool_reliability.evaluation import calculator_live_multistep_contract as contract


class CalculatorLiveMultiStepContractTests(unittest.TestCase):
    def test_population_is_fixed_before_prediction_values(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["population"]["task_ids"], list(contract.SELECTED_TASK_IDS))
        self.assertEqual(value["population"]["difficulty_order"], list(contract.DIFFICULTIES))
        self.assertEqual(value["authoring_boundary"]["prediction_or_probability_values_read"], 0)
        self.assertEqual(value["authoring_boundary"]["source_row_values_read_for_this_contract"], 0)

    def test_frozen_routing_has_no_fit_or_reselection(self) -> None:
        routing = contract.build_contract()["routing"]
        self.assertEqual(routing["threshold"], 0.5)
        self.assertTrue(routing["threshold_equality_routes_tool"])
        self.assertTrue(routing["direct_prediction_is_terminal_tool_skip"])
        self.assertFalse(routing["train_fit_refit_or_threshold_search_allowed"])

    def test_safe_arithmetic_policy_is_exact(self) -> None:
        tool = contract.build_contract()["tool_policy"]
        self.assertEqual(tool["tool_name"], "safe_arithmetic_expression")
        self.assertEqual(tool["allowed_operators"], ["Add", "Sub", "Mult", "FloorDiv", "Mod", "Pow"])
        self.assertTrue(tool["source_step_string_is_verifier_only_not_tool_output_source"])
        self.assertEqual(tool["name_policy"], {"step_1": [], "step_2": ["x"], "step_3": ["y"]})

    def test_metrics_keep_fixed_task_and_step_denominators(self) -> None:
        metrics = contract.build_contract()["metrics"]
        self.assertEqual(metrics["assigned_task_denominator"], 3)
        self.assertEqual(metrics["assigned_step_denominator"], 9)
        self.assertEqual(metrics["zero_division"], "null")

    def test_trace_zero_output_tokens_means_no_generation(self) -> None:
        trace = contract.build_contract()["trace_policy"]
        self.assertEqual(trace["output_tokens"], 0)
        self.assertTrue(trace["output_tokens_zero_means_no_generation_was_performed"])
        self.assertTrue(trace["stopped_later_steps_have_no_trace"])

    def test_interpretation_is_narrow_and_honest(self) -> None:
        interpretation = contract.build_contract()["interpretation"]
        self.assertTrue(interpretation["pilot_is_result_informed_and_calculator_only"])
        self.assertFalse(interpretation["generalization_or_unbiased_claim_allowed"])
        self.assertFalse(interpretation["end_to_end_final_answer_generation_evaluated"])
        self.assertTrue(interpretation["tool_execution_is_live_and_bounded"])

    def test_marker_precedes_source_and_prediction_value_read(self) -> None:
        execution = contract.build_contract()["execution"]
        self.assertTrue(execution["attempt_marker_before_source_row_or_prediction_value_read"])
        self.assertFalse(execution["same_version_retry_after_marker"])
        self.assertFalse(execution["external_side_effects_allowed"])

    def test_tracked_artifacts_forbid_raw_and_per_row_values(self) -> None:
        forbidden = contract.build_contract()["persistence"]["tracked_forbidden"]
        for key in ("instruction", "probabilities", "task_ids", "tool_results", "trace_ids"):
            self.assertIn(key, forbidden)

    def test_fixed_files_match_and_planned_runner_absent(self) -> None:
        contract.verify_anchors()
        for relative in contract.PLANNED_IMPLEMENTATION_FILES:
            self.assertFalse((contract.PROJECT_ROOT / relative).exists())

    def test_tamper_rejected_after_rehash(self) -> None:
        forged = deepcopy(contract.build_contract())
        forged["routing"]["threshold"] = 0.4
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(contract.CalculatorLiveMultiStepContractError, "contract differs"):
            contract.validate_contract(forged)

    def test_writer_rejects_arbitrary_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(contract.CalculatorLiveMultiStepContractError, "path is not fixed"):
                contract.write_contract(contract.build_contract(), Path(directory) / "x.json")

    def test_build_is_value_blind_and_import_light(self) -> None:
        roots = {"langgraph", "numpy", "pyarrow", "safetensors", "torch"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_committed_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
