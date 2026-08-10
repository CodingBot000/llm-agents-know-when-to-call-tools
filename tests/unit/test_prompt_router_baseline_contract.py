from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import prompt_router_baseline_contract as contract


class PromptRouterBaselineContractTests(unittest.TestCase):
    def test_current_contract_builds_without_numeric_imports(self) -> None:
        before = contract.numeric_modules_loaded()
        value = contract.build_contract()
        self.assertEqual(before, contract.numeric_modules_loaded())
        self.assertEqual(value["data_policy"]["validation_anchor"], contract.EXPECTED_VALIDATION)
        self.assertFalse(value["authoring_boundary"]["prompt_router_generation_or_metric_performed"])

    def test_prior_results_are_declared_but_prompt_router_is_unobserved(self) -> None:
        prior = contract.build_contract()["authoring_boundary"]["prior_observations"]
        self.assertTrue(prior["native_validation_result_already_observed"])
        self.assertTrue(prior["probe_vs_native_paired_result_already_observed"])
        self.assertFalse(prior["prompt_router_predictions_or_metrics_already_observed"])
        self.assertEqual(prior["prompt_router_prompt_candidates_compared"], 0)

    def test_prompt_is_single_exact_tool_direct_classifier(self) -> None:
        policy = contract.build_contract()["routing_policy"]
        prompt = policy["prompt"]
        self.assertIn("Return exactly one uppercase word: TOOL or DIRECT.", prompt["system_prompt"])
        self.assertEqual(prompt["source"], "phase2-reproduction-plan-single-example-no-candidate-search")
        self.assertFalse(prompt["tools_argument_passed_to_chat_template"])
        self.assertFalse(prompt["enable_thinking"])
        self.assertEqual(policy["generation"]["max_rounds"], 1)
        self.assertEqual(policy["generation"]["max_new_tokens"], 16)
        self.assertFalse(policy["generation"]["do_sample"])

    def test_parser_is_exact_case_sensitive_and_never_executes_tools(self) -> None:
        parse = contract.build_contract()["routing_policy"]["parse"]
        self.assertIn("exactly-TOOL", parse["tool_prediction"])
        self.assertIn("exactly-DIRECT", parse["direct_prediction"])
        self.assertFalse(parse["case_folding"])
        self.assertIn("noncanonical_output", parse["null_prediction"])
        self.assertFalse(parse["tool_execution_performed"])

    def test_validation_and_null_population_are_fixed(self) -> None:
        value = contract.build_contract()
        data = value["data_policy"]
        self.assertEqual(data["validation_anchor"]["assigned_count"], 180)
        self.assertEqual(data["validation_anchor"]["binary_valid_count"], 167)
        self.assertIn("exclude", data["label_null_handling"])
        self.assertIn("exclude", data["router_null_handling"])
        self.assertIn("not-unbiased-final-test", data["validation_role"])

    def test_output_paths_are_distinct_and_current_result_is_complete(self) -> None:
        paths = {
            contract.CANDIDATE_RELATIVE_PATH,
            contract.LOCAL_RESULT_RELATIVE_PATH,
            contract.EVIDENCE_RELATIVE_PATH,
        }
        self.assertEqual(len(paths), 3)
        self.assertFalse(
            (contract.PROJECT_ROOT / contract.CANDIDATE_RELATIVE_PATH).exists()
        )
        self.assertTrue(
            (contract.PROJECT_ROOT / contract.LOCAL_RESULT_RELATIVE_PATH).is_dir()
        )
        self.assertTrue(
            (contract.PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATH).is_file()
        )

    def test_tampered_prompt_or_generation_is_rejected(self) -> None:
        value = contract.build_contract()
        for path, replacement in (
            (("routing_policy", "prompt", "system_prompt"), "choose well"),
            (("routing_policy", "generation", "max_new_tokens"), 17),
        ):
            forged = copy.deepcopy(value)
            cursor = forged
            for key in path[:-1]:
                cursor = cursor[key]
            cursor[path[-1]] = replacement
            forged["semantic_sha256"] = contract.semantic_sha256(forged)
            with self.assertRaises(contract.PromptRouterContractError):
                contract.validate_contract(forged)

    def test_no_raw_rows_or_prediction_arrays_are_persisted(self) -> None:
        text = json.dumps(contract.build_contract(), ensure_ascii=False, sort_keys=True)
        for forbidden in ('"instructions"', '"answers"', '"task_ids"', '"records"', '"predictions"'):
            self.assertNotIn(forbidden, text)

    def test_writer_is_fixed_path_and_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / contract.CONTRACT_RELATIVE_PATH
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"unrelated")
            with self.assertRaises(contract.PromptRouterContractError):
                contract.write_contract(root)
            self.assertEqual(destination.read_bytes(), b"unrelated")

    def test_semantic_hash_is_self_consistent(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["semantic_sha256"], contract.semantic_sha256(value))


if __name__ == "__main__":
    unittest.main()
