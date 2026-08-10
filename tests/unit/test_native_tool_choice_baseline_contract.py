from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import native_tool_choice_baseline_contract as contract


class NativeToolChoiceBaselineContractTests(unittest.TestCase):
    def test_current_contract_builds_without_numeric_imports(self) -> None:
        before = contract.numeric_modules_loaded()
        value = contract.build_contract()
        self.assertEqual(before, contract.numeric_modules_loaded())
        self.assertEqual(value["data_policy"]["validation_anchor"], contract.EXPECTED_VALIDATION)
        self.assertFalse(value["authoring_boundary"]["native_tool_choice_predictions_or_metrics_already_observed"])
        self.assertFalse(value["authoring_boundary"]["tool_execution_performed"])

    def test_policy_is_native_one_round_greedy_and_no_tool_execution(self) -> None:
        value = contract.build_contract()
        policy = value["routing_policy"]
        self.assertEqual(policy["generation"]["max_rounds"], 1)
        self.assertEqual(policy["generation"]["max_new_tokens"], 256)
        self.assertFalse(policy["generation"]["do_sample"])
        self.assertFalse(policy["prompt"]["extra_router_instruction_added"])
        self.assertFalse(policy["parse"]["tool_arguments_executed"])
        self.assertFalse(policy["parse"]["direct_answer_correctness_scored"])

    def test_validation_is_development_not_unbiased_test(self) -> None:
        value = contract.build_contract()
        data = value["data_policy"]
        self.assertEqual(data["evaluation_split"], "validation")
        self.assertEqual(data["validation_anchor"]["assigned_count"], 180)
        self.assertEqual(data["validation_anchor"]["binary_valid_count"], 167)
        self.assertIn("not-unbiased-final-test", data["validation_role"])

    def test_router_null_is_excluded_and_coverage_reported(self) -> None:
        value = contract.build_contract()
        self.assertIn("exclude", value["data_policy"]["router_null_handling"])
        metrics = value["metric_policy"]["secondary_metrics"]
        self.assertIn("router_decision_coverage", metrics)
        self.assertFalse(value["metric_policy"]["score_or_auroc_available"])

    def test_output_paths_are_distinct_and_lifecycle_consistent(self) -> None:
        values = {
            contract.CANDIDATE_RELATIVE_PATH,
            contract.LOCAL_RESULT_RELATIVE_PATH,
            contract.EVIDENCE_RELATIVE_PATH,
        }
        self.assertEqual(len(values), 3)
        candidate = contract.PROJECT_ROOT / contract.CANDIDATE_RELATIVE_PATH
        final = contract.PROJECT_ROOT / contract.LOCAL_RESULT_RELATIVE_PATH
        evidence = contract.PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATH
        self.assertFalse(candidate.exists())
        self.assertEqual(final.exists(), evidence.is_file())
        if final.exists():
            self.assertTrue((final / "result.v1.json").is_file())

    def test_tampered_contract_is_rejected(self) -> None:
        value = contract.build_contract()
        forged = copy.deepcopy(value)
        forged["routing_policy"]["generation"]["max_new_tokens"] = 257
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.NativeToolChoiceContractError):
            contract.validate_contract(forged)

    def test_no_raw_rows_or_id_arrays_are_persisted(self) -> None:
        value = contract.build_contract()
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        for forbidden in ('"instructions"', '"answers"', '"task_ids"', '"records"'):
            self.assertNotIn(forbidden, text)

    def test_writer_is_fixed_path_and_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / contract.CONTRACT_RELATIVE_PATH
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"unrelated")
            with self.assertRaises(contract.NativeToolChoiceContractError):
                contract.write_contract(root)
            self.assertEqual(destination.read_bytes(), b"unrelated")

    def test_semantic_hash_is_self_consistent(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["semantic_sha256"], contract.semantic_sha256(value))


if __name__ == "__main__":
    unittest.main()
