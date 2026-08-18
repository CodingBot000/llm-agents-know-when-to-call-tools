from __future__ import annotations

from copy import deepcopy
import unittest

from agent_tool_reliability.evaluation import oracle_final_answer_contract_v2 as contract


class OracleFinalAnswerContractV2Tests(unittest.TestCase):
    def test_v1_and_failure_are_exact_predecessors(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["predecessor"]["commit"], contract.V1_COMMIT)
        self.assertEqual(value["predecessor"]["semantic_sha256"], contract.V1_SEMANTIC)
        self.assertEqual(value["failure_evidence"]["file_sha256"], contract.FAILURE_EVIDENCE_SHA256)

    def test_only_change_is_tokenizers_environment_and_zero_warning(self) -> None:
        correction = contract.build_contract()["correction"]
        self.assertFalse(correction["behavior_policy_changed"])
        self.assertFalse(correction["generation_prompt_parser_metric_changed"])
        self.assertEqual(correction["stderr_warning_count_required"], 0)
        self.assertEqual(
            correction["sole_change"],
            "set-TOKENIZERS_PARALLELISM-false-before-tokenizer-use",
        )
        self.assertEqual(
            contract.build_contract()["execution"]["tokenizers_parallelism_environment"],
            "false",
        )

    def test_v2_has_fresh_paths_and_runner(self) -> None:
        value = contract.build_contract()
        self.assertIn("_v2", value["persistence"]["attempt_relative_path"])
        self.assertTrue(all(path.endswith("_v2.py") for path in value["implementation_plan"]["planned_files"]))

    def test_tamper_rejected(self) -> None:
        value = deepcopy(contract.build_contract())
        value["generation"]["max_new_tokens"] = 64
        value["semantic_sha256"] = contract.semantic_sha256(value)
        with self.assertRaisesRegex(contract.OracleFinalAnswerContractV2Error, "contract differs"):
            contract.validate_contract(value)

    def test_anchors_and_committed_bytes_after_runner(self) -> None:
        contract.verify_anchors()
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
