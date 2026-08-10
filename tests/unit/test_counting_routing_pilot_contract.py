from __future__ import annotations

import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import counting_routing_pilot_contract as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_counting_routing_pilot.py"


class CountingRoutingPilotContractTests(unittest.TestCase):
    def test_contract_is_stable_and_numeric_runtime_free(self) -> None:
        before = contract.numeric_modules_loaded()
        first = contract.build_contract()
        self.assertEqual(first, contract.build_contract())
        self.assertEqual(before, contract.numeric_modules_loaded())
        self.assertEqual(first["data_policy"]["population"], contract.EXPECTED_COUNTING_POPULATION)

    def test_authoring_boundary_is_honest_and_success_blind(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        self.assertTrue(boundary["behavioral_labels_and_three_router_row_decisions_already_observed"])
        self.assertFalse(boundary["counting_tool_action_generation_observed"])
        self.assertFalse(boundary["counting_policy_task_success_metrics_observed"])
        self.assertTrue(boundary["performance_blind_to_pilot_task_success"])

    def test_population_and_null_policy_are_fixed(self) -> None:
        data = contract.build_contract()["data_policy"]
        self.assertEqual(data["environment"], "CountingEnv")
        self.assertEqual(data["population"]["binary_count"], 55)
        self.assertEqual(data["population"]["excluded_null_count"], 5)
        self.assertTrue(data["all_fifty_five_rows_receive_one_shared_tool_action_attempt"])

    def test_generation_parser_and_executor_are_bounded(self) -> None:
        value = contract.build_contract()
        policy = value["model_and_action_policy"]
        self.assertEqual(policy["generation"]["max_new_tokens"], 128)
        self.assertEqual(policy["generation"]["rounds"], 1)
        self.assertFalse(policy["generation"]["do_sample"])
        self.assertEqual(policy["tools"]["ordered_names"], ["combination", "factorial", "permutation"])
        self.assertFalse(value["executor_policy"]["network_subprocess_dynamic_code_or_filesystem_access"])

    def test_primary_metric_keeps_all_assigned_rows_in_denominator(self) -> None:
        policy = contract.build_contract()["policy_evaluation"]
        self.assertIn("denominator-55", policy["primary_metric"])
        self.assertIn("assigned-failure", policy["router_null_outcome"])
        self.assertIn("counterfactual", policy["direct_branch_outcome"]["claim"])

    def test_contract_contains_no_raw_rows_or_pilot_results(self) -> None:
        text = json.dumps(contract.build_contract(), ensure_ascii=False, sort_keys=True)
        for forbidden in (
            '"task_ids"', '"records"', '"instructions"', '"answers"',
            '"tool_arguments"', '"success_rate":', '"tool_result":',
        ):
            self.assertNotIn(forbidden, text)

    def test_tampered_policy_is_rejected(self) -> None:
        forged = copy.deepcopy(contract.build_contract())
        forged["model_and_action_policy"]["generation"]["max_new_tokens"] = 256
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(contract.CountingRoutingPilotContractError, "differs"):
            contract.validate_contract(forged)

    def test_arbitrary_contract_path_is_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forged.json"
            with self.assertRaisesRegex(contract.CountingRoutingPilotContractError, "not fixed"):
                contract.write_contract_atomic(path)
            self.assertFalse(path.exists())

    def test_distinct_existing_contract_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / contract.CONTRACT_RELATIVE_PATH
            path.parent.mkdir(parents=True)
            path.write_bytes(b"unrelated")
            with self.assertRaises(contract.CountingRoutingPilotContractError):
                contract.write_contract_atomic(path, root)
            self.assertEqual(path.read_bytes(), b"unrelated")

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("counting_pilot_contract_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.counting_routing_pilot_contract": None},
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))


if __name__ == "__main__":
    unittest.main()
