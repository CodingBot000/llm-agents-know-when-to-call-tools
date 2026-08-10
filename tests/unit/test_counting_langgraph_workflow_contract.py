from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import counting_langgraph_workflow_contract as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_counting_langgraph_workflow.py"


class CountingLangGraphWorkflowContractTests(unittest.TestCase):
    def test_fixed_graph_and_fallback_semantics(self) -> None:
        value = contract.build_contract()
        transitions = value["transition_policy"]
        self.assertEqual(
            transitions["direct_path"],
            ["validate_input", "route", "direct_answer", "finalize"],
        )
        self.assertEqual(transitions["maximum_retries"], 0)
        self.assertEqual(transitions["fallback_outcome"], "tool-failure-abstain")
        self.assertTrue(transitions["hindsight_route_flip_forbidden"])

    def test_threshold_is_frozen_not_selected_posthoc(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["routing_policy"]["threshold"], "0.5")
        self.assertTrue(value["routing_policy"]["posthoc_threshold_choice_forbidden"])
        self.assertFalse(value["prior_observations"]["performance_blind_preregistration"])
        self.assertTrue(value["prior_observations"]["threshold_sweep_selected_no_winner"])

    def test_population_and_prior_result_are_honest(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["population"]["assigned_count"], 55)
        self.assertEqual(value["population"]["frozen_direct_route_count"], 42)
        self.assertEqual(value["population"]["frozen_tool_route_count"], 13)
        self.assertEqual(value["prior_observations"]["known_assigned_success_at_threshold_0_5"], 48)

    def test_isolated_exact_langgraph_environment_is_anchored(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["dependency_policy"]["langgraph_version"], "1.2.9")
        self.assertTrue(value["dependency_policy"]["package_install_isolated_from_root_and_probe_locks"])
        self.assertEqual(set(value["fixed_environment"]), {"lock", "project", "python_pin"})

    def test_authoring_boundary_has_no_graph_or_metric_execution(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        self.assertFalse(boundary["graph_constructed_or_invoked"])
        self.assertEqual(boundary["assigned_workflow_rows_executed"], 0)
        self.assertFalse(boundary["new_metric_evaluation_performed"])
        self.assertFalse(boundary["tool_execution_performed"])

    def test_contract_is_raw_free_and_outputs_are_disjoint(self) -> None:
        value = contract.build_contract()
        encoded = contract.canonical_json_bytes(value).decode("utf-8")
        for forbidden in ('"records"', '"task_ids"', '"query"', '"prompts"'):
            self.assertNotIn(forbidden, encoded)
        outputs = value["output_policy"]
        self.assertNotEqual(outputs["local_report"], outputs["raw_free_tracked_evidence"])

    def test_input_or_policy_tamper_is_rejected(self) -> None:
        forged = contract.build_contract()
        forged["transition_policy"]["maximum_retries"] = 1
        with self.assertRaisesRegex(contract.CountingLangGraphWorkflowContractError, "differs"):
            contract.validate_contract(forged)
        expected = dict(contract.EXPECTED_REFERENCES["threshold_sweep_result"])
        expected["file_sha256"] = "0" * 64
        with patch.dict(contract.EXPECTED_REFERENCES, {"threshold_sweep_result": expected}):
            with self.assertRaisesRegex(contract.CountingLangGraphWorkflowContractError, "differs"):
                contract.build_contract()

    def test_arbitrary_contract_path_is_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaisesRegex(contract.CountingLangGraphWorkflowContractError, "not fixed"):
                contract.write_contract_atomic(contract.build_contract(), path)
            self.assertFalse(path.exists())

    def test_cli_requires_offline_before_contract_import(self) -> None:
        spec = importlib.util.spec_from_file_location("workflow_contract_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.counting_langgraph_workflow_contract": None},
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_build_does_not_import_langgraph_or_numeric_packages(self) -> None:
        roots = {"langgraph", "numpy", "torch", "sklearn", "safetensors"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_current_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
