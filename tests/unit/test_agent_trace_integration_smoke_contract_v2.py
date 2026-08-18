from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.observability import (
    agent_trace_integration_smoke_contract_v2 as contract,
)


class AgentTraceIntegrationSmokeContractV2Tests(unittest.TestCase):
    def test_v1_is_exact_immutable_predecessor(self) -> None:
        value = contract.build_contract()["predecessor"]
        self.assertEqual(value["commit"], contract.V1_COMMIT)
        self.assertEqual(value["tree"], contract.V1_TREE)
        self.assertEqual(value["file_sha256"], contract.V1_FILE_SHA256)
        self.assertEqual(value["semantic_sha256"], contract.V1_SEMANTIC_SHA256)

    def test_only_correction_is_isolated_workflow_environment(self) -> None:
        correction = contract.build_contract()["correction"]
        self.assertFalse(correction["behavior_policy_changed"])
        self.assertEqual(
            correction["sole_change"],
            "anchor-isolated-workflow-environment-and-test-command",
        )
        self.assertFalse(correction["production_marker_trace_or_result_created"])
        self.assertFalse(correction["v1_runner_prototype_committed"])

    def test_exact_python_langgraph_lock_and_test_location_are_fixed(self) -> None:
        dependency = contract.build_contract()["dependency_policy"]
        self.assertEqual(dependency["python_version"], "3.11.15")
        self.assertEqual(dependency["langgraph_version"], "1.2.9")
        self.assertFalse(dependency["root_environment_langgraph_required"])
        self.assertEqual(
            dependency["runtime_test_module"],
            "tests/workflow/test_agent_trace_integration_smoke.py",
        )
        self.assertEqual(dependency["environment_files"], contract.WORKFLOW_FILES)

    def test_v2_uses_fresh_output_namespace_and_preserves_case_policy(self) -> None:
        value = contract.build_contract()
        self.assertEqual([item["role"] for item in value["case_plan"]], list(contract.CASE_ROLES))
        self.assertIn("integration_smoke_v2", value["persistence"]["attempt_relative_path"])
        self.assertTrue(
            value["implementation_plan"][
                "runtime_tests_execute_only_in_isolated_workflow_environment"
            ]
        )

    def test_anchors_match_and_planned_runner_is_absent(self) -> None:
        contract.verify_anchors()
        for relative in contract.PLANNED_IMPLEMENTATION_FILES:
            self.assertFalse((contract.PROJECT_ROOT / relative).exists())

    def test_tamper_rejected_even_after_rehash(self) -> None:
        forged = deepcopy(contract.build_contract())
        forged["dependency_policy"]["langgraph_version"] = "latest"
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.AgentTraceIntegrationSmokeContractV2Error, "contract differs"
        ):
            contract.validate_contract(forged)

    def test_writer_rejects_arbitrary_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v2.json"
            with self.assertRaisesRegex(
                contract.AgentTraceIntegrationSmokeContractV2Error, "path is not fixed"
            ):
                contract.write_contract(contract.build_contract(), path)

    def test_committed_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
