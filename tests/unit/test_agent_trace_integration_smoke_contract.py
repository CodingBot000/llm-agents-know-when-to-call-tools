from __future__ import annotations

from copy import deepcopy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.observability import (
    agent_trace_integration_smoke_contract as contract,
)


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_agent_trace_integration_smoke.py"


class AgentTraceIntegrationSmokeContractTests(unittest.TestCase):
    def test_three_paths_and_expected_outcomes_are_exact(self) -> None:
        value = contract.build_contract()
        self.assertEqual(
            [item["role"] for item in value["case_plan"]], list(contract.CASE_ROLES)
        )
        self.assertEqual(
            [item["expected_route"] for item in value["case_plan"]],
            ["direct", "tool", "tool"],
        )
        self.assertEqual(
            [item["expected_final_status"] for item in value["case_plan"]],
            ["success", "success", "abstained"],
        )

    def test_exact_graph_tool_and_trace_binding_are_fixed(self) -> None:
        runtime = contract.build_contract()["runtime_policy"]
        self.assertEqual(runtime["case_order"], list(contract.CASE_ROLES))
        self.assertTrue(runtime["bounded_add_is_the_only_tool"])
        self.assertTrue(runtime["adapter_and_store_are_explicit_workflow_dependencies"])
        self.assertIn("adapt_trace", runtime["workflow_nodes"])
        self.assertIn("store_trace", runtime["workflow_nodes"])

    def test_one_shot_no_retry_and_output_paths_are_fixed(self) -> None:
        persistence = contract.build_contract()["persistence"]
        self.assertTrue(persistence["attempt_marker_before_first_workflow_or_tool_operation"])
        self.assertFalse(persistence["same_version_retry_after_marker"])
        self.assertEqual(persistence["attempt_relative_path"], contract.ATTEMPT_RELATIVE_PATH)
        self.assertEqual(persistence["result_relative_path"], contract.RESULT_RELATIVE_PATH)
        self.assertEqual(persistence["evidence_relative_path"], contract.EVIDENCE_RELATIVE_PATH)

    def test_interpretation_is_engineering_only(self) -> None:
        interpretation = contract.build_contract()["interpretation"]
        self.assertTrue(interpretation["engineering_integration_proof_only"])
        self.assertFalse(interpretation["model_or_probe_performance_claim_allowed"])
        self.assertFalse(interpretation["task_success_or_reliability_metric_allowed"])
        self.assertTrue(
            interpretation["token_counts_are_synthetic_whitespace_units_not_model_tokens"]
        )

    def test_contract_authoring_is_runtime_blind(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        for key in (
            "adapter_invoked",
            "langgraph_imported_or_invoked",
            "model_or_probe_invoked",
            "performance_metric_computed",
            "production_trace_written",
            "tool_executed",
        ):
            self.assertFalse(boundary[key])
        self.assertEqual(boundary["existing_local_trace_rows_read"], 0)

    def test_anchor_files_match_and_planned_runner_is_absent(self) -> None:
        contract.verify_anchors()
        for relative in contract.PLANNED_IMPLEMENTATION_FILES:
            self.assertFalse((contract.PROJECT_ROOT / relative).exists())

    def test_policy_tamper_is_rejected_after_rehash(self) -> None:
        forged = deepcopy(contract.build_contract())
        forged["persistence"]["same_version_retry_after_marker"] = True
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.AgentTraceIntegrationSmokeContractError, "contract differs"
        ):
            contract.validate_contract(forged)

    def test_writer_rejects_arbitrary_path_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaisesRegex(
                contract.AgentTraceIntegrationSmokeContractError, "path is not fixed"
            ):
                contract.write_contract(contract.build_contract(), path)
            self.assertFalse(path.exists())

    def test_build_is_standard_library_only(self) -> None:
        roots = {"langgraph", "numpy", "torch", "sklearn", "safetensors"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_cli_requires_offline_before_contract_import(self) -> None:
        spec = importlib.util.spec_from_file_location("integration_smoke_contract_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with mock.patch.dict(
            sys.modules,
            {
                "agent_tool_reliability.observability.agent_trace_integration_smoke_contract": None
            },
        ), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_committed_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
