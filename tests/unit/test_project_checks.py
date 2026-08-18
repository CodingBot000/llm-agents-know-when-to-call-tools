from __future__ import annotations

from unittest.mock import patch
import unittest

from scripts import check


class ProjectChecksTests(unittest.TestCase):
    def test_portable_scope_is_explicit_and_does_not_use_discovery(self) -> None:
        commands = check.commands_for("portable")
        test_command = commands[1]
        self.assertIn("unittest", test_command)
        self.assertNotIn("discover", test_command)
        self.assertIn("tests.unit.test_resource_snapshot", test_command)
        self.assertIn("tests.unit.test_agent_trace_adapter_contract", test_command)
        self.assertIn("tests.unit.test_agent_trace_adapter", test_command)
        self.assertIn("tests.unit.test_agent_trace_integration_smoke_contract", test_command)
        self.assertIn("tests.unit.test_agent_trace_integration_smoke_contract_v2", test_command)
        self.assertIn("tests.unit.test_calculator_live_multistep_contract", test_command)
        self.assertIn("tests.unit.test_oracle_final_answer_contract", test_command)
        self.assertIn("tests.unit.test_oracle_final_answer_diagnostic", test_command)
        self.assertIn("tests.unit.test_oracle_final_answer_contract_v2", test_command)
        self.assertIn("tests.unit.test_oracle_final_answer_diagnostic_v2", test_command)
        self.assertIn("tests.integration.test_unified_eval_harness_cli", test_command)
        self.assertIn(
            "tests.integration.test_agent_trace_adapter_contract_cli", test_command
        )
        self.assertIn("tests.integration.test_agent_trace_adapter", test_command)
        self.assertIn(
            "tests.integration.test_agent_trace_integration_smoke_contract_cli",
            test_command,
        )
        self.assertIn("tests.integration.test_calculator_live_multistep_contract_cli", test_command)
        self.assertIn("tests.integration.test_oracle_final_answer_contract_cli", test_command)
        self.assertIn("tests.integration.test_oracle_final_answer_diagnostic_cli", test_command)
        self.assertIn("tests.integration.test_oracle_final_answer_contract_v2_cli", test_command)
        self.assertIn(
            "tests.integration.test_agent_trace_integration_smoke_contract_v2_cli",
            test_command,
        )
        self.assertFalse(any(command[0] == "git" for command in commands))

    def test_full_scope_is_explicitly_local_artifact_dependent(self) -> None:
        commands = check.commands_for("full")
        self.assertEqual(sum("discover" in command for command in commands), 2)
        with patch("scripts.check.subprocess.run") as run:
            summary = check.run_checks("full")
        self.assertTrue(summary["local_artifact_dependent_tests_included"])
        self.assertEqual(run.call_count, 4)


if __name__ == "__main__":
    unittest.main()
