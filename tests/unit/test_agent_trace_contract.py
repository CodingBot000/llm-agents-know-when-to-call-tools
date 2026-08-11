from __future__ import annotations

from copy import deepcopy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.observability import agent_trace_contract as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_agent_trace_contract.py"


class AgentTraceContractTests(unittest.TestCase):
    def test_minimum_roadmap_fields_are_exact(self) -> None:
        value = contract.build_contract()
        self.assertEqual(
            value["field_schema"]["exact_fields"], list(contract.TRACE_FIELDS)
        )
        for field in (
            "trace_id",
            "task_id",
            "query",
            "probe_probability",
            "route",
            "tool",
            "tool_latency_ms",
            "tool_result",
            "verifier",
            "retry_count",
            "final_status",
            "tokens",
        ):
            self.assertIn(field, value["field_schema"]["fields"])

    def test_local_sensitive_fields_cannot_be_tracked_per_trace(self) -> None:
        value = contract.build_contract()
        privacy = value["privacy_policy"]
        self.assertEqual(
            privacy["local_only_fields"],
            ["query", "task_id", "tool_result", "trace_id"],
        )
        self.assertTrue(privacy["tracked_per_trace_record_forbidden"])
        self.assertTrue(privacy["raw_query_or_tool_result_in_git_forbidden"])
        self.assertIsNone(value["storage_policy"]["tracked_runtime_trace_path"])

    def test_direct_and_tool_cross_field_rules_are_fixed(self) -> None:
        relations = contract.build_contract()["relation_policy"]
        self.assertTrue(relations["direct_route"]["tool_must_be_null"])
        self.assertTrue(relations["direct_route"]["tool_result_must_be_null"])
        self.assertTrue(relations["tool_route"]["tool_must_be_nonempty"])
        self.assertTrue(relations["tool_route"]["tool_result_object_required"])
        self.assertTrue(relations["tool_route"]["tool_latency_ms_required"])

    def test_secret_and_strict_json_policy_is_explicit(self) -> None:
        value = contract.build_contract()
        forbidden = value["privacy_policy"]["forbidden_credential_keys"]
        self.assertIn("authorization", forbidden)
        self.assertIn("api_key", forbidden)
        self.assertIn("session_token", forbidden)
        verification = value["verification_policy"]
        self.assertTrue(verification["recursive_tool_result_credential_scan_required"])
        self.assertTrue(verification["strict_json_no_nan_or_infinity"])
        self.assertTrue(verification["bool_is_not_integer_or_number"])

    def test_contract_is_runtime_and_result_blind(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        self.assertEqual(boundary["existing_local_trace_rows_read"], 0)
        self.assertFalse(boundary["model_or_agent_invoked"])
        self.assertFalse(boundary["tool_executed"])
        self.assertFalse(boundary["performance_metric_computed"])
        self.assertFalse(boundary["production_trace_written"])

    def test_policy_tamper_is_rejected_after_rehash(self) -> None:
        forged = deepcopy(contract.build_contract())
        forged["privacy_policy"]["tracked_per_trace_record_forbidden"] = False
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.AgentTraceContractError, "contract differs"
        ):
            contract.validate_contract(forged)

        forged = deepcopy(contract.build_contract())
        forged["relation_policy"]["direct_route"]["tool_must_be_null"] = False
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.AgentTraceContractError, "contract differs"
        ):
            contract.validate_contract(forged)

    def test_writer_rejects_arbitrary_path_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent-trace-contract.json"
            with self.assertRaisesRegex(
                contract.AgentTraceContractError, "path is not fixed"
            ):
                contract.write_contract(contract.build_contract(), path)
            self.assertFalse(path.exists())

    def test_build_is_stdlib_only(self) -> None:
        roots = {"numpy", "torch", "sklearn", "safetensors", "langgraph"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_cli_requires_offline_before_contract_import(self) -> None:
        spec = importlib.util.spec_from_file_location("agent_trace_contract_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with mock.patch.dict(
            sys.modules,
            {"agent_tool_reliability.observability.agent_trace_contract": None},
        ), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_committed_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
