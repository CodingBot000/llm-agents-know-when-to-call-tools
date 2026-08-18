from __future__ import annotations

from copy import deepcopy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.observability import agent_trace_adapter_contract as contract


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/prepare_agent_trace_adapter_contract.py"
)


class AgentTraceAdapterContractTests(unittest.TestCase):
    def test_event_and_output_fields_are_exact(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["event_schema"]["exact_fields"], list(contract.EVENT_FIELDS))
        self.assertEqual(
            value["mapping_policy"]["output_exact_fields"],
            [
                "schema_version",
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
            ],
        )

    def test_latency_and_token_derivations_are_fixed(self) -> None:
        mapping = contract.build_contract()["mapping_policy"]
        self.assertEqual(
            mapping["tool_latency_ms"]["formula"],
            "(tool_finished_monotonic_ns - tool_started_monotonic_ns) / 1000000",
        )
        self.assertTrue(mapping["tool_latency_ms"]["tool_finish_must_not_precede_start"])
        self.assertEqual(mapping["tokens"]["formula"], "input_tokens + output_tokens")
        self.assertTrue(mapping["tokens"]["overflow_rejected"])

    def test_direct_tool_and_fallback_relations_are_fixed(self) -> None:
        value = contract.build_contract()
        relations = value["relation_policy"]
        self.assertTrue(relations["direct_route"]["tool_timestamps_must_be_null"])
        self.assertTrue(relations["tool_route"]["tool_timestamps_required"])
        self.assertTrue(relations["tool_route"]["tool_result_object_required"])
        fallback = value["mapping_policy"]["fallback_representation"]
        self.assertTrue(fallback["fallback_does_not_create_a_new_route_enum"])
        self.assertTrue(fallback["abstention_uses_final_status_abstained"])

    def test_adapter_stays_independent_from_workflow_clock_and_persistence(self) -> None:
        boundary = contract.build_contract()["adapter_boundary"]
        self.assertFalse(boundary["runtime_adapter_imports_agent_or_workflow_module"])
        self.assertFalse(boundary["filesystem_or_trace_persistence_performed"])
        self.assertFalse(boundary["randomness_clock_or_uuid_calls_allowed"])
        self.assertTrue(boundary["caller_provides_trace_id"])
        self.assertTrue(boundary["caller_provides_monotonic_timestamps"])

    def test_privacy_and_future_production_gate_are_explicit(self) -> None:
        value = contract.build_contract()
        privacy = value["privacy_policy"]
        self.assertEqual(
            privacy["local_sensitive_fields"],
            ["query", "task_id", "tool_result", "trace_id"],
        )
        self.assertTrue(privacy["tracked_per_event_or_trace_record_forbidden"])
        self.assertTrue(privacy["exceptions_may_not_echo_event_values"])
        self.assertTrue(
            value["implementation_plan"][
                "production_trace_requires_a_separate_preregistered_run_contract"
            ]
        )

    def test_contract_is_runtime_and_result_blind(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        self.assertEqual(boundary["existing_local_trace_rows_read"], 0)
        self.assertFalse(boundary["model_or_agent_invoked"])
        self.assertFalse(boundary["workflow_invoked"])
        self.assertFalse(boundary["tool_executed"])
        self.assertFalse(boundary["performance_metric_computed"])
        self.assertFalse(boundary["production_trace_written"])

    def test_base_trace_contract_and_runtime_are_exactly_anchored(self) -> None:
        contract.verify_base_anchors()
        base = contract.build_contract()["base_trace_boundary"]
        self.assertEqual(
            base["contract_semantic_sha256"],
            contract.BASE_TRACE_CONTRACT_SEMANTIC_SHA256,
        )
        self.assertEqual(base["runtime_commit"], contract.BASE_TRACE_RUNTIME_COMMIT)
        self.assertEqual(base["runtime_tree"], contract.BASE_TRACE_RUNTIME_TREE)

    def test_policy_tamper_is_rejected_even_after_rehash(self) -> None:
        forged = deepcopy(contract.build_contract())
        forged["adapter_boundary"]["randomness_clock_or_uuid_calls_allowed"] = True
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.AgentTraceAdapterContractError, "contract differs"
        ):
            contract.validate_contract(forged)

        forged = deepcopy(contract.build_contract())
        forged["mapping_policy"]["tokens"]["formula"] = "input_tokens"
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.AgentTraceAdapterContractError, "contract differs"
        ):
            contract.validate_contract(forged)

    def test_writer_rejects_arbitrary_path_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent-trace-adapter-contract.json"
            with self.assertRaisesRegex(
                contract.AgentTraceAdapterContractError, "path is not fixed"
            ):
                contract.write_contract(contract.build_contract(), path)
            self.assertFalse(path.exists())

    def test_build_is_standard_library_only(self) -> None:
        roots = {"numpy", "torch", "sklearn", "safetensors", "langgraph"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_cli_requires_offline_before_contract_import(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "agent_trace_adapter_contract_cli", SCRIPT
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with mock.patch.dict(
            sys.modules,
            {
                "agent_tool_reliability.observability.agent_trace_adapter_contract": None
            },
        ), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_planned_adapter_is_absent_and_contract_matches_fresh_derivation(self) -> None:
        for relative in contract.PLANNED_IMPLEMENTATION_FILES:
            self.assertFalse((contract.PROJECT_ROOT / relative).exists())
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
