from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import three_router_comparison_contract as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_three_router_comparison.py"


class ThreeRouterComparisonContractTests(unittest.TestCase):
    def test_fresh_contract_is_stable_and_prompt_pairing_blind(self) -> None:
        first = contract.build_contract()
        self.assertEqual(first, contract.build_contract())
        boundary = first["authoring_boundary"]
        self.assertTrue(boundary["probe_vs_native_paired_metrics_already_observed"])
        self.assertTrue(boundary["prompt_aggregate_metrics_already_observed"])
        self.assertFalse(boundary["prompt_involving_row_join_observed"])
        self.assertFalse(boundary["three_way_common_count_observed"])

    def test_stored_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify_contract(), contract.build_contract())

    def test_common_population_and_two_primary_estimands_are_fixed(self) -> None:
        policy = contract.build_contract()["comparison_policy"]
        self.assertEqual(
            policy["common_primary_population"],
            "binary-label-and-probe-binary-and-native-binary-and-prompt-binary",
        )
        self.assertEqual(len(policy["primary_estimands"]), 2)
        self.assertTrue(policy["null_handling"]["never_impute_router_null"])

    def test_result_counts_and_prompt_paired_cells_are_not_embedded(self) -> None:
        encoded = contract.canonical_json_bytes(contract.build_contract()).decode("utf-8")
        for forbidden in (
            '"three_way_common_count":',
            '"probe_correct_prompt_wrong":',
            '"prompt_correct_native_wrong":',
            '"records":',
            '"task_ids":',
        ):
            self.assertNotIn(forbidden, encoded)

    def test_reference_hash_drift_is_rejected(self) -> None:
        forged = dict(contract.EXPECTED_REFERENCES["prompt_evidence"])
        forged["file_sha256"] = "0" * 64
        with patch.dict(contract.EXPECTED_REFERENCES, {"prompt_evidence": forged}):
            with self.assertRaisesRegex(contract.ThreeRouterContractError, "hash differs"):
                contract.build_contract()

    def test_arbitrary_contract_path_is_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forged.json"
            with self.assertRaisesRegex(contract.ThreeRouterContractError, "not fixed"):
                contract.write_contract_atomic(path)
            self.assertFalse(path.exists())

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("three_router_contract_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.three_router_comparison_contract": None},
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))


if __name__ == "__main__":
    unittest.main()
