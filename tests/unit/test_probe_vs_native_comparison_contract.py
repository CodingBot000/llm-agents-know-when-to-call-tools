from __future__ import annotations

import copy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import probe_vs_native_comparison_contract as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_probe_vs_native_comparison.py"


class ProbeVsNativeComparisonContractTests(unittest.TestCase):
    def test_fresh_contract_is_stable_and_performance_blind(self) -> None:
        first = contract.build_contract()
        second = contract.build_contract()
        self.assertEqual(first, second)
        self.assertFalse(first["authoring_boundary"]["paired_disagreement_or_correctness_counts_observed"])
        self.assertFalse(first["scope_boundaries"]["fit_partial_fit_refit"])
        self.assertEqual(first["comparison_policy"]["probe"]["candidate_index"], 4)

    def test_stored_contract_matches_fresh_derivation(self) -> None:
        stored = contract.verify_contract()
        self.assertEqual(stored, contract.build_contract())

    def test_common_population_null_and_mcnemar_rules_are_fixed(self) -> None:
        policy = contract.build_contract()["comparison_policy"]
        self.assertEqual(policy["common_primary_expected_count_from_native_coverage"], 157)
        self.assertTrue(policy["coverage"]["native_null_never_imputed_as_0_or_1"])
        self.assertTrue(policy["paired_descriptive"]["mcnemar_is_descriptive_not_model_selection"])

    def test_reference_hash_drift_is_rejected(self) -> None:
        original = contract.EXPECTED_REFERENCES["native_evidence"]
        forged = dict(original)
        forged["file_sha256"] = "0" * 64
        with patch.dict(contract.EXPECTED_REFERENCES, {"native_evidence": forged}):
            with self.assertRaisesRegex(contract.ProbeVsNativeContractError, "hash differs"):
                contract.build_contract()

    def test_arbitrary_contract_path_is_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forged.json"
            with self.assertRaisesRegex(contract.ProbeVsNativeContractError, "not fixed"):
                contract.write_contract_atomic(path)
            self.assertFalse(path.exists())

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("paired_contract_cli_test", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(sys.modules, {"agent_tool_reliability.evaluation.probe_vs_native_comparison_contract": None}), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_contract_contains_no_per_row_arrays_or_result_counts(self) -> None:
        value = contract.build_contract()
        encoded = contract.canonical_json_bytes(value).decode("utf-8")
        for forbidden in ('"task_ids"', '"records"', '"both_correct":', '"probe0_native0":'):
            self.assertNotIn(forbidden, encoded)


if __name__ == "__main__":
    unittest.main()
