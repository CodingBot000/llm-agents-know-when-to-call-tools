from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    bfcl_failure_aware_confirmation_contract as contract,
)


class BFCLFailureAwareConfirmationContractTests(unittest.TestCase):
    def _value(self):
        return contract.build_contract(
            require_runner_absent=False, require_outputs_absent=False
        )

    def test_population_and_adapter_are_exact(self) -> None:
        value = self._value()
        population = value["population"]
        self.assertEqual(population["rows"], 479)
        self.assertEqual((population["direct_rows"], population["tool_rows"]), (239, 240))
        self.assertEqual(population["category_counts"], contract.EXPECTED_CATEGORY_COUNTS)
        self.assertEqual(
            population["normalized_tools_row_hashes_sha256"],
            contract.EXPECTED_NORMALIZED_TOOLS_ROW_HASHES_SHA256,
        )
        self.assertEqual(value["adapter"]["type_mapping"]["any"], "omit_type")

    def test_tokenizer_prior_is_nontruncating_and_model_output_blind(self) -> None:
        value = self._value()
        self.assertEqual(value["representation"]["maximum_input_tokens"], 8192)
        self.assertLessEqual(
            max(item["maximum"] for item in value["representation"]["tokenizer_prior"].values()),
            8192,
        )
        self.assertFalse(
            value["boundaries"]["bfcl_model_outputs_or_metrics_observed_before_contract"]
        )
        self.assertTrue(
            value["boundaries"]["tokenizer_only_adapter_diagnostic_observed_before_contract"]
        )

    def test_frozen_policy_and_metrics_have_no_selection(self) -> None:
        value = self._value()
        self.assertEqual(value["routers"]["probe_candidate_index"], 4)
        self.assertEqual(value["routers"]["probe_threshold_inclusive"], 0.5)
        self.assertEqual(
            (value["risk_policy"]["low_threshold_inclusive"], value["risk_policy"]["high_threshold_inclusive"]),
            (0.2, 0.8),
        )
        self.assertFalse(value["metrics"]["winner_selection"])
        self.assertEqual(
            value["metrics"]["null_confusion_policy"],
            "direct_required_null_is_false_positive_and_tool_required_null_is_false_negative",
        )
        self.assertFalse(value["routers"]["threshold_or_policy_search_on_bfcl"])

    def test_honest_prior_records_negative_toolfailbench_result(self) -> None:
        observed = self._value()["prior_observations"]
        self.assertTrue(observed["design_is_failure_informed_by_toolfailbench"])
        self.assertTrue(
            observed["toolfailbench_959_result"]
            ["risk_aware_underperformed_probe_on_toolfailbench"]
        )
        self.assertFalse(observed["bfcl_model_output_or_metric_observed"])

    def test_contract_is_raw_free_and_contains_no_row_ids(self) -> None:
        value = self._value()
        contract._scan_raw_free(value)
        serialized = contract.canonical_json_bytes(value)
        index = json.loads(
            (contract.PROJECT_ROOT / contract.SOURCE_INDEX_RELATIVE_PATH).read_text()
        )
        self.assertFalse(
            any(
                contract.canonical_json_bytes(item["row_id"]) in serialized
                for item in index["records"]
            )
        )

    def test_policy_population_and_prior_tamper_reject_after_rehash(self) -> None:
        expected = self._value()
        for kind in ("threshold", "rows", "prior"):
            forged = deepcopy(expected)
            if kind == "threshold":
                forged["risk_policy"]["high_threshold_inclusive"] = 0.7
            elif kind == "rows":
                forged["population"]["rows"] = 478
            else:
                forged["prior_observations"]["bfcl_model_output_or_metric_observed"] = True
            forged["semantic_sha256"] = contract.semantic_sha256(forged)
            with self.assertRaisesRegex(
                contract.BFCLFailureAwareConfirmationContractError, "differs"
            ):
                contract.validate_contract(forged, expected=expected)

    def test_schema_normalization_distinguishes_property_named_type(self) -> None:
        schema = {
            "type": "dict",
            "properties": {
                "type": {"type": "string"},
                "value": {"type": "float"},
                "opaque": {"type": "any"},
            },
        }
        self.assertEqual(
            contract.normalize_bfcl_schema(schema),
            {
                "type": "object",
                "properties": {
                    "type": {"type": "string"},
                    "value": {"type": "number"},
                    "opaque": {},
                },
            },
        )

    def test_writer_rejects_arbitrary_path(self) -> None:
        payload = contract.pretty_json_bytes(self._value())
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory) / "contract.json"
            with self.assertRaisesRegex(
                contract.BFCLFailureAwareConfirmationContractError, "path differs"
            ):
                contract._write_no_clobber(other, payload)
            self.assertFalse(other.exists())

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation freezes")
        actual = json.loads(path.read_text(encoding="utf-8"))
        expected = self._value()
        self.assertEqual(
            contract.canonical_json_bytes(actual), contract.canonical_json_bytes(expected)
        )


if __name__ == "__main__":
    unittest.main()
