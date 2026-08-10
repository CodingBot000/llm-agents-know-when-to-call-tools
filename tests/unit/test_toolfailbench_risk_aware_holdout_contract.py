from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_contract as contract,
)


class ToolFailBenchRiskAwareHoldoutContractTests(unittest.TestCase):
    def _value(self):
        return contract.build_contract(
            require_runner_absent=False, require_outputs_absent=False
        )

    def test_holdout_partition_is_exact_and_ids_are_not_persisted(self) -> None:
        value = self._value()
        holdout = value["holdout"]
        self.assertEqual(holdout["holdout_rows"], 959)
        self.assertEqual(holdout["excluded_routing_pilot_rows"], 40)
        self.assertEqual(holdout["excluded_prior_exposed_rows"], 1)
        self.assertEqual(
            holdout["holdout_ids_sha256"], contract.HOLDOUT_IDS_SHA256
        )
        self.assertEqual(holdout["cell_counts"], contract.EXPECTED_CELL_COUNTS)
        serialized = contract.canonical_json_bytes(value)
        index = json.loads(
            (contract.PROJECT_ROOT / contract.SOURCE_INDEX_RELATIVE_PATH).read_text()
        )
        self.assertFalse(
            any(row["task_id"].encode() in serialized for row in index["records"])
        )

    def test_risk_rule_cost_and_honest_prior_are_fixed(self) -> None:
        value = self._value()
        risk = value["risk_policy"]
        self.assertEqual(
            (risk["false_negative_cost"], risk["false_positive_cost"]), (4, 1)
        )
        self.assertEqual(
            (
                risk["low_threshold_inclusive"],
                risk["high_threshold_inclusive"],
            ),
            (0.2, 0.8),
        )
        self.assertEqual(
            risk["secondary_check_in_open_interval"], "fixed_prompt_router"
        )
        self.assertEqual(
            risk["prompt_null_in_uncertainty_band"], "tool_fail_safe"
        )
        self.assertTrue(
            value["prior_observations"]["design_informed_by_40_row_pilot"]
        )
        self.assertFalse(
            value["prior_observations"]
            ["remaining_959_route_predictions_or_metrics_observed"]
        )
        self.assertFalse(
            value["boundaries"]
            ["router_or_threshold_selection_on_holdout_allowed"]
        )

    def test_policy_and_partition_tamper_reject_after_rehash(self) -> None:
        expected = self._value()
        for mutation in ("threshold", "count", "winner"):
            forged = deepcopy(expected)
            if mutation == "threshold":
                forged["risk_policy"]["high_threshold_inclusive"] = 0.7
            elif mutation == "count":
                forged["holdout"]["holdout_rows"] = 958
            else:
                forged["metrics"]["winner_selection"] = True
            forged["semantic_sha256"] = contract.semantic_sha256(forged)
            with self.assertRaisesRegex(
                contract.ToolFailBenchRiskAwareHoldoutContractError, "differs"
            ):
                contract.validate_contract(forged, expected=expected)

    def test_contract_is_raw_free_and_stage_order_is_explicit(self) -> None:
        value = self._value()
        contract._scan_raw_free(value)
        self.assertEqual(value["stage_order"][0], "contract_commit")
        self.assertEqual(
            value["stage_order"][3], "materialization_evidence_commit"
        )
        self.assertEqual(
            value["stage_order"][4], "one_shot_no_fit_evaluation"
        )
        self.assertEqual(value["materialization"]["shard_count"], 20)
        self.assertEqual(
            sum(
                item["row_count"]
                for item in value["materialization"]["shards"]
            ),
            959,
        )

    def test_writer_rejects_arbitrary_path_without_writing(self) -> None:
        payload = contract.pretty_json_bytes(self._value())
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory) / "contract.json"
            with self.assertRaisesRegex(
                contract.ToolFailBenchRiskAwareHoldoutContractError,
                "path differs",
            ):
                contract._write_no_clobber(other, payload)
            self.assertFalse(other.exists())

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation freezes")
        value = json.loads(path.read_text(encoding="utf-8"))
        expected = contract.build_contract(
            require_runner_absent=False, require_outputs_absent=False
        )
        self.assertEqual(
            contract.canonical_json_bytes(value),
            contract.canonical_json_bytes(expected),
        )


if __name__ == "__main__":
    unittest.main()
