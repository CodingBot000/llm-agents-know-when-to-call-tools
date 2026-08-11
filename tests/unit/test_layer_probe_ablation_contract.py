from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    layer_probe_ablation_contract as contract,
)
from agent_tool_reliability.evaluation import unified_eval_harness as common


class LayerProbeAblationContractTests(unittest.TestCase):
    def test_protocol_fixes_two_single_layer_representations(self) -> None:
        value = contract.author_contract()
        protocol = value["ablation_protocol"]
        representations = protocol["representations"]
        self.assertEqual(
            [item["representation_id"] for item in representations],
            ["middle_hidden_tuple_index_14", "last_hidden_tuple_index_28"],
        )
        self.assertEqual([item["tuple_index"] for item in representations], [14, 28])
        self.assertTrue(
            all(item["feature_dimension"] == 2048 for item in representations)
        )
        self.assertEqual(protocol["fit"]["fit_count"], 2)
        self.assertEqual(protocol["fit"]["c"], "0.0001")
        self.assertFalse(protocol["fit"]["new_c_search_allowed"])
        self.assertFalse(protocol["comparison"]["full_29_layer_sweep_allowed"])
        self.assertFalse(
            protocol["comparison"][
                "representation_ranking_or_winner_selection_allowed"
            ]
        )

    def test_contract_is_honest_about_result_informed_validation_scope(self) -> None:
        value = contract.author_contract()
        boundaries = value["boundaries"]
        self.assertTrue(boundaries["all_layer_validation_metrics_already_observed"])
        self.assertTrue(
            boundaries["result_informed_validation_only_descriptive_ablation"]
        )
        self.assertFalse(boundaries["independent_confirmation_claimed"])
        self.assertFalse(boundaries["middle_or_last_single_layer_fit_before_contract"])
        self.assertFalse(
            boundaries["middle_or_last_single_layer_metric_before_contract"]
        )
        self.assertFalse(boundaries["official_test_file_or_row_access_allowed"])
        self.assertFalse(boundaries["production_router_or_policy_change_allowed"])

    def test_predecessor_reference_and_all_layer_anchor_are_exact(self) -> None:
        value = contract.author_contract()
        references = value["source_references"]
        self.assertEqual(len(references), len(contract.REFERENCE_SPECS))
        self.assertEqual(
            {item["reference_id"] for item in references},
            {item["reference_id"] for item in contract.REFERENCE_SPECS},
        )
        self.assertEqual(
            value["ablation_protocol"]["all_layer_reference"],
            contract.ALL_LAYER_REFERENCE,
        )
        self.assertEqual(
            value["ablation_protocol"]["data"]["train_binary_count"], 602
        )
        self.assertEqual(
            value["ablation_protocol"]["data"]["validation_binary_count"], 167
        )

    def test_analysis_freedom_and_boundary_tamper_are_rejected(self) -> None:
        original = contract.author_contract()

        forged = deepcopy(original)
        forged["ablation_protocol"]["representations"].append({
            "feature_dimension": 2048,
            "feature_operation": "select_exact_tuple_index_without_pooling",
            "representation_id": "posthoc_index_20",
            "selection_rationale": "result_based",
            "tuple_index": 20,
        })
        forged["semantic_sha256"] = common._semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.LayerProbeAblationContractError, "content differs"
        ):
            contract.validate_contract(forged)

        forged = deepcopy(original)
        forged["boundaries"]["official_test_file_or_row_access_allowed"] = True
        forged["semantic_sha256"] = common._semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.LayerProbeAblationContractError, "content differs"
        ):
            contract.validate_contract(forged)

    def test_raw_field_and_reference_hash_drift_are_rejected(self) -> None:
        forged = deepcopy(contract.author_contract())
        forged["result_contract"]["prediction"] = "forbidden"
        forged["semantic_sha256"] = common._semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.LayerProbeAblationContractError, "raw field"
        ):
            contract.validate_contract(forged)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "source.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                contract.LayerProbeAblationContractError, "reference hash differs"
            ):
                contract._load_json_with_hash(
                    path,
                    expected_sha256="0" * 64,
                    expected_size=2,
                    root=root,
                )

    def test_committed_contract_is_canonical_and_current(self) -> None:
        value = contract.verify_contract_file()
        self.assertEqual(value, contract.author_contract())
        self.assertEqual(
            contract.canonical_contract_bytes(value),
            common._canonical_json_bytes(value),
        )
        self.assertEqual(len(contract.contract_file_sha256()), 64)


if __name__ == "__main__":
    unittest.main()
