from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import unified_eval_harness as common
from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_contract as contract,
)


class CrossBenchmarkDivergenceContractTests(unittest.TestCase):
    def test_contract_is_honest_about_post_hoc_result_informed_scope(self) -> None:
        value = contract.author_contract()
        self.assertTrue(value["boundaries"]["exploratory_result_informed_post_hoc"])
        self.assertTrue(
            value["prior_observations"][
                "all_committed_raw_free_aggregate_fields_already_observed"
            ]
        )
        self.assertFalse(
            value["prior_observations"][
                "cross_benchmark_decomposition_computed_before_contract"
            ]
        )
        self.assertFalse(value["boundaries"]["cross_population_ranking_allowed"])
        self.assertFalse(
            value["boundaries"][
                "causal_mechanism_or_root_cause_claim_allowed"
            ]
        )

    def test_sources_policy_comparisons_and_native_subgroups_are_exact(self) -> None:
        value = contract.author_contract()
        self.assertEqual(
            [item["benchmark_id"] for item in value["sources"]],
            [
                "toolfailbench_risk_aware_holdout",
                "bfcl_failure_aware_confirmation",
            ],
        )
        self.assertEqual(
            {item["population"] for item in value["sources"]}, {959, 479}
        )
        self.assertEqual(
            value["sources"][0]["risk_policy"], contract.SHARED_RISK_POLICY
        )
        self.assertEqual(
            value["sources"][1]["risk_policy"], contract.SHARED_RISK_POLICY
        )
        self.assertEqual(
            [
                item["comparison_id"]
                for item in value["analysis_plan"]["comparisons"]
            ],
            ["risk_aware_minus_probe", "risk_aware_minus_prompt"],
        )
        self.assertEqual(
            list(value["sources"][0]["source_native_subgroups"]),
            ["domain", "target_failure_mode"],
        )
        self.assertEqual(
            list(value["sources"][1]["source_native_subgroups"]),
            ["category", "routing_label"],
        )

    def test_analysis_plan_fixes_reconciliation_without_pooling(self) -> None:
        plan = contract.author_contract()["analysis_plan"]
        self.assertIn(
            "same_row_treatment_only_minus_baseline_only_equals_correct_delta",
            plan["reconciliation_rules"],
        )
        self.assertIn(
            "direct_plus_tool_cost_delta_equals_overall_cost_numerator_delta",
            plan["reconciliation_rules"],
        )
        self.assertFalse(
            plan["cross_benchmark_summary"][
                "combined_or_weighted_effect_allowed"
            ]
        )
        self.assertFalse(
            plan["cross_benchmark_summary"][
                "source_native_subgroup_alignment_allowed"
            ]
        )
        self.assertEqual(
            plan["uncertainty_band_rule"],
            "counts_and_population_shares_only_no_within_band_performance_claim",
        )

    def test_semantic_or_analysis_freedom_tamper_is_rejected(self) -> None:
        value = contract.author_contract()
        forged = deepcopy(value)
        forged["analysis_plan"]["comparisons"].append({
            "baseline": "default_agent",
            "comparison_id": "risk_aware_minus_default",
            "treatment": "risk_aware_router",
        })
        forged["semantic_sha256"] = common._semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.CrossBenchmarkDivergenceContractError,
            "content differs",
        ):
            contract.validate_contract(forged)
        forged = deepcopy(value)
        forged["boundaries"]["cross_population_ranking_allowed"] = True
        forged["semantic_sha256"] = common._semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.CrossBenchmarkDivergenceContractError,
            "content differs",
        ):
            contract.validate_contract(forged)

    def test_source_hash_drift_and_raw_keys_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "source.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                contract.CrossBenchmarkDivergenceContractError,
                "hash differs",
            ):
                contract._load_json_with_hash(
                    path,
                    expected_sha256="0" * 64,
                    root=root,
                )
        forged = deepcopy(contract.author_contract())
        forged["result_schema"]["prediction"] = "secret"
        forged["semantic_sha256"] = common._semantic_sha256(forged)
        with self.assertRaisesRegex(
            contract.CrossBenchmarkDivergenceContractError,
            "raw field",
        ):
            contract.validate_contract(forged)

    def test_committed_contract_is_canonical_and_current(self) -> None:
        value = contract.verify_contract_file()
        self.assertEqual(value, contract.author_contract())
        self.assertEqual(len(contract.contract_file_sha256()), 64)


if __name__ == "__main__":
    unittest.main()
