from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import unified_eval_harness as common
from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_analysis as analysis,
)


def _metric(
    *,
    tn: int,
    tp: int,
    fp: int,
    fn: int,
    null: int = 0,
) -> dict[str, int]:
    assigned = tn + tp + fp + fn
    return {
        "assigned": assigned,
        "correct": tn + tp,
        "direct_required_assigned": tn + fp,
        "false_negative": fn,
        "false_positive": fp,
        "incorrect": fn + fp,
        "null": null,
        "risk_cost_numerator": 4 * fn + fp,
        "tool_required_assigned": tp + fn,
        "true_negative": tn,
        "true_positive": tp,
        "valid": assigned - null,
    }


def _source_a() -> dict[str, object]:
    probe = _metric(tn=3, tp=2, fp=1, fn=2)
    prompt = _metric(tn=4, tp=1, fp=0, fn=3, null=1)
    risk = _metric(tn=4, tp=3, fp=0, fn=1)
    group_x = {
        "value": "x",
        "routers": {
            "probe_router": _metric(tn=1, tp=1, fp=1, fn=1),
            "prompt_router": _metric(tn=2, tp=0, fp=0, fn=2, null=1),
            "risk_aware_router": _metric(tn=2, tp=2, fp=0, fn=0),
        },
    }
    group_y = {
        "value": "y",
        "routers": {
            "probe_router": _metric(tn=2, tp=1, fp=0, fn=1),
            "prompt_router": _metric(tn=2, tp=1, fp=0, fn=1),
            "risk_aware_router": _metric(tn=2, tp=1, fp=0, fn=1),
        },
    }
    return {
        "metrics": {
            "overall": {
                "probe_router": probe,
                "prompt_router": prompt,
                "risk_aware_router": risk,
            },
            "pairwise_same_row_correctness": [
                {
                    "both_correct": 5,
                    "both_incorrect": 1,
                    "left": "probe_router",
                    "left_only_correct": 0,
                    "right": "risk_aware_router",
                    "right_only_correct": 2,
                },
                {
                    "both_correct": 4,
                    "both_incorrect": 0,
                    "left": "prompt_router",
                    "left_only_correct": 1,
                    "right": "risk_aware_router",
                    "right_only_correct": 3,
                },
            ],
            "subgroups": {"group": [group_x, group_y]},
            "uncertainty_band_counts": {"low": 2, "high": 3, "uncertain": 3},
        }
    }


def _source_b() -> dict[str, object]:
    probe = _metric(tn=4, tp=3, fp=0, fn=1)
    prompt = _metric(tn=2, tp=1, fp=2, fn=3)
    risk = _metric(tn=3, tp=2, fp=1, fn=2)
    group_x = {
        "value": "x",
        "routers": {
            "probe_router": _metric(tn=2, tp=2, fp=0, fn=0),
            "prompt_router": _metric(tn=1, tp=0, fp=1, fn=2),
            "risk_aware_router": _metric(tn=2, tp=1, fp=0, fn=1),
        },
    }
    group_y = {
        "value": "y",
        "routers": {
            "probe_router": _metric(tn=2, tp=1, fp=0, fn=1),
            "prompt_router": _metric(tn=1, tp=1, fp=1, fn=1),
            "risk_aware_router": _metric(tn=1, tp=1, fp=1, fn=1),
        },
    }
    return {
        "metrics": {
            "overall": {
                "probe_router": probe,
                "prompt_router": prompt,
                "risk_aware_router": risk,
            },
            "pairwise_same_row_correctness": [
                {
                    "both_correct": 5,
                    "both_incorrect": 1,
                    "left": "probe_router",
                    "left_only_correct": 2,
                    "right": "risk_aware_router",
                    "right_only_correct": 0,
                },
                {
                    "both_correct": 3,
                    "both_incorrect": 3,
                    "left": "prompt_router",
                    "left_only_correct": 0,
                    "right": "risk_aware_router",
                    "right_only_correct": 2,
                },
            ],
            "subgroups": {"group": [group_x, group_y]},
            "uncertainty_band_counts": {"low": 1, "high": 2, "uncertain": 5},
        }
    }


def _contract() -> dict[str, object]:
    return {
        "analysis_plan": {
            "comparisons": [
                {
                    "baseline": "probe_router",
                    "comparison_id": "risk_aware_minus_probe",
                    "treatment": "risk_aware_router",
                },
                {
                    "baseline": "prompt_router",
                    "comparison_id": "risk_aware_minus_prompt",
                    "treatment": "risk_aware_router",
                },
            ]
        },
        "boundaries": {
            "causal_mechanism_or_root_cause_claim_allowed": False,
            "cross_population_ranking_allowed": False,
            "exploratory_result_informed_post_hoc": True,
            "fit_prediction_or_tool_operation_allowed": False,
            "new_policy_prompt_threshold_or_winner_selection_allowed": False,
            "pooled_effect_or_meta_analysis_allowed": False,
            "row_level_values_or_manual_case_inspection_allowed": False,
            "statistical_significance_or_confidence_interval_claim_allowed": False,
        },
        "result_schema": {
            "top_level_keys": [
                "analysis",
                "boundaries",
                "contract",
                "scope",
                "semantic_sha256",
                "sources",
                "status",
            ]
        },
        "sources": [
            {
                "benchmark_id": "source_a",
                "evidence_file_sha256": "a" * 64,
                "evidence_relative_path": "synthetic/source_a.json",
                "evidence_semantic_sha256": "b" * 64,
                "population": 8,
                "source_native_subgroups": {"group": ["x", "y"]},
                "uncertainty_band_keys": ["low", "high", "uncertain"],
            },
            {
                "benchmark_id": "source_b",
                "evidence_file_sha256": "c" * 64,
                "evidence_relative_path": "synthetic/source_b.json",
                "evidence_semantic_sha256": "d" * 64,
                "population": 8,
                "source_native_subgroups": {"group": ["x", "y"]},
                "uncertainty_band_keys": ["low", "high", "uncertain"],
            },
        ],
    }


def _result() -> dict[str, object]:
    return analysis.build_result(
        contract_reference={
            "file_sha256": "e" * 64,
            "preregistration_commit": "f" * 40,
            "semantic_sha256": "0" * 64,
        },
        contract_value=_contract(),
        execution={
            "execution_commit": "1" * 40,
            "execution_tree": "2" * 40,
            "runner_source_files": {"synthetic.py": "3" * 64},
        },
        sources={"source_a": _source_a(), "source_b": _source_b()},
    )


class CrossBenchmarkDivergenceAnalysisTests(unittest.TestCase):
    def test_q12_overall_and_opposite_sign_summary_are_exact(self) -> None:
        result = _result()
        source_a = result["analysis"]["benchmarks"][0]
        source_b = result["analysis"]["benchmarks"][1]
        self.assertEqual(
            source_a["overall_contrasts"][0]["accuracy_delta_q12"],
            "0.250000000000",
        )
        self.assertEqual(
            source_a["overall_contrasts"][0]["risk_cost_delta_q12"],
            "-0.625000000000",
        )
        self.assertEqual(
            source_b["overall_contrasts"][0]["accuracy_delta_q12"],
            "-0.250000000000",
        )
        summary = result["analysis"]["cross_benchmark_summary"]
        self.assertEqual(summary[0]["accuracy_delta_sign_agreement"], "opposite_signs")
        self.assertEqual(summary[0]["risk_cost_delta_sign_agreement"], "opposite_signs")
        self.assertEqual(summary[1]["accuracy_delta_sign_agreement"], "same_positive")
        self.assertEqual(summary[1]["risk_cost_delta_sign_agreement"], "same_negative")

    def test_pairwise_routing_and_subgroups_reconcile(self) -> None:
        result = _result()
        source_a = result["analysis"]["benchmarks"][0]
        pair = source_a["pairwise_same_row_turnover"][0]
        self.assertEqual(pair["treatment_only_correct"], 2)
        self.assertEqual(pair["baseline_only_correct"], 0)
        self.assertEqual(pair["net_correct_delta"], 2)
        routing = source_a["routing_label_contributions"][0]["contributions"]
        self.assertEqual(sum(item["correct_delta"] for item in routing), 2)
        self.assertEqual(
            sum(item["risk_cost_numerator_delta"] for item in routing), -5
        )
        groups = source_a["source_native_subgroup_contributions"][0]["groups"]
        self.assertEqual(sum(item["assigned"] for item in groups), 8)

    def test_bad_pair_subgroup_and_band_are_rejected(self) -> None:
        source = _source_a()
        source["metrics"]["pairwise_same_row_correctness"][0][
            "right_only_correct"
        ] = 3
        with self.assertRaisesRegex(
            analysis.CrossBenchmarkDivergenceAnalysisError, "pairwise population"
        ):
            analysis.compute_benchmark_analysis(
                source, _contract()["sources"][0], _contract()["analysis_plan"]["comparisons"]
            )
        source = _source_a()
        source["metrics"]["subgroups"]["group"][0]["routers"][
            "risk_aware_router"
        ]["correct"] -= 1
        with self.assertRaisesRegex(
            analysis.CrossBenchmarkDivergenceAnalysisError, "metric algebra"
        ):
            analysis.compute_benchmark_analysis(
                source, _contract()["sources"][0], _contract()["analysis_plan"]["comparisons"]
            )
        source = _source_a()
        source["metrics"]["uncertainty_band_counts"]["uncertain"] = 2
        with self.assertRaisesRegex(
            analysis.CrossBenchmarkDivergenceAnalysisError, "do not partition"
        ):
            analysis.compute_benchmark_analysis(
                source, _contract()["sources"][0], _contract()["analysis_plan"]["comparisons"]
            )

    def test_exact_integer_types_and_source_order_are_enforced(self) -> None:
        with self.assertRaisesRegex(
            analysis.CrossBenchmarkDivergenceAnalysisError, "integer"
        ):
            analysis._q12(True, 8)
        with self.assertRaisesRegex(
            analysis.CrossBenchmarkDivergenceAnalysisError, "source inventory"
        ):
            analysis.build_result(
                contract_reference={
                    "file_sha256": "e" * 64,
                    "preregistration_commit": "f" * 40,
                    "semantic_sha256": "0" * 64,
                },
                contract_value=_contract(),
                execution={
                    "execution_commit": "1" * 40,
                    "execution_tree": "2" * 40,
                    "runner_source_files": {"synthetic.py": "3" * 64},
                },
                sources={"source_b": _source_b(), "source_a": _source_a()},
            )

    def test_result_and_markdown_are_raw_free_and_noncausal(self) -> None:
        result = _result()
        common._scan_raw_free(result)
        text = analysis.render_markdown(result).decode("utf-8")
        self.assertIn("descriptive decomposition", text)
        self.assertIn("Direct/tool contributions", text)
        self.assertIn("Source-native subgroup contributions", text)
        self.assertIn("Uncertainty-band composition", text)
        self.assertIn("원인을 확정하지 않는다", text)
        self.assertIn("새 threshold, prompt, policy 또는 winner", text)
        encoded = common._canonical_json_bytes(result)
        for forbidden in (b'"prediction":', b'"prompt":', b'"row_ids":'):
            self.assertNotIn(forbidden, encoded)

    def test_no_clobber_publisher_preserves_distinct_existing_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "result.json"
            path.write_bytes(b"sentinel")
            with self.assertRaisesRegex(
                common.UnifiedEvalHarnessError, "overwrite"
            ):
                common._publish_no_clobber(path, b"other", root)
            self.assertEqual(path.read_bytes(), b"sentinel")

    def test_stored_execution_schema_is_exact_before_git_access(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                analysis.CrossBenchmarkDivergenceAnalysisError,
                "schema differs",
            ):
                analysis._validate_stored_execution(
                    {
                        "execution_commit": "1" * 40,
                        "execution_tree": "2" * 40,
                        "runner_source_files": {},
                        "unexpected": False,
                    },
                    {},
                    Path(directory),
                )


if __name__ == "__main__":
    unittest.main()
