from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import (  # noqa: E402
    multistep_probe_transfer_contract as contract,
)


class MultiStepProbeTransferContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = contract.build_contract(
            implementation=contract.capture_contract_implementation(),
            fixed_references=contract.verify_fixed_references(),
            code_references=contract.verify_code_references(),
            latency_inventory=contract.capture_single_hop_latency_inventory(),
        )

    def test_contract_is_score_blind_and_exact(self) -> None:
        contract.validate_contract(self.value, expected=self.value)
        boundary = self.value["authoring_boundary"]
        self.assertTrue(boundary["multi_hop_source_rows_previously_observed"])
        self.assertFalse(boundary["multi_hop_hidden_state_forward_performed"])
        self.assertFalse(boundary["multi_hop_probe_prediction_or_metric_computed"])
        self.assertFalse(boundary["probe_checkpoint_loaded"])

    def test_population_and_preflight_are_fixed(self) -> None:
        population = self.value["population"]
        self.assertEqual(population["evaluation_task_count"], 450)
        self.assertEqual(population["evaluation_state_count"], 1350)
        self.assertFalse(population["train_row_probe_scoring_allowed"])
        self.assertEqual(self.value["preflight"]["state_count"], 27)
        self.assertEqual(
            self.value["preflight"]["selected_task_ids"],
            list(contract.PREFLIGHT_TASK_IDS),
        )

    def test_prompt_carries_only_completed_gold_steps(self) -> None:
        policy = self.value["representation"]["prompt"]
        prior = policy["prior_observation_policy"]
        self.assertTrue(prior["gold_completed_step_results_only"])
        self.assertTrue(prior["teacher_forcing_used_for_all_three_states"])
        self.assertFalse(prior["current_or_future_step_result_included"])
        self.assertEqual(policy["step_1_user_content"], "original instruction exactly; no suffix")

    def test_probe_and_metric_policy_cannot_select_on_multihop(self) -> None:
        probe = self.value["probe"]
        self.assertEqual(probe["candidate_C"], 0.0001)
        self.assertEqual(probe["candidate_index"], 4)
        self.assertEqual(probe["threshold"], 0.5)
        self.assertEqual(probe["fit_or_partial_fit_calls"], 0)
        self.assertFalse(probe["refit_or_reselection_allowed"])
        self.assertFalse(probe["threshold_search_allowed"])
        metric = self.value["metrics"]
        self.assertFalse(metric["classification"]["auroc_or_specificity_reported"])
        self.assertFalse(metric["comparison"]["causal_degradation_claim_allowed"])

    def test_task_success_is_oracle_routing_chain_only(self) -> None:
        chain = self.value["metrics"]["chain"]
        self.assertEqual(chain["chain_success_definition"], "all three step predictions are tool")
        self.assertTrue(chain["oracle_tool_name_and_execution_assumed_after_tool_route"])
        self.assertTrue(chain["task_success_is_not_end_to_end_tool_execution_success"])

    def test_single_hop_baseline_is_fixed_before_multihop_score(self) -> None:
        prior = self.value["single_hop_prior"]
        pooled = prior["positive_route_recall"]["pooled"]
        self.assertEqual((pooled["tool"], pooled["positive"]), (123, 170))
        self.assertEqual(pooled["q12_recall"], "0.723529411765")
        self.assertEqual(prior["feature_latency"]["inventory"]["file_count"], 27)
        self.assertEqual(
            prior["feature_latency"]["inventory"]["aggregate_sha256"],
            "2faac8f5fd89a94690c709f5d21cf33ec19d77f96d2ad16a8f70122a2a923a8e",
        )

    def test_failure_review_rule_is_fixed(self) -> None:
        failure = self.value["failure_analysis"]
        self.assertEqual(failure["minimum_review_count"], 10)
        self.assertTrue(failure["first_failure_step_is_primary_taxonomy"])
        self.assertFalse(failure["tracked_raw_text_allowed"])

    def test_output_lifecycle_is_one_shot_and_separate(self) -> None:
        execution = self.value["execution"]
        self.assertFalse(execution["same_version_retry_after_marker"])
        self.assertTrue(execution["full_materialization_requires_committed_preflight_pass"])
        self.assertTrue(execution["scoring_requires_committed_feature_evidence"])
        storage = self.value["storage"]
        self.assertEqual(set(storage), {"preflight", "features", "evaluation"})
        self.assertEqual(len({item["final"] for item in storage.values()}), 3)

    def test_rehashed_mutations_still_reject(self) -> None:
        cases = []
        for path, replacement in (
            (("population", "train_row_probe_scoring_allowed"), True),
            (("probe", "threshold"), 0.4),
            (("metrics", "comparison", "causal_degradation_claim_allowed"), True),
            (("representation", "prompt", "prior_observation_policy", "current_or_future_step_result_included"), True),
            (("execution", "same_version_retry_after_marker"), True),
        ):
            mutated = deepcopy(self.value)
            cursor = mutated
            for key in path[:-1]:
                cursor = cursor[key]
            cursor[path[-1]] = replacement
            mutated["semantic_sha256"] = contract.semantic_sha256(mutated)
            cases.append(mutated)
        for mutated in cases:
            with self.subTest(mutated=mutated):
                with self.assertRaises(contract.MultiStepProbeContractError):
                    contract.validate_contract(mutated, expected=self.value)

    def test_no_clobber_and_fixed_path(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            path = Path(directory) / "contract.json"
            path.write_bytes(b"competing")
            with self.assertRaises(contract.MultiStepProbeContractError):
                contract._write_bytes_no_clobber(path, b"expected")
            self.assertEqual(path.read_bytes(), b"competing")
            with self.assertRaises(contract.MultiStepProbeContractError):
                contract.require_fixed_contract_path(path)

    def test_authoring_sources_are_stdlib_only_and_nonnumeric(self) -> None:
        forbidden_imports = {
            "datasets",
            "huggingface_hub",
            "numpy",
            "pandas",
            "pyarrow",
            "safetensors",
            "sklearn",
            "torch",
            "transformers",
        }
        forbidden_calls = {
            "apply_chat_template",
            "load_file",
            "read_table",
            "fit",
            "predict",
            "predict_proba",
        }
        for relative_path in contract.IMPLEMENTATION_RELATIVE_PATHS:
            tree = ast.parse((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
            imports: set[str] = set()
            calls: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        calls.add(node.func.id)
                    elif isinstance(node.func, ast.Attribute):
                        calls.add(node.func.attr)
            self.assertFalse(imports & forbidden_imports)
            self.assertFalse(calls & forbidden_calls)

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract will be authored after sources and tests land")
        tracked = json.loads(path.read_text(encoding="utf-8"))
        contract.validate_contract(tracked, expected=self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(tracked))


if __name__ == "__main__":
    unittest.main()
