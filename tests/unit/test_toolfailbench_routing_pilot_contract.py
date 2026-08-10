from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent_tool_reliability.evaluation import toolfailbench_routing_pilot_contract as contract


class ToolFailBenchRoutingPilotContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Preregistration required both future runner paths and all outputs to
        # be absent.  Once the separately committed runner stage starts, keep
        # testing the immutable scientific contract from its frozen inputs
        # without reasserting that historical authoring-only boundary.
        cls.value = contract.build_contract(
            references=contract.verify_reference_files(),
            implementation={
                relative: contract._capture_file(relative)
                for relative in contract.IMPLEMENTATION_RELATIVE_PATHS
            },
            selection=contract.derive_selection(),
        )

    def test_authoring_is_score_blind_and_has_no_model_execution(self) -> None:
        boundary = self.value["authoring_boundary"]
        self.assertFalse(boundary["model_weights_loaded"])
        self.assertFalse(boundary["pilot_model_generation_or_forward_performed"])
        self.assertFalse(boundary["pilot_route_predictions_observed"])
        self.assertFalse(boundary["pilot_performance_metric_computed"])
        self.assertFalse(boundary["tool_execution_performed"])
        self.assertTrue(boundary["tokenizer_loaded_for_input_length_diagnostic"])

    def test_deterministic_balanced_selection_is_exact(self) -> None:
        selection = contract.derive_selection()
        self.assertEqual(selection["pilot_rows"], 40)
        self.assertEqual((selection["tool_required_rows"], selection["control_rows"]), (30, 10))
        self.assertEqual(set(selection["cell_counts"].values()), {2})
        self.assertEqual(len(selection["cell_counts"]), 20)
        self.assertEqual(selection["selected_ids_sha256"], contract.SELECTED_IDS_SHA256)
        self.assertEqual(selection["selected_records_sha256"], contract.SELECTED_RECORDS_SHA256)

    def test_selected_task_ids_are_not_persisted_in_contract(self) -> None:
        payload = contract.canonical_json_bytes(self.value)
        selected_ids = contract._selected_ids_for_scan()
        self.assertEqual(len(selected_ids), 40)
        self.assertTrue(all(task_id.encode("utf-8") not in payload for task_id in selected_ids))
        self.assertEqual(
            self.value["selection"]["exclude_before_hash_selection"],
            ["RI-FIN-001"],
        )

    def test_three_routers_and_fixed_probe_are_preregistered(self) -> None:
        routers = self.value["routers"]
        self.assertEqual(set(routers), {"default_agent", "probe_router", "prompt_router", "shared"})
        self.assertEqual(routers["probe_router"]["selected_candidate_index"], 4)
        self.assertEqual(routers["probe_router"]["selected_c"], 0.0001)
        self.assertEqual(
            routers["probe_router"]["classification_rule"],
            "probability_class_1>=0.5_is_tool",
        )
        self.assertTrue(routers["probe_router"]["no_fit_refit_threshold_search_or_selection"])
        self.assertFalse(routers["shared"]["tool_execution"])
        self.assertEqual(
            routers["shared"]["model_revision"],
            "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        )

    def test_prior_tokenization_observation_is_honestly_recorded(self) -> None:
        prior = self.value["prior_observations"]["tokenization_diagnostic"]
        self.assertTrue(prior["tokenizer_loaded"])
        self.assertFalse(prior["model_weights_loaded"])
        self.assertFalse(prior["route_outputs_or_metrics_observed"])
        self.assertEqual(prior["selected_rows_tokenized"], 40)
        self.assertEqual(prior["variants"]["default_agent"]["total_tokens"], 166_394)
        self.assertEqual(prior["variants"]["probe_router"]["total_tokens"], 60_578)
        self.assertEqual(prior["variants"]["prompt_router"]["total_tokens"], 50_474)

    def test_metrics_are_descriptive_with_no_winner_or_threshold_selection(self) -> None:
        metrics = self.value["metrics"]
        boundary = self.value["study_boundary"]
        self.assertTrue(metrics["descriptive_only_no_winner_selection"])
        self.assertTrue(metrics["assigned_denominator_includes_null_predictions"])
        self.assertFalse(boundary["threshold_or_router_selection_allowed"])
        self.assertTrue(boundary["pilot_is_routing_only_pipeline_smoke"])
        self.assertFalse(boundary["pilot_is_population_weighted_estimate"])
        self.assertFalse(boundary["tool_result_or_final_answer_evaluated"])

    def test_two_stage_commit_gate_and_no_retry_are_fixed(self) -> None:
        planned = self.value["planned_execution"]
        persistence = self.value["persistence"]
        self.assertTrue(planned["materialization_evidence_commit_required_before_evaluation"])
        self.assertFalse(planned["network_allowed"])
        self.assertFalse(planned["same_version_retry_after_marker"])
        self.assertTrue(persistence["marker_before_model_load_generation_forward_or_metric"])
        self.assertTrue(persistence["candidate_or_warning_or_crash_blocks_same_version_retry"])
        self.assertTrue(persistence["tracked_evidence_last_no_clobber"])

    def test_frozen_source_and_probe_references_are_current(self) -> None:
        references = contract.verify_reference_files()
        self.assertEqual(
            references["source_manifest"]["file_sha256"],
            "714e1096a9e1bbe9d16ca0c4d3c934158c796589639b61861dee995a9606ecf7",
        )
        self.assertEqual(
            references["probe_checkpoint"]["file_sha256"],
            "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
        )

    def test_mutations_are_rejected_after_rehash(self) -> None:
        cases: list[dict[str, object]] = []
        for path, replacement in (
            (("selection", "rows_per_domain_mode"), 3),
            (("routers", "probe_router", "selected_candidate_index"), 5),
            (("routers", "shared", "tool_execution"), True),
            (("study_boundary", "threshold_or_router_selection_allowed"), True),
            (("planned_execution", "network_allowed"), True),
        ):
            changed = deepcopy(self.value)
            cursor = changed
            for key in path[:-1]:
                cursor = cursor[key]  # type: ignore[index]
            cursor[path[-1]] = replacement  # type: ignore[index]
            changed["semantic_sha256"] = contract.semantic_sha256(changed)
            cases.append(changed)
        for changed in cases:
            with self.subTest(changed=changed):
                with self.assertRaises(contract.ToolFailBenchRoutingPilotContractError):
                    contract.validate_contract(changed, expected=self.value)

    def test_fixed_path_and_no_clobber_preserve_competing_bytes(self) -> None:
        with tempfile.TemporaryDirectory(dir=contract.PROJECT_ROOT) as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaises(contract.ToolFailBenchRoutingPilotContractError):
                contract.require_fixed_contract_path(path)
            path.write_bytes(b"competing")
            with self.assertRaises(contract.ToolFailBenchRoutingPilotContractError):
                contract._write_no_clobber(path, b"expected")
            self.assertEqual(path.read_bytes(), b"competing")

    def test_authoring_sources_have_no_numeric_model_metric_or_network_calls(self) -> None:
        forbidden_imports = {
            "datasets", "huggingface_hub", "numpy", "pandas", "requests",
            "safetensors", "sklearn", "torch", "transformers", "urllib",
        }
        forbidden_calls = {
            "fit", "fit_transform", "generate", "load_dataset", "predict",
            "predict_proba", "read_parquet", "urlopen",
        }
        for relative_path in contract.IMPLEMENTATION_RELATIVE_PATHS:
            tree = ast.parse((contract.PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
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

    def test_cli_requires_offline_before_contract_action(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/prepare_toolfailbench_routing_pilot.py", "verify-contract"],
            cwd=contract.PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires --offline", result.stderr)

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation and tests land")
        tracked = json.loads(path.read_text(encoding="utf-8"))
        contract.validate_contract(tracked, expected=self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(tracked))


if __name__ == "__main__":
    unittest.main()
