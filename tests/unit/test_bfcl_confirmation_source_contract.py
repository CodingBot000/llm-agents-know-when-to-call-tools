from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import bfcl_confirmation_source_contract as contract


class BFCLConfirmationSourceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = contract.build_contract(
            implementation=contract.capture_implementation(),
            references=contract.verify_reference_files(),
        )

    def test_contract_is_source_only_and_performance_blind(self) -> None:
        contract.validate_contract(self.value, expected=self.value)
        boundary = self.value["authoring_boundary"]
        study = self.value["study_boundary"]
        self.assertFalse(boundary["remote_task_file_bodies_read"])
        self.assertFalse(boundary["remote_task_row_values_read"])
        self.assertFalse(boundary["model_probe_prompt_or_metric_executed"])
        self.assertFalse(study["confirmation_metric_observed"])
        self.assertFalse(study["model_prompt_or_probe_execution_performed"])

    def test_source_revision_and_five_blobs_are_exact(self) -> None:
        self.assertEqual(self.value["source"]["revision"], contract.SOURCE_REVISION)
        self.assertEqual(self.value["source"]["license"], "Apache-2.0")
        self.assertEqual(len(self.value["remote_source_files"]), 5)
        self.assertEqual(
            self.value["remote_source_files"]["BFCL_v3_irrelevance.json"]["git_blob_sha1"],
            "9daeeff29ddb6ba7edb6383d42ca322a3ad0d7fe",
        )

    def test_population_and_content_blind_selection_are_fixed(self) -> None:
        population = self.value["population_and_selection"]
        self.assertEqual(population["total_source_rows_expected"], 1240)
        self.assertEqual(population["direct_rows_after_exclusion_expected"], 239)
        self.assertEqual(population["positive_rows_per_category"], 60)
        self.assertEqual(
            (population["expected_selected_direct_rows"], population["expected_selected_tool_rows"]),
            (239, 240),
        )
        self.assertEqual(population["expected_selected_rows"], 479)
        self.assertEqual(population["selection_key_hash"], "sha256")
        self.assertIn("row_id", population["selection_key_encoding"])

    def test_prior_preview_exposure_is_honestly_excluded_without_raw_text(self) -> None:
        exposure = self.value["prior_observations"]["search_preview_exposure"]
        self.assertEqual(exposure["exposed_row_ids"], ["irrelevance_62"])
        self.assertTrue(exposure["exclude_from_all_selection_evaluation_and_failure_analysis"])
        self.assertFalse(exposure["raw_query_or_function_text_persisted"])
        serialized = contract.canonical_json_bytes(self.value).decode("utf-8")
        self.assertNotIn("query_text", serialized)
        self.assertNotIn("function_name", serialized)

    def test_chatable_is_excluded_and_function_present_control_is_used(self) -> None:
        categories = self.value["population_and_selection"]["category_order"]
        self.assertNotIn("chatable", categories)
        irrelevance = self.value["remote_source_files"]["BFCL_v3_irrelevance.json"]
        self.assertEqual(irrelevance["routing_label"], "direct")
        self.assertEqual(irrelevance["expected_rows"], 240)

    def test_future_confirmation_cannot_select_policy_on_confirmation_rows(self) -> None:
        study = self.value["study_boundary"]
        self.assertTrue(study["policy_selection_on_confirmation_rows_forbidden"])
        self.assertTrue(study["exact_failure_aware_policy_must_be_separately_preregistered"])
        self.assertEqual(
            study["future_primary_cost"],
            "(4*false_negative + false_positive)/assigned",
        )
        self.assertFalse(study["bfcl_official_answer_correctness_claim_allowed"])

    def test_planned_runner_is_marker_first_content_blind_and_no_retry(self) -> None:
        planned = self.value["planned_execution"]
        self.assertEqual(planned["operation_order"][1], "durably_write_attempt_marker")
        self.assertFalse(planned["same_version_retry_after_marker"])
        self.assertTrue(planned["selection_may_read_row_id_and_category_only"])
        self.assertTrue(planned["selection_must_not_read_query_function_or_answer_values"])
        self.assertFalse(planned["tracked_manifest_contains_row_id_array"])

    def test_mutations_are_rejected_even_after_rehash(self) -> None:
        cases: list[dict[str, object]] = []
        for path, replacement in (
            (("source", "revision"), "0" * 40),
            (("population_and_selection", "positive_rows_per_category"), 61),
            (("population_and_selection", "excluded_row_ids"), []),
            (("study_boundary", "policy_selection_on_confirmation_rows_forbidden"), False),
            (("planned_execution", "same_version_retry_after_marker"), True),
        ):
            changed = deepcopy(self.value)
            cursor = changed
            for key in path[:-1]:
                cursor = cursor[key]
            cursor[path[-1]] = replacement
            changed["semantic_sha256"] = contract.semantic_sha256(changed)
            cases.append(changed)
        for changed in cases:
            with self.subTest(changed=changed):
                with self.assertRaises(contract.BFCLConfirmationSourceContractError):
                    contract.validate_contract(changed, expected=self.value)

    def test_fixed_contract_path_rejects_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(contract.BFCLConfirmationSourceContractError):
                contract.require_fixed_contract_path(Path(directory) / "contract.json")

    def test_no_clobber_writer_preserves_competing_bytes(self) -> None:
        with tempfile.TemporaryDirectory(dir=contract.PROJECT_ROOT) as directory:
            path = Path(directory) / "contract.json"
            path.write_bytes(b"competing")
            with self.assertRaises(contract.BFCLConfirmationSourceContractError):
                contract._write_bytes_no_clobber(path, b"expected")
            self.assertEqual(path.read_bytes(), b"competing")

    def test_authoring_sources_are_stdlib_only_without_network_or_rows(self) -> None:
        forbidden_imports = {
            "datasets", "huggingface_hub", "numpy", "pandas", "pyarrow", "requests",
            "safetensors", "sklearn", "torch", "transformers", "urllib",
        }
        forbidden_calls = {
            "fit", "load_dataset", "predict", "read_csv", "read_json", "urlopen",
        }
        for relative_path in contract.IMPLEMENTATION_RELATIVE_PATHS:
            tree = ast.parse(
                (contract.PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
            )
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
        path = contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation and tests land")
        tracked = json.loads(path.read_text(encoding="utf-8"))
        contract.validate_contract(tracked, expected=self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(tracked))


if __name__ == "__main__":
    unittest.main()
