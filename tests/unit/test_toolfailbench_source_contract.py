from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import toolfailbench_source_contract as contract


class ToolFailBenchSourceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = contract.build_contract(
            implementation=contract.capture_implementation(),
            references=contract.verify_reference_files(),
        )

    def test_contract_is_source_only_and_performance_blind(self) -> None:
        contract.validate_contract(self.value, expected=self.value)
        self.assertFalse(self.value["authoring_boundary"]["remote_task_row_values_read"])
        self.assertFalse(self.value["study_boundary"]["performance_metric_observed"])
        self.assertFalse(self.value["study_boundary"]["tool_or_model_execution_performed"])

    def test_source_commit_and_all_15_blobs_are_fixed(self) -> None:
        self.assertEqual(self.value["source"]["commit"], contract.SOURCE_COMMIT)
        self.assertEqual(self.value["source"]["tree"], contract.SOURCE_TREE)
        self.assertEqual(len(self.value["remote_source_files"]), 15)
        self.assertEqual(
            self.value["remote_source_files"]["tasks_v5/finance/tasks.json"]["git_blob_sha1"],
            "ce1d85da47b8ed676153a50aacd070f0532c2d52",
        )

    def test_expected_population_and_taxonomy_are_fixed(self) -> None:
        expected = self.value["expected_index"]
        self.assertEqual((expected["total_rows"], expected["primary_evaluation_rows"]), (1000, 999))
        self.assertEqual((expected["tool_required_rows"], expected["control_rows"]), (750, 250))
        self.assertEqual(expected["tasks_per_domain"], 200)
        self.assertEqual(expected["target_failure_modes_allowed"], list(contract.TARGET_FAILURE_MODES))

    def test_prior_exposed_trace_is_honestly_excluded(self) -> None:
        observed = self.value["prior_observations"]["trace_viewer_exposure"]
        self.assertEqual(observed["exposed_task_ids"], ["RI-FIN-001"])
        self.assertTrue(observed["exclude_from_all_primary_metrics_and_failure_sampling"])
        self.assertEqual(
            self.value["expected_index"]["primary_evaluation_excluded_task_ids"],
            ["RI-FIN-001"],
        )

    def test_planned_runner_is_marker_first_and_no_retry(self) -> None:
        planned = self.value["planned_execution"]
        self.assertEqual(planned["operation_order"][1], "durably_write_attempt_marker")
        self.assertFalse(planned["same_version_retry_after_marker"])
        self.assertFalse(planned["performance_evaluation_allowed"])
        self.assertEqual(planned["allowed_initial_host"], "raw.githubusercontent.com")

    def test_mutations_are_rejected_even_after_rehash(self) -> None:
        cases = []
        for path, replacement in (
            (("source", "commit"), "0" * 40),
            (("expected_index", "total_rows"), 999),
            (("planned_execution", "performance_evaluation_allowed"), True),
            (("prior_observations", "trace_viewer_exposure", "exposed_task_ids"), []),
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
                with self.assertRaises(contract.ToolFailBenchSourceContractError):
                    contract.validate_contract(changed, expected=self.value)

    def test_fixed_contract_path_rejects_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(contract.ToolFailBenchSourceContractError):
                contract.require_fixed_contract_path(Path(directory) / "contract.json")

    def test_no_clobber_writer_preserves_competing_bytes(self) -> None:
        with tempfile.TemporaryDirectory(dir=contract.PROJECT_ROOT) as directory:
            path = Path(directory) / "contract.json"
            path.write_bytes(b"competing")
            with self.assertRaises(contract.ToolFailBenchSourceContractError):
                contract._write_bytes_no_clobber(path, b"expected")
            self.assertEqual(path.read_bytes(), b"competing")

    def test_authoring_sources_are_stdlib_only_without_network_or_rows(self) -> None:
        forbidden_imports = {
            "datasets", "huggingface_hub", "numpy", "pandas", "pyarrow",
            "requests", "safetensors", "sklearn", "torch", "transformers", "urllib",
        }
        forbidden_calls = {"urlopen", "load_dataset", "read_parquet", "fit", "predict"}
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

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation and tests land")
        tracked = json.loads(path.read_text(encoding="utf-8"))
        contract.validate_contract(tracked, expected=self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(tracked))


if __name__ == "__main__":
    unittest.main()
