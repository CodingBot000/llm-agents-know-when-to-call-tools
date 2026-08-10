from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
import sys

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import (  # noqa: E402
    when2tool_multihop_source_contract as contract,
)


class MultiHopSourceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.references = contract.verify_reference_files()
        cls.implementation = contract.capture_contract_implementation()
        cls.value = contract.build_contract(
            implementation=cls.implementation,
            references=cls.references,
        )

    def test_contract_is_exact_and_result_blind(self) -> None:
        contract.validate_contract(self.value, expected=self.value)
        boundary = self.value["authoring_boundary"]
        self.assertFalse(boundary["multi_hop_parquet_downloaded"])
        self.assertFalse(boundary["multi_hop_row_values_read"])
        self.assertFalse(boundary["probe_score_or_performance_metric_computed"])
        self.assertTrue(boundary["network_metadata_already_observed"])

    def test_remote_files_are_fixed_to_pinned_revision(self) -> None:
        self.assertEqual(self.value["dataset"]["revision"], contract.SOURCE_REVISION)
        self.assertEqual(set(self.value["remote_files"]), {"train", "test"})
        self.assertEqual(
            self.value["remote_files"]["train"]["lfs_sha256"],
            "3ce97ecbff40e1bdcab0863fc67b9aa012b7b3b5310d4935d8c28f575abe8be2",
        )
        self.assertEqual(
            self.value["remote_files"]["test"]["lfs_sha256"],
            "2a8bb3450f5afcc834dae260aa56e33674f5edbc9c6ce7096693198d372f634a",
        )

    def test_expected_multihop_structure_is_preregistered(self) -> None:
        expected = self.value["expected_index"]
        self.assertEqual((expected["train_rows"], expected["test_rows"]), (180, 450))
        self.assertEqual(expected["steps_json_array_length"], 3)
        self.assertTrue(expected["multi_step_exact"])
        self.assertEqual(
            expected["environment_order"],
            ["CalculatorEnv", "CodeExecutorEnv", "RetrieverEnv"],
        )

    def test_execution_is_one_shot_and_source_only(self) -> None:
        execution = self.value["planned_execution"]
        self.assertFalse(execution["same_version_retry_after_marker"])
        self.assertFalse(execution["performance_evaluation_allowed"])
        self.assertEqual(
            execution["operation_order"][1], "durably_write_attempt_marker"
        )
        self.assertEqual(
            execution["operation_order"][-1],
            "publish_tracked_raw_free_manifest_last",
        )
        self.assertEqual(execution["allowed_initial_request_host"], "huggingface.co")
        self.assertEqual(execution["allowed_redirect_host_suffix"], ".hf.co")
        self.assertEqual(execution["redirect_scheme_exact"], "https")
        self.assertTrue(
            self.value["prior_observations"]["v1_transport_correction"][
                "fixed_before_source_access"
            ]
        )

    def test_mutations_reject(self) -> None:
        cases = []
        for path, value in (
            (("expected_index", "test_rows"), 451),
            (("planned_execution", "performance_evaluation_allowed"), True),
            (("remote_files", "train", "lfs_sha256"), "0" * 64),
            (("study_boundary", "official_test_accessed"), True),
        ):
            mutated = deepcopy(self.value)
            cursor = mutated
            for key in path[:-1]:
                cursor = cursor[key]
            cursor[path[-1]] = value
            mutated["semantic_sha256"] = contract.semantic_sha256(mutated)
            cases.append(mutated)
        for mutated in cases:
            with self.subTest(mutated=mutated):
                with self.assertRaises(contract.MultiHopSourceContractError):
                    contract.validate_contract(mutated, expected=self.value)

    def test_fixed_path_rejects_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(contract.MultiHopSourceContractError):
                contract.require_fixed_contract_path(Path(directory) / "contract.json")

    def test_no_clobber_writer_preserves_competing_bytes(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            path = Path(directory) / "value.json"
            path.write_bytes(b"competing")
            with self.assertRaises(contract.MultiHopSourceContractError):
                contract._write_bytes_no_clobber(path, b"expected")
            self.assertEqual(path.read_bytes(), b"competing")

    def test_contract_sources_are_stdlib_only_and_have_no_row_access(self) -> None:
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
        forbidden_calls = {"load_dataset", "read_parquet", "urlopen"}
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
            self.skipTest("contract is authored after source/test files land")
        tracked = json.loads(path.read_text(encoding="utf-8"))
        contract.validate_contract(tracked, expected=self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(tracked))


if __name__ == "__main__":
    unittest.main()
