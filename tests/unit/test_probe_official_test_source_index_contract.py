from __future__ import annotations

import ast
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from agent_tool_reliability.evaluation import (
    probe_official_test_source_index_contract as contract,
)


class OfficialTestSourceIndexContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.value = contract._strict_json(
            contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH,
            "tracked source-index contract",
        )
        cls.inputs = cls.value["anchors"]
        cls.implementation = cls.value["implementation"]

    def assert_rejected(self, value: object) -> None:
        with self.assertRaises(contract.OfficialTestSourceIndexContractError):
            contract.validate_source_index_contract(
                value,
                expected_inputs=self.inputs,
                expected_implementation=self.implementation,
            )

    def test_tracked_contract_matches_frozen_derivation(self) -> None:
        contract.validate_source_index_contract(
            self.value,
            expected_inputs=self.inputs,
            expected_implementation=self.implementation,
        )
        self.assertEqual(
            contract.sha256_file(
                contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
            ),
            "1544609046dd40af2e33a0811d43c14e69d5774a745c0a13118bb7f4aef712b7",
        )

    def test_predecessors_and_verified_blob_are_exact(self) -> None:
        anchors = self.inputs["anchors"]
        self.assertEqual(
            anchors["verified_http_blob"]["file_sha256"],
            contract.EXPECTED_BLOB_SHA256,
        )
        self.assertEqual(
            anchors["verified_http_blob"]["size_bytes"],
            contract.EXPECTED_BLOB_SIZE,
        )
        self.assertEqual(self.inputs["pyarrow_version"], "21.0.0")
        self.assertEqual(
            self.inputs["predecessor_result_commit"],
            contract.PREDECESSOR_RESULT_COMMIT,
        )

    def test_authoring_boundary_is_performance_and_row_blind(self) -> None:
        boundary = self.value["authoring_boundary"]
        self.assertTrue(boundary["blob_bytes_read_only_for_sha256"])
        self.assertTrue(boundary["performance_blind_to_official_test"])
        for key in (
            "contract_author_imported_pyarrow_or_numeric_packages",
            "contract_author_opened_parquet",
            "contract_author_read_official_row_values",
            "contract_author_used_network_or_subprocess",
            "local_row_count_known",
            "official_test_performance_observed",
        ):
            self.assertIs(boundary[key], False)

    def test_parser_and_access_policy_are_exact(self) -> None:
        parser = self.value["parser_policy"]
        access = self.value["access_policy"]
        self.assertEqual(parser["reader"], "pyarrow.parquet.read_table")
        self.assertEqual(parser["full_table_read_call_count"], 1)
        self.assertEqual(
            parser["expected_arrow_schema"],
            [
                {"name": name, "type": type_name}
                for name, type_name in contract.EXPECTED_ARROW_SCHEMA
            ],
        )
        self.assertTrue(parser["import_after_durable_marker"])
        self.assertFalse(access["network_allowed"])
        self.assertFalse(access["official_metric_allowed"])
        self.assertFalse(access["qwen_model_or_tokenizer_allowed"])
        self.assertFalse(access["row_access_before_durable_marker_allowed"])

    def test_validation_policy_fixes_full_inventory(self) -> None:
        policy = self.value["validation_policy"]
        self.assertEqual(policy["expected_row_count"], 2_250)
        self.assertEqual(policy["environment_count"], 15)
        self.assertEqual(policy["expected_group_count"], 45)
        self.assertEqual(policy["difficulty_counts"], {
            "easy": 750,
            "hard": 750,
            "medium": 750,
        })
        self.assertEqual(policy["environments"], list(contract.EXPECTED_ENVIRONMENTS))
        self.assertFalse(policy["multi_step"])

    def test_local_index_and_tracked_evidence_boundary(self) -> None:
        policy = self.value["local_index_policy"]
        forbidden = set(policy["tracked_evidence_forbidden"])
        self.assertTrue(
            {"answer", "instruction", "records", "task_ids", "tools"}
            <= forbidden
        )
        self.assertIn(
            "digest-only task-id and source-order commitments",
            policy["tracked_evidence_required"],
        )
        self.assertTrue(self.value["persistence"]["tracked_raw_free"])

    def test_persistence_and_future_execution_are_one_shot(self) -> None:
        persistence = self.value["persistence"]
        future = self.value["future_execution"]
        self.assertEqual(
            persistence["marker"]["status"],
            "source_index_v2_boundary_armed",
        )
        self.assertTrue(
            persistence["marker"]["fsync_before_pyarrow_import_or_row_read"]
        )
        self.assertEqual(
            persistence["final_without_evidence"],
            "evidence-only-recovery-with-zero-row-reread",
        )
        self.assertEqual(persistence["attempt_limit"], 1)
        self.assertEqual(
            persistence["operation_order"], list(contract.FIXED_OPERATION_ORDER)
        )
        self.assertEqual(future["commands"], ["verify-input", "index", "verify"])
        self.assertEqual(
            future["index_command"], "index --offline --confirm-source-access"
        )
        self.assertTrue(future["no_path_or_source_override"])

    def test_result_schemas_are_outcome_exact_and_raw_free(self) -> None:
        schema = self.value["persistence"]["result_schema"]
        self.assertEqual(schema["marker_schema"]["attempt_number"], 1)
        self.assertEqual(
            set(schema["outcome_fields_exact"]), set(contract.OUTCOME_KINDS)
        )
        self.assertIn(
            "index_reference",
            schema["evidence_top_level_fields_by_outcome"][
                "source-index-passed"
            ],
        )
        self.assertNotIn(
            "index_reference",
            schema["evidence_top_level_fields_by_outcome"]["warning-captured"],
        )
        self.assertFalse(schema["error_schema"]["raw_message_persisted"])
        self.assertFalse(schema["warning_schema"]["absolute_source_paths_allowed"])
        self.assertFalse(schema["warning_schema"]["locals_captured"])

    def test_network_or_performance_mutation_is_rejected(self) -> None:
        for section, key in (
            ("access_policy", "network_allowed"),
            ("access_policy", "official_metric_allowed"),
            ("authoring_boundary", "official_test_performance_observed"),
        ):
            forged = copy.deepcopy(self.value)
            forged[section][key] = True
            forged["semantic_sha256"] = contract.semantic_sha256(forged)
            self.assert_rejected(forged)

    def test_schema_count_and_operation_mutations_are_rejected(self) -> None:
        forged = copy.deepcopy(self.value)
        forged["validation_policy"]["expected_row_count"] = 2_249
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)
        forged = copy.deepcopy(self.value)
        forged["parser_policy"]["expected_arrow_schema"][0]["type"] = "string"
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)
        forged = copy.deepcopy(self.value)
        forged["persistence"]["outcome_kinds"].reverse()
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)
        forged = copy.deepcopy(self.value)
        forged["persistence"]["operation_order"].reverse()
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)
        forged = copy.deepcopy(self.value)
        forged["persistence"]["result_schema"]["report_top_level_fields_exact"].append(
            "raw_rows"
        )
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)

    def test_bool_integer_alias_is_rejected(self) -> None:
        forged = copy.deepcopy(self.value)
        forged["access_policy"]["network_allowed"] = 0
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)
        forged = copy.deepcopy(self.value)
        forged["validation_policy"]["expected_row_count"] = True
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)

    def test_raw_field_or_output_path_mutation_is_rejected(self) -> None:
        forged = copy.deepcopy(self.value)
        forged["local_index_policy"]["tracked_evidence_required"].append(
            "instruction"
        )
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)
        forged = copy.deepcopy(self.value)
        forged["persistence"]["evidence"] = "data/manifests/alternate.json"
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        self.assert_rejected(forged)

    def test_future_runner_landed_and_terminal_evidence_is_exact(self) -> None:
        for relative_path in contract.PLANNED_RUNNER_RELATIVE_PATHS:
            path = contract.PROJECT_ROOT / relative_path
            self.assertTrue(path.is_file())
            self.assertFalse(path.is_symlink())

        candidate = (
            contract.PROJECT_ROOT
            / contract.SOURCE_V2_CANDIDATE_DIRECTORY_RELATIVE_PATH
        )
        self.assertFalse(candidate.exists())
        self.assertFalse(candidate.is_symlink())

        evidence_path = (
            contract.PROJECT_ROOT / contract.SOURCE_V2_EVIDENCE_RELATIVE_PATH
        )
        self.assertTrue(evidence_path.is_file())
        self.assertFalse(evidence_path.is_symlink())
        self.assertEqual(
            contract.sha256_file(evidence_path),
            "56f778e7471b6b3a436aab17e3d616c94d6b784f5c1096b730ef9453da5de039",
        )
        evidence = contract._strict_json(
            evidence_path,
            "tracked source-index v2 terminal evidence",
        )
        self.assertEqual(evidence["outcome"]["kind"], "source-index-passed")
        self.assertEqual(evidence["outcome"]["warning_count"], 0)
        self.assertEqual(evidence["outcome"]["counts"]["row_count"], 2_250)
        self.assertEqual(evidence["outcome"]["counts"]["null_count"], 0)
        self.assertEqual(evidence["outcome"]["counts"]["environment_count"], 15)
        self.assertEqual(evidence["outcome"]["counts"]["group_count"], 45)
        self.assertEqual(
            evidence["index_reference"]["file_sha256"],
            "47ffb173642275245e8743c4fa68e0b54566864ef668c756a4741e9e5e4e49d6",
        )
        self.assertEqual(evidence["index_reference"]["size_bytes"], 11_848_928)
        for key in (
            "fit_prediction_or_metric_performed",
            "network_performed",
            "official_test_performance_observed",
            "qwen_model_or_tokenizer_used",
        ):
            self.assertIs(evidence["boundaries"][key], False)

        final_directory = (
            contract.PROJECT_ROOT
            / contract.SOURCE_V2_FINAL_DIRECTORY_RELATIVE_PATH
        )
        if final_directory.exists():
            self.assertTrue(final_directory.is_dir())
            self.assertFalse(final_directory.is_symlink())
            self.assertEqual(
                {path.name for path in final_directory.iterdir()},
                {"index.v2.json", "report.v2.json"},
            )

    def test_author_sources_have_no_forbidden_import_or_execution_call(self) -> None:
        forbidden_imports = set(contract._FORBIDDEN_AUTHOR_IMPORTS)
        forbidden_calls = {
            "Popen",
            "check_call",
            "check_output",
            "load_tasks_from_parquet",
            "read_parquet",
            "read_table",
            "run",
        }
        for relative_path in contract.IMPLEMENTATION_RELATIVE_PATHS:
            tree = ast.parse((contract.PROJECT_ROOT / relative_path).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = {alias.name.split(".", 1)[0] for alias in node.names}
                    self.assertTrue(roots.isdisjoint(forbidden_imports))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".", 1)[0], forbidden_imports)
                elif isinstance(node, ast.Call):
                    name = None
                    if isinstance(node.func, ast.Name):
                        name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        name = node.func.attr
                    self.assertNotIn(name, forbidden_calls)

    def test_fresh_contract_import_does_not_load_pyarrow(self) -> None:
        code = (
            "import sys; "
            "from agent_tool_reliability.evaluation import "
            "probe_official_test_source_index_contract; "
            "print(any(x == 'pyarrow' or x.startswith('pyarrow.') "
            "for x in sys.modules))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=contract.PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.stdout.strip(), "False")

    def test_authoring_cli_is_sealed_after_terminal_result(self) -> None:
        script = contract.PROJECT_ROOT / contract.IMPLEMENTATION_RELATIVE_PATHS[0]
        missing = subprocess.run(
            [sys.executable, str(script), "verify"],
            cwd=contract.PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("requires --offline", missing.stderr)
        completed = subprocess.run(
            [sys.executable, str(script), "verify", "--offline"],
            cwd=contract.PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("source-index v2 output", completed.stderr)

    def test_public_verifier_rejects_arbitrary_path(self) -> None:
        with TemporaryDirectory() as temporary:
            arbitrary = Path(temporary) / "contract.json"
            arbitrary.write_bytes(contract.pretty_json_bytes(self.value))
            with self.assertRaises(contract.OfficialTestSourceIndexContractError):
                contract.assert_source_index_contract_matches(arbitrary, self.value)

    def test_writer_preserves_unrelated_existing_bytes(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / contract.CONTRACT_RELATIVE_PATH
            path.parent.mkdir(parents=True)
            sentinel = b"unrelated\n"
            path.write_bytes(sentinel)
            with mock.patch.object(contract, "validate_source_index_contract"):
                with self.assertRaises(contract.OfficialTestSourceIndexContractError):
                    contract._write_contract_no_clobber(
                        path,
                        self.value,
                        project_root=root,
                    )
            self.assertEqual(path.read_bytes(), sentinel)

    def test_writer_rejects_orphan_and_competing_publish(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / contract.CONTRACT_RELATIVE_PATH
            path.parent.mkdir(parents=True)
            orphan = path.parent / f".{path.name}.old.candidate"
            orphan.write_bytes(b"orphan")
            with mock.patch.object(contract, "validate_source_index_contract"):
                with self.assertRaises(contract.OfficialTestSourceIndexContractError):
                    contract._write_contract_no_clobber(
                        path,
                        self.value,
                        project_root=root,
                    )
            self.assertEqual(orphan.read_bytes(), b"orphan")

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / contract.CONTRACT_RELATIVE_PATH
            path.parent.mkdir(parents=True)
            competing = b"competing\n"

            def publish_competitor() -> None:
                path.write_bytes(competing)

            with mock.patch.object(contract, "validate_source_index_contract"):
                with self.assertRaises(contract.OfficialTestSourceIndexContractError):
                    contract._write_contract_no_clobber(
                        path,
                        self.value,
                        project_root=root,
                        before_publish=publish_competitor,
                    )
            self.assertEqual(path.read_bytes(), competing)
            candidates = tuple(path.parent.glob(f".{path.name}.*.candidate"))
            self.assertEqual(len(candidates), 1)

    def test_verified_blob_anchor_rejects_snapshot_escape(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_blob = contract.PROJECT_ROOT / contract.HTTP_BLOB_RELATIVE_PATH
            blob = root / contract.HTTP_BLOB_RELATIVE_PATH
            snapshot = root / contract.HTTP_SNAPSHOT_RELATIVE_PATH
            blob.parent.mkdir(parents=True)
            snapshot.parent.mkdir(parents=True)
            shutil.copyfile(source_blob, blob)
            os.symlink("../../../../../../outside", snapshot)
            with self.assertRaises(contract.OfficialTestSourceIndexContractError):
                contract._verified_blob_anchor(root)


if __name__ == "__main__":
    unittest.main()
