from __future__ import annotations

import ast
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import (  # noqa: E402
    probe_official_test_source_diagnostic_contract as contract,
)


class OfficialTestSourceDiagnosticContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # The authoring verifier intentionally requires the future runner paths
        # to be absent.  After the separately committed runner stage begins,
        # rederive the immutable contract from its already-verified anchors
        # without weakening that preregistration-only production guard.
        cls.inputs = contract._expected_input_anchors()
        cls.implementation = contract.capture_contract_implementation()
        cls.value = contract.build_source_diagnostic_contract(
            input_anchors=cls.inputs,
            implementation=cls.implementation,
        )

    def _execution(self) -> dict[str, object]:
        files = {
            relative: {
                "file_sha256": "1" * 64,
                "relative_path": relative,
                "size_bytes": 100 + index,
            }
            for index, relative in enumerate(contract.PLANNED_RUNNER_RELATIVE_PATHS)
        }
        return {
            "contract_commit": "1" * 40,
            "contract_tree": "2" * 40,
            "execution_commit": "3" * 40,
            "execution_files": files,
            "execution_files_sha256": contract.sha256_bytes(
                contract.canonical_json_bytes(files)
            ),
            "execution_tree": "4" * 40,
            "tracked_worktree_clean_before_attempt": True,
        }

    def _metadata(self) -> dict[str, object]:
        return {
            "file": contract.SOURCE_FILE,
            "git_blob_sha1": "5" * 40,
            "lfs_sha256": "6" * 64,
            "repo_id": contract.SOURCE_REPO_ID,
            "repo_type": contract.SOURCE_REPO_TYPE,
            "repository_tree_file_count": 6,
            "revision": contract.SOURCE_REVISION,
            "size_bytes": 12_345,
        }

    def _trace(self) -> list[dict[str, object]]:
        return [
            {
                "function": "hf_hub_download",
                "line": 123,
                "path_normalized": "huggingface_hub/file_download.py",
            }
        ]

    def _warning_outcome(self) -> dict[str, object]:
        message = "deprecated download API"
        return {
            "kind": "warning-captured",
            "remote_metadata": self._metadata(),
            "warning": {
                "category": "builtins.DeprecationWarning",
                "message_exact": message,
                "message_sha256": contract.sha256_bytes(message.encode()),
                "operation": "shard_download",
                "sanitized_trace": self._trace(),
                "source_line": 123,
                "source_path_normalized": "huggingface_hub/file_download.py",
            },
        }

    def _report(self, outcome: dict[str, object] | None = None) -> dict[str, object]:
        value: dict[str, object] = {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "boundaries": dict(contract.RESULT_BOUNDARIES),
            "contract": {
                "file_sha256": contract.sha256_file(
                    PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
                ),
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "diagnostic_version": 1,
            "execution": self._execution(),
            "marker": {
                "file_sha256": "8" * 64,
                "relative_path": contract.DIAGNOSTIC_MARKER_RELATIVE_PATH,
                "semantic_sha256": "9" * 64,
                "status": "download_diagnostic_boundary_armed",
            },
            "outcome": outcome or self._warning_outcome(),
            "scope": contract.LOCAL_REPORT_SCOPE,
            "status": "complete",
        }
        value["semantic_sha256"] = contract.semantic_sha256(value)
        return value

    def _evidence(self, outcome: dict[str, object] | None = None) -> dict[str, object]:
        value = self._report(outcome)
        value.pop("diagnostic_version")
        value["evidence_version"] = 1
        value["scope"] = contract.TRACKED_EVIDENCE_SCOPE
        value["status"] = "recorded"
        value["terminal_report"] = {
            "file_sha256": "a" * 64,
            "relative_path": contract.DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
            "semantic_sha256": "b" * 64,
            "size_bytes": 4_096,
        }
        value["semantic_sha256"] = contract.semantic_sha256(value)
        return value

    def test_fixed_predecessor_state_and_no_success_outputs(self) -> None:
        self.assertEqual(self.inputs, contract._expected_input_anchors())
        marker = self.inputs["failed_v1_source_campaign"]["marker"]
        self.assertEqual(marker["file_sha256"], contract.V1_MARKER_FILE_SHA256)
        self.assertEqual(marker["candidate_directory_inventory"], ["attempt.v1.json"])
        self.assertEqual(
            self.inputs["failed_v1_source_campaign"]["failure_evidence"][
                "file_sha256"
            ],
            contract.V1_FAILURE_EVIDENCE_FILE_SHA256,
        )
        self.assertTrue(
            all(
                state == "absent"
                for state in self.inputs["successful_and_downstream_outputs"].values()
            )
        )

    def test_contract_freezes_first_warning_and_no_row_boundary(self) -> None:
        contract.validate_source_diagnostic_contract(self.value)
        execution = self.value["diagnostic_execution"]
        self.assertEqual(
            execution["fixed_operation_order"],
            list(contract.DIAGNOSTIC_OPERATION_ORDER),
        )
        self.assertTrue(execution["warning_capture"]["capture_only_first_warning"])
        self.assertFalse(
            execution["warning_capture"][
                "continue_current_or_later_operation_after_warning"
            ]
        )
        self.assertFalse(
            execution["validation"]["row_parser_import_or_call_allowed"]
        )
        self.assertEqual(
            self.value["result_contract"]["allowed_outcomes"],
            list(contract.DIAGNOSTIC_OUTCOMES),
        )

    def test_contract_is_failure_informed_but_result_blind(self) -> None:
        prior = self.value["prior_observations"]
        self.assertEqual(
            prior["first_source_campaign"]["warning_category"],
            "builtins.DeprecationWarning",
        )
        self.assertFalse(
            prior["first_source_campaign"]["exact_warning_message_preserved"]
        )
        self.assertFalse(
            self.value["preregistration_boundary"]["diagnostic_result_already_observed"]
        )
        self.assertFalse(
            self.value["preregistration_boundary"][
                "fix_or_warning_suppression_selected"
            ]
        )

    def test_fixed_policy_and_anchor_mutations_reject(self) -> None:
        cases = []
        mutated = deepcopy(self.value)
        mutated["diagnostic_execution"]["warning_capture"][
            "capture_only_first_warning"
        ] = False
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["prior_observations"]["first_source_campaign"][
            "root_cause_established"
        ] = True
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["input_anchors"]["source_identity"]["revision"] = "0" * 40
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["persistence"]["marker"]["attempt_number"] = True
        cases.append(mutated)
        for candidate in cases:
            with self.subTest(candidate=len(cases)):
                with self.assertRaises(
                    contract.OfficialTestSourceDiagnosticContractError
                ):
                    contract.validate_source_diagnostic_contract(candidate)

    def test_warning_report_and_evidence_exact_schema_pass(self) -> None:
        contract.validate_source_diagnostic_local_report(self._report())
        contract.validate_source_diagnostic_tracked_evidence(self._evidence())

    def test_no_warning_and_nonwarning_failure_outcomes_pass(self) -> None:
        metadata = self._metadata()
        no_warning = {
            "checks": dict(contract.NO_WARNING_CHECKS),
            "kind": "no-warning-download-complete",
            "local_file": {
                "cache_role": "ignored-diagnostic-cache",
                "file_sha256": metadata["lfs_sha256"],
                "size_bytes": metadata["size_bytes"],
                "upstream_relative_path": contract.SOURCE_FILE,
            },
            "remote_metadata": metadata,
        }
        contract.validate_source_diagnostic_local_report(self._report(no_warning))
        failure = {
            "failure": {
                "category": "builtins.OSError",
                "message_sha256": "c" * 64,
                "operation": "shard_download",
                "sanitized_trace": self._trace(),
                "source_line": 123,
                "source_path_normalized": "huggingface_hub/file_download.py",
            },
            "kind": "operation-failed-without-warning",
            "remote_metadata": metadata,
        }
        contract.validate_source_diagnostic_local_report(self._report(failure))

    def test_result_forgery_rejects_raw_keys_paths_types_and_nonfinite(self) -> None:
        cases = []
        mutated = self._report()
        mutated["outcome"]["warning"]["category"] = "DeprecationWarning"
        cases.append(mutated)
        mutated = self._report()
        mutated["outcome"]["warning"]["message_exact"] = "bad\nmessage"
        mutated["outcome"]["warning"]["message_sha256"] = contract.sha256_bytes(
            b"bad\nmessage"
        )
        cases.append(mutated)
        mutated = self._report()
        mutated["outcome"]["warning"]["source_path_normalized"] = "/tmp/raw.py"
        cases.append(mutated)
        mutated = self._report()
        mutated["attempt_number"] = True
        cases.append(mutated)
        mutated = self._report()
        mutated["outcome"]["warning"]["labels"] = "secret"
        cases.append(mutated)
        mutated = self._report()
        mutated["outcome"]["remote_metadata"]["size_bytes"] = math.nan
        cases.append(mutated)
        for index, candidate in enumerate(cases):
            try:
                candidate["semantic_sha256"] = contract.semantic_sha256(candidate)
            except contract.OfficialTestSourceDiagnosticContractError:
                candidate["semantic_sha256"] = "0" * 64
            with self.subTest(index=index):
                with self.assertRaises(
                    contract.OfficialTestSourceDiagnosticContractError
                ):
                    contract.validate_source_diagnostic_local_report(candidate)

    def test_no_warning_checks_and_remote_local_binding_reject(self) -> None:
        metadata = self._metadata()
        outcome = {
            "checks": dict(contract.NO_WARNING_CHECKS),
            "kind": "no-warning-download-complete",
            "local_file": {
                "cache_role": "ignored-diagnostic-cache",
                "file_sha256": metadata["lfs_sha256"],
                "size_bytes": metadata["size_bytes"],
                "upstream_relative_path": contract.SOURCE_FILE,
            },
            "remote_metadata": metadata,
        }
        forged = self._report(outcome)
        forged["outcome"]["checks"]["warning_count"] = False
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestSourceDiagnosticContractError):
            contract.validate_source_diagnostic_local_report(forged)
        forged = self._report(outcome)
        forged["outcome"]["local_file"]["file_sha256"] = "d" * 64
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestSourceDiagnosticContractError):
            contract.validate_source_diagnostic_local_report(forged)

    def test_public_writer_refuses_arbitrary_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaises(contract.OfficialTestSourceDiagnosticContractError):
                contract.write_source_diagnostic_contract_atomic(path, self.value)
            self.assertFalse(path.exists())

    def test_private_no_clobber_preserves_unrelated_and_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "manifest.json"
            destination.write_bytes(b"unrelated")
            with self.assertRaises(contract.OfficialTestSourceDiagnosticContractError):
                contract._publish_no_clobber(destination, b"expected", root=root)
            self.assertEqual(destination.read_bytes(), b"unrelated")
            destination.unlink()
            target = root / "target.json"
            target.write_bytes(b"target")
            destination.symlink_to(target)
            with self.assertRaises(contract.OfficialTestSourceDiagnosticContractError):
                contract._publish_no_clobber(destination, b"expected", root=root)
            self.assertEqual(target.read_bytes(), b"target")

    def test_contract_module_is_stdlib_only_and_import_has_no_numeric_or_hf(self) -> None:
        module_path = (
            PROJECT_ROOT
            / "src/agent_tool_reliability/evaluation/"
            "probe_official_test_source_diagnostic_contract.py"
        )
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        self.assertFalse(
            roots
            & {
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
        )
        command = [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import agent_tool_reliability.evaluation."
                "probe_official_test_source_diagnostic_contract; "
                "print(','.join(sorted(set(sys.modules) & "
                "{'huggingface_hub','numpy','pandas','pyarrow','sklearn','torch'})))"
            ),
        ]
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "")

    def test_cli_requires_offline_and_has_no_path_override(self) -> None:
        command = [
            sys.executable,
            "scripts/prepare_official_test_source_diagnostic.py",
            "verify-contract",
        ]
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires --offline", result.stderr)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [*command, "--offline", "--contract", str(Path(directory) / "x.json")],
                cwd=PROJECT_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("sole fixed path", result.stderr)

    def test_tracked_contract_equals_fresh_derivation(self) -> None:
        path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        contract.assert_source_diagnostic_contract_matches(path, self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(self.value))


if __name__ == "__main__":
    unittest.main()
