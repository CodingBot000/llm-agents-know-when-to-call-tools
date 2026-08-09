from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import (  # noqa: E402
    probe_official_test_source_http_preflight_contract as contract,
)


class OfficialTestSourceHttpPreflightContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # The preregistration stage required the future runner paths to be
        # absent.  This historical contract test now runs after those runner
        # paths have been implemented, so rebuild from the frozen input
        # anchors instead of reasserting the superseded authoring boundary.
        cls.inputs = contract._expected_input_anchors()
        cls.implementation = contract.capture_contract_implementation()
        cls.value = contract.build_http_preflight_contract(
            input_anchors=cls.inputs,
            implementation=cls.implementation,
        )

    def _execution(self) -> dict[str, object]:
        files = {
            relative_path: {
                "file_sha256": str(index + 1) * 64,
                "relative_path": relative_path,
                "size_bytes": 1_000 + index,
            }
            for index, relative_path in enumerate(
                contract.PLANNED_RUNNER_RELATIVE_PATHS
            )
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

    def _trace(self) -> list[dict[str, object]]:
        return [
            {
                "function": "hf_hub_download",
                "line": 321,
                "path_normalized": "huggingface_hub/file_download.py",
            }
        ]

    def _warning_outcome(self) -> dict[str, object]:
        message = "synthetic transport warning"
        return {
            "kind": "warning-captured",
            "remote_metadata": dict(contract.EXPECTED_REMOTE_METADATA),
            "warning": {
                "category": "builtins.RuntimeWarning",
                "message_exact": message,
                "message_sha256": contract.sha256_bytes(message.encode()),
                "operation": "shard_download",
                "sanitized_trace": self._trace(),
                "source_line": 321,
                "source_path_normalized": "huggingface_hub/file_download.py",
            },
        }

    def _failure_outcome(self) -> dict[str, object]:
        return {
            "failure": {
                "category": "builtins.ConnectionError",
                "message_sha256": "a" * 64,
                "operation": "metadata_lookup",
                "sanitized_trace": self._trace(),
                "source_line": 111,
                "source_path_normalized": "huggingface_hub/hf_api.py",
            },
            "kind": "operation-failed-without-warning",
            "remote_metadata": None,
        }

    def _passed_outcome(self) -> dict[str, object]:
        return {
            "checks": dict(contract.NO_WARNING_CHECKS),
            "kind": "http-preflight-passed",
            "local_file": {
                "cache_role": "ignored-http-preflight-cache",
                "file_sha256": contract.EXPECTED_REMOTE_METADATA["lfs_sha256"],
                "size_bytes": contract.EXPECTED_REMOTE_METADATA["size_bytes"],
                "upstream_relative_path": contract.SOURCE_FILE,
            },
            "remote_metadata": dict(contract.EXPECTED_REMOTE_METADATA),
            "transport": {
                "hf_hub_disable_xet": True,
                "hf_xet_available": False,
                "selected_transport": "regular-http",
            },
        }

    def _common(self, outcome: dict[str, object]) -> dict[str, object]:
        tracked_contract = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        return {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "boundaries": dict(contract.RESULT_BOUNDARIES),
            "contract": {
                "file_sha256": contract.sha256_file(tracked_contract),
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "environment": {
                "required_absent_before_import": list(
                    contract.REQUIRED_ABSENT_ENVIRONMENT
                ),
                "required_before_import": dict(contract.REQUIRED_ENVIRONMENT),
            },
            "execution": self._execution(),
            "marker": {
                "file_sha256": "b" * 64,
                "relative_path": contract.PREFLIGHT_MARKER_RELATIVE_PATH,
                "semantic_sha256": "c" * 64,
                "status": contract.MARKER_STATUS,
            },
            "outcome": outcome,
        }

    def _report(self, outcome: dict[str, object]) -> dict[str, object]:
        value = self._common(outcome)
        value.update(
            {
                "preflight_version": 2,
                "scope": contract.LOCAL_REPORT_SCOPE,
                "status": "complete",
            }
        )
        value["semantic_sha256"] = contract.semantic_sha256(value)
        return value

    def _evidence(self, outcome: dict[str, object]) -> dict[str, object]:
        value = self._common(outcome)
        value.update(
            {
                "evidence_version": 2,
                "scope": contract.TRACKED_EVIDENCE_SCOPE,
                "status": "recorded",
                "terminal_report": {
                    "file_sha256": "d" * 64,
                    "relative_path": contract.PREFLIGHT_FINAL_REPORT_RELATIVE_PATH,
                    "semantic_sha256": "e" * 64,
                    "size_bytes": 4_096,
                },
            }
        )
        value["semantic_sha256"] = contract.semantic_sha256(value)
        return value

    def test_fresh_contract_matches_tracked_bytes(self) -> None:
        contract.validate_http_preflight_contract(self.value)
        path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        tracked = json.loads(path.read_text(encoding="utf-8"))
        contract.assert_http_preflight_contract_matches(path, self.value)
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(tracked))
        self.assertEqual(
            contract.canonical_json_bytes(tracked),
            contract.canonical_json_bytes(self.value),
        )

    def test_single_transport_delta_keeps_dependency_graph_fixed(self) -> None:
        delta = self.value["runtime_transport_delta"]
        self.assertEqual(delta["single_change"], "HF_HUB_DISABLE_XET unset-to-1")
        self.assertEqual(delta["fixed_package_versions"]["hf-xet"], "1.6.0")
        self.assertEqual(
            delta["fixed_package_versions"]["huggingface-hub"], "0.36.2"
        )
        self.assertTrue(delta["root_pyproject_and_lock_unchanged"])
        self.assertFalse(delta["warning_policy_changed"])
        self.assertEqual(contract.REQUIRED_ENVIRONMENT, {"HF_HUB_DISABLE_XET": "1"})
        self.assertFalse(
            self.inputs["dependency_graph"]["package_versions_changed"]
        )

    def test_contract_is_diagnostic_informed_but_result_and_row_blind(self) -> None:
        prior = self.value["prior_observations"]
        self.assertTrue(prior["design_informed_by_terminal_diagnostic"])
        self.assertEqual(
            prior["diagnostic_result"]["warning"], contract.EXPECTED_WARNING
        )
        self.assertFalse(
            prior["root_cause_scope"]["http_preflight_result_observed"]
        )
        self.assertTrue(
            self.value["preregistration_boundary"][
                "official_test_performance_blind"
            ]
        )
        self.assertFalse(
            self.value["authoring_boundary"]["network_or_download_performed"]
        )
        self.assertFalse(
            self.value["authoring_boundary"]["official_test_row_read"]
        )

    def test_fixed_one_shot_operation_and_persistence_policy(self) -> None:
        execution = self.value["http_preflight_execution"]
        self.assertEqual(
            execution["fixed_operation_order"],
            list(contract.DIAGNOSTIC_OPERATION_ORDER),
        )
        self.assertTrue(execution["warning_capture"]["capture_only_first_warning"])
        self.assertFalse(execution["warning_capture"]["continue_after_warning"])
        persistence = self.value["persistence"]
        self.assertFalse(persistence["marker"]["automatic_retry_after_marker"])
        self.assertEqual(
            persistence["state_machine"]["candidate_or_partial"],
            "terminal-no-retry-preserve",
        )
        self.assertEqual(
            persistence["storage"]["final_directory_inventory"],
            ["preflight.v2.json"],
        )

    def test_predecessors_exact_and_tracked_terminal_evidence(self) -> None:
        self.assertEqual(
            self.inputs["diagnostic_result"]["outcome_kind"], "warning-captured"
        )
        self.assertEqual(
            self.inputs["diagnostic_result"]["persistence_state"],
            {
                "candidate_directory": "absent",
                "evidence_orphans": 0,
                "final_directory_inventory": ["diagnostic.v1.json"],
            },
        )
        self.assertFalse(
            (
                PROJECT_ROOT
                / contract.PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH
            ).exists()
        )
        evidence_path = PROJECT_ROOT / contract.PREFLIGHT_EVIDENCE_RELATIVE_PATH
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        contract.validate_http_preflight_tracked_evidence(evidence)
        self.assertEqual(evidence["outcome"]["kind"], "http-preflight-passed")
        for relative_path in contract.PLANNED_RUNNER_RELATIVE_PATHS:
            self.assertTrue((PROJECT_ROOT / relative_path).is_file())
        self.assertEqual(
            contract.sha256_file(PROJECT_ROOT / "uv.lock"),
            contract.EXPECTED_REFERENCES["root_lock"]["file_sha256"],
        )

    def test_contract_mutations_reject(self) -> None:
        cases: list[dict[str, object]] = []
        mutated = deepcopy(self.value)
        mutated["runtime_transport_delta"]["required_environment_before_import"] = {}
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["runtime_transport_delta"]["fixed_package_versions"]["hf-xet"] = "0"
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["http_preflight_execution"]["warning_capture"][
            "continue_after_warning"
        ] = True
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["prior_observations"]["root_cause_scope"][
            "http_preflight_result_observed"
        ] = True
        cases.append(mutated)
        mutated = deepcopy(self.value)
        mutated["persistence"]["marker"]["attempt_number"] = True
        cases.append(mutated)
        for index, candidate in enumerate(cases):
            with self.subTest(index=index):
                with self.assertRaises(
                    contract.OfficialTestSourceHttpPreflightContractError
                ):
                    contract.validate_http_preflight_contract(candidate)

    def test_all_three_result_outcomes_have_exact_schema(self) -> None:
        for outcome in (
            self._passed_outcome(),
            self._warning_outcome(),
            self._failure_outcome(),
        ):
            with self.subTest(kind=outcome["kind"]):
                contract.validate_http_preflight_local_report(
                    self._report(deepcopy(outcome))
                )
                contract.validate_http_preflight_tracked_evidence(
                    self._evidence(deepcopy(outcome))
                )

    def test_passed_outcome_binds_regular_http_hash_and_size(self) -> None:
        report = self._report(self._passed_outcome())
        contract.validate_http_preflight_local_report(report)
        for field, replacement in (
            ("file_sha256", "f" * 64),
            ("size_bytes", contract.EXPECTED_REMOTE_METADATA["size_bytes"] + 1),
        ):
            mutated = deepcopy(report)
            mutated["outcome"]["local_file"][field] = replacement
            mutated["semantic_sha256"] = contract.semantic_sha256(mutated)
            with self.assertRaises(
                contract.OfficialTestSourceHttpPreflightContractError
            ):
                contract.validate_http_preflight_local_report(mutated)
        mutated = deepcopy(report)
        mutated["outcome"]["transport"]["selected_transport"] = "xet"
        mutated["semantic_sha256"] = contract.semantic_sha256(mutated)
        with self.assertRaises(contract.OfficialTestSourceHttpPreflightContractError):
            contract.validate_http_preflight_local_report(mutated)

    def test_result_type_raw_and_warning_path_mutations_reject(self) -> None:
        report = self._report(self._warning_outcome())
        mutations: list[dict[str, object]] = []
        mutated = deepcopy(report)
        mutated["attempt_number"] = True
        mutations.append(mutated)
        mutated = deepcopy(report)
        mutated["boundaries"]["official_test_row_values_read"] = 0
        mutations.append(mutated)
        mutated = deepcopy(report)
        mutated["outcome"]["warning"]["labels"] = "secret"
        mutations.append(mutated)
        mutated = deepcopy(report)
        mutated["outcome"]["warning"]["category"] = "RuntimeWarning"
        mutations.append(mutated)
        mutated = deepcopy(report)
        mutated["outcome"]["warning"]["source_path_normalized"] = "/tmp/x.py"
        mutations.append(mutated)
        for index, candidate in enumerate(mutations):
            candidate["semantic_sha256"] = contract.semantic_sha256(candidate)
            with self.subTest(index=index):
                with self.assertRaises(
                    contract.OfficialTestSourceHttpPreflightContractError
                ):
                    contract.validate_http_preflight_local_report(candidate)

    def test_contract_writer_fixed_path_and_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixed = root / contract.CONTRACT_RELATIVE_PATH
            arbitrary = root / "arbitrary.json"
            fixed.parent.mkdir(parents=True)
            fixed.write_bytes(b"unrelated\n")
            before = fixed.read_bytes()
            with (
                mock.patch.object(contract, "PROJECT_ROOT", root),
                mock.patch.object(
                    contract, "validate_http_preflight_contract", return_value=None
                ),
            ):
                with self.assertRaises(
                    contract.OfficialTestSourceHttpPreflightContractError
                ):
                    contract.write_http_preflight_contract_atomic(arbitrary, {})
                self.assertFalse(arbitrary.exists())
                with self.assertRaises(
                    contract.OfficialTestSourceHttpPreflightContractError
                ):
                    contract.write_http_preflight_contract_atomic(fixed, {})
            self.assertEqual(fixed.read_bytes(), before)

    def test_authoring_sources_do_not_import_numeric_or_network_packages(self) -> None:
        forbidden_import_roots = {
            "datasets",
            "huggingface_hub",
            "numpy",
            "pandas",
            "pyarrow",
            "requests",
            "sklearn",
            "torch",
        }
        for relative_path in contract.IMPLEMENTATION_RELATIVE_PATHS:
            tree = ast.parse((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
            imported = {
                alias.name.split(".")[0]
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            }
            imported.update(
                node.module.split(".")[0]
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module
            )
            self.assertTrue(imported.isdisjoint(forbidden_import_roots))

    def test_cli_requires_offline_and_fixed_path(self) -> None:
        script = PROJECT_ROOT / "scripts/prepare_official_test_source_http_preflight.py"
        missing = subprocess.run(
            [sys.executable, str(script), "verify-contract"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("requires --offline", missing.stderr)
        with tempfile.TemporaryDirectory() as temporary:
            alternate = Path(temporary) / "contract.json"
            wrong = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "verify-contract",
                    "--offline",
                    "--contract",
                    str(alternate),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(wrong.returncode, 2)
        self.assertIn("sole fixed path", wrong.stderr)


if __name__ == "__main__":
    unittest.main()
