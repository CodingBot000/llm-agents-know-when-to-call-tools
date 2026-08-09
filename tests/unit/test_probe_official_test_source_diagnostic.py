from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import (  # noqa: E402
    probe_official_test_source_diagnostic as diagnostic,
)
from agent_tool_reliability.evaluation import (  # noqa: E402
    probe_official_test_source_diagnostic_contract as contract,
)


class OfficialTestSourceDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.preserved = {
            "marker": diagnostic._read_regular_snapshot(
                PROJECT_ROOT / contract.V1_MARKER_RELATIVE_PATH,
                "preserved marker",
            ),
            "failure": diagnostic._read_regular_snapshot(
                PROJECT_ROOT / contract.V1_FAILURE_EVIDENCE_RELATIVE_PATH,
                "preserved evidence",
            ),
            "incomplete": diagnostic._read_regular_snapshot(
                PROJECT_ROOT / contract.V1_INCOMPLETE_CACHE_RELATIVE_PATH,
                "preserved incomplete",
            ),
        }

    @classmethod
    def tearDownClass(cls) -> None:
        current = {
            "marker": diagnostic._read_regular_snapshot(
                PROJECT_ROOT / contract.V1_MARKER_RELATIVE_PATH,
                "preserved marker",
            ),
            "failure": diagnostic._read_regular_snapshot(
                PROJECT_ROOT / contract.V1_FAILURE_EVIDENCE_RELATIVE_PATH,
                "preserved evidence",
            ),
            "incomplete": diagnostic._read_regular_snapshot(
                PROJECT_ROOT / contract.V1_INCOMPLETE_CACHE_RELATIVE_PATH,
                "preserved incomplete",
            ),
        }
        if current != cls.preserved:
            raise AssertionError("synthetic tests changed preserved production state")

    def _metadata(self, payload: bytes = b"fixed diagnostic shard") -> dict[str, object]:
        return {
            "file": contract.SOURCE_FILE,
            "git_blob_sha1": "5" * 40,
            "lfs_sha256": hashlib.sha256(payload).hexdigest(),
            "repo_id": contract.SOURCE_REPO_ID,
            "repo_type": contract.SOURCE_REPO_TYPE,
            "repository_tree_file_count": 6,
            "revision": contract.SOURCE_REVISION,
            "size_bytes": len(payload),
        }

    def _source_factory(
        self,
        root: Path,
        *,
        payload: bytes = b"fixed diagnostic shard",
        calls: list[str] | None = None,
        metadata_hook=None,
        download_hook=None,
    ):
        metadata = self._metadata(payload)
        call_log = calls if calls is not None else []

        def factory() -> diagnostic.SourceDiagnosticApi:
            def lookup():
                call_log.append("metadata")
                if metadata_hook is not None:
                    metadata_hook()
                return diagnostic._MetadataFixture.from_mapping(metadata)

            def download() -> Path:
                call_log.append("download")
                if download_hook is not None:
                    download_hook()
                path = root / "fake-cache/shard.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                return path

            return diagnostic.SourceDiagnosticApi(lookup, download)

        return factory, call_log

    def test_synthetic_root_must_be_disjoint_from_repository(self) -> None:
        for root in (PROJECT_ROOT, PROJECT_ROOT.parent, PROJECT_ROOT / "nested"):
            with self.subTest(root=root), self.assertRaises(
                diagnostic.SourceDiagnosticError
            ):
                diagnostic.validate_source_diagnostic_paths(
                    diagnostic.SourceDiagnosticPaths.synthetic_fixture(root),
                    require_production=False,
                )

    def test_no_warning_run_then_skip_without_second_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)
            factory, calls = self._source_factory(root)
            first = diagnostic.run_synthetic_source_diagnostic_transaction(
                paths=paths, source_api_factory=factory
            )
            self.assertEqual(first.action, "run")
            self.assertEqual(first.report.outcome_kind, "no-warning-download-complete")
            self.assertTrue(first.network_path_executed)
            self.assertEqual(calls, ["metadata", "download"])
            self.assertFalse(paths.candidate_directory.exists())
            self.assertEqual(
                {item.name for item in paths.final_directory.iterdir()},
                {"diagnostic.v1.json"},
            )
            second = diagnostic.run_synthetic_source_diagnostic_transaction(
                paths=paths,
                source_api_factory=lambda: (_ for _ in ()).throw(
                    AssertionError("skip cannot construct source API")
                ),
            )
            self.assertEqual(second.action, "skip")
            self.assertFalse(second.network_path_executed)
            self.assertEqual(calls, ["metadata", "download"])

    def test_warning_at_each_operation_is_first_terminal(self) -> None:
        for target in diagnostic.DiagnosticOperation:
            with self.subTest(operation=target.value), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)
                factory, calls = self._source_factory(root)
                observed: list[str] = []

                def observer(operation: diagnostic.DiagnosticOperation) -> None:
                    observed.append(operation.value)
                    if operation is target:
                        warnings.warn(
                            "fixed synthetic warning",
                            DeprecationWarning,
                            stacklevel=2,
                        )

                result = diagnostic.run_synthetic_source_diagnostic_transaction(
                    paths=paths,
                    source_api_factory=factory,
                    observer=observer,
                )
                self.assertEqual(result.report.outcome_kind, "warning-captured")
                report = json.loads(paths.final_report.read_text())
                warning = report["outcome"]["warning"]
                self.assertEqual(warning["operation"], target.value)
                self.assertEqual(
                    warning["category"], "builtins.DeprecationWarning"
                )
                self.assertEqual(warning["message_exact"], "fixed synthetic warning")
                expected_prefix = list(diagnostic.DiagnosticOperation)
                expected = [item.value for item in expected_prefix[: expected_prefix.index(target) + 1]]
                self.assertEqual(observed, expected)
                self.assertNotIn(
                    diagnostic.DiagnosticOperation.DOWNLOADED_FILE_VALIDATION.value,
                    observed[:-1] if target is diagnostic.DiagnosticOperation.DOWNLOADED_FILE_VALIDATION else observed,
                )
                if target in {
                    diagnostic.DiagnosticOperation.METADATA_LOOKUP,
                    diagnostic.DiagnosticOperation.METADATA_VALIDATION,
                }:
                    self.assertNotIn("download", calls)

    def test_showwarning_preserves_stacklevel_display_origin(self) -> None:
        expected_line = 0

        def inner() -> None:
            warnings.warn("display origin", RuntimeWarning, stacklevel=2)

        def outer() -> None:
            nonlocal expected_line
            expected_line = inspect.currentframe().f_lineno + 1
            inner()

        with self.assertRaises(diagnostic._CapturedWarning) as raised:
            diagnostic._execute_operation(
                diagnostic.DiagnosticOperation.SHARD_DOWNLOAD,
                outer,
                project_root=PROJECT_ROOT,
                observer=None,
            )
        captured = raised.exception.metadata
        self.assertEqual(captured["source_line"], expected_line)
        self.assertTrue(
            captured["source_path_normalized"].endswith(
                "tests/unit/test_probe_official_test_source_diagnostic.py"
            )
        )
        self.assertFalse(captured["source_path_normalized"].startswith("/"))

    def test_marker_is_durable_before_first_metadata_callable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)

            def check_marker() -> None:
                self.assertTrue(paths.attempt_marker.is_file())
                marker = json.loads(paths.attempt_marker.read_text())
                self.assertEqual(marker["status"], diagnostic.ATTEMPT_STATUS)

            factory, _ = self._source_factory(root, metadata_hook=check_marker)
            diagnostic.run_synthetic_source_diagnostic_transaction(
                paths=paths, source_api_factory=factory
            )

    def test_uncaught_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)

            def crash() -> None:
                raise KeyboardInterrupt("synthetic crash")

            factory, calls = self._source_factory(root, metadata_hook=crash)
            with self.assertRaises(KeyboardInterrupt):
                diagnostic.run_synthetic_source_diagnostic_transaction(
                    paths=paths, source_api_factory=factory
                )
            self.assertTrue(paths.attempt_marker.is_file())
            self.assertEqual(calls, ["metadata"])
            retry_factory_calls = 0

            def forbidden_factory():
                nonlocal retry_factory_calls
                retry_factory_calls += 1
                raise AssertionError("orphan retry cannot construct API")

            with self.assertRaises(diagnostic.SourceDiagnosticError):
                diagnostic.run_synthetic_source_diagnostic_transaction(
                    paths=paths, source_api_factory=forbidden_factory
                )
            self.assertEqual(retry_factory_calls, 0)
            self.assertTrue(paths.attempt_marker.is_file())

    def test_final_without_evidence_recovers_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)
            factory, calls = self._source_factory(root)

            def crash_after_report() -> None:
                raise RuntimeError("crash after final report")

            with self.assertRaisesRegex(RuntimeError, "after final"):
                diagnostic.run_synthetic_source_diagnostic_transaction(
                    paths=paths,
                    source_api_factory=factory,
                    after_report_published=crash_after_report,
                )
            self.assertTrue(paths.final_report.is_file())
            self.assertFalse(paths.tracked_evidence.exists())
            recovered = diagnostic.run_synthetic_source_diagnostic_transaction(
                paths=paths,
                source_api_factory=lambda: (_ for _ in ()).throw(
                    AssertionError("evidence recovery cannot construct API")
                ),
            )
            self.assertEqual(recovered.action, "finalize_evidence")
            self.assertFalse(recovered.network_path_executed)
            self.assertEqual(calls, ["metadata", "download"])

    def test_competing_final_is_preserved_and_candidate_becomes_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)
            factory, _ = self._source_factory(root)

            def competitor() -> None:
                paths.final_directory.mkdir()
                (paths.final_directory / "unrelated").write_bytes(b"preserve")

            with self.assertRaises(diagnostic.SourceDiagnosticError):
                diagnostic.run_synthetic_source_diagnostic_transaction(
                    paths=paths,
                    source_api_factory=factory,
                    before_publish=competitor,
                )
            self.assertEqual(
                (paths.final_directory / "unrelated").read_bytes(), b"preserve"
            )
            self.assertTrue(paths.candidate_report.is_file())

    def test_competing_evidence_is_not_overwritten_and_orphan_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)
            factory, _ = self._source_factory(root)

            def competitor() -> None:
                paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
                paths.tracked_evidence.write_bytes(b"unrelated")

            with self.assertRaises(diagnostic.SourceDiagnosticError):
                diagnostic.run_synthetic_source_diagnostic_transaction(
                    paths=paths,
                    source_api_factory=factory,
                    before_evidence_publish=competitor,
                )
            self.assertEqual(paths.tracked_evidence.read_bytes(), b"unrelated")
            self.assertEqual(len(diagnostic._evidence_orphans(paths)), 1)

    def test_regular_exception_records_hash_not_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = diagnostic.SourceDiagnosticPaths.synthetic_fixture(root)

            def fail() -> None:
                raise OSError("do not persist this exact exception")

            factory, _ = self._source_factory(root, download_hook=fail)
            result = diagnostic.run_synthetic_source_diagnostic_transaction(
                paths=paths, source_api_factory=factory
            )
            self.assertEqual(
                result.report.outcome_kind, "operation-failed-without-warning"
            )
            report = json.loads(paths.final_report.read_text())
            failure = report["outcome"]["failure"]
            self.assertNotIn("message_exact", failure)
            self.assertEqual(
                failure["message_sha256"],
                hashlib.sha256(b"do not persist this exact exception").hexdigest(),
            )
            self.assertNotIn("do not persist", paths.final_report.read_text())

    def test_marker_bool_int_alias_and_forged_production_context_reject(self) -> None:
        execution = diagnostic.synthetic_execution_fixture()
        marker = diagnostic._marker_value(
            execution=execution,
            contract_file_sha256=diagnostic.EXPECTED_CONTRACT_SHA256,
        )
        marker["attempt_number"] = True
        marker["semantic_sha256"] = contract.semantic_sha256(marker)
        with self.assertRaises(diagnostic.SourceDiagnosticError):
            diagnostic.validate_source_diagnostic_marker(
                marker,
                execution=execution,
                contract_file_sha256=diagnostic.EXPECTED_CONTRACT_SHA256,
            )
        forged = diagnostic.SourceDiagnosticContext(
            contract_value={},
            contract_file_sha256=diagnostic.EXPECTED_CONTRACT_SHA256,
            execution=execution,
            predecessor_snapshots={},
            fingerprint="0" * 64,
            _authorization=object(),
        )
        with self.assertRaises(diagnostic.SourceDiagnosticError):
            diagnostic.run_production_source_diagnostic_transaction(forged)

    def test_module_import_does_not_import_hub_or_row_stack(self) -> None:
        module_path = (
            PROJECT_ROOT
            / "src/agent_tool_reliability/evaluation/"
            "probe_official_test_source_diagnostic.py"
        )
        code = f"""
import importlib.util, json, sys
sys.path.insert(0, {str(SRC_ROOT)!r})
spec=importlib.util.spec_from_file_location('isolated_source_diagnostic', {str(module_path)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
names={{'huggingface_hub','numpy','pandas','pyarrow','torch','sklearn'}}
print(json.dumps(sorted(names & set(sys.modules))))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [])


if __name__ == "__main__":
    unittest.main()
