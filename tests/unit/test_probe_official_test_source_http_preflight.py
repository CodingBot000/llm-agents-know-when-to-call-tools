from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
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
    probe_official_test_source_http_preflight as runner,
)
from agent_tool_reliability.evaluation import (  # noqa: E402
    probe_official_test_source_http_preflight_contract as contract,
)


class OfficialTestSourceHttpPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = runner.HttpPreflightPaths.synthetic_fixture(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _run(self, **overrides: object) -> runner.HttpPreflightTransactionSummary:
        arguments: dict[str, object] = {
            "paths": self.paths,
            "source_api_factory": runner._synthetic_pass_api_factory,
        }
        arguments.update(overrides)
        return runner._run_synthetic_http_preflight_transaction(**arguments)

    def _warning_factory(
        self,
        *,
        operation: str = "runtime",
        calls: list[str] | None = None,
    ) -> runner.SourceHttpPreflightApi:
        calls = calls if calls is not None else []
        base = runner._synthetic_pass_api_factory()

        def emit_from_helper() -> None:
            warnings.warn("synthetic transport warning", RuntimeWarning, stacklevel=2)

        def runtime() -> dict[str, object]:
            calls.append("runtime")
            if operation == "runtime":
                emit_from_helper()
            return dict(base.runtime_transport_validation())

        def metadata() -> object:
            calls.append("metadata")
            return base.metadata_lookup()

        def download() -> Path:
            calls.append("download")
            if operation == "download":
                emit_from_helper()
            return base.shard_download()

        def validate(
            path: Path, metadata_value: object
        ) -> dict[str, object]:
            calls.append("validate")
            return dict(base.downloaded_file_validation(path, metadata_value))

        return runner.SourceHttpPreflightApi(runtime, metadata, download, validate)

    def test_paths_are_fixed_disjoint_and_collision_free(self) -> None:
        runner.validate_http_preflight_paths(self.paths, require_production=False)
        with self.assertRaises(runner.SourceHttpPreflightError):
            runner.validate_http_preflight_paths(
                runner.HttpPreflightPaths.synthetic_fixture(PROJECT_ROOT),
                require_production=False,
            )
        forged = replace(
            self.paths, candidate_directory=self.root / "different-candidate"
        )
        with self.assertRaises(runner.SourceHttpPreflightError):
            runner.validate_http_preflight_paths(forged, require_production=False)

    def test_preregistration_commit_excludes_runner_sources(self) -> None:
        runner._validate_preregistration_git(PROJECT_ROOT)

    def test_marker_is_durable_before_factory_and_every_operation(self) -> None:
        seen: list[tuple[str, bool]] = []
        factory_marker_state: list[bool] = []

        def factory() -> runner.SourceHttpPreflightApi:
            factory_marker_state.append(self.paths.attempt_marker.is_file())
            return runner._synthetic_pass_api_factory()

        result = self._run(
            source_api_factory=factory,
            observer=lambda operation: seen.append(
                (operation.value, self.paths.attempt_marker.is_file())
            ),
        )
        self.assertEqual(result.action, "run")
        self.assertEqual(factory_marker_state, [True])
        self.assertEqual(
            [name for name, _present in seen],
            list(contract.DIAGNOSTIC_OPERATION_ORDER),
        )
        self.assertTrue(all(present for _name, present in seen))

    def test_pass_publishes_exact_report_evidence_then_skips_without_api(self) -> None:
        first = self._run()
        self.assertTrue(first.preflight_executed)
        self.assertTrue(first.network_operation_entered)
        self.assertEqual(first.report.outcome_kind, "http-preflight-passed")
        self.assertFalse(self.paths.candidate_directory.exists())
        self.assertEqual(
            {item.name for item in self.paths.final_directory.iterdir()},
            {runner.REPORT_FILE_NAME},
        )
        self.assertTrue(self.paths.tracked_evidence.is_file())
        second = self._run(
            source_api_factory=lambda: (_ for _ in ()).throw(
                AssertionError("preflight reran")
            )
        )
        self.assertEqual(second.action, "skip")
        self.assertFalse(second.preflight_executed)
        self.assertFalse(second.network_operation_entered)

    def test_first_warning_is_terminal_and_preserves_display_origin(self) -> None:
        calls: list[str] = []
        result = self._run(
            source_api_factory=lambda: self._warning_factory(calls=calls)
        )
        self.assertEqual(result.report.outcome_kind, "warning-captured")
        self.assertEqual(calls, ["runtime"])
        report = json.loads(self.paths.final_report.read_text())
        warning = report["outcome"]["warning"]
        self.assertEqual(warning["category"], "builtins.RuntimeWarning")
        self.assertEqual(warning["message_exact"], "synthetic transport warning")
        self.assertEqual(warning["operation"], "runtime_transport_validation")
        self.assertEqual(
            warning["message_sha256"],
            hashlib.sha256(b"synthetic transport warning").hexdigest(),
        )
        self.assertEqual(
            warning["source_path_normalized"],
            "external/test_probe_official_test_source_http_preflight.py",
        )

    def test_download_warning_keeps_metadata_and_stops_validation(self) -> None:
        calls: list[str] = []
        result = self._run(
            source_api_factory=lambda: self._warning_factory(
                operation="download", calls=calls
            )
        )
        self.assertEqual(result.report.outcome_kind, "warning-captured")
        self.assertEqual(calls, ["runtime", "metadata", "download"])
        report = json.loads(self.paths.final_report.read_text())
        self.assertEqual(
            report["outcome"]["remote_metadata"], contract.EXPECTED_REMOTE_METADATA
        )
        self.assertEqual(report["outcome"]["warning"]["operation"], "shard_download")

    def test_exception_becomes_terminal_failure_without_raw_message(self) -> None:
        base = runner._synthetic_pass_api_factory()

        def fail_metadata() -> object:
            raise ConnectionError("private endpoint text")

        api = runner.SourceHttpPreflightApi(
            base.runtime_transport_validation,
            fail_metadata,
            base.shard_download,
            base.downloaded_file_validation,
        )
        result = self._run(source_api_factory=lambda: api)
        self.assertEqual(
            result.report.outcome_kind, "operation-failed-without-warning"
        )
        report = json.loads(self.paths.final_report.read_text())
        failure = report["outcome"]["failure"]
        self.assertEqual(failure["category"], "builtins.ConnectionError")
        self.assertEqual(failure["operation"], "metadata_lookup")
        self.assertNotIn("message_exact", failure)
        self.assertNotIn("private endpoint text", self.paths.final_report.read_text())

    def test_post_operation_crash_preserves_marker_and_blocks_retry(self) -> None:
        checks = 0

        def crash_on_second_check() -> None:
            nonlocal checks
            checks += 1
            if checks == 2:
                raise RuntimeError("injected post-operation crash")

        with self.assertRaisesRegex(RuntimeError, "injected post-operation crash"):
            self._run(assert_unchanged=crash_on_second_check)
        self.assertTrue(self.paths.candidate_directory.is_dir())
        self.assertTrue(self.paths.attempt_marker.is_file())
        self.assertFalse(self.paths.final_directory.exists())
        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "candidate is terminal"
        ):
            self._run()

    def test_final_without_evidence_recovers_without_preflight(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "after report"):
            self._run(
                after_report_published=lambda: (_ for _ in ()).throw(
                    RuntimeError("after report")
                )
            )
        self.assertTrue(self.paths.final_report.is_file())
        self.assertFalse(self.paths.tracked_evidence.exists())
        recovered = self._run(
            source_api_factory=lambda: (_ for _ in ()).throw(
                AssertionError("preflight reran")
            )
        )
        self.assertEqual(recovered.action, "finalize_evidence")
        self.assertFalse(recovered.preflight_executed)
        self.assertFalse(recovered.network_operation_entered)

    def test_evidence_race_preserves_competing_bytes_and_orphan(self) -> None:
        competing = b"competing evidence\n"

        def create_competitor() -> None:
            self.paths.tracked_evidence.write_bytes(competing)

        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "competing HTTP preflight evidence"
        ):
            self._run(before_evidence_publish=create_competitor)
        self.assertEqual(self.paths.tracked_evidence.read_bytes(), competing)
        self.assertTrue(runner._evidence_orphans(self.paths))
        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "evidence orphan"
        ):
            self._run()

    def test_final_directory_race_preserves_competitor_and_blocks_retry(self) -> None:
        sentinel = b"competing final bytes\n"

        def create_competitor() -> None:
            self.paths.final_directory.mkdir()
            (self.paths.final_directory / "sentinel").write_bytes(sentinel)

        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError,
            "final HTTP preflight directory appeared",
        ):
            self._run(before_publish=create_competitor)
        self.assertEqual(
            (self.paths.final_directory / "sentinel").read_bytes(), sentinel
        )
        self.assertTrue(self.paths.candidate_directory.is_dir())
        self.assertTrue(self.paths.attempt_marker.is_file())
        with self.assertRaises(runner.SourceHttpPreflightError):
            self._run()

    def test_cache_without_durable_state_is_rejected(self) -> None:
        self.paths.cache_directory.mkdir(parents=True)
        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "cache exists without"
        ):
            self._run()
        self.assertFalse(self.paths.candidate_directory.exists())

    def test_final_extra_leaf_and_candidate_symlink_are_rejected(self) -> None:
        self._run()
        (self.paths.final_directory / "extra").write_text("x")
        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "final inventory differs"
        ):
            self._run()
        with tempfile.TemporaryDirectory() as another:
            root = Path(another)
            paths = runner.HttpPreflightPaths.synthetic_fixture(root)
            paths.bundle_parent.mkdir(parents=True)
            target = root / "target"
            target.mkdir()
            paths.candidate_directory.symlink_to(target, target_is_directory=True)
            with self.assertRaises(runner.SourceHttpPreflightError):
                runner._run_synthetic_http_preflight_transaction(
                    paths=paths,
                    source_api_factory=runner._synthetic_pass_api_factory,
                )

    def test_marker_type_and_report_raw_tampering_reject(self) -> None:
        execution = runner._synthetic_execution_fixture()
        environment = {
            "required_absent_before_import": list(
                contract.REQUIRED_ABSENT_ENVIRONMENT
            ),
            "required_before_import": dict(contract.REQUIRED_ENVIRONMENT),
        }
        anchors_hash = contract.sha256_bytes(
            contract.canonical_json_bytes(contract._expected_input_anchors())
        )
        marker = runner._marker_value(
            execution=execution,
            contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
            environment=environment,
            input_anchors_sha256=anchors_hash,
        )
        marker["attempt_number"] = True
        marker["semantic_sha256"] = contract.semantic_sha256(marker)
        with self.assertRaises(runner.SourceHttpPreflightError):
            runner.validate_http_preflight_marker(
                marker,
                execution=execution,
                contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                environment=environment,
                input_anchors_sha256=anchors_hash,
            )
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        report["outcome"]["labels"] = "raw secret"
        report["semantic_sha256"] = contract.semantic_sha256(report)
        self.paths.final_report.write_bytes(contract.pretty_json_bytes(report))
        with self.assertRaises(contract.OfficialTestSourceHttpPreflightContractError):
            contract.validate_http_preflight_local_report(report)

    def test_download_validator_allows_internal_snapshot_symlink_only(self) -> None:
        cache = self.root / "cache"
        blob = cache / "blobs/payload"
        snapshot = cache / "snapshots/revision/file.parquet"
        blob.parent.mkdir(parents=True)
        snapshot.parent.mkdir(parents=True)
        payload = b"tiny-http-payload"
        blob.write_bytes(payload)
        snapshot.symlink_to(Path("../../blobs/payload"))
        metadata = {
            "lfs_sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
        summary = runner._validate_downloaded_file(
            snapshot, metadata, cache_directory=cache, project_root=self.root
        )
        self.assertEqual(summary["file_sha256"], metadata["lfs_sha256"])
        external = self.root / "external"
        external.write_bytes(payload)
        bad = cache / "snapshots/revision/bad.parquet"
        bad.symlink_to(external)
        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "escapes the fixed HTTP cache"
        ):
            runner._validate_downloaded_file(
                bad, metadata, cache_directory=cache, project_root=self.root
            )

    def test_forged_production_context_is_rejected_before_output(self) -> None:
        def snapshot(path: Path) -> tuple[int, int, int, int] | None:
            if not path.exists() and not path.is_symlink():
                return None
            details = path.lstat()
            return (
                details.st_mode,
                details.st_ino,
                details.st_size,
                details.st_mtime_ns,
            )

        before = {
            relative_path: snapshot(PROJECT_ROOT / relative_path)
            for relative_path in contract.PREFLIGHT_OUTPUT_RELATIVE_PATHS
        }
        forged = runner.HttpPreflightContext(
            contract_value={},
            contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
            environment={},
            execution={},
            snapshots={},
            fingerprint="0" * 64,
            _authorization=object(),
        )
        with self.assertRaisesRegex(
            runner.SourceHttpPreflightError, "context is unauthorized"
        ):
            runner.run_production_http_preflight_transaction(forged)
        after = {
            relative_path: snapshot(PROJECT_ROOT / relative_path)
            for relative_path in contract.PREFLIGHT_OUTPUT_RELATIVE_PATHS
        }
        self.assertEqual(after, before)

    def test_import_is_stdlib_only_and_does_not_load_hub_or_parquet(self) -> None:
        source = (
            "import sys; "
            "from agent_tool_reliability.evaluation import "
            "probe_official_test_source_http_preflight; "
            "bad=[x for x in sys.modules if x=='huggingface_hub' or "
            "x.startswith('huggingface_hub.') or x in {'pyarrow','pandas'}]; "
            "print(bad)"
        )
        result = subprocess.run(
            [sys.executable, "-c", source],
            cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
