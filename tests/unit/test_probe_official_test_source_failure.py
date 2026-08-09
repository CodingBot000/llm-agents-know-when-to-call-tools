from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import (
    probe_official_test_source_failure as failure,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/"
    "probe_official_test_source_failure.py"
)
SCRIPT_PATH = PROJECT_ROOT / "scripts/record_official_test_source_failure.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "official_source_failure_cli", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load source failure CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root.absolute()
        self.paths = failure.FailurePaths.fixed(self.root)
        runner_hashes: dict[str, str] = {}
        runner_sizes: dict[str, int] = {}
        runner_references: dict[str, object] = {}
        for relative in failure.RUNNER_RELATIVE_PATHS:
            payload = f"synthetic runner {relative}\n".encode()
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            digest = failure._sha256_bytes(payload)
            runner_hashes[relative] = digest
            runner_sizes[relative] = len(payload)
            runner_references[relative] = {
                "file_sha256": digest,
                "relative_path": relative,
                "size_bytes": len(payload),
            }
        for relative, source in (
            (failure.RECORDER_RELATIVE_PATHS[0], SCRIPT_PATH),
            (failure.RECORDER_RELATIVE_PATHS[1], MODULE_PATH),
        ):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source.read_bytes())
        aggregate = failure._sha256_bytes(
            failure.canonical_json_bytes(runner_references)
        )
        self.marker = {
            "attempt_version": 1,
            "automatic_retry_after_marker": False,
            "context_sha256": failure.CONTRACT_SHA256,
            "execution": {
                "execution_commit": failure.RUNNER_COMMIT,
                "execution_tree": failure.RUNNER_TREE,
                "preregistration_commit": failure.PREREGISTRATION_COMMIT,
                "preregistration_tree": failure.PREREGISTRATION_TREE,
                "runner_files": runner_references,
                "runner_files_sha256": aggregate,
                "tracked_worktree_clean_before_attempt": True,
            },
            "stage": "index-source",
            "status": "attempt-armed",
        }
        self.marker["semantic_sha256"] = failure._semantic_sha256(self.marker)
        marker_payload = failure.pretty_json_bytes(self.marker)
        self.paths.marker_directory.mkdir(parents=True)
        self.paths.marker.write_bytes(marker_payload)
        self.paths.cache_incomplete.parent.mkdir(parents=True, exist_ok=True)
        self.paths.cache_incomplete.write_bytes(b"")
        self.policy = failure.FailurePolicy(
            marker_file_sha256=failure._sha256_bytes(marker_payload),
            marker_semantic_sha256=self.marker["semantic_sha256"],
            marker_size_bytes=len(marker_payload),
            runner_hashes=runner_hashes,
            runner_sizes=runner_sizes,
            runner_aggregate_sha256=aggregate,
            verify_git=False,
        )


class OfficialTestSourceFailureTests(unittest.TestCase):
    def test_author_verify_is_raw_free_idempotent_and_marker_immutable(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            marker_before = (
                fixture.paths.marker.read_bytes(),
                fixture.paths.marker.stat().st_ino,
                fixture.paths.marker.stat().st_mtime_ns,
            )
            first = failure._author(fixture.paths, fixture.policy)
            evidence_before = (
                fixture.paths.failure_evidence.read_bytes(),
                fixture.paths.failure_evidence.stat().st_mtime_ns,
            )
            second = failure._author(fixture.paths, fixture.policy)
            verified = failure._verify(fixture.paths, fixture.policy)
            self.assertEqual(first, second)
            self.assertEqual(second, verified)
            self.assertEqual(
                marker_before,
                (
                    fixture.paths.marker.read_bytes(),
                    fixture.paths.marker.stat().st_ino,
                    fixture.paths.marker.stat().st_mtime_ns,
                ),
            )
            self.assertEqual(
                evidence_before,
                (
                    fixture.paths.failure_evidence.read_bytes(),
                    fixture.paths.failure_evidence.stat().st_mtime_ns,
                ),
            )
            value = json.loads(fixture.paths.failure_evidence.read_text())
            self.assertEqual(value["process_observation"], failure.PROCESS_OBSERVATION)
            self.assertFalse(value["boundaries"]["official_test_row_values_read"])
            self.assertFalse(value["code_path_conclusions"]["root_cause_established"])
            self.assertEqual(value["cache_observation"]["incomplete_download_bytes"], 0)

    def test_verify_does_not_depend_on_mutable_ignored_cache_after_author(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            failure._author(fixture.paths, fixture.policy)
            fixture.paths.cache_incomplete.unlink()
            failure._verify(fixture.paths, fixture.policy)

    def test_marker_tamper_extra_inventory_and_success_outputs_are_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.paths.marker.write_bytes(b"{}\n")
            with self.assertRaisesRegex(
                failure.OfficialTestSourceFailureError, "marker bytes"
            ):
                failure._author(fixture.paths, fixture.policy)
        with TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            (fixture.paths.marker_directory / "index.v1.json").write_bytes(b"{}\n")
            with self.assertRaisesRegex(
                failure.OfficialTestSourceFailureError, "inventory"
            ):
                failure._author(fixture.paths, fixture.policy)
        for output_name in ("source_index", "source_manifest", "local_root"):
            with self.subTest(output_name=output_name), TemporaryDirectory() as directory:
                fixture = Fixture(Path(directory))
                output = getattr(fixture.paths, output_name)
                if output_name == "local_root":
                    output.mkdir(parents=True)
                else:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(b"unrelated")
                with self.assertRaisesRegex(
                    failure.OfficialTestSourceFailureError, "must remain absent"
                ):
                    failure._author(fixture.paths, fixture.policy)

    def test_unrelated_or_symlink_evidence_is_preserved_and_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            fixture.paths.failure_evidence.parent.mkdir(parents=True, exist_ok=True)
            fixture.paths.failure_evidence.write_bytes(b"unrelated\n")
            with self.assertRaisesRegex(
                failure.OfficialTestSourceFailureError, "overwrite distinct"
            ):
                failure._author(fixture.paths, fixture.policy)
            self.assertEqual(fixture.paths.failure_evidence.read_bytes(), b"unrelated\n")
        with TemporaryDirectory() as directory:
            fixture = Fixture(Path(directory))
            target = fixture.root / "target.json"
            target.write_bytes(b"preserve")
            fixture.paths.failure_evidence.parent.mkdir(parents=True, exist_ok=True)
            fixture.paths.failure_evidence.symlink_to(target)
            with self.assertRaises(failure.OfficialTestSourceFailureError):
                failure._author(fixture.paths, fixture.policy)
            self.assertEqual(target.read_bytes(), b"preserve")

    def test_raw_keys_nonfinite_and_bool_int_alias_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            failure.OfficialTestSourceFailureError, "raw/per-row"
        ):
            failure._walk_raw_free({"nested": {"records": []}})
        with self.assertRaises(failure.OfficialTestSourceFailureError):
            failure.pretty_json_bytes({"value": float("nan")})
        self.assertNotEqual(
            failure.canonical_json_bytes({"value": True}),
            failure.canonical_json_bytes({"value": 1}),
        )

    def test_module_and_cli_are_stdlib_only_and_cli_has_fixed_path(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in (
            "import numpy",
            "import sklearn",
            "import torch",
            "import transformers",
            "from huggingface_hub",
            "from agent_tool_reliability.datasets",
        ):
            self.assertNotIn(forbidden, source)
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('source_failure_import', {str(MODULE_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{name: name in sys.modules for name in ('numpy','sklearn','torch','transformers','huggingface_hub')}}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(all(not value for value in json.loads(completed.stdout).values()))
        with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
            CLI.main(["verify"])
        self.assertEqual(raised.exception.code, 2)
        with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
            CLI.main(["verify", "--offline", "--output", "/tmp/redirect"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
