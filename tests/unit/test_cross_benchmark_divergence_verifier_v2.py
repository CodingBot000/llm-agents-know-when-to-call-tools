from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_verifier_v2 as verifier,
)


def _preserved_execution() -> dict[str, object]:
    return {
        "execution_commit": "3" * 40,
        "execution_tree": "4" * 40,
        "runner_source_files": {
            relative: hashlib.sha256(relative.encode("utf-8")).hexdigest()
            for relative in verifier.contract.ORIGINAL_RUNNER_FILES
        },
    }


class CrossBenchmarkDivergenceVerifierV2Tests(unittest.TestCase):
    def test_corrected_mapping_accepts_reverse_order_but_rejects_key_or_hash(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(
                ["git", "config", "user.email", "fixture@example.invalid"],
                cwd=root,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Fixture"], cwd=root, check=True
            )
            paths = ("src/fixed.py", "scripts/fixed.py")
            expected: dict[str, str] = {}
            for relative in paths:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = f"fixed:{relative}\n".encode("utf-8")
                path.write_bytes(payload)
                expected[relative] = hashlib.sha256(payload).hexdigest()
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            tree = subprocess.run(
                ["git", "rev-parse", "HEAD^{tree}"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            reversed_files = {
                relative: expected[relative] for relative in reversed(paths)
            }
            stored = {
                "execution_commit": commit,
                "execution_tree": tree,
                "runner_source_files": reversed_files,
            }
            current = {
                "execution_commit": commit,
                "execution_tree": tree,
                "runner_source_files": expected,
            }
            verifier.validate_corrected_stored_execution(
                stored, current, root, expected_runner_hashes=expected
            )
            forged = deepcopy(stored)
            forged["runner_source_files"]["extra.py"] = "0" * 64
            with self.assertRaisesRegex(
                verifier.CrossBenchmarkDivergenceVerifierV2Error,
                "value differs",
            ):
                verifier.validate_corrected_stored_execution(
                    forged, current, root, expected_runner_hashes=expected
                )
            forged = deepcopy(stored)
            forged["runner_source_files"][paths[0]] = "0" * 64
            with self.assertRaisesRegex(
                verifier.CrossBenchmarkDivergenceVerifierV2Error,
                "per-key hash",
            ):
                verifier.validate_corrected_stored_execution(
                    forged, current, root, expected_runner_hashes=expected
                )

    def test_marker_exists_before_fixture_replay_and_success_is_one_shot(self) -> None:
        with TemporaryDirectory() as directory:
            paths = verifier.VerificationPaths.fixture(Path(directory))
            calls = 0

            def replay(marker: Path):
                nonlocal calls
                calls += 1
                self.assertTrue(marker.is_file())
                self.assertEqual(
                    verifier._load_json(marker, paths.root, "marker")["status"],
                    "corrected-verification-boundary-armed",
                )
                return _preserved_execution()

            first = verifier.run_fixture_transaction(paths, replay)
            second = verifier.run_fixture_transaction(paths, replay)
            self.assertEqual(first.action, "verified-result")
            self.assertTrue(first.corrected_replay_performed)
            self.assertEqual(second.action, "skip")
            self.assertFalse(second.corrected_replay_performed)
            self.assertEqual(calls, 1)
            self.assertFalse(paths.candidate.exists())
            self.assertEqual(
                sorted(child.name for child in paths.final.iterdir()),
                [verifier.REPORT_LEAF],
            )

    def test_crash_after_marker_preserves_candidate_and_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths = verifier.VerificationPaths.fixture(Path(directory))
            calls = 0

            def crash(marker: Path):
                nonlocal calls
                calls += 1
                self.assertTrue(marker.exists())
                raise RuntimeError("injected replay crash")

            with self.assertRaisesRegex(RuntimeError, "injected"):
                verifier.run_fixture_transaction(paths, crash)
            marker = paths.candidate / verifier.ATTEMPT_LEAF
            self.assertTrue(marker.is_file())
            before = marker.read_bytes()
            with self.assertRaisesRegex(
                verifier.CrossBenchmarkDivergenceVerifierV2Error,
                "retry forbidden",
            ):
                verifier.run_fixture_transaction(paths, crash)
            self.assertEqual(calls, 1)
            self.assertEqual(marker.read_bytes(), before)

    def test_final_without_evidence_recovers_without_replay(self) -> None:
        with TemporaryDirectory() as directory:
            paths = verifier.VerificationPaths.fixture(Path(directory))
            calls = 0

            def replay(marker: Path):
                nonlocal calls
                calls += 1
                return _preserved_execution()

            with self.assertRaisesRegex(
                verifier.CrossBenchmarkDivergenceVerifierV2Error,
                "after final",
            ):
                verifier.run_fixture_transaction(
                    paths, replay, crash_after_final=True
                )
            self.assertTrue(paths.final.is_dir())
            self.assertFalse(paths.evidence.exists())

            def forbidden(_: Path):
                raise AssertionError("evidence-only recovery replayed")

            recovered = verifier.run_fixture_transaction(paths, forbidden)
            self.assertEqual(recovered.action, "finalized-evidence")
            self.assertFalse(recovered.corrected_replay_performed)
            self.assertEqual(calls, 1)

    def test_raw_keys_semantic_drift_and_evidence_orphan_reject(self) -> None:
        context = verifier._fixture_context()
        marker = verifier._build_attempt_marker(context)
        marker_payload = verifier.pretty_json_bytes(marker)
        marker_reference = {
            "file_sha256": hashlib.sha256(marker_payload).hexdigest(),
            "semantic_sha256": marker["semantic_sha256"],
            "size_bytes": len(marker_payload),
            "status": "corrected-verification-boundary-armed",
        }
        report = verifier._build_report(
            context, _preserved_execution(), marker_reference
        )
        forged = deepcopy(report)
        forged["corrected_verification"]["metric_values"] = {"secret": 1}
        forged["semantic_sha256"] = verifier.semantic_sha256(forged)
        with self.assertRaisesRegex(
            verifier.CrossBenchmarkDivergenceVerifierV2Error,
            "policy differs|forbidden",
        ):
            verifier.validate_report_structural(
                forged, expected_context=context
            )
        forged = deepcopy(report)
        forged["semantic_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            verifier.CrossBenchmarkDivergenceVerifierV2Error, "semantic"
        ):
            verifier.validate_report_structural(
                forged, expected_context=context
            )
        with TemporaryDirectory() as directory:
            paths = verifier.VerificationPaths.fixture(Path(directory))
            paths.evidence.parent.mkdir(parents=True)
            candidate = paths.evidence.with_name(f".{paths.evidence.name}.candidate")
            candidate.write_bytes(b"preserve")
            with self.assertRaisesRegex(
                verifier.CrossBenchmarkDivergenceVerifierV2Error,
                "candidate requires inspection",
            ):
                verifier.inspect_output_state(paths)
            self.assertEqual(candidate.read_bytes(), b"preserve")

    def test_fixture_namespace_cannot_overlap_project(self) -> None:
        paths = verifier.VerificationPaths.fixture(verifier.PROJECT_ROOT)
        with self.assertRaisesRegex(
            verifier.CrossBenchmarkDivergenceVerifierV2Error, "overlaps"
        ):
            verifier.run_fixture_transaction(
                paths, lambda _: _preserved_execution()
            )

    def test_symlink_component_is_rejected_before_artifact_write(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as outside:
            root = Path(directory)
            (root / "local").symlink_to(Path(outside), target_is_directory=True)
            paths = verifier.VerificationPaths.fixture(root)
            with self.assertRaisesRegex(
                verifier.CrossBenchmarkDivergenceVerifierV2Error,
                "component|symlink",
            ):
                verifier.run_fixture_transaction(
                    paths, lambda _: _preserved_execution()
                )
            self.assertEqual(list(Path(outside).iterdir()), [])

    def test_module_import_does_not_load_original_analysis_or_numeric_packages(self) -> None:
        module_path = Path(verifier.__file__).resolve()
        code = (
            "import importlib.util,json,sys;"
            f"p={str(module_path)!r};"
            "s=importlib.util.spec_from_file_location('verifier_probe',p);"
            "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;"
            "s.loader.exec_module(m);"
            "names=['numpy','torch','transformers',"
            "'agent_tool_reliability.evaluation.cross_benchmark_divergence_analysis'];"
            "print(json.dumps({k:(k in sys.modules) for k in names}))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=verifier.PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(
            all(not state for state in json.loads(completed.stdout).values())
        )


if __name__ == "__main__":
    unittest.main()
