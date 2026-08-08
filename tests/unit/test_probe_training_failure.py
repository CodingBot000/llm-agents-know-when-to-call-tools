from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import probe_training_failure as failure


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/record_probe_training_failure.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/probe_training_failure.py"
)


def _write_bytes(path: Path, payload: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.chmod(mode)


def _load_cli():
    spec = importlib.util.spec_from_file_location("phase1h_failure_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load failure evidence CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


class SyntheticFailureFixture:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.absolute()
        self.paths = failure.FailureEvidencePaths.fixed(self.project_root)
        self._write_implementation_files()
        self.anchors = self._write_anchor_files()
        self.marker = self._build_marker()
        self.marker_payload = failure._json_file_bytes(self.marker)
        self.paths.candidate_directory.mkdir(parents=True, mode=0o700)
        self.paths.candidate_directory.chmod(0o700)
        _write_bytes(self.paths.marker, self.marker_payload)
        hb_hashes = self.anchors["files"]
        self.policy = failure.FailureEvidencePolicy(
            marker_file_sha256=failure._sha256_bytes(self.marker_payload),
            marker_semantic_sha256=self.marker["semantic_sha256"],
            marker_size_bytes=len(self.marker_payload),
            hb_implementation_hashes=hb_hashes,
            hb_implementation_aggregate_sha256=self.anchors["files_sha256"],
        )

    def _write_implementation_files(self) -> None:
        for relative, source in (
            (
                "scripts/record_probe_training_failure.py",
                SCRIPT_PATH,
            ),
            (
                "src/agent_tool_reliability/evaluation/probe_training_failure.py",
                MODULE_PATH,
            ),
        ):
            _write_bytes(self.project_root / relative, source.read_bytes(), 0o644)
        for relative in failure.HB_IMPLEMENTATION_RELATIVE_PATHS:
            _write_bytes(
                self.project_root / relative,
                f"synthetic frozen H-B file: {relative}\n".encode(),
                0o644,
            )

    def _write_anchor_files(self) -> dict[str, object]:
        for relative in failure.ANCHOR_FILE_RELATIVE_PATHS.values():
            _write_bytes(
                self.project_root / relative,
                f"synthetic fixed anchor: {relative}\n".encode(),
                0o644,
            )
        hb_files = {
            relative: failure._sha256_file(self.project_root / relative)
            for relative in failure.HB_IMPLEMENTATION_RELATIVE_PATHS
        }
        anchors: dict[str, object] = {
            key: failure._sha256_file(self.project_root / relative)
            for key, relative in failure.ANCHOR_FILE_RELATIVE_PATHS.items()
        }
        anchors.update(
            {
                "files": hb_files,
                "files_sha256": failure._sha256_bytes(
                    failure.canonical_json_bytes(hb_files)
                ),
                "probe_environment": {
                    "environment": {"OMP_NUM_THREADS": "1"},
                    "packages": {"scikit-learn": "1.9.0"},
                    "platform_machine": "synthetic",
                    "python": "3.11.15",
                    "sys_platform": "synthetic",
                    "threadpools": [],
                },
            }
        )
        return anchors

    def _build_marker(self) -> dict[str, object]:
        dataset: dict[str, object] = {
            "excluded_development_smoke_count": 12,
            "source_row_count": 900,
            "train": {"assigned_count": 708, "binary_valid_count": 602},
            "unresolved_null_count": 121,
            "validation": {"assigned_count": 180, "binary_valid_count": 167},
        }
        dataset["semantic_sha256"] = failure._semantic_sha256(dataset)
        marker: dict[str, object] = {
            "anchors": self.anchors,
            "artifact_namespace": failure.ARTIFACT_NAMESPACE,
            "attempt_version": 1,
            "boundary": {
                "automatic_retry_after_marker": False,
                "fit_may_start_after_marker_fsync": True,
                "official_test_rows_accessed": False,
            },
            "dataset": dataset,
            "scope": "phase1h-qwen3-linear-probe-attempt-v1",
            "status": "fit_boundary_armed",
        }
        marker["semantic_sha256"] = failure._semantic_sha256(marker)
        return marker

    def author(self, *, before_publish=None):
        return failure._author_failure_evidence(
            self.paths,
            policy=self.policy,
            before_publish=before_publish,
        )

    def verify(self):
        return failure._verify_failure_evidence(self.paths, policy=self.policy)


class ProbeTrainingFailureEvidenceTests(unittest.TestCase):
    def test_author_verify_is_atomic_idempotent_raw_free_and_marker_immutable(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = SyntheticFailureFixture(Path(directory))
            marker_before = failure._snapshot_regular_file(
                fixture.paths.marker, "attempt marker"
            )[0]
            first = fixture.author()
            evidence_snapshot = (
                fixture.paths.failure_evidence.read_bytes(),
                fixture.paths.failure_evidence.stat().st_mtime_ns,
            )
            second = fixture.author()
            verified = fixture.verify()
            marker_after = failure._snapshot_regular_file(
                fixture.paths.marker, "attempt marker"
            )[0]
            self.assertEqual(first, second)
            self.assertEqual(second, verified)
            self.assertEqual(marker_before, marker_after)
            self.assertEqual(
                evidence_snapshot,
                (
                    fixture.paths.failure_evidence.read_bytes(),
                    fixture.paths.failure_evidence.stat().st_mtime_ns,
                ),
            )
            evidence = json.loads(fixture.paths.failure_evidence.read_text())
            self.assertEqual(
                evidence["process_observation"], failure.PROCESS_OBSERVATION
            )
            diagnostic = evidence["unpreregistered_diagnostic_observation"]
            self.assertFalse(diagnostic["preregistered"])
            self.assertFalse(diagnostic["warning_cause_established"])
            self.assertEqual(
                diagnostic["summary"]["zero_variance_feature_count"], 2_048
            )
            self.assertEqual(
                evidence["code_path_conclusions"][
                    "candidate_indices_not_attempted"
                ],
                [1, 2, 3, 4, 5],
            )
            self.assertFalse(
                evidence["code_path_conclusions"][
                    "project_metric_evaluation_started"
                ]
            )
            self.assertFalse(
                evidence["code_path_conclusions"]["winner_selected"]
            )

    def test_module_and_cli_import_no_numeric_or_training_module(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("from agent_tool_reliability.models", source)
        self.assertNotIn("import numpy", source)
        self.assertNotIn("import sklearn", source)
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('failure_import_check', {str(MODULE_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{'numpy': 'numpy' in sys.modules, 'sklearn': 'sklearn' in sys.modules, 'probe_training': 'agent_tool_reliability.models.probe_training' in sys.modules}}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            json.loads(completed.stdout),
            {"numpy": False, "probe_training": False, "sklearn": False},
        )

    def test_cli_requires_offline_and_exposes_no_path_override(self) -> None:
        with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
            CLI.main(["verify"])
        self.assertEqual(raised.exception.code, 2)
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "verify",
                "--offline",
                "--output",
                "/tmp/redirected",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("unrecognized arguments", completed.stderr)

    def test_marker_symlink_and_extra_candidate_entry_are_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = SyntheticFailureFixture(Path(directory))
            target = fixture.project_root / "marker-target.json"
            target.write_bytes(fixture.marker_payload)
            fixture.paths.marker.unlink()
            fixture.paths.marker.symlink_to(target)
            with self.assertRaisesRegex(
                failure.ProbeTrainingFailureEvidenceError, "symlink"
            ):
                fixture.author()
            self.assertEqual(target.read_bytes(), fixture.marker_payload)
        with TemporaryDirectory() as directory:
            fixture = SyntheticFailureFixture(Path(directory))
            fixture.paths.candidate_checkpoint.write_bytes(b"partial")
            with self.assertRaisesRegex(
                failure.ProbeTrainingFailureEvidenceError, "inventory differs"
            ):
                fixture.author()

    def test_final_or_success_output_presence_is_rejected(self) -> None:
        for relative_kind in ("final_bundle", "success_evidence"):
            with self.subTest(relative_kind=relative_kind), TemporaryDirectory() as directory:
                fixture = SyntheticFailureFixture(Path(directory))
                target = getattr(fixture.paths, relative_kind)
                if relative_kind == "final_bundle":
                    target.mkdir(parents=True)
                else:
                    _write_bytes(target, b"unrelated")
                with self.assertRaisesRegex(
                    failure.ProbeTrainingFailureEvidenceError, "must remain absent"
                ):
                    fixture.author()

    def test_existing_unrelated_or_symlink_evidence_is_preserved_and_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = SyntheticFailureFixture(Path(directory))
            unrelated = b"{\"unrelated\":true}\n"
            _write_bytes(fixture.paths.failure_evidence, unrelated)
            with self.assertRaises(failure.ProbeTrainingFailureEvidenceError):
                fixture.author()
            self.assertEqual(fixture.paths.failure_evidence.read_bytes(), unrelated)
        with TemporaryDirectory() as directory:
            fixture = SyntheticFailureFixture(Path(directory))
            target = fixture.project_root / "unrelated-evidence.json"
            target.write_bytes(b"preserve-me")
            fixture.paths.failure_evidence.parent.mkdir(parents=True, exist_ok=True)
            fixture.paths.failure_evidence.symlink_to(target)
            with self.assertRaisesRegex(
                failure.ProbeTrainingFailureEvidenceError, "symlink"
            ):
                fixture.author()
            self.assertEqual(target.read_bytes(), b"preserve-me")

    def test_raw_key_and_observation_drift_are_rejected_even_with_new_semantic_hash(self) -> None:
        for mutation in ("raw", "observation"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                fixture = SyntheticFailureFixture(Path(directory))
                fixture.author()
                evidence = json.loads(fixture.paths.failure_evidence.read_text())
                if mutation == "raw":
                    evidence["labels"] = [0, 1]
                else:
                    evidence["process_observation"]["exit_code"] = 0
                evidence["semantic_sha256"] = failure._semantic_sha256(evidence)
                fixture.paths.failure_evidence.write_bytes(
                    failure._json_file_bytes(evidence)
                )
                if mutation == "raw":
                    expected = "forbidden key"
                else:
                    expected = "differs from current preserved state"
                with self.assertRaisesRegex(
                    failure.ProbeTrainingFailureEvidenceError, expected
                ):
                    fixture.verify()

    def test_marker_or_recorder_drift_before_publication_blocks_without_output(self) -> None:
        for mutation in ("marker", "recorder"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                fixture = SyntheticFailureFixture(Path(directory))

                def mutate() -> None:
                    if mutation == "marker":
                        fixture.paths.marker.write_bytes(
                            fixture.paths.marker.read_bytes() + b" "
                        )
                    else:
                        recorder = fixture.project_root / (
                            "scripts/record_probe_training_failure.py"
                        )
                        recorder.write_bytes(recorder.read_bytes() + b"\n# drift\n")

                with self.assertRaisesRegex(
                    failure.ProbeTrainingFailureEvidenceError, "changed"
                ):
                    fixture.author(before_publish=mutate)
                self.assertFalse(fixture.paths.failure_evidence.exists())

    def test_orphan_candidate_is_preserved_and_fixed_root_symlink_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            fixture = SyntheticFailureFixture(Path(directory))
            orphan = fixture.paths.failure_evidence.parent / (
                f".{fixture.paths.failure_evidence.name}.orphan.candidate"
            )
            _write_bytes(orphan, b"partial")
            with self.assertRaisesRegex(
                failure.ProbeTrainingFailureEvidenceError, "orphan"
            ):
                fixture.author()
            self.assertEqual(orphan.read_bytes(), b"partial")
        with TemporaryDirectory() as directory:
            real = Path(directory) / "real"
            real.mkdir()
            link = Path(directory) / "project-link"
            link.symlink_to(real, target_is_directory=True)
            paths = failure.FailureEvidencePaths.fixed(link.absolute())
            with self.assertRaisesRegex(
                failure.ProbeTrainingFailureEvidenceError, "project root cannot"
            ):
                failure._author_failure_evidence(
                    paths,
                    policy=failure.PRODUCTION_POLICY,
                )


if __name__ == "__main__":
    unittest.main()
