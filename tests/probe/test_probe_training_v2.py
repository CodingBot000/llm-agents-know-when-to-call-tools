from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import numpy as np

from agent_tool_reliability.models import probe_training_v2 as core
from agent_tool_reliability.models import probe_training_artifacts_v2 as artifacts


def _sha(character: str) -> str:
    return character * 64


def _filesystem_snapshot(path: Path) -> tuple[object, ...]:
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return ("absent",)
    identity = (stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns)
    if path.is_symlink():
        return ("symlink", identity, os.readlink(path))
    if path.is_dir():
        return (
            "directory",
            identity,
            tuple(
                (child.name, _filesystem_snapshot(child))
                for child in sorted(path.iterdir(), key=lambda item: item.name)
            ),
        )
    return ("file", identity, path.read_bytes())


def _context() -> artifacts.ProbeV2ExecutionContext:
    files = {
        relative: _sha(str(index + 1))
        for index, relative in enumerate(artifacts.IMPLEMENTATION_RELATIVE_PATHS)
    }
    anchors = {
        "compact_feature_report_sha256": _sha("a"),
        "compact_feature_tensors_sha256": _sha("b"),
        "compact_labels_sha256": _sha("c"),
        "contract_sha256": artifacts.EXPECTED_PROBE_CONTRACT_SHA256,
        "files": dict(sorted(files.items())),
        "files_sha256": artifacts.sha256_bytes(
            artifacts.canonical_json_bytes(dict(sorted(files.items())))
        ),
        "probe_environment": {"synthetic": True},
        "probe_project_sha256": _sha("d"),
        "probe_python_version_sha256": _sha("e"),
        "probe_uv_lock_sha256": _sha("f"),
        "readiness_evidence_sha256": _sha("1"),
        "readiness_report_sha256": _sha("2"),
        "root_uv_lock_sha256": _sha("3"),
        "warning_diagnostic_evidence_sha256": _sha("4"),
        "warning_diagnostic_report_sha256": _sha("5"),
    }
    prereg = {relative: _sha("6") for relative in artifacts.PREREGISTRATION_RELATIVE_PATHS}
    git = {
        "contract_and_environment_bytes_match_preregistration_tree": True,
        "execution_commit": "7" * 40,
        "execution_tree": "8" * 40,
        "planned_runner_paths_absent_in_preregistration_tree": True,
        "preregistration_commit": artifacts.PREREGISTRATION_COMMIT,
        "preregistration_files": prereg,
        "preregistration_files_sha256": artifacts.sha256_bytes(
            artifacts.canonical_json_bytes(dict(sorted(prereg.items())))
        ),
        "preregistration_is_ancestor_of_execution": True,
        "preregistration_tree": artifacts.PREREGISTRATION_TREE,
        "tracked_worktree_clean": True,
    }
    return artifacts.ProbeV2ExecutionContext(
        contract={},
        runtime_identity={"synthetic": True},
        execution_anchors=anchors,
        git_provenance=git,
        input_anchors_sha256=_sha("9"),
    )


def _pass_checks() -> dict[str, bool]:
    return {
        "all_finite": True,
        "dtype_is_float64": True,
        "exact_identity": True,
        "shape_is_15_by_15": True,
    }


def _group_counts(row_count: int) -> tuple[core.AssignedGroupCount, ...]:
    return tuple(
        core.AssignedGroupCount(dimension=name, value=value, assigned_count=row_count)
        for name, value in (
            ("category", "synthetic"),
            ("environment", "SyntheticEnv"),
            ("difficulty", "easy"),
        )
    )


def _split(
    name: str, values: np.ndarray, labels: np.ndarray, offset: int
) -> core.ProbeSplitData:
    count = len(labels)
    return core.ProbeSplitData(
        name=name,
        hidden_states=np.ascontiguousarray(values, dtype=np.float32),
        labels=np.ascontiguousarray(labels, dtype=np.int64),
        task_ids=tuple(range(offset, offset + count)),
        categories=("synthetic",) * count,
        environments=("SyntheticEnv",) * count,
        difficulties=("easy",) * count,
        assigned_count=count,
        assigned_group_counts=_group_counts(count),
    )


def _dataset() -> core.ProbeDataset:
    train = np.asarray(
        [
            [[-3.0, -1.0, 0.0]],
            [[-2.0, -2.0, 1.0]],
            [[-1.5, -0.5, -1.0]],
            [[-0.5, -1.5, 0.5]],
            [[0.5, 1.5, -0.5]],
            [[1.5, 0.5, 1.0]],
            [[2.0, 2.0, -1.0]],
            [[3.0, 1.0, 0.0]],
        ],
        dtype=np.float32,
    )
    validation = np.asarray(
        [
            [[-2.5, -1.0, 0.25]],
            [[-0.75, -1.25, -0.25]],
            [[0.75, 1.25, 0.25]],
            [[2.5, 1.0, -0.25]],
        ],
        dtype=np.float32,
    )
    return core.ProbeDataset(
        train=_split(
            "train", train, np.asarray([0, 0, 0, 0, 1, 1, 1, 1]), 10_000
        ),
        validation=_split(
            "validation", validation, np.asarray([0, 0, 1, 1]), 20_000
        ),
        source_row_count=12,
        excluded_development_smoke_count=0,
        unresolved_null_count=0,
    )


def _preflight_reference() -> dict[str, object]:
    return {
        "evidence": {
            "file_sha256": _sha("a"),
            "relative_path": artifacts.PREFLIGHT_EVIDENCE_RELATIVE_PATH,
            "semantic_sha256": _sha("b"),
            "size_bytes": 10,
        },
        "outcome": "preflight-passed",
        "report": {
            "file_sha256": _sha("c"),
            "relative_path": (
                f"{artifacts.PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/"
                f"{artifacts.PREFLIGHT_REPORT_FILE_NAME}"
            ),
            "semantic_sha256": _sha("d"),
            "size_bytes": 11,
        },
    }


class ProbeV2PreflightOperationTests(unittest.TestCase):
    def test_fake_pass_and_result_failure_have_exact_outcomes(self) -> None:
        passed = artifacts.execute_synthetic_preflight_probe(_pass_checks)
        self.assertEqual(passed["kind"], "preflight-passed")
        self.assertEqual(passed["checks"]["warning_count"], 0)
        failed = artifacts.execute_synthetic_preflight_probe(
            lambda: {**_pass_checks(), "exact_identity": False}
        )
        self.assertEqual(failed["kind"], "preflight-failed-result")

    def test_first_warning_is_terminal_and_preserves_display_origin(self) -> None:
        reached: list[str] = []

        def emit() -> dict[str, bool]:
            reached.append("before")
            warnings.warn("first warning", RuntimeWarning, stacklevel=1)
            reached.append("after")
            warnings.warn("second warning", RuntimeWarning, stacklevel=1)
            return _pass_checks()

        outcome = artifacts.execute_synthetic_preflight_probe(emit)
        self.assertEqual(reached, ["before"])
        self.assertEqual(outcome["kind"], "preflight-failed-warning")
        warning = outcome["warning"]
        self.assertEqual(warning["message_exact"], "first warning")
        self.assertTrue(warning["source_path_normalized"].endswith(__file__.split("/")[-1]))
        self.assertGreater(warning["source_line"], 0)

    def test_real_identity_entry_requires_private_token(self) -> None:
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "authorization"
        ):
            artifacts._execute_production_identity_preflight(authorization=object())

    def test_synthetic_probe_rejects_array_like_or_extra_result(self) -> None:
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "four aggregate"
        ):
            artifacts.execute_synthetic_preflight_probe(
                lambda: {**_pass_checks(), "array": True}
            )

    def test_warning_category_requires_module_qualified_name(self) -> None:
        def emit() -> dict[str, bool]:
            warnings.warn("qualified category", RuntimeWarning)
            return _pass_checks()

        outcome = artifacts.execute_synthetic_preflight_probe(emit)
        outcome["warning"]["category"] = "RuntimeWarning"
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "warning metadata"
        ):
            artifacts._validate_preflight_outcome(outcome)

    def test_full_clean_gate_rejects_any_untracked_nonignored_file(self) -> None:
        def fake_git(_root, arguments, *, check=True):
            del check
            if arguments[:1] == ["rev-parse"]:
                value = {
                    f"{artifacts.PREREGISTRATION_COMMIT}^{{tree}}": (
                        artifacts.PREREGISTRATION_TREE
                    ),
                    "HEAD": "a" * 40,
                    "HEAD^{tree}": "b" * 40,
                }[arguments[1]]
                return SimpleNamespace(
                    returncode=0, stdout=f"{value}\n".encode(), stderr=b""
                )
            if arguments[:2] == ["merge-base", "--is-ancestor"]:
                return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
            if arguments[:2] == ["status", "--porcelain=v1"]:
                self.assertIn("--untracked-files=all", arguments)
                return SimpleNamespace(
                    returncode=0,
                    stdout=b"?? experiments/manifests/uncommitted.json\n",
                    stderr=b"",
                )
            raise AssertionError(arguments)

        with mock.patch.object(artifacts, "_run_git", side_effect=fake_git):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "including untracked"
            ):
                artifacts.capture_probe_v2_git_provenance()

    def test_uncommitted_preflight_evidence_cannot_open_training_gate(self) -> None:
        missing = SimpleNamespace(returncode=1, stdout=b"", stderr=b"")
        with mock.patch.object(artifacts, "_run_git", return_value=missing):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "not committed"
            ):
                artifacts.build_verified_probe_v2_preflight_gate_reference(
                    context=_context()
                )

    def test_postwrite_git_state_allows_only_exact_expected_evidence(self) -> None:
        for relative in (
            artifacts.PREFLIGHT_EVIDENCE_RELATIVE_PATH,
            artifacts.TRACKED_EVIDENCE_RELATIVE_PATH,
        ):
            evidence = artifacts.PROJECT_ROOT / relative
            allowed = SimpleNamespace(
                returncode=0,
                stdout=f"?? {relative}\0".encode(),
                stderr=b"",
            )
            with mock.patch.object(artifacts, "_run_git", return_value=allowed):
                artifacts._assert_only_expected_evidence_dirty(
                    project_root=artifacts.PROJECT_ROOT,
                    evidence_path=evidence,
                )
            unexpected = SimpleNamespace(
                returncode=0,
                stdout=f"?? {relative}\0?? unrelated.txt\0".encode(),
                stderr=b"",
            )
            with (
                mock.patch.object(artifacts, "_run_git", return_value=unexpected),
                self.assertRaisesRegex(
                    artifacts.ProbeTrainingArtifactError, "unexpected dirty"
                ),
            ):
                artifacts._assert_only_expected_evidence_dirty(
                    project_root=artifacts.PROJECT_ROOT,
                    evidence_path=evidence,
                )


class ProbeV2PreflightTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = artifacts.ProbeV2PreflightPaths.synthetic(self.root)
        self.context = _context()
        def rename_no_replace(source: Path, destination: Path) -> None:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            os.rename(source, destination)

        self.validation_patches = (
            mock.patch.object(
                artifacts, "validate_probe_v2_git_provenance", lambda *a, **k: None
            ),
            mock.patch.object(
                artifacts, "_validate_runtime_identity", lambda *a, **k: None
            ),
            mock.patch.object(
                artifacts,
                "_rename_directory_no_replace",
                rename_no_replace,
            ),
        )
        for patcher in self.validation_patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in reversed(self.validation_patches):
            patcher.stop()
        self.temporary.cleanup()

    def _run(self, outcome_factory=None):
        return artifacts.run_synthetic_probe_v2_preflight_transaction(
            paths=self.paths,
            context=self.context,
            outcome_factory=(
                outcome_factory
                if outcome_factory is not None
                else lambda: artifacts.execute_synthetic_preflight_probe(_pass_checks)
            ),
        )

    def test_marker_exists_before_fake_operation_and_final_is_raw_free(self) -> None:
        observed: list[set[str]] = []

        def outcome():
            observed.append({entry.name for entry in self.paths.candidate_directory.iterdir()})
            self.assertTrue(self.paths.attempt_marker.is_file())
            return artifacts.execute_synthetic_preflight_probe(_pass_checks)

        summary = self._run(outcome)
        self.assertEqual(observed, [{artifacts.PREFLIGHT_ATTEMPT_FILE_NAME}])
        self.assertEqual(summary.action, "run")
        self.assertTrue(summary.identity_operation_performed)
        self.assertFalse(self.paths.candidate_directory.exists())
        self.assertEqual(
            {entry.name for entry in self.paths.final_directory.iterdir()},
            {artifacts.PREFLIGHT_REPORT_FILE_NAME},
        )
        report = json.loads(self.paths.final_report.read_text())
        self.assertEqual(report["outcome"]["kind"], "preflight-passed")
        serialized = self.paths.final_report.read_text() + self.paths.tracked_evidence.read_text()
        self.assertNotIn("feature_values", serialized)
        self.assertNotIn("[", serialized)
        self.assertNotIn("elapsed_ms", serialized)
        self.assertNotIn('"rss"', serialized)

    def test_crash_after_marker_is_terminal_and_not_retried(self) -> None:
        calls = 0

        def crash():
            nonlocal calls
            calls += 1
            raise RuntimeError("synthetic crash")

        with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
            self._run(crash)
        self.assertEqual(calls, 1)
        self.assertTrue(self.paths.attempt_marker.is_file())
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "blocks every retry"
        ):
            self._run(crash)
        self.assertEqual(calls, 1)

    def test_final_without_evidence_recovers_without_operation(self) -> None:
        original = artifacts._write_preflight_evidence
        with mock.patch.object(
            artifacts,
            "_write_preflight_evidence",
            side_effect=RuntimeError("after final"),
        ):
            with self.assertRaisesRegex(RuntimeError, "after final"):
                self._run()
        self.assertTrue(self.paths.final_report.is_file())
        self.assertFalse(self.paths.tracked_evidence.exists())
        with mock.patch.object(
            artifacts,
            "_write_preflight_evidence",
            side_effect=lambda **kwargs: original(**kwargs),
        ):
            summary = self._run(
                lambda: self.fail("numeric/fake operation must not be repeated")
            )
        self.assertEqual(summary.action, "finalize_evidence")
        self.assertFalse(summary.identity_operation_performed)

    def test_competing_final_directory_preserved_and_candidate_blocks(self) -> None:
        def outcome():
            self.paths.final_directory.mkdir(parents=True)
            return artifacts.execute_synthetic_preflight_probe(_pass_checks)

        with self.assertRaises(FileExistsError):
            self._run(outcome)
        self.assertTrue(self.paths.final_directory.is_dir())
        self.assertTrue(self.paths.candidate_directory.is_dir())

    def test_symlink_component_and_schema_extra_are_rejected(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        linked = self.root / "linked"
        linked.symlink_to(outside, target_is_directory=True)
        bad = artifacts.ProbeV2PreflightPaths.synthetic(linked)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "symlink"
        ):
            artifacts.validate_probe_v2_preflight_paths(
                bad, require_production=False
            )
        outcome = artifacts.execute_synthetic_preflight_probe(_pass_checks)
        outcome["extra"] = False
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "schema"
        ):
            artifacts._validate_preflight_outcome(outcome)

    def test_synthetic_namespace_cannot_contain_or_be_contained_by_repo(self) -> None:
        for root in (
            artifacts.PROJECT_ROOT.parent,
            artifacts.PROJECT_ROOT / ".synthetic-preflight-boundary-test",
        ):
            with self.subTest(root=root), self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "overlaps"
            ):
                artifacts.validate_probe_v2_preflight_paths(
                    artifacts.ProbeV2PreflightPaths.synthetic(root),
                    require_production=False,
                )

    def test_final_inventory_and_candidate_are_checked_by_evidence_verifier(self) -> None:
        self._run()
        extra = self.paths.final_directory / "unexpected"
        extra.write_bytes(b"do-not-ignore")
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "inventory"
        ):
            artifacts.verify_probe_v2_preflight_evidence(
                paths=self.paths, context=self.context
            )
        extra.unlink()
        self.paths.candidate_directory.mkdir()
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "candidate"
        ):
            artifacts.verify_probe_v2_preflight_evidence(
                paths=self.paths, context=self.context
            )

    def test_final_without_evidence_rejects_different_active_git(self) -> None:
        with mock.patch.object(
            artifacts,
            "_write_preflight_evidence",
            side_effect=RuntimeError("after final"),
        ):
            with self.assertRaisesRegex(RuntimeError, "after final"):
                self._run()
        altered_git = dict(self.context.git_provenance)
        altered_git["execution_commit"] = "a" * 40
        altered = artifacts.ProbeV2ExecutionContext(
            contract=self.context.contract,
            runtime_identity=self.context.runtime_identity,
            execution_anchors=self.context.execution_anchors,
            git_provenance=altered_git,
            input_anchors_sha256=self.context.input_anchors_sha256,
        )
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "active context"
        ):
            artifacts.run_synthetic_probe_v2_preflight_transaction(
                paths=self.paths,
                context=altered,
                outcome_factory=lambda: self.fail("operation must not repeat"),
            )

    def test_failed_preflight_rejects_impossible_production_training_state(self) -> None:
        self._run(
            lambda: artifacts.execute_synthetic_preflight_probe(
                lambda: {**_pass_checks(), "exact_identity": False}
            )
        )
        with (
            mock.patch.object(
                artifacts, "validate_probe_v2_preflight_paths", lambda *a, **k: None
            ),
            mock.patch.object(
                artifacts, "_production_training_state_present", return_value=True
            ),
            mock.patch.object(
                artifacts,
                "_validate_production_envelope_anchors",
                lambda **kwargs: None,
            ),
            self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "failed preflight"
            ),
        ):
            artifacts.inspect_probe_v2_preflight_state(
                paths=self.paths,
                context=self.context,
                require_production=True,
            )

    def test_swapped_preflight_marker_status_is_rejected_in_report_and_evidence(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        report["attempt_marker"]["status"] = "fit_boundary_armed"
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "marker reference"
        ):
            artifacts.validate_probe_v2_preflight_report(
                report, require_production=False
            )
        evidence = json.loads(self.paths.tracked_evidence.read_text())
        evidence["attempt_marker"]["status"] = "fit_boundary_armed"
        evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "marker reference"
        ):
            artifacts.validate_probe_v2_preflight_evidence(
                evidence, require_production=False
            )

    def test_preflight_envelopes_reject_bool_integer_aliases_recursively(self) -> None:
        marker = artifacts._preflight_attempt_marker_value(
            context=self.context, require_production=False
        )
        mutations = (
            ("attempt number", lambda value: value.__setitem__("attempt_number", True)),
            (
                "boundary booleans",
                lambda value: value.__setitem__(
                    "boundary",
                    {
                        "automatic_retry_after_marker": 0,
                        "identity_operation_may_start_after_marker_fsync": 1,
                        "production_marker_armed": 0,
                    },
                ),
            ),
        )
        for name, mutate in mutations:
            with self.subTest(envelope="marker", mutation=name):
                forged = json.loads(json.dumps(marker))
                mutate(forged)
                forged["semantic_sha256"] = artifacts._semantic_sha256(forged)
                with self.assertRaisesRegex(
                    artifacts.ProbeTrainingArtifactError, "marker identity"
                ):
                    artifacts.validate_probe_v2_preflight_marker(
                        forged, require_production=False
                    )

        self._run()
        report = json.loads(self.paths.final_report.read_text())
        evidence = json.loads(self.paths.tracked_evidence.read_text())
        for label, baseline, validator in (
            (
                "report",
                report,
                lambda value: artifacts.validate_probe_v2_preflight_report(
                    value, require_production=False
                ),
            ),
            (
                "evidence",
                evidence,
                lambda value: artifacts.validate_probe_v2_preflight_evidence(
                    value, require_production=False
                ),
            ),
        ):
            for name, mutate in (
                (
                    "attempt number",
                    lambda value: value.__setitem__("attempt_number", True),
                ),
                (
                    "boundary booleans",
                    lambda value: value.__setitem__(
                        "boundaries",
                        {
                            key: int(item)
                            for key, item in artifacts._PREFLIGHT_BOUNDARIES.items()
                        },
                    ),
                ),
            ):
                with self.subTest(envelope=label, mutation=name):
                    forged = json.loads(json.dumps(baseline))
                    mutate(forged)
                    forged["semantic_sha256"] = artifacts._semantic_sha256(forged)
                    with self.assertRaisesRegex(
                        artifacts.ProbeTrainingArtifactError, "identity"
                    ):
                        validator(forged)

    def test_preflight_runtime_anchor_cannot_diverge_from_envelope(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        report["execution_anchors"]["probe_environment"] = {"forged": True}
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "runtime anchor"
        ):
            artifacts.validate_probe_v2_preflight_report(
                report, require_production=False
            )

    def test_public_preflight_envelopes_bind_exact_frozen_input_digest(self) -> None:
        marker = artifacts._preflight_attempt_marker_value(
            context=self.context,
            require_production=False,
        )
        outcome = artifacts.execute_synthetic_preflight_probe(_pass_checks)
        report = artifacts.build_probe_v2_preflight_report(
            marker_reference={
                "file_sha256": _sha("1"),
                "relative_path": (
                    f"{artifacts.PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/"
                    f"{artifacts.PREFLIGHT_ATTEMPT_FILE_NAME}"
                ),
                "semantic_sha256": marker["semantic_sha256"],
                "status": "preflight_boundary_armed",
            },
            outcome=outcome,
            context=self.context,
            require_production=False,
        )
        evidence = {
            **report,
            "evidence_version": 2,
            "scope": artifacts.PREFLIGHT_EVIDENCE_SCOPE,
            "status": "recorded",
            "terminal_report": {
                "file_sha256": _sha("2"),
                "relative_path": (
                    f"{artifacts.PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH}/"
                    f"{artifacts.PREFLIGHT_REPORT_FILE_NAME}"
                ),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": 1,
            },
        }
        evidence.pop("preflight_version")
        evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
        for value, validator in (
            (marker, artifacts.validate_probe_v2_preflight_marker),
            (report, artifacts.validate_probe_v2_preflight_report),
            (evidence, artifacts.validate_probe_v2_preflight_evidence),
        ):
            with self.subTest(validator=validator.__name__), self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "input anchors differ"
            ):
                validator(value)

    def test_public_preflight_report_rejects_forged_fixed_execution_anchor(self) -> None:
        anchors = json.loads(json.dumps(self.context.execution_anchors))
        anchors.update(artifacts._expected_fixed_execution_anchor_hashes())
        exact_context = artifacts.ProbeV2ExecutionContext(
            contract=self.context.contract,
            runtime_identity=self.context.runtime_identity,
            execution_anchors=anchors,
            git_provenance=self.context.git_provenance,
            input_anchors_sha256=artifacts._frozen_input_anchors_sha256(),
        )
        report = artifacts.build_probe_v2_preflight_report(
            marker_reference={
                "file_sha256": _sha("1"),
                "relative_path": (
                    f"{artifacts.PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH}/"
                    f"{artifacts.PREFLIGHT_ATTEMPT_FILE_NAME}"
                ),
                "semantic_sha256": _sha("2"),
                "status": "preflight_boundary_armed",
            },
            outcome=artifacts.execute_synthetic_preflight_probe(_pass_checks),
            context=exact_context,
            require_production=False,
        )
        report["execution_anchors"]["compact_feature_report_sha256"] = _sha("0")
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "fixed execution anchor"
        ):
            artifacts.validate_probe_v2_preflight_report(report)


class ProbeV2TrainingTransactionTests(unittest.TestCase):
    policy = artifacts.ProbeTrainingArtifactPolicy(
        feature_count=3,
        train_count=8,
        validation_count=4,
        candidate_count=6,
    )

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.paths = artifacts.ProbeTrainingArtifactPaths.production(self.root)
        self.dataset = _dataset()
        self.context = _context()
        self.preflight = _preflight_reference()

        def rename_no_replace(source: Path, destination: Path) -> None:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            os.rename(source, destination)

        self.patches = (
            mock.patch.object(
                artifacts, "validate_probe_v2_git_provenance", lambda *a, **k: None
            ),
            mock.patch.object(
                artifacts, "_validate_runtime_identity", lambda *a, **k: None
            ),
            mock.patch.object(
                artifacts,
                "_rename_directory_no_replace",
                rename_no_replace,
            ),
        )
        for patcher in self.patches:
            patcher.start()

    def tearDown(self) -> None:
        for patcher in reversed(self.patches):
            patcher.stop()
        self.temporary.cleanup()

    def _run(self, **overrides):
        arguments = {
            "paths": self.paths,
            "dataset": self.dataset,
            "anchors": self.context.execution_anchors,
            "git_provenance": self.context.git_provenance,
            "preflight": self.preflight,
            "policy": self.policy,
        }
        arguments.update(overrides)
        return artifacts.run_probe_training_transaction(**arguments)

    def _rewrite_report_and_evidence(
        self, report: dict[str, object], evidence: dict[str, object]
    ) -> None:
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        self.paths.final_report.write_bytes(artifacts._json_bytes(report))
        evidence["local_bundle"]["report"].update(
            {
                "file_sha256": artifacts.sha256_file(self.paths.final_report),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": self.paths.final_report.stat().st_size,
            }
        )
        evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
        self.paths.tracked_evidence.write_bytes(artifacts._json_bytes(evidence))

    def test_tiny_training_marker_before_fit_and_strict_replay(self) -> None:
        marker_seen = False

        def guarded_fit(dataset, *, before_first_fit):
            def arm() -> None:
                nonlocal marker_seen
                before_first_fit()
                marker_seen = self.paths.attempt_marker.is_file()

            return core.fit_probe_candidates(dataset, before_first_fit=arm)

        result = self._run(fit=guarded_fit)
        self.assertTrue(marker_seen)
        self.assertTrue(result.fit_performed)
        self.assertEqual(result.action, "run")
        report = json.loads(self.paths.final_report.read_text())
        self.assertEqual(report["report_version"], 2)
        self.assertEqual(report["preflight"], self.preflight)
        self.assertEqual(report["git_provenance"], self.context.git_provenance)
        self.assertEqual(len(report["candidates"]), 6)
        self.assertFalse(self.paths.candidate_bundle.exists())
        strict = artifacts.verify_probe_training_evidence(
            paths=self.paths,
            dataset=self.dataset,
            anchors=self.context.execution_anchors,
            policy=self.policy,
        )
        self.assertEqual(strict.bundle, result.bundle)

    def test_fit_failure_preserves_marker_and_blocks_retry(self) -> None:
        calls = 0

        def fail(dataset, *, before_first_fit):
            nonlocal calls
            calls += 1
            before_first_fit()
            raise RuntimeError("tiny fit crash")

        with self.assertRaisesRegex(RuntimeError, "tiny fit crash"):
            self._run(fit=fail)
        self.assertTrue(self.paths.attempt_marker.is_file())
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "candidate requires"
        ):
            self._run(fit=fail)
        self.assertEqual(calls, 1)

    def test_final_without_evidence_finalizes_without_refit(self) -> None:
        def crash_after_bundle() -> None:
            raise RuntimeError("after bundle")

        with self.assertRaisesRegex(RuntimeError, "after bundle"):
            self._run(after_bundle_published=crash_after_bundle)
        self.assertTrue(self.paths.final_bundle.is_dir())
        self.assertFalse(self.paths.tracked_evidence.exists())
        fit_calls = 0

        def forbidden_fit(*args, **kwargs):
            nonlocal fit_calls
            fit_calls += 1
            raise AssertionError("must not refit")

        resumed = self._run(fit=forbidden_fit)
        self.assertEqual(resumed.action, "finalize_evidence")
        self.assertFalse(resumed.fit_performed)
        self.assertEqual(fit_calls, 0)

    def test_recovery_warning_leaves_durable_orphan_and_blocks_retry(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "after bundle"):
            self._run(
                after_bundle_published=lambda: (_ for _ in ()).throw(
                    RuntimeError("after bundle")
                )
            )

        def warn_during_replay(**kwargs):
            del kwargs
            warnings.warn("recovery replay warning", RuntimeWarning)
            self.fail("warning must terminate recovery replay")

        with mock.patch.object(
            artifacts,
            "_strict_replay_probe_training_unchecked",
            side_effect=warn_during_replay,
        ):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError,
                "strict replay emitted fatal RuntimeWarning",
            ):
                self._run(fit=lambda *a, **k: self.fail("must not refit"))
        recovery = artifacts._training_recovery_candidate_path(self.paths)
        self.assertTrue(recovery.is_file())
        self.assertFalse(self.paths.tracked_evidence.exists())
        with (
            mock.patch.object(
                artifacts,
                "strict_replay_probe_training",
                side_effect=AssertionError("replay must not retry"),
            ),
            self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError,
                "evidence.*candidate",
            ),
        ):
            self._run(fit=lambda *a, **k: self.fail("must not refit"))

    def test_fresh_post_unlink_path_never_reopens_numeric_state(self) -> None:
        original_strict = artifacts.strict_replay_probe_training
        original_evidence_validator = artifacts._validate_evidence_value

        def guarded_strict(**kwargs):
            self.assertTrue(self.paths.attempt_marker.is_file())
            return original_strict(**kwargs)

        def guarded_evidence_validator(*args, **kwargs):
            self.assertTrue(self.paths.attempt_marker.is_file())
            return original_evidence_validator(*args, **kwargs)

        with (
            mock.patch.object(
                artifacts,
                "strict_replay_probe_training",
                side_effect=guarded_strict,
            ),
            mock.patch.object(
                artifacts,
                "_validate_evidence_value",
                side_effect=guarded_evidence_validator,
            ),
        ):
            self._run()

    def test_completed_transaction_noop_does_not_repeat_strict_replay(self) -> None:
        self._run()
        with mock.patch.object(
            artifacts,
            "strict_replay_probe_training",
            side_effect=AssertionError("completed transaction must remain nonnumeric"),
        ):
            repeated = self._run(fit=lambda *a, **k: self.fail("must not refit"))
        self.assertEqual(repeated.action, "skip")

    def test_completed_transaction_noop_rejects_rehashed_safe_extra_field(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        report["apparently_safe_extra"] = True
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        self.paths.final_report.write_bytes(artifacts._json_bytes(report))
        evidence = json.loads(self.paths.tracked_evidence.read_text())
        evidence["local_bundle"]["report"].update(
            {
                "file_sha256": artifacts.sha256_file(self.paths.final_report),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": self.paths.final_report.stat().st_size,
            }
        )
        evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
        self.paths.tracked_evidence.write_bytes(artifacts._json_bytes(evidence))
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "report schema"
        ):
            self._run(fit=lambda *a, **k: self.fail("must not refit"))

    def test_completed_noop_rejects_bool_as_candidate_index(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        evidence = json.loads(self.paths.tracked_evidence.read_text())
        report["candidates"][0]["candidate_index"] = False
        evidence["candidate_metrics_q12"][0]["candidate_index"] = False
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        self.paths.final_report.write_bytes(artifacts._json_bytes(report))
        evidence["local_bundle"]["report"].update(
            {
                "file_sha256": artifacts.sha256_file(self.paths.final_report),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": self.paths.final_report.stat().st_size,
            }
        )
        evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
        self.paths.tracked_evidence.write_bytes(artifacts._json_bytes(evidence))
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "candidate identity"
        ):
            self._run(fit=lambda *a, **k: self.fail("must not refit"))

    def test_completed_noop_binds_report_to_current_dataset(self) -> None:
        self._run()
        alternate = _dataset()
        alternate.train.hidden_states[0, 0, 0] += np.float32(0.25)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "current verified dataset"
        ):
            self._run(
                dataset=alternate,
                fit=lambda *a, **k: self.fail("must not refit"),
            )

    def test_completed_noop_rejects_rehashed_alternate_valid_dataset_anchor(self) -> None:
        self._run()
        alternate = _dataset()
        alternate.train.hidden_states[0, 0, 0] += np.float32(0.25)
        alternate_anchor = artifacts.build_probe_dataset_anchor(alternate)
        artifacts.validate_probe_dataset_anchor(
            alternate_anchor, policy=self.policy
        )
        report = json.loads(self.paths.final_report.read_text())
        evidence = json.loads(self.paths.tracked_evidence.read_text())
        report["dataset"] = alternate_anchor
        evidence["dataset"] = alternate_anchor
        self._rewrite_report_and_evidence(report, evidence)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "current verified dataset"
        ):
            self._run(fit=lambda *a, **k: self.fail("must not refit"))

    def test_completed_noop_recomputes_q12_and_winner_from_raw_metrics(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        evidence = json.loads(self.paths.tracked_evidence.read_text())
        forged_auroc = "0.500000000000"
        forged_loss = "1.000000000000"
        for candidate, metric in zip(
            report["candidates"], evidence["candidate_metrics_q12"], strict=True
        ):
            candidate["validation_auroc_q12"] = forged_auroc
            candidate["validation_log_loss_q12"] = forged_loss
            metric["validation_auroc_q12"] = forged_auroc
            metric["validation_log_loss_q12"] = forged_loss
        report["selection"] = {
            "selected_c": self.policy.c_candidates[-1],
            "selected_candidate_index": self.policy.candidate_count - 1,
            "validation_auroc_q12": forged_auroc,
            "validation_log_loss_q12": forged_loss,
        }
        evidence["selection"] = {
            "selected_c": self.policy.c_candidates[-1],
            "selected_candidate_index": self.policy.candidate_count - 1,
        }
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        self.paths.final_report.write_bytes(artifacts._json_bytes(report))
        evidence["local_bundle"]["report"].update(
            {
                "file_sha256": artifacts.sha256_file(self.paths.final_report),
                "semantic_sha256": report["semantic_sha256"],
                "size_bytes": self.paths.final_report.stat().st_size,
            }
        )
        evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
        self.paths.tracked_evidence.write_bytes(artifacts._json_bytes(evidence))
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "candidate identity"
        ):
            self._run(fit=lambda *a, **k: self.fail("must not refit"))

    def test_production_completed_state_uses_stored_git_verification_context(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            final_report = Path(temporary) / "report.v2.json"
            final_report.write_text("{}")
            paths = SimpleNamespace(
                final_report=final_report,
                tracked_evidence=Path(temporary) / "evidence.v2.json",
            )
            execution = SimpleNamespace(
                runtime_identity={},
                execution_anchors={},
                git_provenance={"stored": "ancestor"},
                input_anchors_sha256=_sha("1"),
            )
            production_context = SimpleNamespace(runtime={}, dataset=mock.sentinel.dataset)
            expected = mock.sentinel.transaction
            with (
                mock.patch.object(
                    artifacts.ProbeTrainingArtifactPaths,
                    "production",
                    return_value=paths,
                ),
                mock.patch.object(
                    artifacts,
                    "build_probe_v2_training_verification_context",
                    return_value=execution,
                ) as stored_builder,
                mock.patch.object(
                    artifacts,
                    "build_probe_v2_execution_context",
                    side_effect=AssertionError("fresh HEAD context must not replace stored Git"),
                ),
                mock.patch.object(
                    artifacts,
                    "build_verified_probe_v2_preflight_gate_reference",
                    return_value={},
                ),
                mock.patch.object(
                    artifacts,
                    "assert_probe_training_execution_anchors_unchanged",
                ) as numeric_recapture,
                mock.patch.object(
                    artifacts,
                    "_validate_production_envelope_anchors",
                    lambda **kwargs: None,
                ),
                mock.patch.object(
                    artifacts,
                    "capture_probe_v2_git_provenance",
                    return_value=execution.git_provenance,
                ),
                mock.patch.object(
                    artifacts,
                    "verify_production_probe_context",
                    return_value=production_context,
                ),
                mock.patch.object(
                    artifacts,
                    "_run_probe_training_transaction_impl",
                    return_value=expected,
                ),
            ):
                actual = artifacts.run_production_probe_training_transaction()
            self.assertIs(actual, expected)
            stored_builder.assert_called_once_with(artifacts.PROJECT_ROOT)
            numeric_recapture.assert_not_called()

    def test_failed_preflight_reference_rejected_before_marker(self) -> None:
        failed = dict(self.preflight)
        failed["outcome"] = "preflight-failed-result"
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "did not pass"
        ):
            self._run(preflight=failed)
        self.assertFalse(self.paths.candidate_bundle.exists())

    def test_strict_replay_warning_is_fatal(self) -> None:
        def warning_replay(**kwargs):
            warnings.warn("tiny replay warning", RuntimeWarning)
            raise AssertionError("warning must stop replay")

        with mock.patch.object(
            artifacts,
            "_rebuild_probe_training_run_without_fit_unchecked",
            side_effect=warning_replay,
        ):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "strict replay emitted fatal"
            ):
                artifacts.rebuild_probe_training_run_without_fit(
                    arrays={}, dataset=self.dataset, policy=self.policy
                )

    def test_synthetic_training_namespace_cannot_be_inside_repo(self) -> None:
        root = artifacts.PROJECT_ROOT / ".synthetic-training-boundary-test"
        paths = artifacts.ProbeTrainingArtifactPaths.production(root)
        self.assertFalse(root.exists())
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "overlaps"
        ):
            artifacts.run_probe_training_transaction(
                paths=paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                git_provenance=self.context.git_provenance,
                preflight=self.preflight,
                policy=self.policy,
            )
        self.assertFalse(root.exists())

    def test_forged_policy_cannot_admit_production_shaped_dataset(self) -> None:
        production_shaped = SimpleNamespace(
            train=SimpleNamespace(
                labels=range(602),
                hidden_states=SimpleNamespace(shape=(602, 29, 2_048)),
            ),
            validation=SimpleNamespace(
                labels=range(167),
                hidden_states=SimpleNamespace(shape=(167, 29, 2_048)),
            ),
        )
        forged = artifacts.ProbeTrainingArtifactPolicy(
            max_iter=artifacts.PRODUCTION_ARTIFACT_POLICY.max_iter + 1
        )
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "production-shaped"
        ):
            artifacts.run_probe_training_transaction(
                paths=self.paths,
                dataset=production_shaped,
                anchors=self.context.execution_anchors,
                git_provenance=self.context.git_provenance,
                preflight=self.preflight,
                policy=forged,
                fit=lambda *a, **k: self.fail("production-shaped fit must not start"),
            )
        self.assertFalse(self.paths.candidate_bundle.exists())

    def test_scaler_state_warning_stops_before_classifier(self) -> None:
        reached: list[str] = []

        class WarningArray:
            def __array__(self, dtype=None, copy=None):
                reached.append("state-before-warning")
                warnings.warn("scaler state warning", RuntimeWarning)
                reached.append("state-after-warning")
                return np.zeros(3, dtype=np.float64 if dtype is None else dtype)

        class WarningStateScaler:
            def __init__(self, **kwargs):
                self.mean_ = WarningArray()
                self.var_ = np.ones(3, dtype=np.float64)
                self.scale_ = np.ones(3, dtype=np.float64)
                self.n_samples_seen_ = 8
                self.n_features_in_ = 3

            def fit_transform(self, values):
                return np.asarray(values, dtype=np.float64)

            def transform(self, values):
                return np.asarray(values, dtype=np.float64)

        classifier_calls = 0

        def classifier_factory(**kwargs):
            nonlocal classifier_calls
            classifier_calls += 1
            raise AssertionError("classifier must not be constructed")

        marker_calls = 0

        def marker() -> None:
            nonlocal marker_calls
            marker_calls += 1

        with self.assertRaisesRegex(
            core.ProbeCandidateFailureError, "StandardScaler emitted fatal"
        ):
            core.fit_probe_candidates(
                self.dataset,
                scaler_factory=WarningStateScaler,
                classifier_factory=classifier_factory,
                before_first_fit=marker,
            )
        self.assertEqual(marker_calls, 1)
        self.assertEqual(classifier_calls, 0)
        self.assertEqual(reached, ["state-before-warning"])

    def test_checkpoint_state_warning_is_terminal_and_preserves_candidate(self) -> None:
        reached: list[str] = []

        def warning_checkpoint(run):
            reached.append("before")
            warnings.warn("checkpoint state warning", RuntimeWarning)
            reached.append("after")
            return {}

        with mock.patch.object(
            artifacts, "_checkpoint_arrays", side_effect=warning_checkpoint
        ):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError,
                "checkpoint state serialization emitted fatal",
            ):
                self._run()
        self.assertEqual(reached, ["before"])
        self.assertTrue(self.paths.attempt_marker.is_file())
        self.assertFalse(self.paths.candidate_checkpoint.exists())

    def test_checkpoint_competing_leaf_is_never_overwritten(self) -> None:
        real_open = artifacts.os.open
        competitor = b"competing-checkpoint-bytes"
        injected = False

        def racing_open(path, flags, mode=0o777):
            nonlocal injected
            if (
                Path(path) == self.paths.candidate_checkpoint
                and flags & os.O_EXCL
                and not injected
            ):
                injected = True
                self.paths.candidate_checkpoint.write_bytes(competitor)
            return real_open(path, flags, mode)

        with mock.patch.object(artifacts.os, "open", side_effect=racing_open):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "appeared concurrently"
            ):
                self._run()
        self.assertTrue(injected)
        self.assertEqual(self.paths.candidate_checkpoint.read_bytes(), competitor)

    def test_final_verifiers_reject_candidate_and_evidence_orphans(self) -> None:
        self._run()
        self.paths.candidate_bundle.mkdir()
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "orphan"
        ):
            artifacts.verify_probe_training_evidence_structural(
                paths=self.paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                policy=self.policy,
            )
        self.paths.candidate_bundle.rmdir()
        orphan = (
            self.paths.tracked_evidence.parent
            / f".{self.paths.tracked_evidence.name}.race.candidate"
        )
        orphan.write_bytes(b"preserve")
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "orphan"
        ):
            artifacts.verify_probe_training_evidence(
                paths=self.paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                policy=self.policy,
            )

    def test_structural_verifier_binds_every_metric_inventory_and_count(self) -> None:
        self._run()
        baseline_report = json.loads(self.paths.final_report.read_text())
        baseline_evidence = json.loads(self.paths.tracked_evidence.read_text())

        def overall(report):
            return report["candidates"][0]["train_metrics"]["overall"]

        def subgroup(report):
            return report["candidates"][0]["train_metrics"]["subgroups"][0]

        def coherent_assigned_count(report):
            metrics = overall(report)
            metrics["assigned_count"] += 1
            metrics["binary_coverage"] = (
                metrics["binary_valid_count"] / metrics["assigned_count"]
            )

        def class_total_preserving_confusion(report):
            confusion = overall(report)["confusion_tn_fp_fn_tp"]
            if confusion[0] > 0:
                confusion[0] -= 1
                confusion[1] += 1
            else:
                confusion[0] += 1
                confusion[1] -= 1

        mutations = (
            (
                "overall assigned count",
                lambda report: overall(report).__setitem__(
                    "assigned_count", overall(report)["assigned_count"] + 1
                ),
            ),
            ("internally coherent assigned count", coherent_assigned_count),
            (
                "overall binary count",
                lambda report: overall(report).__setitem__(
                    "binary_valid_count", overall(report)["binary_valid_count"] + 1
                ),
            ),
            (
                "confusion sum",
                lambda report: overall(report)["confusion_tn_fp_fn_tp"].__setitem__(
                    0, overall(report)["confusion_tn_fp_fn_tp"][0] + 1
                ),
            ),
            (
                "class-total-preserving confusion",
                class_total_preserving_confusion,
            ),
            (
                "subgroup assigned count",
                lambda report: subgroup(report)["metrics"].__setitem__(
                    "assigned_count",
                    subgroup(report)["metrics"]["assigned_count"] + 1,
                ),
            ),
            (
                "subgroup binary count",
                lambda report: subgroup(report)["metrics"].__setitem__(
                    "binary_valid_count",
                    subgroup(report)["metrics"]["binary_valid_count"] + 1,
                ),
            ),
            (
                "subgroup raw identity",
                lambda report: subgroup(report).__setitem__(
                    "dimension", "RAW PROMPT SECRET"
                ),
            ),
            (
                "subgroup order",
                lambda report: report["candidates"][0]["train_metrics"].__setitem__(
                    "subgroups",
                    list(
                        reversed(
                            report["candidates"][0]["train_metrics"]["subgroups"]
                        )
                    ),
                ),
            ),
            (
                "derived accuracy",
                lambda report: overall(report).__setitem__(
                    "accuracy", max(0.0, overall(report)["accuracy"] - 0.125)
                ),
            ),
        )
        for name, mutate in mutations:
            with self.subTest(name=name):
                report = json.loads(json.dumps(baseline_report))
                evidence = json.loads(json.dumps(baseline_evidence))
                mutate(report)
                self._rewrite_report_and_evidence(report, evidence)
                with self.assertRaises(artifacts.ProbeTrainingArtifactError):
                    artifacts.verify_probe_training_evidence_structural(
                        paths=self.paths,
                        dataset=self.dataset,
                        anchors=self.context.execution_anchors,
                        policy=self.policy,
                    )

    def test_structural_verifier_rejects_bool_aliases_in_dynamic_fields(self) -> None:
        self._run()
        baseline_report = json.loads(self.paths.final_report.read_text())
        baseline_evidence = json.loads(self.paths.tracked_evidence.read_text())
        report_mutations = (
            lambda report: report.__setitem__("report_version", True),
            lambda report: report["candidates"][0].__setitem__(
                "candidate_index", False
            ),
            lambda report: report["candidates"][0].__setitem__("c", True),
            lambda report: report["candidates"][0].__setitem__("n_iter", True),
            lambda report: report["candidates"][0]["train_metrics"][
                "overall"
            ].__setitem__("assigned_count", True),
            lambda report: report["candidates"][0]["train_metrics"][
                "overall"
            ]["confusion_tn_fp_fn_tp"].__setitem__(0, True),
            lambda report: report["selection"].__setitem__(
                "selected_candidate_index", False
            ),
            lambda report: report["boundaries"].__setitem__(
                "final_refit_performed", 0
            ),
            lambda report: report["persistence"].__setitem__(
                "metadata_empty", 1
            ),
            lambda report: report["checkpoint"].__setitem__("size_bytes", True),
        )
        for index, mutate in enumerate(report_mutations):
            with self.subTest(envelope="report", index=index):
                report = json.loads(json.dumps(baseline_report))
                evidence = json.loads(json.dumps(baseline_evidence))
                mutate(report)
                self._rewrite_report_and_evidence(report, evidence)
                with self.assertRaises(artifacts.ProbeTrainingArtifactError):
                    artifacts.verify_probe_training_evidence_structural(
                        paths=self.paths,
                        dataset=self.dataset,
                        anchors=self.context.execution_anchors,
                        policy=self.policy,
                    )
        evidence_mutations = (
            lambda evidence: evidence.__setitem__("evidence_version", True),
            lambda evidence: evidence["candidate_metrics_q12"][0].__setitem__(
                "candidate_index", False
            ),
            lambda evidence: evidence["selection"].__setitem__(
                "selected_c", True
            ),
            lambda evidence: evidence["boundaries"].__setitem__(
                "strict_replay_verified", 1
            ),
            lambda evidence: evidence["local_bundle"]["checkpoint"].__setitem__(
                "size_bytes", True
            ),
        )
        for index, mutate in enumerate(evidence_mutations):
            with self.subTest(envelope="evidence", index=index):
                report = json.loads(json.dumps(baseline_report))
                evidence = json.loads(json.dumps(baseline_evidence))
                mutate(evidence)
                self._rewrite_report_and_evidence(report, evidence)
                with self.assertRaises(artifacts.ProbeTrainingArtifactError):
                    artifacts.verify_probe_training_evidence_structural(
                        paths=self.paths,
                        dataset=self.dataset,
                        anchors=self.context.execution_anchors,
                        policy=self.policy,
                    )

    def test_forged_nested_undefined_reason_is_rejected(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        metrics = report["candidates"][0]["train_metrics"]["overall"]
        metrics["auroc"] = None
        metrics["undefined_reasons"] = {"auroc": "raw secret"}
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        self.paths.final_report.write_bytes(
            artifacts.canonical_json_bytes(report) + b"\n"
        )
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "undefined reasons"
        ):
            artifacts.verify_probe_training_bundle(
                paths=self.paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                policy=self.policy,
            )

    def test_swapped_training_marker_status_is_rejected(self) -> None:
        self._run()
        report = json.loads(self.paths.final_report.read_text())
        report["attempt_marker"]["status"] = "preflight_boundary_armed"
        report["semantic_sha256"] = artifacts._semantic_sha256(report)
        self.paths.final_report.write_bytes(
            artifacts.canonical_json_bytes(report) + b"\n"
        )
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "marker reference"
        ):
            artifacts.verify_probe_training_bundle(
                paths=self.paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                policy=self.policy,
            )

    def test_final_without_evidence_rejects_different_active_git(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "after bundle"):
            self._run(
                after_bundle_published=lambda: (_ for _ in ()).throw(
                    RuntimeError("after bundle")
                )
            )
        altered = dict(self.context.git_provenance)
        altered["execution_commit"] = "b" * 40
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "active context"
        ):
            self._run(
                git_provenance=altered,
                fit=lambda *a, **k: self.fail("fit must not repeat"),
            )

    def test_mutating_publishers_are_private_and_capability_gated(self) -> None:
        self.assertFalse(
            hasattr(artifacts, "publish_probe_training_bundle_atomic")
        )
        self.assertFalse(
            hasattr(artifacts, "write_probe_training_evidence_atomic")
        )
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "publish authorization"
        ):
            artifacts._publish_probe_training_bundle_atomic(
                paths=self.paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                run=mock.sentinel.run,
                authorization=object(),
                require_production=False,
                policy=self.policy,
            )
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "evidence authorization"
        ):
            artifacts._write_probe_training_evidence_atomic(
                paths=self.paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                authorization=object(),
                require_production=False,
                policy=self.policy,
            )
        self.assertFalse(self.paths.candidate_bundle.exists())

    def test_production_publish_capability_rejects_direct_call_without_writes(self) -> None:
        paths = artifacts.ProbeTrainingArtifactPaths.production()
        leaves = (paths.candidate_bundle, paths.final_bundle, paths.tracked_evidence)
        before = tuple(_filesystem_snapshot(leaf) for leaf in leaves)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "publish authorization"
        ):
            artifacts._publish_probe_training_bundle_atomic(
                paths=paths,
                dataset=self.dataset,
                anchors=self.context.execution_anchors,
                run=mock.sentinel.run,
                authorization=object(),
                require_production=True,
                policy=artifacts.PRODUCTION_ARTIFACT_POLICY,
            )
        self.assertEqual(tuple(_filesystem_snapshot(leaf) for leaf in leaves), before)

    def test_strict_candidate_failure_preserves_marker_before_unlink(self) -> None:
        original = artifacts.strict_replay_probe_training

        def fail_candidate(**kwargs):
            if kwargs.get("bundle_path") == self.paths.candidate_bundle:
                self.assertTrue(self.paths.attempt_marker.is_file())
                raise artifacts.ProbeTrainingArtifactError("injected strict failure")
            return original(**kwargs)

        with mock.patch.object(
            artifacts,
            "strict_replay_probe_training",
            side_effect=fail_candidate,
        ):
            with self.assertRaisesRegex(
                artifacts.ProbeTrainingArtifactError, "injected strict failure"
            ):
                self._run()
        self.assertTrue(self.paths.attempt_marker.is_file())
        self.assertTrue(self.paths.candidate_checkpoint.is_file())
        self.assertTrue(self.paths.candidate_report.is_file())

    def test_training_marker_dataset_schema_is_exact_and_raw_free(self) -> None:
        marker = artifacts._attempt_value(
            dataset=self.dataset,
            anchors=self.context.execution_anchors,
            git_provenance=self.context.git_provenance,
            preflight=self.preflight,
            policy=self.policy,
        )
        forged = json.loads(json.dumps(marker))
        forged["dataset"]["raw_rows"] = []
        forged["dataset"]["semantic_sha256"] = artifacts._semantic_sha256(
            forged["dataset"]
        )
        forged["semantic_sha256"] = artifacts._semantic_sha256(forged)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "dataset anchor schema"
        ):
            artifacts.validate_probe_v2_training_marker(
                forged, policy=self.policy
            )
        forged = json.loads(json.dumps(marker))
        forged["dataset"]["train"]["feature_payload_sha256"] = "0" * 64
        forged["semantic_sha256"] = artifacts._semantic_sha256(forged)
        with self.assertRaisesRegex(
            artifacts.ProbeTrainingArtifactError, "dataset semantic"
        ):
            artifacts.validate_probe_v2_training_marker(
                forged, policy=self.policy
            )

    def test_training_marker_rejects_bool_integer_aliases(self) -> None:
        marker = artifacts._attempt_value(
            dataset=self.dataset,
            anchors=self.context.execution_anchors,
            git_provenance=self.context.git_provenance,
            preflight=self.preflight,
            policy=self.policy,
        )
        mutations = (
            lambda value: value.__setitem__("attempt_number", True),
            lambda value: value.__setitem__("attempt_version", 2.0),
            lambda value: value.__setitem__(
                "boundary",
                {
                    "automatic_retry_after_marker": 0,
                    "fit_may_start_after_marker_fsync": 1,
                    "official_test_rows_accessed": 0,
                },
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                forged = json.loads(json.dumps(marker))
                mutate(forged)
                forged["semantic_sha256"] = artifacts._semantic_sha256(forged)
                with self.assertRaisesRegex(
                    artifacts.ProbeTrainingArtifactError, "marker identity"
                ):
                    artifacts.validate_probe_v2_training_marker(
                        forged, policy=self.policy
                    )


if __name__ == "__main__":
    unittest.main()
