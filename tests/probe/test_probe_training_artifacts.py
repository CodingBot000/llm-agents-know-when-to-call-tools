from __future__ import annotations

from importlib import metadata
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np


SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


try:
    SKLEARN_1_9_AVAILABLE = metadata.version("scikit-learn") == "1.9.0"
except metadata.PackageNotFoundError:
    SKLEARN_1_9_AVAILABLE = False


if SKLEARN_1_9_AVAILABLE:
    from safetensors import safe_open
    from safetensors.numpy import save_file

    import agent_tool_reliability.models.probe_training as probe_training_core
    import agent_tool_reliability.models.probe_training_artifacts as artifacts
    from agent_tool_reliability.models.probe_training import (
        AssignedGroupCount,
        ProbeDataset,
        ProbeSplitData,
        fit_probe_candidates,
        validate_probe_runtime_environment,
    )
    from agent_tool_reliability.models.probe_training_artifacts import (
        ATTEMPT_SCOPE,
        CANDIDATE_DIRECTORY_NAME,
        CHECKPOINT_FILE_NAME,
        CHECKPOINT_TENSOR_KEYS,
        LOCAL_BUNDLE_RELATIVE_PATH,
        REPORT_FILE_NAME,
        TRACKED_EVIDENCE_RELATIVE_PATH,
        ProbeTrainingArtifactError,
        ProbeTrainingArtifactPaths,
        ProbeTrainingArtifactPolicy,
        run_probe_training_transaction,
        strict_replay_probe_training,
        verify_probe_training_bundle,
        verify_probe_training_evidence,
        verify_probe_training_evidence_structural,
    )
    from agent_tool_reliability.models.provenance import (
        canonical_json_bytes,
        sha256_bytes,
    )


def _group_counts(row_count: int) -> tuple[AssignedGroupCount, ...]:
    return tuple(
        AssignedGroupCount(dimension=dimension, value=value, assigned_count=row_count)
        for dimension, value in (
            ("category", "synthetic"),
            ("environment", "SyntheticEnv"),
            ("difficulty", "easy"),
        )
    )


def _split(
    name: str,
    values: np.ndarray,
    labels: np.ndarray,
    *,
    task_id_offset: int,
) -> ProbeSplitData:
    row_count = len(labels)
    return ProbeSplitData(
        name=name,
        hidden_states=np.ascontiguousarray(values, dtype=np.float32),
        labels=np.ascontiguousarray(labels, dtype=np.int64),
        task_ids=tuple(range(task_id_offset, task_id_offset + row_count)),
        categories=("synthetic",) * row_count,
        environments=("SyntheticEnv",) * row_count,
        difficulties=("easy",) * row_count,
        assigned_count=row_count,
        assigned_group_counts=_group_counts(row_count),
    )


def _synthetic_dataset(
    *, validation_values: np.ndarray | None = None
) -> ProbeDataset:
    train_values = np.asarray(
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
    if validation_values is None:
        validation_values = np.asarray(
            [
                [[-2.5, -1.0, 0.25]],
                [[-0.75, -1.25, -0.25]],
                [[0.75, 1.25, 0.25]],
                [[2.5, 1.0, -0.25]],
            ],
            dtype=np.float32,
        )
    return ProbeDataset(
        train=_split(
            "train",
            train_values,
            np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
            task_id_offset=10_000,
        ),
        validation=_split(
            "validation",
            validation_values,
            np.asarray([0, 0, 1, 1], dtype=np.int64),
            task_id_offset=20_000,
        ),
        source_row_count=12,
        excluded_development_smoke_count=0,
        unresolved_null_count=0,
    )


def _synthetic_anchors() -> dict[str, object]:
    files = {
        "synthetic/probe_training.py": "1" * 64,
        "synthetic/probe_training_artifacts.py": "2" * 64,
    }
    return {
        "contract_sha256": "3" * 64,
        "compact_feature_report_sha256": "8" * 64,
        "compact_feature_tensors_sha256": "9" * 64,
        "compact_labels_sha256": "a" * 64,
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
        "probe_environment": dict(validate_probe_runtime_environment()),
        "probe_project_sha256": "4" * 64,
        "probe_python_version_sha256": "5" * 64,
        "probe_uv_lock_sha256": "6" * 64,
        "readiness_evidence_sha256": "b" * 64,
        "readiness_report_sha256": "c" * 64,
        "root_uv_lock_sha256": "7" * 64,
    }


def _snapshot(path: Path) -> tuple[bytes, int]:
    return path.read_bytes(), path.stat().st_mtime_ns


def _write_execution_anchor_fixture(project_root: Path) -> None:
    for relative in artifacts.IMPLEMENTATION_RELATIVE_PATHS:
        path = project_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic implementation {relative}\n", encoding="utf-8")
    for relative in (
        artifacts.ROOT_UV_LOCK_RELATIVE_PATH,
        artifacts.PROBE_PROJECT_RELATIVE_PATH,
        artifacts.PROBE_UV_LOCK_RELATIVE_PATH,
        artifacts.PROBE_PYTHON_VERSION_RELATIVE_PATH,
        artifacts.COMPACT_LABELS_RELATIVE_PATH,
        artifacts.COMPACT_FEATURE_REPORT_RELATIVE_PATH,
        artifacts.COMPACT_FEATURE_TENSORS_RELATIVE_PATH,
        artifacts.READINESS_REPORT_RELATIVE_PATH,
        artifacts.READINESS_EVIDENCE_RELATIVE_PATH,
    ):
        path = project_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic anchor {relative}\n".encode("utf-8"))

    def reference(relative: str) -> dict[str, object]:
        path = project_root / relative
        return {
            "file_sha256": artifacts.sha256_file(path),
            "relative_path": relative,
            "size_bytes": path.stat().st_size,
        }

    contract = {
        "input_anchor": {
            "compact_artifacts": {
                "feature_report": reference(
                    artifacts.COMPACT_FEATURE_REPORT_RELATIVE_PATH
                ),
                "feature_tensors": reference(
                    artifacts.COMPACT_FEATURE_TENSORS_RELATIVE_PATH
                ),
                "labels": reference(artifacts.COMPACT_LABELS_RELATIVE_PATH),
            },
            "readiness_evidence": reference(
                artifacts.READINESS_EVIDENCE_RELATIVE_PATH
            ),
            "readiness_report": reference(
                artifacts.READINESS_REPORT_RELATIVE_PATH
            ),
        }
    }
    contract_path = project_root / artifacts.CONTRACT_RELATIVE_PATH
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@unittest.skipUnless(
    SKLEARN_1_9_AVAILABLE,
    "run in the exact environments/probe scikit-learn 1.9.0 environment",
)
class ProbeTrainingArtifactSyntheticTests(unittest.TestCase):
    """Every artifact is rooted in a disposable synthetic project."""

    policy = ProbeTrainingArtifactPolicy(
        feature_count=3,
        train_count=8,
        validation_count=4,
        candidate_count=6,
    )

    def _inputs(
        self, project_root: Path
    ) -> tuple[ProbeTrainingArtifactPaths, ProbeDataset, dict[str, object]]:
        paths = ProbeTrainingArtifactPaths.production(project_root)
        self.assertEqual(
            paths.final_bundle.relative_to(project_root).as_posix(),
            LOCAL_BUNDLE_RELATIVE_PATH,
        )
        self.assertEqual(
            paths.candidate_bundle.name,
            CANDIDATE_DIRECTORY_NAME,
        )
        self.assertEqual(
            paths.tracked_evidence.relative_to(project_root).as_posix(),
            TRACKED_EVIDENCE_RELATIVE_PATH,
        )
        return paths, _synthetic_dataset(), _synthetic_anchors()

    def _run_complete(
        self,
        paths: ProbeTrainingArtifactPaths,
        dataset: ProbeDataset,
        anchors: dict[str, object],
    ) -> None:
        result = run_probe_training_transaction(
            paths=paths,
            dataset=dataset,
            anchors=anchors,
            policy=self.policy,
        )
        self.assertEqual(result.action, "run")
        self.assertTrue(result.fit_performed)

    def _publish_bundle_then_crash(
        self,
        paths: ProbeTrainingArtifactPaths,
        dataset: ProbeDataset,
        anchors: dict[str, object],
    ) -> None:
        class SyntheticCrash(RuntimeError):
            pass

        def crash_after_bundle() -> None:
            self.assertTrue(paths.final_bundle.is_dir())
            self.assertFalse(paths.tracked_evidence.exists())
            raise SyntheticCrash("synthetic crash after bundle publication")

        with self.assertRaisesRegex(SyntheticCrash, "after bundle"):
            run_probe_training_transaction(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                policy=self.policy,
                after_bundle_published=crash_after_bundle,
            )

    def test_full_transaction_marker_and_exact_no_write_resume(self) -> None:
        with TemporaryDirectory() as directory:
            project_root = Path(directory)
            paths, dataset, anchors = self._inputs(project_root)
            observed_marker: list[bytes] = []

            def guarded_fit(
                dataset_value: ProbeDataset, *, before_first_fit: object
            ) -> object:
                def arm_and_observe() -> None:
                    before_first_fit()  # type: ignore[operator]
                    self.assertTrue(paths.attempt_marker.is_file())
                    marker = json.loads(paths.attempt_marker.read_text("utf-8"))
                    self.assertEqual(marker["scope"], ATTEMPT_SCOPE)
                    self.assertEqual(marker["status"], "fit_boundary_armed")
                    observed_marker.append(paths.attempt_marker.read_bytes())

                return fit_probe_candidates(
                    dataset_value,
                    before_first_fit=arm_and_observe,
                )

            first = run_probe_training_transaction(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                policy=self.policy,
                fit=guarded_fit,
            )
            self.assertEqual(first.action, "run")
            self.assertTrue(first.fit_performed)
            self.assertEqual(len(observed_marker), 1)
            self.assertFalse(paths.candidate_bundle.exists())
            self.assertFalse(paths.attempt_marker.exists())

            outputs = (
                paths.final_checkpoint,
                paths.final_report,
                paths.tracked_evidence,
            )
            before = {path: _snapshot(path) for path in outputs}
            fit_count = 0

            def forbidden_fit(*args: object, **kwargs: object) -> object:
                nonlocal fit_count
                fit_count += 1
                raise AssertionError("resume must not fit")

            second = run_probe_training_transaction(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                policy=self.policy,
                fit=forbidden_fit,
            )
            self.assertEqual(second.action, "skip")
            self.assertFalse(second.fit_performed)
            self.assertEqual(fit_count, 0)
            self.assertEqual(before, {path: _snapshot(path) for path in outputs})

    def test_crash_after_bundle_resumes_evidence_only_without_fit(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._publish_bundle_then_crash(paths, dataset, anchors)
            bundle_before = {
                path: _snapshot(path)
                for path in (paths.final_checkpoint, paths.final_report)
            }
            fit_count = 0

            def forbidden_fit(*args: object, **kwargs: object) -> object:
                nonlocal fit_count
                fit_count += 1
                raise AssertionError("evidence finalization must not fit")

            resumed = run_probe_training_transaction(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                policy=self.policy,
                fit=forbidden_fit,
            )
            self.assertEqual(resumed.action, "finalize_evidence")
            self.assertFalse(resumed.fit_performed)
            self.assertEqual(fit_count, 0)
            self.assertTrue(paths.tracked_evidence.is_file())
            self.assertEqual(
                bundle_before,
                {
                    path: _snapshot(path)
                    for path in (paths.final_checkpoint, paths.final_report)
                },
            )

    def test_fit_failure_preserves_armed_orphan_and_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))

            class SyntheticFitFailure(RuntimeError):
                pass

            def failing_fit(
                dataset_value: ProbeDataset, *, before_first_fit: object
            ) -> object:
                self.assertIs(dataset_value, dataset)
                before_first_fit()  # type: ignore[operator]
                self.assertTrue(paths.attempt_marker.is_file())
                raise SyntheticFitFailure("synthetic fit failure")

            with self.assertRaisesRegex(SyntheticFitFailure, "fit failure"):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                    fit=failing_fit,
                )
            self.assertTrue(paths.candidate_bundle.is_dir())
            self.assertEqual(
                {entry.name for entry in paths.candidate_bundle.iterdir()},
                {paths.attempt_marker.name},
            )
            preserved = _snapshot(paths.attempt_marker)
            fit_count = 0

            def forbidden_fit(*args: object, **kwargs: object) -> object:
                nonlocal fit_count
                fit_count += 1
                raise AssertionError("orphaned attempt must block retry")

            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "candidate requires explicit inspection"
            ):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                    fit=forbidden_fit,
                )
            self.assertEqual(fit_count, 0)
            self.assertEqual(_snapshot(paths.attempt_marker), preserved)

    def test_unrelated_evidence_is_preserved_and_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            paths.tracked_evidence.parent.mkdir(parents=True)
            paths.tracked_evidence.write_bytes(b'{"owner":"unrelated"}\n')
            preserved = _snapshot(paths.tracked_evidence)
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "evidence exists without"
            ):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
            self.assertEqual(_snapshot(paths.tracked_evidence), preserved)

    def test_partial_evidence_is_preserved_and_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._publish_bundle_then_crash(paths, dataset, anchors)
            paths.tracked_evidence.parent.mkdir(parents=True, exist_ok=True)
            paths.tracked_evidence.write_bytes(b'{"scope":')
            preserved = _snapshot(paths.tracked_evidence)
            with self.assertRaises(ProbeTrainingArtifactError):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
            self.assertEqual(_snapshot(paths.tracked_evidence), preserved)

    def test_symlink_evidence_is_preserved_and_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            project_root = Path(directory)
            paths, dataset, anchors = self._inputs(project_root)
            paths.tracked_evidence.parent.mkdir(parents=True)
            target = project_root / "unrelated-evidence-target.json"
            target.write_bytes(b'{"owner":"unrelated-target"}\n')
            target_before = _snapshot(target)
            paths.tracked_evidence.symlink_to(target)
            link_before = os.readlink(paths.tracked_evidence)
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "path contains a symlink"
            ):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
            self.assertTrue(paths.tracked_evidence.is_symlink())
            self.assertEqual(os.readlink(paths.tracked_evidence), link_before)
            self.assertEqual(_snapshot(target), target_before)

    def test_orphan_evidence_candidate_is_preserved_and_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            paths.tracked_evidence.parent.mkdir(parents=True)
            orphan = paths.tracked_evidence.parent / (
                f".{paths.tracked_evidence.name}.synthetic.candidate"
            )
            orphan.write_bytes(b"orphaned candidate bytes")
            preserved = _snapshot(orphan)
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "orphan tracked evidence candidate"
            ):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
            self.assertEqual(_snapshot(orphan), preserved)

    def test_checkpoint_has_exact_tensor_schema_and_empty_metadata(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._run_complete(paths, dataset, anchors)
            expected = {
                "candidate_coefficients": (np.dtype("float64"), (6, 3)),
                "candidate_intercepts": (np.dtype("float64"), (6,)),
                "candidate_n_iter": (np.dtype("int64"), (6,)),
                "classes": (np.dtype("int64"), (2,)),
                "scaler_mean": (np.dtype("float64"), (3,)),
                "scaler_n_samples_seen": (np.dtype("int64"), ()),
                "scaler_scale": (np.dtype("float64"), (3,)),
                "scaler_var": (np.dtype("float64"), (3,)),
            }
            with safe_open(str(paths.final_checkpoint), framework="np") as source:
                self.assertIsNone(source.metadata())
                self.assertEqual(frozenset(source.keys()), CHECKPOINT_TENSOR_KEYS)
                self.assertEqual(len(tuple(source.keys())), 8)
                observed = {
                    name: (source.get_tensor(name).dtype, source.get_tensor(name).shape)
                    for name in source.keys()
                }
            self.assertEqual(observed, expected)

    def test_strict_replay_detects_report_checkpoint_and_dataset_drift(self) -> None:
        for drift in ("report", "checkpoint", "dataset"):
            with self.subTest(drift=drift), TemporaryDirectory() as directory:
                paths, dataset, anchors = self._inputs(Path(directory))
                self._run_complete(paths, dataset, anchors)
                replay_dataset = dataset
                if drift == "report":
                    report = json.loads(paths.final_report.read_text("utf-8"))
                    report["status"] = "synthetic-drift"
                    paths.final_report.write_text(
                        json.dumps(
                            report,
                            ensure_ascii=False,
                            indent=2,
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                elif drift == "checkpoint":
                    with safe_open(
                        str(paths.final_checkpoint), framework="np"
                    ) as source:
                        arrays = {
                            name: source.get_tensor(name).copy()
                            for name in source.keys()
                        }
                    arrays["candidate_coefficients"][0, 0] += 0.25
                    save_file(arrays, str(paths.final_checkpoint), metadata=None)
                else:
                    changed_validation = (
                        dataset.validation.hidden_states.copy()
                    )
                    changed_validation[0, 0, 0] += 0.5
                    replay_dataset = _synthetic_dataset(
                        validation_values=changed_validation
                    )

                sentinel = mock.Mock(
                    side_effect=AssertionError("strict replay must not fit")
                )
                with (
                    mock.patch.object(
                        probe_training_core, "fit_probe_candidates", sentinel
                    ),
                    mock.patch.object(artifacts, "fit_probe_candidates", sentinel),
                    self.assertRaises(ProbeTrainingArtifactError),
                ):
                    strict_replay_probe_training(
                        paths=paths,
                        dataset=replay_dataset,
                        anchors=anchors,
                        policy=self.policy,
                    )
                sentinel.assert_not_called()

    def test_evidence_is_raw_free_and_contains_no_task_arrays(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._run_complete(paths, dataset, anchors)
            evidence = json.loads(paths.tracked_evidence.read_text("utf-8"))
            forbidden_keys = {
                "answers",
                "coefficients",
                "hidden_states",
                "input_ids",
                "intercepts",
                "labels",
                "logits",
                "messages",
                "predictions",
                "probabilities",
                "prompts",
                "records",
                "task_ids",
                "token_ids",
            }

            def all_keys(value: object) -> set[str]:
                if isinstance(value, dict):
                    return set(value).union(
                        *(all_keys(child) for child in value.values())
                    )
                if isinstance(value, list):
                    return set().union(*(all_keys(child) for child in value))
                return set()

            self.assertTrue(forbidden_keys.isdisjoint(all_keys(evidence)))
            for split in ("train", "validation"):
                self.assertFalse(
                    any(
                        isinstance(value, list)
                        for value in evidence["dataset"][split].values()
                    )
                )
            self.assertEqual(len(evidence["candidate_metrics_q12"]), 6)
            self.assertFalse(evidence["boundaries"]["official_test_rows_accessed"])
            self.assertFalse(evidence["boundaries"]["per_row_values_persisted"])

    def test_production_evidence_verifier_rejects_raw_label_and_prompt_keys(self) -> None:
        for forbidden_key in ("label", "labels", "prompts", "instructions"):
            with self.subTest(forbidden_key=forbidden_key), TemporaryDirectory() as directory:
                paths, dataset, anchors = self._inputs(Path(directory))
                self._run_complete(paths, dataset, anchors)
                evidence = json.loads(paths.tracked_evidence.read_text("utf-8"))
                evidence[forbidden_key] = "synthetic raw sentinel"
                paths.tracked_evidence.write_text(
                    json.dumps(
                        evidence,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                        allow_nan=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                preserved = _snapshot(paths.tracked_evidence)
                with self.assertRaisesRegex(
                    ProbeTrainingArtifactError,
                    f"tracked evidence key is forbidden: {forbidden_key}",
                ):
                    verify_probe_training_evidence(
                        paths=paths,
                        dataset=dataset,
                        anchors=anchors,
                        policy=self.policy,
                    )
                self.assertEqual(_snapshot(paths.tracked_evidence), preserved)

    def test_structural_verifier_rejects_extra_nested_metric_schema(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._run_complete(paths, dataset, anchors)
            report = json.loads(paths.final_report.read_text("utf-8"))
            report["candidates"][0]["train_metrics"]["overall"]["query"] = "raw"
            report["semantic_sha256"] = artifacts._semantic_sha256(report)
            paths.final_report.write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "schema differs"
            ):
                verify_probe_training_bundle(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )

    def test_structural_evidence_is_distinct_from_strict_metric_replay(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._run_complete(paths, dataset, anchors)
            report = json.loads(paths.final_report.read_text("utf-8"))
            original = report["candidates"][0]["train_metrics"]["overall"]["accuracy"]
            report["candidates"][0]["train_metrics"]["overall"]["accuracy"] = (
                0.0 if original != 0.0 else 1.0
            )
            report["semantic_sha256"] = artifacts._semantic_sha256(report)
            paths.final_report.write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            evidence = json.loads(paths.tracked_evidence.read_text("utf-8"))
            evidence["local_bundle"]["report"].update(
                {
                    "file_sha256": artifacts.sha256_file(paths.final_report),
                    "semantic_sha256": report["semantic_sha256"],
                    "size_bytes": paths.final_report.stat().st_size,
                }
            )
            evidence["semantic_sha256"] = artifacts._semantic_sha256(evidence)
            paths.tracked_evidence.write_text(
                json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            verify_probe_training_evidence_structural(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                policy=self.policy,
            )
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "strict no-fit replay differs"
            ):
                verify_probe_training_evidence(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )

    def test_generic_transaction_rejects_production_policy(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "production policy requires"
            ):
                run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=artifacts.PRODUCTION_ARTIFACT_POLICY,
                )

    def test_execution_anchor_reference_symlink_is_rejected_before_hashing(self) -> None:
        with TemporaryDirectory() as directory:
            project_root = Path(directory)
            for relative in artifacts.IMPLEMENTATION_RELATIVE_PATHS:
                path = project_root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic implementation\n", encoding="utf-8")
            for relative in (
                artifacts.ROOT_UV_LOCK_RELATIVE_PATH,
                artifacts.PROBE_PROJECT_RELATIVE_PATH,
                artifacts.PROBE_UV_LOCK_RELATIVE_PATH,
                artifacts.PROBE_PYTHON_VERSION_RELATIVE_PATH,
            ):
                path = project_root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic anchor\n", encoding="utf-8")
            contract = project_root / artifacts.CONTRACT_RELATIVE_PATH
            contract.parent.mkdir(parents=True, exist_ok=True)
            target = project_root / "synthetic-contract-target.json"
            target.write_text("{}\n", encoding="utf-8")
            contract.symlink_to(target)
            with self.assertRaisesRegex(
                ProbeTrainingArtifactError, "path contains a symlink"
            ):
                artifacts.capture_probe_training_execution_anchors(
                    project_root,
                    runtime=validate_probe_runtime_environment(),
                )

    def test_execution_anchor_recapture_detects_fixed_input_byte_drift(self) -> None:
        with TemporaryDirectory() as directory:
            project_root = Path(directory)
            _write_execution_anchor_fixture(project_root)
            runtime = validate_probe_runtime_environment()
            contract_sha = artifacts.sha256_file(
                project_root / artifacts.CONTRACT_RELATIVE_PATH
            )
            with mock.patch.object(
                artifacts, "EXPECTED_PROBE_CONTRACT_SHA256", contract_sha
            ):
                anchors = artifacts.capture_probe_training_execution_anchors(
                    project_root, runtime=runtime
                )
                tensor_path = (
                    project_root / artifacts.COMPACT_FEATURE_TENSORS_RELATIVE_PATH
                )
                tensor_path.write_bytes(tensor_path.read_bytes() + b"drift")
                with self.assertRaisesRegex(
                    ProbeTrainingArtifactError, "reference differs from current bytes"
                ):
                    artifacts.assert_probe_training_execution_anchors_unchanged(
                        anchors,
                        project_root=project_root,
                        runtime=runtime,
                    )

    def test_successful_transaction_checks_anchors_at_all_durable_boundaries(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            checks = 0

            def checked() -> None:
                nonlocal checks
                checks += 1

            result = run_probe_training_transaction(
                paths=paths,
                dataset=dataset,
                anchors=anchors,
                policy=self.policy,
                assert_anchors_unchanged=checked,
            )
            self.assertEqual(result.action, "run")
            # before marker, after fit, after bundle, before evidence, after evidence
            self.assertEqual(checks, 5)

    def test_verify_and_replay_never_call_fit(self) -> None:
        with TemporaryDirectory() as directory:
            paths, dataset, anchors = self._inputs(Path(directory))
            self._run_complete(paths, dataset, anchors)
            sentinel = mock.Mock(
                side_effect=AssertionError("verify/replay must not fit")
            )
            with (
                mock.patch.object(
                    probe_training_core, "fit_probe_candidates", sentinel
                ),
                mock.patch.object(artifacts, "fit_probe_candidates", sentinel),
            ):
                verify_probe_training_bundle(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
                strict_replay_probe_training(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
                verify_probe_training_evidence(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=self.policy,
                )
            sentinel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
