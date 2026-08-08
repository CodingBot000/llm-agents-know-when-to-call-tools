from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


try:
    SKLEARN_1_9_AVAILABLE = metadata.version("scikit-learn") == "1.9.0"
except metadata.PackageNotFoundError:
    SKLEARN_1_9_AVAILABLE = False


if SKLEARN_1_9_AVAILABLE:
    import agent_tool_reliability.models.probe_warning_diagnostic as diagnostic
    from agent_tool_reliability.evaluation.probe_training_contract import (
        EXPECTED_PROBE_PACKAGE_VERSIONS,
    )
    from agent_tool_reliability.evaluation.probe_warning_diagnostic_contract import (
        DIAGNOSTIC_OPERATION_ORDER,
        RESULT_BOUNDARIES,
        validate_probe_warning_diagnostic_local_report,
        validate_probe_warning_diagnostic_tracked_evidence,
    )
    from agent_tool_reliability.models.probe_training import (
        CLASSIFIER_MAX_ITER,
        CLASSIFIER_TOL,
        AssignedGroupCount,
        ProbeDataset,
        ProbeSplitData,
    )
    from agent_tool_reliability.models.provenance import (
        canonical_json_bytes,
        sha256_bytes,
    )
    from agent_tool_reliability.models.probe_warning_diagnostic import (
        EXPECTED_INPUT_ANCHORS_SHA256,
        IMPLEMENTATION_RELATIVE_PATHS,
        REQUIRED_ENVIRONMENT,
        DiagnosticOperation,
        ImmutableFileSnapshot,
        WarningDiagnosticContext,
        WarningDiagnosticError,
        WarningDiagnosticPaths,
        WarningDiagnosticPolicy,
        build_warning_diagnostic_local_report,
        inspect_warning_diagnostic_state,
        run_production_warning_diagnostic_transaction,
        run_synthetic_warning_diagnostic_transaction,
        run_warning_diagnostic_numeric_path,
        validate_warning_diagnostic_runtime_identity,
    )


POLICY = None
if SKLEARN_1_9_AVAILABLE:
    POLICY = WarningDiagnosticPolicy(
        feature_count=4,
        train_count=8,
        validation_count=4,
    )


def _group_counts(row_count: int) -> tuple[object, ...]:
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
) -> object:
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


def _dataset() -> object:
    train = np.asarray(
        [
            [[-4.0, -3.0], [-2.0, -1.0]],
            [[-3.0, -2.0], [-1.0, 0.0]],
            [[-2.0, -1.0], [0.0, 1.0]],
            [[-1.0, 0.0], [1.0, 2.0]],
            [[0.0, 1.0], [2.0, 3.0]],
            [[1.0, 2.0], [3.0, 4.0]],
            [[2.0, 3.0], [4.0, 5.0]],
            [[3.0, 4.0], [5.0, 6.0]],
        ],
        dtype=np.float32,
    )
    validation = np.asarray(
        [
            [[-2.5, -1.5], [-0.5, 0.5]],
            [[-0.5, 0.5], [1.5, 2.5]],
            [[0.5, 1.5], [2.5, 3.5]],
            [[2.5, 3.5], [4.5, 5.5]],
        ],
        dtype=np.float32,
    )
    return ProbeDataset(
        train=_split(
            "train",
            train,
            np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
            task_id_offset=10_000,
        ),
        validation=_split(
            "validation",
            validation,
            np.asarray([0, 0, 1, 1], dtype=np.int64),
            task_id_offset=20_000,
        ),
        source_row_count=12,
        excluded_development_smoke_count=0,
        unresolved_null_count=0,
    )


def _runtime_identity() -> dict[str, object]:
    return {
        "blas_lapack": "Apple Accelerate",
        "environment_variables": dict(REQUIRED_ENVIRONMENT),
        "machine_model": "Apple M4 Max",
        "packages": dict(EXPECTED_PROBE_PACKAGE_VERSIONS),
        "platform_machine": "arm64",
        "python": "3.11.15",
        "sys_platform": "darwin",
        "threadpools": [],
    }


def _execution_anchors() -> dict[str, object]:
    files = {
        relative: str(index + 1) * 64
        for index, relative in enumerate(IMPLEMENTATION_RELATIVE_PATHS)
    }
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


class _FakeScaler:
    instances: list["_FakeScaler"] = []
    marker_path: Path | None = None

    def __init__(self, **arguments: object) -> None:
        if arguments != {"copy": True, "with_mean": True, "with_std": True}:
            raise AssertionError(f"unexpected scaler arguments: {arguments}")
        self.arguments = arguments
        self.fit_transform_count = 0
        self.transform_count = 0
        self.fit_input: np.ndarray | None = None
        type(self).instances.append(self)

    def fit_transform(self, values: object) -> np.ndarray:
        if self.marker_path is not None and not self.marker_path.is_file():
            raise AssertionError("scaler fit preceded the durable marker")
        array = np.asarray(values)
        self.fit_transform_count += 1
        self.fit_input = np.array(array, copy=True)
        feature_count = array.shape[1]
        self.mean_ = np.zeros(feature_count, dtype=np.float64)
        self.var_ = np.ones(feature_count, dtype=np.float64)
        self.scale_ = np.ones(feature_count, dtype=np.float64)
        self.n_samples_seen_ = np.asarray(array.shape[0], dtype=np.int64)
        self.n_features_in_ = feature_count
        return np.asarray(array, dtype=np.float64).copy(order="C")

    def transform(self, values: object) -> np.ndarray:
        self.transform_count += 1
        return np.asarray(values, dtype=np.float64).copy(order="C")


class _FakeClassifier:
    instances: list["_FakeClassifier"] = []

    def __init__(self, **arguments: object) -> None:
        expected = {
            "C": 1.0,
            "l1_ratio": 0.0,
            "dual": False,
            "tol": CLASSIFIER_TOL,
            "fit_intercept": True,
            "class_weight": None,
            "solver": "lbfgs",
            "max_iter": CLASSIFIER_MAX_ITER,
            "warm_start": False,
        }
        if arguments != expected:
            raise AssertionError(f"unexpected classifier arguments: {arguments}")
        self.arguments = arguments
        self.fit_count = 0
        self.decision_count = 0
        self.probability_count = 0
        type(self).instances.append(self)

    def fit(self, values: object, labels: object) -> "_FakeClassifier":
        array = np.asarray(values)
        label_values = np.asarray(labels)
        self.fit_count += 1
        self.fit_shape = array.shape
        self.fit_labels = label_values.copy()
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.coef_ = np.zeros((1, array.shape[1]), dtype=np.float64)
        self.intercept_ = np.zeros(1, dtype=np.float64)
        self.n_iter_ = np.asarray([1], dtype=np.int32)
        return self

    def decision_function(self, values: object) -> np.ndarray:
        self.decision_count += 1
        return np.zeros(len(np.asarray(values)), dtype=np.float64)

    def predict_proba(self, values: object) -> np.ndarray:
        self.probability_count += 1
        return np.full((len(np.asarray(values)), 2), 0.5, dtype=np.float64)


def _reset_fakes() -> None:
    _FakeScaler.instances.clear()
    _FakeScaler.marker_path = None
    _FakeClassifier.instances.clear()


def _all_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key))
            keys.update(_all_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(_all_keys(child))
    return keys


@unittest.skipUnless(
    SKLEARN_1_9_AVAILABLE,
    "run in the exact environments/probe scikit-learn 1.9.0 environment",
)
class ProbeWarningDiagnosticSyntheticTests(unittest.TestCase):
    """Every numeric test uses tiny synthetic arrays, never production inputs."""

    def setUp(self) -> None:
        _reset_fakes()

    def test_frozen_operation_enum_and_no_warning_call_counts_are_exact(self) -> None:
        operations: list[str] = []
        armed: list[bool] = []
        result = run_warning_diagnostic_numeric_path(
            _dataset(),
            policy=POLICY,
            project_root=PROJECT_ROOT,
            before_first_numeric=lambda: armed.append(True),
            scaler_factory=_FakeScaler,
            classifier_factory=_FakeClassifier,
            operation_observer=lambda operation: operations.append(operation.value),
        )
        self.assertEqual(tuple(operations), tuple(DIAGNOSTIC_OPERATION_ORDER))
        self.assertEqual(result.operations_attempted, tuple(DIAGNOSTIC_OPERATION_ORDER))
        self.assertEqual(result.outcome, {"kind": "warning-not-reproduced"})
        self.assertTrue(result.classifier_fit_entered)
        self.assertEqual(armed, [True])
        self.assertEqual(len(_FakeScaler.instances), 1)
        self.assertEqual(_FakeScaler.instances[0].fit_transform_count, 1)
        self.assertEqual(_FakeScaler.instances[0].transform_count, 1)
        self.assertEqual(len(_FakeClassifier.instances), 1)
        self.assertEqual(_FakeClassifier.instances[0].fit_count, 1)
        self.assertEqual(_FakeClassifier.instances[0].decision_count, 2)
        self.assertEqual(_FakeClassifier.instances[0].probability_count, 2)

    def test_flatten_is_c_order_fp64_and_validation_labels_never_reach_estimator(self) -> None:
        dataset = _dataset()
        run_warning_diagnostic_numeric_path(
            dataset,
            policy=POLICY,
            project_root=PROJECT_ROOT,
            before_first_numeric=lambda: None,
            scaler_factory=_FakeScaler,
            classifier_factory=_FakeClassifier,
        )
        scaler = _FakeScaler.instances[0]
        expected = dataset.train.hidden_states.reshape(8, 4).astype(np.float64)
        self.assertEqual(scaler.fit_input.dtype, np.float64)
        self.assertTrue(scaler.fit_input.flags.c_contiguous)
        np.testing.assert_array_equal(scaler.fit_input, expected)
        classifier = _FakeClassifier.instances[0]
        np.testing.assert_array_equal(classifier.fit_labels, dataset.train.labels)
        self.assertFalse(
            np.array_equal(classifier.fit_labels, dataset.validation.labels)
        )

    def test_synthetic_numeric_surfaces_reject_every_production_dimension_variant(self) -> None:
        altered = WarningDiagnosticPolicy(
            feature_count=29 * 2_048,
            train_count=602,
            validation_count=167,
            max_iter=CLASSIFIER_MAX_ITER + 1,
        )
        boundary_calls = 0

        def forbidden_boundary() -> None:
            nonlocal boundary_calls
            boundary_calls += 1

        with self.assertRaisesRegex(WarningDiagnosticError, "durable transaction"):
            run_warning_diagnostic_numeric_path(
                _dataset(),
                policy=altered,
                project_root=PROJECT_ROOT,
                before_first_numeric=forbidden_boundary,
                scaler_factory=_FakeScaler,
                classifier_factory=_FakeClassifier,
            )
        self.assertEqual(boundary_calls, 0)
        self.assertEqual(len(_FakeScaler.instances), 0)

        with TemporaryDirectory() as directory, self.assertRaisesRegex(
            WarningDiagnosticError, "production policy"
        ):
            run_synthetic_warning_diagnostic_transaction(
                paths=WarningDiagnosticPaths.synthetic_fixture(Path(directory)),
                dataset=_dataset(),
                policy=altered,
                runtime_identity=_runtime_identity(),
                execution_anchors=_execution_anchors(),
                scaler_factory=_FakeScaler,
                classifier_factory=_FakeClassifier,
            )
        self.assertEqual(boundary_calls, 0)
        self.assertEqual(len(_FakeScaler.instances), 0)

    def test_each_first_warning_is_terminal_and_preserves_exact_metadata(self) -> None:
        for target_index, target in enumerate(DiagnosticOperation):
            with self.subTest(operation=target.value):
                _reset_fakes()

                def observe(operation: DiagnosticOperation) -> None:
                    if operation is target:
                        warnings.warn("synthetic diagnostic warning", RuntimeWarning)

                result = run_warning_diagnostic_numeric_path(
                    _dataset(),
                    policy=POLICY,
                    project_root=PROJECT_ROOT,
                    before_first_numeric=lambda: None,
                    scaler_factory=_FakeScaler,
                    classifier_factory=_FakeClassifier,
                    operation_observer=observe,
                )
                self.assertEqual(
                    result.operations_attempted,
                    tuple(DIAGNOSTIC_OPERATION_ORDER[: target_index + 1]),
                )
                self.assertEqual(result.outcome["kind"], "warning-captured")
                warning_value = result.outcome["warning"]
                self.assertEqual(warning_value["category"], "builtins.RuntimeWarning")
                self.assertEqual(
                    warning_value["message_exact"], "synthetic diagnostic warning"
                )
                self.assertEqual(
                    warning_value["message_sha256"],
                    sha256(b"synthetic diagnostic warning").hexdigest(),
                )
                self.assertEqual(warning_value["operation"], target.value)
                self.assertNotIn(str(PROJECT_ROOT), json.dumps(warning_value))
                self.assertLessEqual(len(warning_value["sanitized_trace"]), 16)
                self.assertEqual(
                    set(warning_value["sanitized_trace"][-1]),
                    {"function", "line", "path_normalized"},
                )

    def test_warning_outside_callback_is_captured_with_original_trace(self) -> None:
        class WarningScaler(_FakeScaler):
            def fit_transform(self, values: object) -> np.ndarray:
                warnings.warn("warning from fake scaler", RuntimeWarning)
                raise AssertionError("warning-as-error must stop this operation")

        result = run_warning_diagnostic_numeric_path(
            _dataset(),
            policy=POLICY,
            project_root=PROJECT_ROOT,
            before_first_numeric=lambda: None,
            scaler_factory=WarningScaler,
            classifier_factory=_FakeClassifier,
        )
        warning_value = result.outcome["warning"]
        self.assertEqual(warning_value["operation"], "scaler_fit_transform")
        self.assertEqual(warning_value["message_exact"], "warning from fake scaler")
        self.assertTrue(
            warning_value["source_path_normalized"].endswith(
                "tests/probe/test_probe_warning_diagnostic.py"
            )
        )
        self.assertEqual(len(_FakeClassifier.instances), 0)

    def test_stacklevel_display_origin_is_persisted_not_warning_helper_line(self) -> None:
        expected_lines: list[int] = []

        def warning_helper() -> None:
            warnings.warn(
                "stacklevel synthetic warning", RuntimeWarning, stacklevel=2
            )

        def observe(operation: DiagnosticOperation) -> None:
            if operation is DiagnosticOperation.SCALER_FIT_TRANSFORM:
                expected_lines.append(inspect.currentframe().f_lineno + 1)
                warning_helper()

        result = run_warning_diagnostic_numeric_path(
            _dataset(),
            policy=POLICY,
            project_root=PROJECT_ROOT,
            before_first_numeric=lambda: None,
            scaler_factory=_FakeScaler,
            classifier_factory=_FakeClassifier,
            operation_observer=observe,
        )
        warning_value = result.outcome["warning"]
        self.assertEqual(warning_value["source_line"], expected_lines[0])
        self.assertTrue(
            warning_value["source_path_normalized"].endswith(
                "tests/probe/test_probe_warning_diagnostic.py"
            )
        )
        helper_line = warning_helper.__code__.co_firstlineno + 1
        self.assertNotEqual(warning_value["source_line"], helper_line)
        self.assertEqual(
            result.operations_attempted, ("scaler_fit_transform",)
        )

    def test_runtime_validator_accepts_exact_locked_environment_and_rejects_mutation(self) -> None:
        runtime = validate_warning_diagnostic_runtime_identity()
        self.assertEqual(runtime["packages"]["scikit-learn"], "1.9.0")
        self.assertEqual(runtime["environment_variables"], REQUIRED_ENVIRONMENT)
        for name in REQUIRED_ENVIRONMENT:
            changed = dict(REQUIRED_ENVIRONMENT)
            changed[name] = "2"
            with self.subTest(name=name), self.assertRaisesRegex(
                WarningDiagnosticError, name
            ):
                validate_warning_diagnostic_runtime_identity(changed)

    def test_transaction_arms_marker_before_numeric_and_persists_only_raw_free_result(self) -> None:
        with TemporaryDirectory() as directory:
            paths = WarningDiagnosticPaths.synthetic_fixture(Path(directory))
            _FakeScaler.marker_path = paths.attempt_marker

            def observe(operation: DiagnosticOperation) -> None:
                if operation is DiagnosticOperation.CLASSIFIER_FIT:
                    warnings.warn("terminal synthetic warning", RuntimeWarning)

            result = run_synthetic_warning_diagnostic_transaction(
                paths=paths,
                dataset=_dataset(),
                policy=POLICY,
                runtime_identity=_runtime_identity(),
                execution_anchors=_execution_anchors(),
                scaler_factory=_FakeScaler,
                classifier_factory=_FakeClassifier,
                operation_observer=observe,
            )
            self.assertEqual(result.action, "run")
            self.assertTrue(result.numeric_path_executed)
            self.assertFalse(result.classifier_fit_entered)
            self.assertFalse(paths.candidate_directory.exists())
            self.assertFalse(paths.attempt_marker.exists())
            self.assertEqual(
                {entry.name for entry in paths.final_directory.iterdir()},
                {"diagnostic.v1.json"},
            )
            report = json.loads(paths.final_report.read_text(encoding="utf-8"))
            evidence = json.loads(paths.tracked_evidence.read_text(encoding="utf-8"))
            validate_probe_warning_diagnostic_local_report(report)
            validate_probe_warning_diagnostic_tracked_evidence(evidence)
            self.assertEqual(report["boundaries"], RESULT_BOUNDARIES)
            self.assertEqual(report["outcome"]["kind"], "warning-captured")
            self.assertEqual(evidence["outcome"], report["outcome"])
            forbidden = {
                "checkpoint",
                "coefficients",
                "hidden_states",
                "labels",
                "logits",
                "metrics",
                "predictions",
                "probabilities",
                "scaler_mean",
            }
            self.assertTrue(forbidden.isdisjoint(_all_keys(report)))
            self.assertTrue(forbidden.isdisjoint(_all_keys(evidence)))
            self.assertEqual(list(paths.final_directory.glob("*")), [paths.final_report])

    def test_numeric_crash_preserves_armed_marker_and_rerun_never_refits(self) -> None:
        class ExplodingClassifier(_FakeClassifier):
            def fit(self, values: object, labels: object) -> "_FakeClassifier":
                raise RuntimeError("synthetic crash after marker")

        with TemporaryDirectory() as directory:
            paths = WarningDiagnosticPaths.synthetic_fixture(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
                run_synthetic_warning_diagnostic_transaction(
                    paths=paths,
                    dataset=_dataset(),
                    policy=POLICY,
                    runtime_identity=_runtime_identity(),
                    execution_anchors=_execution_anchors(),
                    scaler_factory=_FakeScaler,
                    classifier_factory=ExplodingClassifier,
                )
            marker_before = paths.attempt_marker.read_bytes()
            marker_mtime = paths.attempt_marker.stat().st_mtime_ns
            factory_calls = 0

            def forbidden_factory(**arguments: object) -> object:
                nonlocal factory_calls
                factory_calls += 1
                raise AssertionError("blocked retry reached a numeric factory")

            with self.assertRaisesRegex(
                WarningDiagnosticError, "blocks every numeric retry"
            ):
                run_synthetic_warning_diagnostic_transaction(
                    paths=paths,
                    dataset=_dataset(),
                    policy=POLICY,
                    runtime_identity=_runtime_identity(),
                    execution_anchors=_execution_anchors(),
                    scaler_factory=forbidden_factory,
                    classifier_factory=forbidden_factory,
                )
            self.assertEqual(factory_calls, 0)
            self.assertEqual(paths.attempt_marker.read_bytes(), marker_before)
            self.assertEqual(paths.attempt_marker.stat().st_mtime_ns, marker_mtime)

    def test_final_report_without_evidence_recovers_without_any_numeric_call(self) -> None:
        with TemporaryDirectory() as directory:
            paths = WarningDiagnosticPaths.synthetic_fixture(Path(directory))

            def crash_after_report() -> None:
                raise RuntimeError("synthetic crash before evidence")

            with self.assertRaisesRegex(RuntimeError, "before evidence"):
                run_synthetic_warning_diagnostic_transaction(
                    paths=paths,
                    dataset=_dataset(),
                    policy=POLICY,
                    runtime_identity=_runtime_identity(),
                    execution_anchors=_execution_anchors(),
                    scaler_factory=_FakeScaler,
                    classifier_factory=_FakeClassifier,
                    after_report_published=crash_after_report,
                )
            report_before = paths.final_report.read_bytes()
            report_mtime = paths.final_report.stat().st_mtime_ns
            self.assertFalse(paths.tracked_evidence.exists())
            factory_calls = 0

            def forbidden_factory(**arguments: object) -> object:
                nonlocal factory_calls
                factory_calls += 1
                raise AssertionError("evidence recovery reached numeric code")

            recovered = run_synthetic_warning_diagnostic_transaction(
                paths=paths,
                dataset=_dataset(),
                policy=POLICY,
                runtime_identity=_runtime_identity(),
                execution_anchors=_execution_anchors(),
                scaler_factory=forbidden_factory,
                classifier_factory=forbidden_factory,
            )
            self.assertEqual(recovered.action, "finalize_evidence")
            self.assertFalse(recovered.numeric_path_executed)
            self.assertFalse(recovered.classifier_fit_entered)
            self.assertEqual(factory_calls, 0)
            self.assertEqual(paths.final_report.read_bytes(), report_before)
            self.assertEqual(paths.final_report.stat().st_mtime_ns, report_mtime)
            skipped = run_synthetic_warning_diagnostic_transaction(
                paths=paths,
                dataset=_dataset(),
                policy=POLICY,
                runtime_identity=_runtime_identity(),
                execution_anchors=_execution_anchors(),
                scaler_factory=forbidden_factory,
                classifier_factory=forbidden_factory,
            )
            self.assertEqual(skipped.action, "skip")
            self.assertFalse(skipped.numeric_path_executed)
            self.assertEqual(factory_calls, 0)

    def test_post_numeric_anchor_change_preserves_marker_and_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths = WarningDiagnosticPaths.synthetic_fixture(Path(directory))
            checks = 0

            def changed_after_numeric() -> None:
                nonlocal checks
                checks += 1
                if checks == 2:
                    raise WarningDiagnosticError("synthetic execution anchor changed")

            with self.assertRaisesRegex(WarningDiagnosticError, "anchor changed"):
                run_synthetic_warning_diagnostic_transaction(
                    paths=paths,
                    dataset=_dataset(),
                    policy=POLICY,
                    runtime_identity=_runtime_identity(),
                    execution_anchors=_execution_anchors(),
                    assert_unchanged=changed_after_numeric,
                    scaler_factory=_FakeScaler,
                    classifier_factory=_FakeClassifier,
                )
            self.assertTrue(paths.attempt_marker.is_file())
            self.assertFalse(paths.candidate_report.exists())

    def test_symlink_and_unexpected_orphan_states_fail_closed(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as outside:
            paths = WarningDiagnosticPaths.synthetic_fixture(Path(directory))
            paths.bundle_parent.mkdir(parents=True)
            paths.candidate_directory.symlink_to(Path(outside), target_is_directory=True)
            with self.assertRaisesRegex(WarningDiagnosticError, "symlink"):
                inspect_warning_diagnostic_state(
                    paths=paths,
                    execution_anchors=_execution_anchors(),
                    input_anchors_sha256=EXPECTED_INPUT_ANCHORS_SHA256,
                    runtime_identity=_runtime_identity(),
                    require_production_paths=False,
                )

        with TemporaryDirectory() as directory:
            paths = WarningDiagnosticPaths.synthetic_fixture(Path(directory))
            paths.bundle_parent.mkdir(parents=True)
            orphan = paths.bundle_parent / ".warning_diagnostic_v1.orphan"
            orphan.mkdir()
            with self.assertRaisesRegex(WarningDiagnosticError, "orphan"):
                inspect_warning_diagnostic_state(
                    paths=paths,
                    execution_anchors=_execution_anchors(),
                    input_anchors_sha256=EXPECTED_INPUT_ANCHORS_SHA256,
                    runtime_identity=_runtime_identity(),
                    require_production_paths=False,
                )
            self.assertTrue(orphan.is_dir())

    def test_synthetic_and_direct_begin_cannot_touch_real_production_namespace(self) -> None:
        paths = WarningDiagnosticPaths.production(PROJECT_ROOT)
        targets = (
            paths.candidate_directory,
            paths.final_directory,
            paths.tracked_evidence,
        )
        before = tuple(path.exists() or path.is_symlink() for path in targets)
        with self.assertRaisesRegex(WarningDiagnosticError, "production project root"):
            run_synthetic_warning_diagnostic_transaction(
                paths=WarningDiagnosticPaths.synthetic_fixture(PROJECT_ROOT),
                dataset=_dataset(),
                policy=POLICY,
                runtime_identity=_runtime_identity(),
                execution_anchors=_execution_anchors(),
                scaler_factory=_FakeScaler,
                classifier_factory=_FakeClassifier,
            )
        with self.assertRaisesRegex(WarningDiagnosticError, "authorization differs"):
            diagnostic._begin_warning_diagnostic_attempt(
                paths=paths,
                contract_sha256=diagnostic.EXPECTED_CONTRACT_SHA256,
                execution_anchors=_execution_anchors(),
                input_anchors_sha256=EXPECTED_INPUT_ANCHORS_SHA256,
                require_production_paths=True,
                _authorization=object(),
            )
        after = tuple(path.exists() or path.is_symlink() for path in targets)
        self.assertEqual(after, before)

    def test_forged_or_replaced_production_context_fails_before_marker(self) -> None:
        original = _dataset()
        forged = _dataset()
        forged.train.hidden_states[0, 0, 0] += 10.0
        for dataset in (original, forged):
            dataset.train.hidden_states.setflags(write=False)
            dataset.train.labels.setflags(write=False)
            dataset.validation.hidden_states.setflags(write=False)
            dataset.validation.labels.setflags(write=False)
        snapshot = ImmutableFileSnapshot(1, 1, 0o600, 1, 1, "0" * 64)
        base = WarningDiagnosticContext(
            dataset=original,
            dataset_fingerprint=diagnostic._dataset_fingerprint(original),
            contract={},
            runtime_identity={},
            execution_anchors={},
            input_anchors_sha256=EXPECTED_INPUT_ANCHORS_SHA256,
            v1_marker_snapshot=snapshot,
            v1_failure_evidence_snapshot=snapshot,
            _authorization=diagnostic._ProductionContextAuthorization(
                diagnostic._dataset_fingerprint(original)
            ),
        )
        production_paths = WarningDiagnosticPaths.production(PROJECT_ROOT)
        before = tuple(
            path.exists() or path.is_symlink()
            for path in (
                production_paths.candidate_directory,
                production_paths.final_directory,
                production_paths.tracked_evidence,
            )
        )
        forged_fingerprint = diagnostic._dataset_fingerprint(forged)
        with self.assertRaisesRegex(WarningDiagnosticError, "binding differs"):
            run_production_warning_diagnostic_transaction(
                replace(
                    base,
                    dataset=forged,
                    dataset_fingerprint=forged_fingerprint,
                ),
                project_root=PROJECT_ROOT,
            )
        with self.assertRaisesRegex(WarningDiagnosticError, "not authorized"):
            run_production_warning_diagnostic_transaction(
                replace(base, _authorization=object()), project_root=PROJECT_ROOT
            )
        after = tuple(
            path.exists() or path.is_symlink()
            for path in (
                production_paths.candidate_directory,
                production_paths.final_directory,
                production_paths.tracked_evidence,
            )
        )
        self.assertEqual(after, before)

    @unittest.skipUnless(sys.platform == "darwin", "frozen runtime is Darwin")
    def test_exclusive_directory_publish_never_replaces_competing_final(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate"
            final = root / "final"
            candidate.mkdir()
            final.mkdir()
            (candidate / "candidate.txt").write_text("candidate", encoding="utf-8")
            with self.assertRaisesRegex(WarningDiagnosticError, "competing final"):
                diagnostic._rename_directory_no_replace(candidate, final)
            self.assertEqual(
                (candidate / "candidate.txt").read_text(encoding="utf-8"),
                "candidate",
            )
            self.assertEqual(list(final.iterdir()), [])

    def test_forged_warning_and_raw_result_keys_are_rejected(self) -> None:
        marker_reference = {
            "file_sha256": "a" * 64,
            "relative_path": diagnostic.DIAGNOSTIC_MARKER_RELATIVE_PATH,
            "semantic_sha256": "b" * 64,
            "status": diagnostic.ATTEMPT_STATUS,
        }
        warning_value = {
            "category": "builtins.RuntimeWarning",
            "message_exact": "forged warning",
            "message_sha256": "0" * 64,
            "operation": "classifier_fit",
            "sanitized_trace": [
                {
                    "function": "test",
                    "line": 1,
                    "path_normalized": "tests/synthetic.py",
                }
            ],
            "source_line": 1,
            "source_path_normalized": "tests/synthetic.py",
        }
        with self.assertRaises(WarningDiagnosticError):
            build_warning_diagnostic_local_report(
                marker_reference=marker_reference,
                outcome={"kind": "warning-captured", "warning": warning_value},
                execution_anchors=_execution_anchors(),
                input_anchors_sha256=EXPECTED_INPUT_ANCHORS_SHA256,
                runtime_identity=_runtime_identity(),
            )
        raw_outcome = {
            "kind": "warning-not-reproduced",
            "predictions": [0, 1],
        }
        with self.assertRaises(WarningDiagnosticError):
            build_warning_diagnostic_local_report(
                marker_reference=marker_reference,
                outcome=raw_outcome,
                execution_anchors=_execution_anchors(),
                input_anchors_sha256=EXPECTED_INPUT_ANCHORS_SHA256,
                runtime_identity=_runtime_identity(),
            )

    def test_source_has_no_metric_selection_test_or_network_surface(self) -> None:
        source = (PROJECT_ROOT / diagnostic.IMPLEMENTATION_RELATIVE_PATHS[1]).read_text(
            encoding="utf-8"
        )
        for forbidden in (
            "compute_binary_metrics",
            "select_candidate_index",
            "strict_replay_probe_training",
            "requests.",
            "urllib.",
            "socket.",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
