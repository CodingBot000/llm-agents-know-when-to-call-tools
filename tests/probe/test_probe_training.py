from __future__ import annotations

from decimal import Decimal
from importlib import metadata
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np


SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


try:
    SKLEARN_1_9_AVAILABLE = metadata.version("scikit-learn") == "1.9.0"
except metadata.PackageNotFoundError:
    SKLEARN_1_9_AVAILABLE = False

if SKLEARN_1_9_AVAILABLE:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from agent_tool_reliability.models.probe_training import (
        CLASSIFIER_MAX_ITER,
        C_CANDIDATES,
        AssignedGroupCount,
        CandidateScore,
        ProbeCandidateFailureError,
        ProbeDataset,
        ProbeSplitData,
        ProbeTrainingDataError,
        compute_binary_metrics,
        fit_probe_candidates,
        flatten_hidden_states,
        quantize_metric_q12,
        select_candidate_index,
        validate_probe_runtime_environment,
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
            task_id_offset=0,
        ),
        validation=_split(
            "validation",
            validation_values,
            np.asarray([0, 0, 1, 1], dtype=np.int64),
            task_id_offset=100,
        ),
        source_row_count=12,
        excluded_development_smoke_count=0,
        unresolved_null_count=0,
    )


def _score(
    index: int,
    *,
    auroc: float = 0.5,
    log_loss: float = 0.7,
) -> CandidateScore:
    return CandidateScore(
        candidate_index=index,
        c=C_CANDIDATES[index],
        validation_auroc=auroc,
        validation_log_loss=log_loss,
    )


@unittest.skipUnless(
    SKLEARN_1_9_AVAILABLE,
    "run in the exact environments/probe scikit-learn 1.9.0 environment",
)
class ProbeTrainingSyntheticTests(unittest.TestCase):
    """No test reads or fits the frozen 900-row production handoff."""

    def test_exact_isolated_sklearn_version_is_active(self) -> None:
        self.assertEqual(metadata.version("scikit-learn"), "1.9.0")
        runtime = validate_probe_runtime_environment()
        self.assertEqual(runtime["packages"]["scikit-learn"], "1.9.0")
        changed = dict(runtime["environment"])
        changed["OMP_NUM_THREADS"] = "2"
        with self.assertRaisesRegex(
            ProbeTrainingDataError, "OMP_NUM_THREADS"
        ):
            validate_probe_runtime_environment(changed)

    def test_durable_callback_runs_once_before_scaler_fit(self) -> None:
        marker: list[str] = []

        class GuardedScaler(StandardScaler):
            def fit_transform(
                self, features: object, labels: object | None = None
            ) -> object:
                if marker != ["durable"]:
                    raise AssertionError("scaler fit preceded durable marker")
                return super().fit_transform(features, labels)

        fit_probe_candidates(
            _synthetic_dataset(),
            scaler_factory=GuardedScaler,
            before_first_fit=lambda: marker.append("durable"),
        )
        self.assertEqual(marker, ["durable"])

    def test_q12_uses_shortest_float_string_and_half_even(self) -> None:
        self.assertEqual(
            quantize_metric_q12(0.1234567890125), Decimal("0.123456789012")
        )
        self.assertEqual(
            quantize_metric_q12(0.1234567890135), Decimal("0.123456789014")
        )
        self.assertEqual(quantize_metric_q12(1.0), Decimal("1.000000000000"))
        with self.assertRaises(ProbeCandidateFailureError):
            quantize_metric_q12(float("nan"))
        with self.assertRaises(ProbeCandidateFailureError):
            quantize_metric_q12(Decimal("0.5"))  # type: ignore[arg-type]

    def test_exact_probability_half_tie_is_positive_class(self) -> None:
        metrics = compute_binary_metrics(
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([0.0, 0.0], dtype=np.float64),
            np.asarray([0.5, 0.5], dtype=np.float64),
            assigned_count=2,
        )
        self.assertEqual(
            (
                metrics.confusion_tn,
                metrics.confusion_fp,
                metrics.confusion_fn,
                metrics.confusion_tp,
            ),
            (0, 1, 0, 1),
        )
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.auroc, 0.5)

    def test_one_class_auroc_and_zero_denominators_are_null(self) -> None:
        metrics = compute_binary_metrics(
            np.asarray([1, 1], dtype=np.int64),
            np.asarray([0.0, 1.0], dtype=np.float64),
            np.asarray([0.5, 0.75], dtype=np.float64),
            assigned_count=2,
        )
        reasons = dict(metrics.undefined_reasons)
        self.assertIsNone(metrics.auroc)
        self.assertEqual(reasons["auroc"], "undefined-one-class-subgroup")
        self.assertIsNone(metrics.specificity)
        self.assertEqual(
            reasons["specificity"], "undefined-zero-denominator"
        )
        self.assertIsNone(metrics.balanced_accuracy)

    def test_selection_total_order_and_execution_order_are_fixed(self) -> None:
        tied = tuple(_score(index) for index in range(6))
        self.assertEqual(select_candidate_index(tied), 5)

        auc_winner = list(tied)
        auc_winner[3] = _score(3, auroc=0.500000000001, log_loss=9.0)
        self.assertEqual(select_candidate_index(auc_winner), 3)

        loss_winner = list(tied)
        loss_winner[1] = _score(1, log_loss=0.699999999999)
        self.assertEqual(select_candidate_index(loss_winner), 1)

        wrong_order = list(tied)
        wrong_order[0], wrong_order[1] = wrong_order[1], wrong_order[0]
        with self.assertRaisesRegex(
            ProbeCandidateFailureError, "execution order"
        ):
            select_candidate_index(wrong_order)

    def test_validation_perturbation_cannot_change_scaler_or_candidates(self) -> None:
        original = _synthetic_dataset()
        perturbation = np.asarray(
            [
                [[1_000_000.0, -500_000.0, 250_000.0]],
                [[-750_000.0, 125_000.0, 875_000.0]],
                [[500_000.0, 900_000.0, -625_000.0]],
                [[-250_000.0, -800_000.0, 375_000.0]],
            ],
            dtype=np.float32,
        )
        changed = _synthetic_dataset(
            validation_values=original.validation.hidden_states + perturbation
        )
        first = fit_probe_candidates(original)
        second = fit_probe_candidates(changed)
        np.testing.assert_array_equal(first.scaler_mean, second.scaler_mean)
        np.testing.assert_array_equal(first.scaler_var, second.scaler_var)
        np.testing.assert_array_equal(first.scaler_scale, second.scaler_scale)
        self.assertEqual(first.scaler_n_samples_seen, 8)
        self.assertEqual(second.scaler_n_samples_seen, 8)
        self.assertEqual(tuple(item.c for item in first.candidates), C_CANDIDATES)
        for left, right in zip(first.candidates, second.candidates, strict=True):
            np.testing.assert_array_equal(left.coefficients, right.coefficients)
            self.assertEqual(left.intercept, right.intercept)

    def test_flatten_is_layer_major_c_order_even_for_strided_input(self) -> None:
        base = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        strided = base[:, :, ::-1]
        self.assertFalse(strided.flags.c_contiguous)
        flattened = flatten_hidden_states(strided)
        self.assertEqual(flattened.dtype, np.float64)
        self.assertTrue(flattened.flags.c_contiguous)
        np.testing.assert_array_equal(
            flattened,
            np.asarray(
                [[2, 1, 0, 5, 4, 3], [8, 7, 6, 11, 10, 9]],
                dtype=np.float64,
            ),
        )
        with self.assertRaises(ProbeTrainingDataError):
            flatten_hidden_states(strided.astype(np.float64))

    def test_one_scaler_and_six_fresh_classifier_instances_are_used(self) -> None:
        classifiers: list[LogisticRegression] = []
        scalers: list[StandardScaler] = []

        def classifier_factory(**kwargs: object) -> LogisticRegression:
            instance = LogisticRegression(**kwargs)
            classifiers.append(instance)
            return instance

        def scaler_factory(**kwargs: object) -> StandardScaler:
            instance = StandardScaler(**kwargs)
            scalers.append(instance)
            return instance

        result = fit_probe_candidates(
            _synthetic_dataset(),
            scaler_factory=scaler_factory,
            classifier_factory=classifier_factory,
        )
        self.assertEqual(len(scalers), 1)
        self.assertEqual(len(classifiers), 6)
        self.assertEqual(len({id(item) for item in classifiers}), 6)
        self.assertEqual(tuple(item.c for item in result.candidates), C_CANDIDATES)

    def test_any_runtime_warning_aborts_the_whole_run(self) -> None:
        class WarningScaler(StandardScaler):
            def fit_transform(
                self, values: np.ndarray, labels: np.ndarray | None = None
            ) -> np.ndarray:
                warnings.warn("synthetic scaler warning", RuntimeWarning)
                return super().fit_transform(values, labels)

        with self.assertRaisesRegex(
            ProbeCandidateFailureError, "fatal RuntimeWarning"
        ):
            fit_probe_candidates(
                _synthetic_dataset(), scaler_factory=WarningScaler
            )

    def test_n_iter_equal_to_max_iter_aborts_the_whole_run(self) -> None:
        class ForcedNonconvergence:
            def __init__(self, **kwargs: object) -> None:
                self.delegate = LogisticRegression(**kwargs)

            def fit(self, values: np.ndarray, labels: np.ndarray) -> "ForcedNonconvergence":
                self.delegate.fit(values, labels)
                self.classes_ = self.delegate.classes_
                self.coef_ = self.delegate.coef_
                self.intercept_ = self.delegate.intercept_
                self.n_iter_ = np.asarray([CLASSIFIER_MAX_ITER], dtype=np.int32)
                return self

            def decision_function(self, values: np.ndarray) -> np.ndarray:
                return self.delegate.decision_function(values)

            def predict_proba(self, values: np.ndarray) -> np.ndarray:
                return self.delegate.predict_proba(values)

        with self.assertRaisesRegex(
            ProbeCandidateFailureError, "did not converge before max_iter"
        ):
            fit_probe_candidates(
                _synthetic_dataset(), classifier_factory=ForcedNonconvergence
            )


if __name__ == "__main__":
    unittest.main()
