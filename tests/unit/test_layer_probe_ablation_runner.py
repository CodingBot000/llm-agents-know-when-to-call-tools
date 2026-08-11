from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import warnings

try:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from agent_tool_reliability.models import layer_probe_ablation as ablation
    from agent_tool_reliability.models import probe_training_v2 as probe
except ModuleNotFoundError as error:  # root lock intentionally excludes probe stack
    raise unittest.SkipTest("requires the locked environments/probe_v2 runtime") from error


def synthetic_policy(hidden_size: int = 8) -> ablation.LayerProbeAblationPolicy:
    return ablation.LayerProbeAblationPolicy(
        source_row_count=36,
        layer_count=29,
        hidden_size=hidden_size,
        development_smoke_assigned_count=0,
        development_smoke_binary_count=0,
        train_assigned_count=24,
        train_binary_count=24,
        train_label_zero_count=12,
        train_label_one_count=12,
        validation_assigned_count=12,
        validation_binary_count=12,
        validation_label_zero_count=6,
        validation_label_one_count=6,
        unresolved_null_count=0,
    )


def _split(
    name: str,
    labels: np.ndarray,
    hidden_states: np.ndarray,
    *,
    task_offset: int,
) -> probe.ProbeSplitData:
    count = len(labels)
    return probe.ProbeSplitData(
        name=name,
        hidden_states=hidden_states,
        labels=labels,
        task_ids=tuple(range(task_offset, task_offset + count)),
        categories=("synthetic",) * count,
        environments=("unit",) * count,
        difficulties=("fixed",) * count,
        assigned_count=count,
        assigned_group_counts=(),
    )


def synthetic_dataset(
    policy: ablation.LayerProbeAblationPolicy,
    *,
    seed: int = 17,
) -> probe.ProbeDataset:
    rng = np.random.default_rng(seed)
    train_labels = np.asarray([0, 1] * (policy.train_binary_count // 2), dtype=np.int64)
    validation_labels = np.asarray(
        [0, 1] * (policy.validation_binary_count // 2), dtype=np.int64
    )
    train = rng.normal(
        size=(policy.train_binary_count, policy.layer_count, policy.hidden_size)
    ).astype(np.float32)
    validation = rng.normal(
        size=(policy.validation_binary_count, policy.layer_count, policy.hidden_size)
    ).astype(np.float32)
    for values, labels in ((train, train_labels), (validation, validation_labels)):
        sign = labels.astype(np.float32) * 2.0 - 1.0
        values[:, 14, 0] += 4.0 * sign
        values[:, 28, min(1, policy.hidden_size - 1)] += 3.0 * sign
    return probe.ProbeDataset(
        train=_split("train", train_labels, train, task_offset=1),
        validation=_split(
            "validation", validation_labels, validation, task_offset=10_001
        ),
        source_row_count=policy.source_row_count,
        excluded_development_smoke_count=policy.development_smoke_assigned_count,
        unresolved_null_count=policy.unresolved_null_count,
    )


class LayerProbeAblationRunnerTests(unittest.TestCase):
    def test_protocol_has_only_two_fixed_representations_and_sixteen_tensors(self) -> None:
        self.assertEqual(
            [item.representation_id for item in ablation.REPRESENTATIONS],
            ["middle_hidden_tuple_index_14", "last_hidden_tuple_index_28"],
        )
        self.assertEqual(
            [item.tuple_index for item in ablation.REPRESENTATIONS], [14, 28]
        )
        self.assertEqual(len(ablation.CHECKPOINT_TENSOR_KEYS), 16)
        self.assertEqual(ablation.CLASSIFIER_C, 0.0001)
        value = ablation.contract.verify_contract_file()
        ablation._validate_production_policy_against_contract(value)

    def test_layer_selection_is_exact_float64_and_contiguous(self) -> None:
        policy = synthetic_policy()
        dataset = synthetic_dataset(policy)
        selected = ablation._select_layer_features(
            dataset.train, ablation.REPRESENTATIONS[0], policy
        )
        self.assertEqual(selected.dtype, np.float64)
        self.assertTrue(selected.flags.c_contiguous)
        np.testing.assert_array_equal(
            selected,
            dataset.train.hidden_states[:, 14, :].astype(np.float64),
        )

    def test_fit_uses_two_fresh_scalers_and_fixed_classifiers(self) -> None:
        policy = synthetic_policy(hidden_size=16)
        dataset = synthetic_dataset(policy)
        scalers: list[StandardScaler] = []
        classifiers: list[LogisticRegression] = []
        classifier_arguments: list[dict[str, object]] = []

        def scaler_factory(**kwargs: object) -> StandardScaler:
            value = StandardScaler(**kwargs)
            scalers.append(value)
            return value

        def classifier_factory(**kwargs: object) -> LogisticRegression:
            classifier_arguments.append(dict(kwargs))
            value = LogisticRegression(**kwargs)
            classifiers.append(value)
            return value

        run = ablation.fit_layer_probes(
            dataset,
            policy=policy,
            scaler_factory=scaler_factory,
            classifier_factory=classifier_factory,
        )
        self.assertEqual(len(scalers), 2)
        self.assertEqual(len(classifiers), 2)
        self.assertIsNot(scalers[0], scalers[1])
        self.assertIsNot(classifiers[0], classifiers[1])
        self.assertEqual(
            [item.representation for item in run.layers],
            list(ablation.REPRESENTATIONS),
        )
        for arguments in classifier_arguments:
            self.assertEqual(
                arguments,
                {
                    "C": 0.0001,
                    "l1_ratio": 0.0,
                    "dual": False,
                    "tol": 1e-6,
                    "fit_intercept": True,
                    "class_weight": None,
                    "solver": "lbfgs",
                    "max_iter": 5000,
                    "warm_start": False,
                },
            )
        metrics = ablation.representation_metrics(run)
        self.assertEqual(len(metrics), 2)
        self.assertTrue(all(item["validation_auroc_raw"] > 0.8 for item in metrics))
        self.assertNotIn("winner", str(metrics).lower())

    def test_fit_rejects_nonfinite_warning_and_reused_estimator(self) -> None:
        policy = synthetic_policy()
        dataset = synthetic_dataset(policy)
        forged = deepcopy(dataset)
        forged.train.hidden_states[0, 14, 0] = np.nan
        with self.assertRaisesRegex(
            ablation.LayerProbeAblationError, "non-finite"
        ):
            ablation.fit_layer_probes(forged, policy=policy)

        def warning_scaler(**kwargs: object) -> StandardScaler:
            warnings.warn("synthetic warning", RuntimeWarning)
            return StandardScaler(**kwargs)

        with self.assertRaisesRegex(
            ablation.LayerProbeAblationError, "fatal RuntimeWarning"
        ):
            ablation.fit_layer_probes(
                synthetic_dataset(policy),
                policy=policy,
                scaler_factory=warning_scaler,
            )

        shared = StandardScaler(copy=True, with_mean=True, with_std=True)
        with self.assertRaisesRegex(
            ablation.LayerProbeAblationError, "reused an estimator"
        ):
            ablation.fit_layer_probes(
                synthetic_dataset(policy),
                policy=policy,
                scaler_factory=lambda **_kwargs: shared,
            )

    def test_checkpoint_round_trip_and_saved_parameter_replay(self) -> None:
        policy = synthetic_policy(hidden_size=16)
        dataset = synthetic_dataset(policy)
        run = ablation.fit_layer_probes(dataset, policy=policy)
        arrays = ablation.checkpoint_arrays(run)
        self.assertEqual(set(arrays), set(ablation.CHECKPOINT_TENSOR_KEYS))
        replayed = ablation.rebuild_layer_probe_run_without_fit(
            arrays=arrays, dataset=dataset, policy=policy
        )
        self.assertEqual(
            ablation.representation_metrics(replayed),
            ablation.representation_metrics(run),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.safetensors"
            payload = ablation.save_safetensors_bytes(arrays, metadata=None)
            path.write_bytes(payload)
            loaded, semantic = ablation.load_checkpoint(path, policy)
            self.assertEqual(set(loaded), set(arrays))
            self.assertEqual(semantic, ablation.checkpoint_semantic_sha256(arrays))

        forged = dict(arrays)
        forged.pop(next(iter(forged)))
        with self.assertRaisesRegex(
            ablation.LayerProbeAblationError, "exactly 16"
        ):
            ablation.rebuild_layer_probe_run_without_fit(
                arrays=forged, dataset=dataset, policy=policy
            )

    def test_full_2048_feature_dimension_is_exercised_synthetically(self) -> None:
        policy = synthetic_policy(hidden_size=2_048)
        dataset = synthetic_dataset(policy)
        run = ablation.fit_layer_probes(dataset, policy=policy)
        self.assertEqual(
            [len(item.coefficients) for item in run.layers], [2_048, 2_048]
        )
        self.assertEqual(len(ablation.checkpoint_arrays(run)), 16)


if __name__ == "__main__":
    unittest.main()
