from __future__ import annotations

import contextlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

try:
    from agent_tool_reliability.evaluation import layer_probe_ablation_contract as contract
    from agent_tool_reliability.evaluation import unified_eval_harness as raw_free
    from agent_tool_reliability.models import layer_probe_ablation as ablation
    from tests.unit.test_layer_probe_ablation_runner import (
        synthetic_dataset,
        synthetic_policy,
    )
    from scripts import run_layer_probe_ablation as cli
except ModuleNotFoundError as error:  # root lock intentionally excludes probe stack
    raise unittest.SkipTest("requires the locked environments/probe_v2 runtime") from error


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/run_layer_probe_ablation.py"


def synthetic_context() -> ablation.LayerProbeExecutionContext:
    value = contract.verify_contract_file()
    return ablation.LayerProbeExecutionContext(
        contract_value=value,
        runtime_identity={"synthetic_runtime": "unit-test-only"},
        execution_provenance={"synthetic_provenance": "unit-test-only"},
    )


class LayerProbeAblationTransactionTests(unittest.TestCase):
    def test_marker_precedes_data_and_full_lifecycle_is_replayable(self) -> None:
        policy = synthetic_policy(hidden_size=16)
        dataset = synthetic_dataset(policy)
        with tempfile.TemporaryDirectory() as directory:
            paths = ablation.LayerProbeArtifactPaths.synthetic(Path(directory))
            observations: list[str] = []

            def loader():
                self.assertTrue(paths.attempt_marker.is_file())
                marker = json.loads(paths.attempt_marker.read_text(encoding="utf-8"))
                self.assertEqual(marker["status"], "numeric_boundary_armed")
                observations.append("loaded-after-marker")
                return dataset

            result = ablation.run_synthetic_ablation_transaction(
                paths=paths,
                context=synthetic_context(),
                dataset_loader=loader,
                policy=policy,
            )
            self.assertEqual(result.action, "run")
            self.assertTrue(result.fit_performed)
            self.assertTrue(result.strict_replay_performed)
            self.assertEqual(observations, ["loaded-after-marker"])
            self.assertFalse(paths.candidate_bundle.exists())
            self.assertEqual(
                {item.name for item in paths.final_bundle.iterdir()},
                {
                    ablation.ATTEMPT_FILE_NAME,
                    ablation.CHECKPOINT_FILE_NAME,
                    ablation.REPORT_FILE_NAME,
                },
            )
            self.assertTrue(paths.tracked_evidence.is_file())
            evidence = json.loads(paths.tracked_evidence.read_text(encoding="utf-8"))
            raw_free._scan_raw_free(evidence)
            self.assertEqual(len(evidence["representation_metrics"]), 2)
            self.assertFalse(
                evidence["boundaries"][
                    "representation_or_hyperparameter_winner_selected"
                ]
            )
            verified = ablation.verify_evidence_structural(
                paths=paths, policy=policy, require_production=False
            )
            replayed = ablation.strict_replay(
                paths=paths,
                dataset=dataset,
                policy=policy,
                require_production=False,
            )
            self.assertEqual(verified.bundle, replayed)

            def forbidden_loader():
                raise AssertionError("skip must not load data")

            skipped = ablation.run_synthetic_ablation_transaction(
                paths=paths,
                context=synthetic_context(),
                dataset_loader=forbidden_loader,
                policy=policy,
                fit_function=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    AssertionError("skip must not fit")
                ),
            )
            self.assertEqual(skipped.action, "skip")
            self.assertFalse(skipped.fit_performed)
            self.assertFalse(skipped.strict_replay_performed)

    def test_final_without_evidence_recovers_without_data_or_score(self) -> None:
        policy = synthetic_policy(hidden_size=8)
        dataset = synthetic_dataset(policy)
        with tempfile.TemporaryDirectory() as directory:
            paths = ablation.LayerProbeArtifactPaths.synthetic(Path(directory))
            first = ablation.run_synthetic_ablation_transaction(
                paths=paths,
                context=synthetic_context(),
                dataset_loader=lambda: dataset,
                policy=policy,
            )
            self.assertEqual(first.action, "run")
            paths.tracked_evidence.unlink()

            def forbidden_loader():
                raise AssertionError("evidence recovery must not load data")

            recovered = ablation.run_synthetic_ablation_transaction(
                paths=paths,
                context=synthetic_context(),
                dataset_loader=forbidden_loader,
                policy=policy,
                fit_function=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    AssertionError("evidence recovery must not fit")
                ),
            )
            self.assertEqual(recovered.action, "finalize_evidence")
            self.assertFalse(recovered.fit_performed)
            self.assertFalse(recovered.strict_replay_performed)
            self.assertTrue(paths.tracked_evidence.is_file())

    def test_failure_after_marker_is_preserved_and_blocks_retry(self) -> None:
        policy = synthetic_policy(hidden_size=8)
        dataset = synthetic_dataset(policy)
        with tempfile.TemporaryDirectory() as directory:
            paths = ablation.LayerProbeArtifactPaths.synthetic(Path(directory))

            def fail(*_args, **_kwargs):
                raise RuntimeError("synthetic crash")

            with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
                ablation.run_synthetic_ablation_transaction(
                    paths=paths,
                    context=synthetic_context(),
                    dataset_loader=lambda: dataset,
                    policy=policy,
                    fit_function=fail,
                )
            self.assertTrue(paths.attempt_marker.is_file())
            self.assertTrue(paths.candidate_bundle.is_dir())
            with self.assertRaisesRegex(
                ablation.LayerProbeAblationError, "blocks same-version retry"
            ):
                ablation.run_synthetic_ablation_transaction(
                    paths=paths,
                    context=synthetic_context(),
                    dataset_loader=lambda: dataset,
                    policy=policy,
                )

    def test_fatal_fit_warning_after_marker_also_blocks_retry(self) -> None:
        policy = synthetic_policy(hidden_size=8)
        dataset = synthetic_dataset(policy)
        with tempfile.TemporaryDirectory() as directory:
            paths = ablation.LayerProbeArtifactPaths.synthetic(Path(directory))

            def warning_fit(observed, *, policy):
                def warning_scaler(**kwargs):
                    warnings.warn("synthetic fit warning", RuntimeWarning)
                    return ablation.StandardScaler(**kwargs)

                return ablation.fit_layer_probes(
                    observed,
                    policy=policy,
                    scaler_factory=warning_scaler,
                )

            with self.assertRaisesRegex(
                ablation.LayerProbeAblationError, "fatal RuntimeWarning"
            ):
                ablation.run_synthetic_ablation_transaction(
                    paths=paths,
                    context=synthetic_context(),
                    dataset_loader=lambda: dataset,
                    policy=policy,
                    fit_function=warning_fit,
                )
            self.assertTrue(paths.attempt_marker.is_file())
            with self.assertRaisesRegex(
                ablation.LayerProbeAblationError, "blocks same-version retry"
            ):
                ablation.inspect_resume_state(
                    paths=paths,
                    policy=policy,
                    require_production=False,
                )


class LayerProbeAblationCliTests(unittest.TestCase):
    def test_fresh_cli_import_does_not_load_numeric_stack(self) -> None:
        code = f"""
import importlib.util, json, sys
p={str(SCRIPT)!r}
s=importlib.util.spec_from_file_location('isolated_layer_ablation_cli', p)
m=importlib.util.module_from_spec(s)
sys.modules[s.name]=m
s.loader.exec_module(m)
print(json.dumps({{name: name in sys.modules for name in (
    'numpy', 'safetensors', 'sklearn', 'scipy'
)}}))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            json.loads(result.stdout),
            {
                "numpy": False,
                "safetensors": False,
                "sklearn": False,
                "scipy": False,
            },
        )

    def test_environment_and_confirmation_gates_precede_api_loader(self) -> None:
        loaded = False

        def loader():
            nonlocal loaded
            loaded = True
            raise AssertionError("loader must remain gated")

        missing = dict(os.environ)
        missing.pop("PYTHONHASHSEED", None)
        with mock.patch.dict(os.environ, missing, clear=True):
            with self.assertRaises(SystemExit):
                cli.main(["verify-input", "--offline"], api_loader=loader)
        self.assertFalse(loaded)
        with mock.patch.dict(
            os.environ, cli.REQUIRED_PROCESS_ENVIRONMENT, clear=True
        ):
            with self.assertRaises(SystemExit):
                cli.main(["run", "--offline"], api_loader=loader)
        self.assertFalse(loaded)

    def test_verify_input_summary_is_metadata_only(self) -> None:
        api = SimpleNamespace(
            artifact_namespace="synthetic",
            error=ablation.LayerProbeAblationError,
            verify_input=lambda _root: {
                "contract_file_sha256": "a" * 64,
                "contract_semantic_sha256": "b" * 64,
                "execution_provenance": {"runner_commit_sha": "c" * 40},
                "resume_action": "start",
                "runtime_identity": {},
            },
        )
        output = StringIO()
        with mock.patch.dict(
            os.environ, cli.REQUIRED_PROCESS_ENVIRONMENT, clear=True
        ), contextlib.redirect_stdout(output):
            result = cli.main(
                ["verify-input", "--offline"], api_loader=lambda: api
            )
        self.assertEqual(result, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["action"], "verified-input-metadata-only")
        self.assertEqual(payload["resume_action"], "start")
        self.assertFalse(payload["feature_tensor_decoded"])
        self.assertFalse(payload["fit_performed"])
        self.assertFalse(payload["metric_evaluation_performed"])
        self.assertFalse(payload["strict_replay_performed"])


if __name__ == "__main__":
    unittest.main()
