from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib import metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/train_probe.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("phase1h_train_probe_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load Phase 1-H training CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()
EXACT_ENV = dict(CLI.REQUIRED_PROCESS_ENVIRONMENT)


def _fake_bundle() -> SimpleNamespace:
    return SimpleNamespace(
        checkpoint_semantic_sha256="1" * 64,
        checkpoint_sha256="2" * 64,
        checkpoint_size_bytes=100,
        report_semantic_sha256="3" * 64,
        report_sha256="4" * 64,
        report_size_bytes=200,
        selected_c=0.01,
        selected_candidate_index=2,
    )


def _fake_session() -> tuple[object, object]:
    bundle = _fake_bundle()
    evidence = SimpleNamespace(
        file_sha256="5" * 64,
        semantic_sha256="6" * 64,
        size_bytes=300,
        bundle=bundle,
    )
    calls: list[str] = []

    def record(name: str, result: object):
        def operation(*args: object, **kwargs: object) -> object:
            calls.append(name)
            return result

        return operation

    api = SimpleNamespace(
        ARTIFACT_NAMESPACE="project_independent_validation_v1",
        assert_anchors=record("assert", None),
        run_production_transaction=record(
            "train",
            SimpleNamespace(
                action="run",
                bundle=bundle,
                evidence=evidence,
                fit_performed=True,
            ),
        ),
        verify_bundle=record("verify-bundle", bundle),
        verify_evidence_structural=record("verify-structural", evidence),
        verify_evidence_strict=record("verify-strict", evidence),
        production_policy=object(),
    )
    context = SimpleNamespace(
        dataset=SimpleNamespace(
            source_row_count=12,
            train=SimpleNamespace(labels=[0] * 8),
            validation=SimpleNamespace(labels=[0] * 4),
        ),
        runtime={"synthetic": True},
    )
    session = CLI.ProbeTrainingCliSession(
        api=api,
        context=context,
        anchors={"contract_sha256": "7" * 64, "files_sha256": "8" * 64},
        paths=object(),
    )
    return session, calls


class ProbeTrainingCliBoundaryTests(unittest.TestCase):
    def test_module_import_is_stdlib_only_before_environment_validation(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_cli', {str(SCRIPT_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{'numpy': 'numpy' in sys.modules, 'sklearn': 'sklearn' in sys.modules}}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), {"numpy": False, "sklearn": False})

    def test_every_command_requires_offline_before_environment_or_core(self) -> None:
        for command in CLI.COMMANDS:
            with self.subTest(command=command):
                argv = [command]
                if command == "train":
                    argv.append("--confirm-training")
                completed = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), *argv],
                    cwd=PROJECT_ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                    env={},
                )
                self.assertEqual(completed.returncode, 2)
                self.assertIn("requires --offline", completed.stderr)
                self.assertNotIn("numpy", completed.stderr.lower())

    def test_missing_or_wrong_environment_fails_before_lazy_loader(self) -> None:
        for mode in ("missing", "wrong"):
            with self.subTest(mode=mode):
                environment = dict(EXACT_ENV)
                if mode == "missing":
                    del environment["PYTHONHASHSEED"]
                else:
                    environment["OMP_NUM_THREADS"] = "2"
                loader_calls = 0

                def forbidden_loader() -> object:
                    nonlocal loader_calls
                    loader_calls += 1
                    raise AssertionError("numeric loader must not run")

                with patch.dict(os.environ, environment, clear=True), self.assertRaises(
                    SystemExit
                ) as raised, redirect_stderr(io.StringIO()):
                    CLI.main(
                        ["verify-input", "--offline"], api_loader=forbidden_loader
                    )
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(loader_calls, 0)

    def test_train_confirmation_and_no_path_override_are_fail_closed(self) -> None:
        with patch.dict(os.environ, EXACT_ENV, clear=True), self.assertRaises(
            SystemExit
        ), redirect_stderr(io.StringIO()):
            CLI.main(["train", "--offline"], api_loader=lambda: None)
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
            env=EXACT_ENV,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("unrecognized arguments", completed.stderr)

    def test_four_commands_have_exact_nonoverlapping_dispatch(self) -> None:
        expected = {
            "verify-input": {"assert", "action:verified-input"},
            "train": {"assert", "train", "action:run"},
            "verify": {
                "assert",
                "verify-bundle",
                "verify-structural",
                "action:verified-structural",
            },
            "strict-replay": {
                "assert",
                "verify-strict",
                "action:verified-strict-no-fit-replay",
            },
        }
        for command, required in expected.items():
            with self.subTest(command=command):
                session, calls = _fake_session()
                summary = CLI._dispatch(command, session)
                observed = set(calls) | {f"action:{summary['action']}"}
                self.assertTrue(required.issubset(observed))
                self.assertFalse(summary["official_test_rows_accessed"])
                self.assertFalse(summary["final_refit_performed"])
                if command != "train":
                    self.assertFalse(summary["probe_fit_performed"])
                if command == "verify":
                    self.assertNotIn("verify-strict", calls)
                    self.assertFalse(summary["prediction_replay_performed"])
                if command == "strict-replay":
                    self.assertNotIn("verify-structural", calls)
                    self.assertTrue(summary["prediction_replay_performed"])

    def test_main_prints_one_fixed_json_summary_after_injected_validation(self) -> None:
        session, _ = _fake_session()
        output = io.StringIO()
        api = session.api
        with patch.dict(os.environ, EXACT_ENV, clear=True), redirect_stdout(output):
            exit_code = CLI.main(
                ["verify-input", "--offline"],
                api_loader=lambda: api,
                session_factory=lambda loaded: session,
            )
        self.assertEqual(exit_code, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(
            set(summary),
            {
                "action",
                "artifact_namespace",
                "command",
                "contract_sha256",
                "execution_files_sha256",
                "final_refit_performed",
                "metric_evaluation_performed",
                "official_test_rows_accessed",
                "offline",
                "phase1g_root_strict_verify_is_external_prerequisite",
                "prediction_replay_performed",
                "probe_fit_performed",
                "source_row_count",
                "status",
                "train_binary_count",
                "validation_binary_count",
            },
        )
        self.assertEqual(summary["command"], "verify-input")
        self.assertFalse(summary["metric_evaluation_performed"])

    def test_runner_has_no_subprocess_or_official_test_surface(self) -> None:
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("import subprocess", source)
        self.assertNotIn("official_test_path", source)
        self.assertNotIn("--contract", source)
        self.assertNotIn("--output", source)


try:
    PROBE_ENV_AVAILABLE = metadata.version("scikit-learn") == "1.9.0"
except metadata.PackageNotFoundError:
    PROBE_ENV_AVAILABLE = False


@unittest.skipUnless(
    PROBE_ENV_AVAILABLE,
    "synthetic transaction integration runs only in environments/probe",
)
class ProbeTrainingCliSyntheticTransactionTests(unittest.TestCase):
    def test_train_dispatch_runs_temp_transaction_then_strict_resume_without_refit(self) -> None:
        from tests.probe.test_probe_training_artifacts import (
            _synthetic_anchors,
            _synthetic_dataset,
        )
        from agent_tool_reliability.models import probe_training as core
        from agent_tool_reliability.models import probe_training_artifacts as artifacts

        with TemporaryDirectory() as directory:
            paths = artifacts.ProbeTrainingArtifactPaths.production(
                Path(directory).absolute()
            )
            dataset = _synthetic_dataset()
            anchors = _synthetic_anchors()
            policy = artifacts.ProbeTrainingArtifactPolicy(
                feature_count=3,
                train_count=8,
                validation_count=4,
                candidate_count=6,
            )
            fit_count = 0

            def counted_fit(*args: object, **kwargs: object) -> object:
                nonlocal fit_count
                fit_count += 1
                return core.fit_probe_candidates(*args, **kwargs)

            def transaction(context: object, *, project_root: Path) -> object:
                self.assertIs(context.dataset, dataset)  # type: ignore[attr-defined]
                self.assertEqual(project_root, PROJECT_ROOT)
                return artifacts.run_probe_training_transaction(
                    paths=paths,
                    dataset=dataset,
                    anchors=anchors,
                    policy=policy,
                    fit=counted_fit,
                )

            api = SimpleNamespace(
                ARTIFACT_NAMESPACE=artifacts.ARTIFACT_NAMESPACE,
                assert_anchors=lambda *args, **kwargs: None,
                run_production_transaction=transaction,
                production_policy=policy,
            )
            context = SimpleNamespace(dataset=dataset, runtime={"synthetic": True})
            session = CLI.ProbeTrainingCliSession(api, context, anchors, paths)
            first = CLI._dispatch("train", session)
            snapshots = {
                path: (path.read_bytes(), path.stat().st_mtime_ns)
                for path in (
                    paths.final_checkpoint,
                    paths.final_report,
                    paths.tracked_evidence,
                )
            }
            second = CLI._dispatch("train", session)
            self.assertEqual(first["action"], "run")
            self.assertEqual(second["action"], "skip")
            self.assertTrue(first["metric_evaluation_performed"])
            self.assertTrue(second["metric_evaluation_performed"])
            self.assertTrue(first["probe_fit_performed"])
            self.assertFalse(second["probe_fit_performed"])
            self.assertEqual(fit_count, 1)
            self.assertEqual(
                snapshots,
                {
                    path: (path.read_bytes(), path.stat().st_mtime_ns)
                    for path in snapshots
                },
            )


if __name__ == "__main__":
    unittest.main()
