from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/train_probe_v2.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("phase1h_train_probe_v2_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load Phase 1-H v2 CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()
EXACT_ENV = dict(CLI.REQUIRED_PROCESS_ENVIRONMENT)


def _bundle():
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


def _file(namespace: str = "file"):
    return SimpleNamespace(
        file_sha256="5" * 64,
        semantic_sha256="6" * 64,
        size_bytes=300,
        outcome_kind="preflight-passed" if namespace == "report" else None,
    )


def _session():
    calls: list[str] = []
    bundle = _bundle()
    report = _file("report")
    preflight_evidence = _file()
    preflight_evidence.report = report
    training_evidence = _file()
    training_evidence.bundle = bundle

    def operation(name, result):
        def call(*args, **kwargs):
            calls.append(name)
            return result

        return call

    api = SimpleNamespace(
        ARTIFACT_NAMESPACE="project_independent_validation_v2",
        PreflightPaths=SimpleNamespace(production=lambda root: "preflight-paths"),
        TrainingPaths=SimpleNamespace(production=lambda root: "training-paths"),
        inspect_preflight=operation(
            "inspect-preflight", SimpleNamespace(action="skip")
        ),
        run_preflight=operation(
            "run-preflight",
            SimpleNamespace(
                action="run",
                evidence=preflight_evidence,
                identity_operation_performed=True,
                report=report,
            ),
        ),
        verify_preflight=operation("verify-preflight", preflight_evidence),
        run_training=operation(
            "run-training",
            SimpleNamespace(
                action="run",
                bundle=bundle,
                evidence=training_evidence,
                fit_performed=True,
            ),
        ),
        verify_bundle=operation("verify-bundle", bundle),
        verify_evidence_structural=operation(
            "verify-structural", training_evidence
        ),
        verify_evidence_strict=operation("verify-strict", training_evidence),
        production_policy=object(),
    )
    metadata = SimpleNamespace(
        execution_anchors={
            "contract_sha256": "7" * 64,
            "files_sha256": "8" * 64,
        }
    )
    production = SimpleNamespace(
        dataset=SimpleNamespace(
            source_row_count=900,
            train=SimpleNamespace(labels=[0] * 602),
            validation=SimpleNamespace(labels=[0] * 167),
        )
    )
    return CLI.ProbeTrainingV2CliSession(api, metadata, production), calls


class ProbeTrainingV2CliTests(unittest.TestCase):
    def test_import_is_stdlib_only_before_environment_gate(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_v2_cli', {str(SCRIPT_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{'numpy': 'numpy' in sys.modules, 'sklearn': 'sklearn' in sys.modules, 'scipy': 'scipy' in sys.modules}}))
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
            {"numpy": False, "scipy": False, "sklearn": False},
        )

    def test_offline_and_confirmations_are_exclusive(self) -> None:
        for command in CLI.COMMANDS:
            argv = [command]
            if command == "preflight":
                argv.append("--confirm-preflight")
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
        for argv in (
            ["preflight", "--offline"],
            ["train", "--offline"],
            ["verify-input", "--offline", "--confirm-preflight"],
            ["verify", "--offline", "--confirm-training"],
        ):
            with self.subTest(argv=argv), mock.patch.dict(
                os.environ, EXACT_ENV, clear=True
            ), self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
                CLI.main(argv, api_loader=lambda: None)
            self.assertEqual(raised.exception.code, 2)

    def test_bad_environment_prevents_numeric_loader(self) -> None:
        environment = dict(EXACT_ENV)
        environment["OMP_NUM_THREADS"] = "2"
        calls = 0

        def forbidden():
            nonlocal calls
            calls += 1
            raise AssertionError("loader must not run")

        with mock.patch.dict(os.environ, environment, clear=True), self.assertRaises(
            SystemExit
        ), redirect_stderr(io.StringIO()):
            CLI.main(["verify-input", "--offline"], api_loader=forbidden)
        self.assertEqual(calls, 0)

    def test_six_commands_dispatch_without_crossing_numeric_boundaries(self) -> None:
        expected = {
            "verify-input": {"inspect-preflight"},
            "preflight": {"run-preflight"},
            "verify-preflight": {"inspect-preflight", "verify-preflight"},
            "train": {"run-training"},
            "verify": {"verify-bundle", "verify-structural"},
            "strict-replay": {"verify-strict"},
        }
        for command, wanted in expected.items():
            with self.subTest(command=command):
                session, calls = _session()
                summary = CLI._dispatch(command, session)
                self.assertEqual(set(calls), wanted)
                self.assertFalse(summary["official_test_rows_accessed"])
                self.assertFalse(summary["final_refit_performed"])
                if command not in {"preflight", "train"}:
                    self.assertFalse(summary["probe_fit_performed"])
                if command == "verify":
                    self.assertFalse(summary["prediction_replay_performed"])
                if command == "strict-replay":
                    self.assertTrue(summary["prediction_replay_performed"])

    def test_main_prints_fixed_verify_input_summary(self) -> None:
        session, _ = _session()
        output = io.StringIO()
        with mock.patch.dict(os.environ, EXACT_ENV, clear=True), redirect_stdout(output):
            result = CLI.main(
                ["verify-input", "--offline"],
                api_loader=lambda: session.api,
                session_factory=lambda api, **kwargs: session,
            )
        self.assertEqual(result, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["source_row_count"], 900)
        self.assertFalse(summary["identity_matmul_preflight_executed"])
        self.assertFalse(summary["metric_evaluation_performed"])

    def test_train_skip_summary_reports_no_metric_or_prediction_replay(self) -> None:
        session, calls = _session()
        session.api.run_training = lambda **kwargs: SimpleNamespace(
            action="skip",
            bundle=_bundle(),
            evidence=_file(),
            fit_performed=False,
        )
        summary = CLI._dispatch("train", session)
        self.assertEqual(calls, [])
        self.assertEqual(summary["action"], "skip")
        self.assertFalse(summary["metric_evaluation_performed"])
        self.assertFalse(summary["prediction_replay_performed"])
        self.assertFalse(summary["probe_fit_performed"])

    def test_no_path_override_or_official_test_surface(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "verify-input",
                "--offline",
                "--output",
                "/tmp/escape",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            env=EXACT_ENV,
        )
        self.assertEqual(completed.returncode, 2)
        source = SCRIPT_PATH.read_text()
        self.assertNotIn("official_test_path", source)
        self.assertNotIn("--contract", source)
        self.assertNotIn("--output", source)


if __name__ == "__main__":
    unittest.main()
