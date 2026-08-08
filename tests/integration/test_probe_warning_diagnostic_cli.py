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
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/run_probe_warning_diagnostic.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "phase1h_warning_diagnostic_cli", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load Phase 1-H warning diagnostic CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()
EXACT_ENV = dict(CLI.REQUIRED_PROCESS_ENVIRONMENT)


def _fake_session() -> tuple[object, list[str]]:
    calls: list[str] = []
    report = SimpleNamespace(
        file_sha256="1" * 64,
        outcome_kind="warning-captured",
        semantic_sha256="2" * 64,
        size_bytes=100,
    )
    evidence = SimpleNamespace(
        file_sha256="3" * 64,
        semantic_sha256="4" * 64,
        size_bytes=200,
        report=report,
    )

    def record(name: str, value: object):
        def operation(*args: object, **kwargs: object) -> object:
            calls.append(name)
            return value

        return operation

    api = SimpleNamespace(
        ARTIFACT_NAMESPACE="project_independent_validation_v1_warning_diagnostic_v1",
        CONTRACT_SHA256="0" * 64,
        errors=(RuntimeError,),
        assert_context=record("assert-context", None),
        inspect_state=record(
            "inspect-state", SimpleNamespace(action="start", reason="absent")
        ),
        run_transaction=record(
            "run-transaction",
            SimpleNamespace(
                action="run",
                report=report,
                evidence=evidence,
                numeric_path_executed=True,
                classifier_fit_entered=False,
            ),
        ),
        verify_artifacts=record("verify-artifacts", evidence),
    )
    context = SimpleNamespace(
        dataset=SimpleNamespace(
            source_row_count=900,
            train=SimpleNamespace(labels=[0] * 602),
            validation=SimpleNamespace(labels=[0] * 167),
        ),
        execution_anchors={"files_sha256": "5" * 64},
        input_anchors_sha256="6" * 64,
        runtime_identity={"synthetic": True},
    )
    return CLI.WarningDiagnosticCliSession(api, context, object()), calls


class ProbeWarningDiagnosticCliBoundaryTests(unittest.TestCase):
    def test_module_import_is_stdlib_only_before_environment_validation(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_warning_cli', {str(SCRIPT_PATH)!r})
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
            {"numpy": False, "sklearn": False, "scipy": False},
        )

    def test_every_command_requires_offline_before_environment_or_core(self) -> None:
        for command in CLI.COMMANDS:
            with self.subTest(command=command):
                argv = [command]
                if command == "run":
                    argv.append("--confirm-diagnostic")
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
                    raise AssertionError("numeric core loader must not run")

                with patch.dict(os.environ, environment, clear=True), self.assertRaises(
                    SystemExit
                ) as raised, redirect_stderr(io.StringIO()):
                    CLI.main(
                        ["verify-input", "--offline"],
                        api_loader=forbidden_loader,
                    )
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(loader_calls, 0)

    def test_confirmation_is_run_only_and_no_path_override_exists(self) -> None:
        with patch.dict(os.environ, EXACT_ENV, clear=True), self.assertRaises(
            SystemExit
        ), redirect_stderr(io.StringIO()):
            CLI.main(["run", "--offline"], api_loader=lambda: None)
        with patch.dict(os.environ, EXACT_ENV, clear=True), self.assertRaises(
            SystemExit
        ), redirect_stderr(io.StringIO()):
            CLI.main(
                ["verify", "--offline", "--confirm-diagnostic"],
                api_loader=lambda: None,
            )
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "verify-input",
                "--offline",
                "--output",
                "/tmp/forbidden",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            env=EXACT_ENV,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("unrecognized arguments", completed.stderr)

    def test_three_commands_have_exact_nonoverlapping_dispatch(self) -> None:
        expected = {
            "verify-input": {"assert-context", "inspect-state"},
            "run": {"assert-context", "run-transaction"},
            "verify": {"assert-context", "verify-artifacts"},
        }
        for command, required in expected.items():
            with self.subTest(command=command):
                session, calls = _fake_session()
                summary = CLI._dispatch(command, session)
                self.assertTrue(required.issubset(set(calls)))
                self.assertFalse(
                    summary["candidate_indices_one_through_five_executed"]
                )
                self.assertFalse(summary["official_test_rows_accessed"])
                self.assertFalse(summary["project_metric_evaluation_performed"])
                self.assertFalse(summary["selection_performed"])
                self.assertFalse(summary["production_v1_retry_performed"])
                if command != "run":
                    self.assertFalse(summary["diagnostic_numeric_path_executed"])
                if command == "run":
                    self.assertNotIn("verify-artifacts", calls)
                if command == "verify":
                    self.assertNotIn("run-transaction", calls)

    def test_main_prints_one_machine_readable_summary(self) -> None:
        session, _ = _fake_session()
        output = io.StringIO()
        with patch.dict(os.environ, EXACT_ENV, clear=True), redirect_stdout(output):
            exit_code = CLI.main(
                ["verify-input", "--offline"],
                api_loader=lambda: session.api,
                session_factory=lambda loaded: session,
            )
        self.assertEqual(exit_code, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["action"], "verified-input")
        self.assertEqual(summary["resume_action"], "start")
        self.assertEqual(summary["train_binary_count"], 602)
        self.assertEqual(summary["validation_binary_count"], 167)
        self.assertFalse(summary["diagnostic_numeric_path_executed"])

    def test_source_exposes_only_fixed_commands_and_no_process_or_path_surface(self) -> None:
        self.assertEqual(CLI.COMMANDS, ("verify-input", "run", "verify"))
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        for forbidden in (
            "subprocess",
            "--path",
            "--output",
            "--input",
            "official_test",
        ):
            with self.subTest(forbidden=forbidden):
                if forbidden == "official_test":
                    self.assertIn("official_test_rows_accessed", source)
                else:
                    self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
