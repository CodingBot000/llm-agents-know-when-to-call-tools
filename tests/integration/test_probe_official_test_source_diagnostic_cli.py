from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/run_official_test_source_diagnostic.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "official_test_source_diagnostic_cli", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load source diagnostic CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


def _fake_session(
    *, run_action: str = "run", network_path_executed: bool = True
) -> tuple[object, list[str]]:
    calls: list[str] = []
    report = SimpleNamespace(
        file_sha256="1" * 64,
        outcome_kind="no-warning-observed",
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
        ARTIFACT_NAMESPACE="official_test_source_download_diagnostic_v1",
        CONTRACT_SHA256="0" * 64,
        errors=(RuntimeError,),
        assert_context=record("assert-context", None),
        inspect_state=record(
            "inspect-state", SimpleNamespace(action="start", reason="absent")
        ),
        run_transaction=record(
            "run-transaction",
            SimpleNamespace(
                action=run_action,
                report=report,
                evidence=evidence,
                network_path_executed=network_path_executed,
            ),
        ),
        verify_artifacts=record("verify-artifacts", evidence),
    )
    context = SimpleNamespace(
        contract_file_sha256="5" * 64,
        execution={"execution_commit": "6" * 40},
    )
    return CLI.OfficialTestSourceDiagnosticCliSession(
        api, context, object()
    ), calls


class OfficialTestSourceDiagnosticCliTests(unittest.TestCase):
    def test_module_import_is_stdlib_only(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_source_cli', {str(SCRIPT_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
names={{'huggingface_hub','numpy','pandas','pyarrow','torch','sklearn'}}
print(json.dumps(sorted(names & set(sys.modules))))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [])

    def test_offline_and_confirmation_gates_precede_lazy_loader(self) -> None:
        cases = (
            ["verify-input"],
            ["verify"],
            ["run"],
            ["run", "--offline", "--confirm-diagnostic"],
            ["verify", "--offline", "--confirm-diagnostic"],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                loader_calls = 0

                def forbidden_loader() -> object:
                    nonlocal loader_calls
                    loader_calls += 1
                    raise AssertionError("lazy core loader must not run")

                with self.assertRaises(SystemExit) as raised, redirect_stderr(
                    io.StringIO()
                ):
                    CLI.main(argv, api_loader=forbidden_loader)
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(loader_calls, 0)

    def test_no_path_or_source_override_exists(self) -> None:
        with self.assertRaises(SystemExit) as raised, redirect_stderr(
            io.StringIO()
        ):
            CLI.main(
                [
                    "verify-input",
                    "--offline",
                    "--output",
                    "/tmp/forbidden",
                ],
                api_loader=lambda: None,
            )
        self.assertEqual(raised.exception.code, 2)

    def test_commands_have_exact_nonoverlapping_dispatch(self) -> None:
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
                self.assertFalse(summary["official_test_row_parser_imported"])
                self.assertFalse(summary["official_test_row_values_accessed"])
                self.assertFalse(summary["official_test_source_index_accessed"])
                self.assertFalse(summary["linear_probe_fit_performed"])
                self.assertFalse(summary["metric_evaluation_performed"])
                self.assertFalse(summary["production_v1_retry_performed"])
                if command != "run":
                    self.assertFalse(summary["network_path_executed"])
                if command == "run":
                    self.assertNotIn("verify-artifacts", calls)
                if command == "verify":
                    self.assertNotIn("run-transaction", calls)

    def test_run_summary_is_action_aware(self) -> None:
        run_session, _ = _fake_session(
            run_action="run", network_path_executed=True
        )
        skip_session, _ = _fake_session(
            run_action="skip", network_path_executed=False
        )
        self.assertTrue(CLI._dispatch("run", run_session)["network_path_executed"])
        self.assertFalse(
            CLI._dispatch("run", skip_session)["network_path_executed"]
        )

    def test_main_prints_one_machine_readable_summary(self) -> None:
        session, _ = _fake_session()
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = CLI.main(
                ["verify-input", "--offline"],
                api_loader=lambda: session.api,
                session_factory=lambda loaded: session,
            )
        self.assertEqual(exit_code, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["action"], "verified-input")
        self.assertEqual(summary["resume_action"], "start")
        self.assertFalse(summary["network_path_executed"])

    def test_exact_command_surface_and_no_process_launcher(self) -> None:
        self.assertEqual(CLI.COMMANDS, ("verify-input", "run", "verify"))
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        for forbidden in ("import subprocess", "--path", "--output", "--input"):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
