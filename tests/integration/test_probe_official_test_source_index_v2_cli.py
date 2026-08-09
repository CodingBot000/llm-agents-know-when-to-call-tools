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
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/index_probe_official_test_source_v2.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("source_index_v2_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load source-index v2 CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


def _fake_session(
    *, decision_action: str = "start", transaction_action: str = "run"
) -> tuple[object, list[str]]:
    calls: list[str] = []
    report = SimpleNamespace(
        file_sha256="1" * 64,
        outcome_kind="source-index-passed",
        semantic_sha256="2" * 64,
        size_bytes=100,
    )
    evidence = SimpleNamespace(
        file_sha256="3" * 64,
        index_file_sha256="4" * 64,
        semantic_sha256="5" * 64,
        size_bytes=200,
        report=report,
    )

    def record(name: str, value: object):
        def operation(*args: object, **kwargs: object) -> object:
            calls.append(name)
            return value

        return operation

    api = SimpleNamespace(
        ARTIFACT_NAMESPACE="project_independent_official_test_source_index_v2",
        errors=(RuntimeError,),
        Paths=SimpleNamespace(production=lambda _root: object()),
        inspect_state=record(
            "inspect-state",
            SimpleNamespace(action=decision_action, reason="synthetic"),
        ),
        run_transaction=record(
            "run-transaction",
            SimpleNamespace(
                action=transaction_action,
                evidence=evidence,
                report=report,
                row_access_performed=transaction_action == "run",
                source_index_built=transaction_action == "run",
            ),
        ),
        verify_artifacts=record("verify-artifacts", evidence),
    )
    context = SimpleNamespace(
        contract_file_sha256="6" * 64,
        execution={"execution_commit": "7" * 40},
        input_anchors={"synthetic": True},
        policy=SimpleNamespace(
            expected_blob_sha256="8" * 64,
            expected_blob_size=513056,
        ),
    )
    return CLI.SourceIndexCliSession(api=api, context=context), calls


class OfficialTestSourceIndexV2CliTests(unittest.TestCase):
    def test_module_import_is_stdlib_only(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_source_index_cli', {str(SCRIPT_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
blocked={{'numpy','pandas','pyarrow','torch','sklearn'}}
print(json.dumps(sorted(blocked & set(sys.modules))))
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

    def test_offline_and_confirmation_gates_precede_loader(self) -> None:
        cases = (
            ["verify-input"],
            ["verify"],
            ["index"],
            ["index", "--offline"],
            ["verify-input", "--offline", "--confirm-source-access"],
            ["verify", "--offline", "--confirm-source-access"],
        )
        for argv in cases:
            with self.subTest(argv=argv):
                calls = 0

                def forbidden_loader() -> object:
                    nonlocal calls
                    calls += 1
                    raise AssertionError("loader must not run before CLI gates")

                with self.assertRaises(SystemExit) as raised, redirect_stderr(
                    io.StringIO()
                ):
                    CLI.main(argv, api_loader=forbidden_loader)
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(calls, 0)

    def test_no_path_or_source_override_exists(self) -> None:
        for option in ("--path", "--source", "--output"):
            with self.subTest(option=option), self.assertRaises(SystemExit) as raised, redirect_stderr(
                io.StringIO()
            ):
                CLI.main(
                    ["verify-input", "--offline", option, "/tmp/forbidden"],
                    api_loader=lambda: None,
                )
            self.assertEqual(raised.exception.code, 2)

    def test_verify_input_is_structural_and_row_free(self) -> None:
        session, calls = _fake_session(decision_action="start")
        summary = CLI._dispatch("verify-input", session)
        self.assertEqual(calls, ["inspect-state"])
        self.assertEqual(summary["action"], "verified-input")
        self.assertEqual(summary["resume_action"], "start")
        self.assertFalse(summary["production_row_values_read"])
        self.assertFalse(summary["parquet_table_read_performed"])
        self.assertFalse(summary["source_index_built"])

    def test_index_and_verify_dispatch_do_not_overlap(self) -> None:
        index_session, index_calls = _fake_session(transaction_action="run")
        index_summary = CLI._dispatch("index", index_session)
        self.assertEqual(index_calls, ["run-transaction"])
        self.assertTrue(index_summary["production_row_values_read"])
        self.assertTrue(index_summary["source_index_built"])

        verify_session, verify_calls = _fake_session(decision_action="skip")
        verify_summary = CLI._dispatch("verify", verify_session)
        self.assertEqual(verify_calls, ["inspect-state", "verify-artifacts"])
        self.assertFalse(verify_summary["production_row_values_read"])
        self.assertFalse(verify_summary["source_index_built"])

    def test_index_resume_summary_is_action_aware(self) -> None:
        session, _ = _fake_session(transaction_action="finalize_evidence")
        summary = CLI._dispatch("index", session)
        self.assertFalse(summary["production_row_values_read"])
        self.assertFalse(summary["parquet_table_read_performed"])
        self.assertFalse(summary["source_index_built"])

    def test_main_prints_one_machine_readable_summary(self) -> None:
        session, _ = _fake_session()
        output = io.StringIO()
        with redirect_stdout(output), mock.patch.object(
            CLI, "_assert_stdlib_startup"
        ):
            result = CLI.main(
                ["verify-input", "--offline"],
                api_loader=lambda: session.api,
                session_factory=lambda _api: session,
            )
        self.assertEqual(result, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["action"], "verified-input")
        self.assertFalse(summary["official_test_performance_observed"])

    def test_exact_command_surface_and_no_process_launcher(self) -> None:
        self.assertEqual(CLI.COMMANDS, ("verify-input", "index", "verify"))
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        for forbidden in (
            "import subprocess",
            "--path",
            "--source",
            "--output",
            "http://",
            "https://",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
