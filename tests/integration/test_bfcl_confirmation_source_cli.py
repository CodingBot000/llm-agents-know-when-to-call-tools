from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/materialize_bfcl_confirmation_source.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("bfcl_confirmation_source_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load BFCL source CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


def _api() -> tuple[SimpleNamespace, list[str]]:
    calls: list[str] = []

    def operation(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            del args, kwargs
            calls.append(name)
            return result

        return call

    summary = SimpleNamespace(
        action="run",
        manifest_file_sha256="1" * 64,
        manifest_semantic_sha256="2" * 64,
        network_performed=True,
        selected_direct_rows=239,
        selected_rows=479,
        selected_tool_rows=240,
        source_bytes_read=True,
        source_rows=1240,
        task_row_values_read=True,
    )
    policy = SimpleNamespace(expected_selected_rows=479, total_source_rows=1240)
    context = SimpleNamespace(
        contract_file_sha256="3" * 64,
        execution={"execution_files_sha256": "4" * 64},
        policy=policy,
    )
    return (
        SimpleNamespace(
            error=RuntimeError,
            paths=lambda: "fixed-paths",
            verify_context=operation("verify-context", context),
            inspect=operation("inspect", SimpleNamespace(action="start")),
            run=operation("run", summary),
            verify=operation(
                "verify",
                SimpleNamespace(
                    **{
                        **summary.__dict__,
                        "action": "verified",
                        "network_performed": False,
                    }
                ),
            ),
        ),
        calls,
    )


class BFCLConfirmationSourceCliTests(unittest.TestCase):
    def test_import_is_stdlib_only_and_does_not_load_source_core(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_bfcl_cli', {str(SCRIPT_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{'core': 'agent_tool_reliability.evaluation.bfcl_confirmation_source' in sys.modules}}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), {"core": False})

    def test_offline_and_confirmation_gates_precede_loader(self) -> None:
        cases = (
            ["verify-input"],
            ["verify"],
            ["index-source", "--offline", "--confirm-source-access"],
            ["index-source"],
            ["verify-input", "--offline", "--confirm-source-access"],
        )
        for argv in cases:
            calls = 0

            def forbidden() -> object:
                nonlocal calls
                calls += 1
                raise AssertionError("loader must not run")

            with self.subTest(argv=argv), self.assertRaises(
                CLI.BFCLConfirmationSourceCliError
            ):
                CLI.main(argv, api_loader=forbidden)
            self.assertEqual(calls, 0)

    def test_verify_input_is_offline_body_blind_and_nonnumeric(self) -> None:
        api, calls = _api()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(
                CLI.main(["verify-input", "--offline"], api_loader=lambda: api), 0
            )
        result = json.loads(output.getvalue())
        self.assertEqual(calls, ["verify-context", "inspect"])
        self.assertEqual(result["action"], "verified-input")
        self.assertEqual((result["source_rows"], result["selected_rows"]), (1240, 479))
        self.assertFalse(result["network_performed"])
        self.assertFalse(result["remote_source_bytes_read"])
        self.assertFalse(result["row_values_read"])
        self.assertFalse(result["model_prompt_probe_or_metric_executed"])

    def test_index_source_is_the_only_online_dispatch(self) -> None:
        api, calls = _api()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(
                CLI.main(
                    ["index-source", "--confirm-source-access"],
                    api_loader=lambda: api,
                ),
                0,
            )
        result = json.loads(output.getvalue())
        self.assertEqual(calls, ["verify-context", "run"])
        self.assertEqual(result["action"], "run")
        self.assertTrue(result["network_performed"])
        self.assertTrue(result["row_values_read"])
        self.assertEqual(
            (result["selected_direct_rows"], result["selected_tool_rows"]),
            (239, 240),
        )
        self.assertFalse(result["failure_aware_policy_selected"])

    def test_verify_is_offline_and_metric_blind(self) -> None:
        api, calls = _api()
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(
                CLI.main(["verify", "--offline"], api_loader=lambda: api), 0
            )
        result = json.loads(output.getvalue())
        self.assertEqual(calls, ["verify"])
        self.assertEqual(result["action"], "verified")
        self.assertFalse(result["network_performed"])
        self.assertTrue(result["row_values_read"])
        self.assertFalse(result["model_prompt_probe_or_metric_executed"])
        self.assertFalse(result["tool_or_final_answer_evaluated"])


if __name__ == "__main__":
    unittest.main()
