from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.observability import agent_trace
from tests.unit.test_agent_trace import direct_trace, tool_trace


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/validate_agent_trace.py"


def load_cli(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class AgentTraceCliTests(unittest.TestCase):
    def test_validate_is_stdlib_only_and_does_not_emit_sensitive_values(self) -> None:
        payload = json.dumps(direct_trace(), separators=(",", ":"))
        code = f"""
import importlib.util, io, json, sys
p={str(SCRIPT)!r}
s=importlib.util.spec_from_file_location('isolated_agent_trace_cli', p)
m=importlib.util.module_from_spec(s)
sys.modules[s.name]=m
s.loader.exec_module(m)
sys.stdin=io.StringIO({payload!r})
m.main(['validate','--offline'])
print(json.dumps({{name: name in sys.modules for name in (
    'numpy', 'torch', 'safetensors', 'sklearn', 'langgraph'
)}}))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        summary, imports = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(summary["action"], "validated")
        self.assertEqual(summary["field_count"], 13)
        self.assertFalse(summary["trace_persisted"])
        self.assertFalse(summary["raw_or_sensitive_value_emitted"])
        self.assertNotIn(direct_trace()["trace_id"], result.stdout)
        self.assertNotIn(direct_trace()["query"], result.stdout)
        self.assertEqual(
            imports,
            {
                "numpy": False,
                "torch": False,
                "safetensors": False,
                "sklearn": False,
                "langgraph": False,
            },
        )

    def test_offline_confirmation_and_trace_id_gates_precede_dispatch(self) -> None:
        commands = (
            ("validate",),
            ("store", "--offline"),
            ("validate", "--offline", "--confirm-store"),
            ("verify", "--offline"),
            ("validate", "--offline", "--trace-id", "a" * 32),
        )
        for arguments in commands:
            result = subprocess.run(
                [sys.executable, str(SCRIPT), *arguments],
                cwd=PROJECT_ROOT,
                input="",
                capture_output=True,
                text=True,
                check=False,
            )
            with self.subTest(arguments=arguments):
                self.assertNotEqual(result.returncode, 0)

    def test_offline_gate_runs_before_core_import_or_stdin_read(self) -> None:
        module = load_cli("agent_trace_cli_gate_test")
        with mock.patch.dict(
            sys.modules,
            {"agent_tool_reliability.observability.agent_trace": None},
        ), mock.patch("sys.stderr", io.StringIO()), mock.patch(
            "sys.stdin", mock.Mock(side_effect=AssertionError("stdin read"))
        ):
            with self.assertRaises(SystemExit):
                module.main(("validate",))

    def test_runtime_import_failure_is_sanitized_without_traceback(self) -> None:
        module = load_cli("agent_trace_cli_import_error_test")
        stderr = io.StringIO()
        with mock.patch.dict(
            sys.modules,
            {"agent_tool_reliability.observability.agent_trace": None},
        ), mock.patch("sys.stderr", stderr):
            with self.assertRaises(SystemExit):
                module.main(("validate", "--offline"))
        self.assertIn("runtime import failed: ModuleNotFoundError", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_cli_store_and_verify_connect_to_synthetic_no_clobber_core(self) -> None:
        module = load_cli("agent_trace_cli_store_test")
        value = tool_trace()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            original_store = agent_trace.store_trace
            original_verify = agent_trace.verify_stored_trace
            stdout = io.StringIO()
            with mock.patch.object(
                agent_trace,
                "store_trace",
                side_effect=lambda trace: original_store(trace, root=root),
            ), mock.patch.object(
                agent_trace,
                "verify_stored_trace",
                side_effect=lambda trace_id: original_verify(trace_id, root=root),
            ), mock.patch("sys.stdin", io.StringIO(json.dumps(value))), mock.patch(
                "sys.stdout", stdout
            ):
                self.assertEqual(
                    module.main(("store", "--offline", "--confirm-store")),
                    0,
                )
            stored = json.loads(stdout.getvalue())
            self.assertEqual(stored["action"], "stored")
            self.assertTrue(stored["trace_persisted"])
            self.assertNotIn(value["trace_id"], stdout.getvalue())

            stdout = io.StringIO()
            with mock.patch.object(
                agent_trace,
                "verify_stored_trace",
                side_effect=lambda trace_id: original_verify(trace_id, root=root),
            ), mock.patch("sys.stdout", stdout):
                self.assertEqual(
                    module.main(("verify", "--offline", "--trace-id", value["trace_id"])),
                    0,
                )
            verified = json.loads(stdout.getvalue())
            self.assertEqual(verified["action"], "verified")
            self.assertFalse(verified["trace_persisted"])

    def test_credential_rejection_does_not_echo_value(self) -> None:
        value = tool_trace()
        value["tool_result"] = {"authorization": "SUPERSECRET123"}
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "validate", "--offline"],
            cwd=PROJECT_ROOT,
            input=json.dumps(value),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("SUPERSECRET123", result.stderr)
        self.assertNotIn(value["query"], result.stderr)

    def test_os_failure_does_not_echo_sensitive_path_or_trace_id(self) -> None:
        module = load_cli("agent_trace_cli_os_error_test")
        value = direct_trace()
        stderr = io.StringIO()
        with mock.patch.object(
            agent_trace,
            "store_trace",
            side_effect=OSError(f"SENSITIVE-PATH-{value['trace_id']}"),
        ), mock.patch("sys.stdin", io.StringIO(json.dumps(value))), mock.patch(
            "sys.stderr", stderr
        ):
            with self.assertRaises(SystemExit):
                module.main(("store", "--offline", "--confirm-store"))
        self.assertNotIn("SENSITIVE-PATH", stderr.getvalue())
        self.assertNotIn(value["trace_id"], stderr.getvalue())
        self.assertIn("OSError", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
