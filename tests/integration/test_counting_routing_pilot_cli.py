from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_counting_routing_pilot.py"


def load_cli():
    spec = importlib.util.spec_from_file_location("counting_routing_pilot_cli_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Summary:
    action: str = "verified"
    assigned_count: int = 55
    action_generation_performed: bool = False
    tool_execution_performed: bool = False
    metric_evaluation_performed: bool = False
    strict_replay_performed: bool = False
    report_file_sha256: str = "1" * 64
    report_semantic_sha256: str = "2" * 64
    evidence_file_sha256: str = "3" * 64
    evidence_semantic_sha256: str = "4" * 64
    official_test_rows_accessed: bool = False


class FakeApi:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def verify_production_context(self, *, require_clean: bool):
        self.calls.append("verify-input")
        return type("Context", (), {"rows": tuple(range(55))})()

    def run_production_transaction(self, context):
        self.calls.append("run")
        return Summary(
            action="run", action_generation_performed=True,
            tool_execution_performed=True, metric_evaluation_performed=True,
        )

    def verify_outputs(self):
        self.calls.append("verify")
        return Summary()

    def strict_replay(self):
        self.calls.append("strict-replay")
        return Summary(action="strict-replayed", metric_evaluation_performed=True, strict_replay_performed=True)


class CountingRoutingPilotCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = load_cli()
        self.env = dict(self.cli._FIXED_ENV)

    def test_offline_confirmation_and_environment_gate_precede_api_load(self) -> None:
        loaded = False

        def loader():
            nonlocal loaded
            loaded = True
            return FakeApi()

        with patch.dict(os.environ, self.env, clear=True), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                self.cli.main(("verify-input",), api_loader=loader)
            self.assertFalse(loaded)
            with self.assertRaises(SystemExit):
                self.cli.main(("run", "--offline"), api_loader=loader)
            self.assertFalse(loaded)
        bad = dict(self.env)
        bad["OMP_NUM_THREADS"] = "2"
        with patch.dict(os.environ, bad, clear=True), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                self.cli.main(("verify-input", "--offline"), api_loader=loader)
        self.assertFalse(loaded)

    def test_four_commands_have_truthful_nonoverlapping_dispatch(self) -> None:
        for command, expected in (
            ("verify-input", "verify-input"),
            ("run", "run"),
            ("verify", "verify"),
            ("strict-replay", "strict-replay"),
        ):
            api = FakeApi()
            args = [command, "--offline"]
            if command == "run":
                args.append("--confirm-run")
            stdout = io.StringIO()
            with patch.dict(os.environ, self.env, clear=True), patch("sys.stdout", stdout):
                self.assertEqual(self.cli.main(tuple(args), api_loader=lambda: api), 0)
            value = json.loads(stdout.getvalue())
            self.assertEqual(api.calls[-1], expected)
            self.assertFalse(value["official_test_rows_accessed"])
            if command == "verify-input":
                self.assertFalse(value["action_generation_performed"])
                self.assertFalse(value["tool_execution_performed"])

    def test_command_surface_has_no_path_or_source_override(self) -> None:
        parser = self.cli.build_parser()
        self.assertEqual(
            parser._actions[1].choices,
            ("verify-input", "run", "verify", "strict-replay"),
        )
        with patch.dict(os.environ, self.env, clear=True), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                self.cli.main(("verify", "--offline", "--path", "/tmp/x"))


if __name__ == "__main__":
    unittest.main()
