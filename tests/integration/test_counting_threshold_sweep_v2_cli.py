from __future__ import annotations

import importlib.util
import io
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_counting_threshold_sweep_v2.py"
SPEC = importlib.util.spec_from_file_location("counting_threshold_v2_cli", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
cli = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cli
SPEC.loader.exec_module(cli)


class CountingThresholdSweepV2CliTests(unittest.TestCase):
    def environment(self) -> dict[str, str]:
        return dict(cli.REQUIRED_ENVIRONMENT)

    def test_environment_gate_precedes_api_import(self) -> None:
        loader = Mock(side_effect=AssertionError("must not import"))
        with patch.dict("os.environ", {}, clear=True), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(("verify-input", "--offline"), api_loader=loader)
        loader.assert_not_called()

    def test_confirmation_and_path_override_are_rejected(self) -> None:
        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(("sweep", "--offline"), api_loader=Mock())
            with self.assertRaises(SystemExit):
                cli.main(("verify", "--offline", "--path", "/tmp/x"), api_loader=Mock())

    def test_verify_input_reports_zero_numeric_and_no_v1_retry(self) -> None:
        api = Mock(errors=(RuntimeError,))
        with patch.dict("os.environ", self.environment(), clear=True), patch(
            "sys.stdout", new_callable=io.StringIO
        ) as output:
            self.assertEqual(cli.main(("verify-input", "--offline"), api_loader=lambda: api), 0)
        value = json.loads(output.getvalue())
        self.assertFalse(value["prediction_replay_performed"])
        self.assertFalse(value["metric_evaluation_performed"])
        self.assertFalse(value["v1_retry_performed"])
        api.verify_input.assert_called_once_with(require_clean=True)

    def test_exact_command_dispatch(self) -> None:
        @dataclass(frozen=True)
        class Summary:
            action: str = "sweep"
            assigned_count: int = 55
            report_file_sha256: str = "a" * 64
            report_semantic_sha256: str = "b" * 64
            tracked_file_sha256: str = "c" * 64
            tracked_semantic_sha256: str = "d" * 64
            prediction_replay_performed: bool = True
            metric_evaluation_performed: bool = True

        api = Mock(errors=(RuntimeError,))
        api.sweep.return_value = Summary()
        api.verify.return_value = Summary(action="verified", prediction_replay_performed=False, metric_evaluation_performed=False)
        api.strict_replay.return_value = Summary(action="strict-replayed")
        commands = (
            (("sweep", "--offline", "--confirm-sweep"), "sweep"),
            (("verify", "--offline"), "verify"),
            (("strict-replay", "--offline"), "strict_replay"),
        )
        with patch.dict("os.environ", self.environment(), clear=True):
            for argv, name in commands:
                with patch("sys.stdout", new_callable=io.StringIO):
                    self.assertEqual(cli.main(argv, api_loader=lambda: api), 0)
                getattr(api, name).assert_called_once()


if __name__ == "__main__":
    unittest.main()
