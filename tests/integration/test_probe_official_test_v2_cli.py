from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/evaluate_probe_official_test_v2.py"


def load_cli():
    spec = importlib.util.spec_from_file_location("evaluate_probe_official_test_v2_cli", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load v2 evaluation CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OfficialTestEvaluationV2CliTests(unittest.TestCase):
    def test_exact_command_surface_has_no_path_override(self) -> None:
        cli = load_cli()
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["verify-input", "--offline"]).command, "verify-input")
        with self.assertRaises(SystemExit):
            parser.parse_args(["verify", "--offline", "--path", "/tmp/x"])

    def test_environment_is_exact(self) -> None:
        cli = load_cli()
        expected = dict(cli.REQUIRED_PROCESS_ENVIRONMENT)
        self.assertEqual(cli.validate_process_environment(expected), expected)
        forged = dict(expected)
        forged["OMP_NUM_THREADS"] = "2"
        with self.assertRaises(cli.OfficialTestEvaluationV2CliError):
            cli.validate_process_environment(forged)

    def test_cli_source_has_no_fit_or_path_argument(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn(".fit(", source)
        self.assertNotIn("--path", source)
        self.assertIn("--confirm-evaluation", source)


if __name__ == "__main__":
    unittest.main()
