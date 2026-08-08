from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class OfficialTestCliBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.materialize = _load(
            "_official_materialize_cli", "scripts/materialize_probe_official_test.py"
        )
        cls.evaluate = _load(
            "_official_evaluate_cli", "scripts/evaluate_probe_official_test.py"
        )

    def test_materialization_command_surface_is_exact(self) -> None:
        parser = self.materialize.build_parser()
        action = next(item for item in parser._actions if item.dest == "command")
        self.assertEqual(
            tuple(action.choices),
            (
                "index-source",
                "preflight",
                "materialize-labels",
                "materialize-features",
                "readiness",
                "verify",
            ),
        )
        self.assertFalse(any(item.dest.endswith("path") for item in parser._actions))

    def test_evaluation_command_surface_is_exact(self) -> None:
        parser = self.evaluate.build_parser()
        action = next(item for item in parser._actions if item.dest == "command")
        self.assertEqual(tuple(action.choices), ("evaluate", "verify", "strict-replay"))
        self.assertFalse(any(item.dest.endswith("path") for item in parser._actions))

    def test_evaluation_environment_rejects_before_numeric_import(self) -> None:
        environment = dict(self.evaluate.REQUIRED_PROCESS_ENVIRONMENT)
        environment["OMP_NUM_THREADS"] = "2"
        with self.assertRaisesRegex(
            self.evaluate.ProbeOfficialEvaluationCliError, "OMP_NUM_THREADS"
        ):
            self.evaluate.validate_process_environment(environment)

    def test_evaluation_environment_accepts_exact_six_variables(self) -> None:
        self.assertEqual(
            self.evaluate.validate_process_environment(
                dict(self.evaluate.REQUIRED_PROCESS_ENVIRONMENT)
            ),
            self.evaluate.REQUIRED_PROCESS_ENVIRONMENT,
        )

    def test_confirm_flags_are_exclusive(self) -> None:
        with patch.object(
            sys,
            "argv",
            ["materialize_probe_official_test.py", "index-source"],
        ), self.assertRaises(SystemExit) as error:
            self.materialize.main()
        self.assertEqual(error.exception.code, 2)
        with self.assertRaises(SystemExit) as error:
            self.evaluate.main(["evaluate", "--offline"])
        self.assertEqual(error.exception.code, 2)

    def test_fresh_structural_import_loads_no_numeric_package(self) -> None:
        code = (
            "import sys; "
            "import agent_tool_reliability.evaluation.probe_official_test; "
            "bad={'numpy','scipy','sklearn','torch','safetensors'} & set(sys.modules); "
            "assert not bad, sorted(bad)"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_preregistered_runner_inventory_is_exact(self) -> None:
        from agent_tool_reliability.evaluation.probe_official_test import (
            RUNNER_RELATIVE_PATHS,
        )

        self.assertEqual(
            RUNNER_RELATIVE_PATHS,
            (
                "scripts/materialize_probe_official_test.py",
                "scripts/evaluate_probe_official_test.py",
                "src/agent_tool_reliability/evaluation/probe_official_test.py",
            ),
        )


if __name__ == "__main__":
    unittest.main()
