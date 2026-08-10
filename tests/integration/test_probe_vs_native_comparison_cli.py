from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/compare_probe_vs_native_validation.py"


def _load():
    spec = importlib.util.spec_from_file_location("paired_cli_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProbeVsNativeComparisonCliTests(unittest.TestCase):
    def test_gates_apply_before_api_import(self) -> None:
        module = _load()
        for argv in (("verify-input",), ("compare", "--offline")):
            with self.subTest(argv=argv), patch.object(module, "_load_api", side_effect=AssertionError), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    module.main(argv)

    def test_verify_input_reports_zero_numeric(self) -> None:
        module = _load()
        api = SimpleNamespace(
            verify_production_inputs=lambda require_clean: SimpleNamespace(
                probe_context=SimpleNamespace(dataset=SimpleNamespace(validation=SimpleNamespace(task_ids=tuple(range(167)))))
            ),
            inspect_state=lambda paths: "start",
            ComparisonPaths=SimpleNamespace(production=lambda: object()),
        )
        output = io.StringIO()
        with patch.dict(os.environ, module.FIXED_ENV, clear=True), patch.object(module, "_load_api", return_value=api), redirect_stdout(output):
            self.assertEqual(module.main(("verify-input", "--offline")), 0)
        self.assertIn('"numerical_prediction_performed": false', output.getvalue())


if __name__ == "__main__":
    unittest.main()
