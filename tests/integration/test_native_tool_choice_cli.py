from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_native_tool_choice_baseline.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("native_tool_choice_cli_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeToolChoiceCliTests(unittest.TestCase):
    def test_offline_and_confirmation_are_required_before_api_load(self) -> None:
        module = _load_module()
        for argv in (("verify-input",), ("run", "--offline")):
            with self.subTest(argv=argv), patch.object(
                module, "_load_api", side_effect=AssertionError("API loaded")
            ), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    module.main(argv)

    def test_verify_input_reports_zero_generation_and_metric(self) -> None:
        module = _load_module()
        api = SimpleNamespace(
            EXPECTED_VALIDATION={"assigned_count": 180, "binary_valid_count": 167},
            NativeToolChoicePaths=SimpleNamespace(production=lambda: object()),
            inspect_resume=lambda _: "start",
            verify_production_context=lambda require_clean: SimpleNamespace(
                tokenized_inputs=tuple(range(180))
            ),
        )
        output = io.StringIO()
        with patch.object(module, "_load_api", return_value=api), redirect_stdout(output):
            self.assertEqual(module.main(("verify-input", "--offline")), 0)
        text = output.getvalue()
        self.assertIn('"generation_performed": false', text)
        self.assertIn('"metric_evaluation_performed": false', text)
        self.assertIn('"resume_action": "start"', text)

    def test_run_and_verify_dispatch_have_truthful_boundaries(self) -> None:
        module = _load_module()
        summary = SimpleNamespace(
            action="run",
            assigned_count=180,
            evaluable_count=160,
            evidence_file_sha256="e" * 64,
            evidence_semantic_sha256="f" * 64,
            generation_performed=True,
            metric_evaluation_performed=True,
            report_file_sha256="a" * 64,
            report_semantic_sha256="b" * 64,
            tool_execution_performed=False,
        )
        api = SimpleNamespace(
            run_production_transaction=lambda: summary,
            verify_production_outputs=lambda: SimpleNamespace(**{
                **summary.__dict__,
                "action": "verified",
                "generation_performed": False,
                "metric_evaluation_performed": False,
            }),
        )
        run_output = io.StringIO()
        with patch.object(module, "_load_api", return_value=api), redirect_stdout(run_output):
            self.assertEqual(
                module.main(("run", "--offline", "--confirm-generation")), 0
            )
        self.assertIn('"generation_performed": true', run_output.getvalue())
        self.assertIn('"tool_execution_performed": false', run_output.getvalue())
        verify_output = io.StringIO()
        with patch.object(module, "_load_api", return_value=api), redirect_stdout(verify_output):
            self.assertEqual(module.main(("verify", "--offline")), 0)
        self.assertIn('"generation_performed": false', verify_output.getvalue())
        self.assertIn('"metric_evaluation_performed": false', verify_output.getvalue())


if __name__ == "__main__":
    unittest.main()
