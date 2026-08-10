from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


feature_cli = _load("multistep_feature_cli", "scripts/materialize_multistep_probe_features.py")
score_cli = _load("multistep_score_cli", "scripts/evaluate_multistep_probe_transfer.py")


class MultiStepProbeTransferCliTests(unittest.TestCase):
    def _environment(self):
        return dict(score_cli.REQUIRED_ENVIRONMENT)

    def test_score_environment_fails_before_api_import(self):
        calls = []
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(score_cli.MultiStepTransferCliError):
                score_cli.main(
                    ["verify-input", "--offline"],
                    api_loader=lambda: calls.append(True),
                )
        self.assertEqual(calls, [])

    def test_confirmation_flags_are_command_exclusive(self):
        with mock.patch.dict("os.environ", self._environment(), clear=True):
            with self.assertRaises(score_cli.MultiStepTransferCliError):
                score_cli.main(["complete-preflight", "--offline"], api_loader=lambda: None)
            with self.assertRaises(score_cli.MultiStepTransferCliError):
                score_cli.main(
                    ["verify", "--offline", "--confirm-evaluation"],
                    api_loader=lambda: None,
                )
        with self.assertRaises(feature_cli.MultiStepFeatureCliError):
            feature_cli.main(
                ["preflight", "--offline"], api_loader=lambda: None
            )

    def test_verify_input_is_nonnumeric(self):
        calls = []
        api = SimpleNamespace(
            namespace="test",
            errors=(RuntimeError,),
            verify_inputs=lambda: {
                "checkpoint_sha256": "a" * 64,
                "runtime": {},
            },
            capture=lambda require_clean: SimpleNamespace(files_sha256="b" * 64),
        )
        with mock.patch.dict("os.environ", self._environment(), clear=True):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(
                    score_cli.main(
                        ["verify-input", "--offline"], api_loader=lambda: api
                    ),
                    0,
                )
        self.assertIn('"saved_parameter_score_performed":false', output.getvalue())
        self.assertEqual(calls, [])

    def test_feature_preflight_summary_reports_actual_boundary(self):
        api = SimpleNamespace(
            namespace="test",
            errors=(RuntimeError,),
            capture=lambda require_clean: object(),
            run_preflight=lambda context: SimpleNamespace(
                action="prepared",
                awaiting_probe_score=True,
                feature_forward_performed=True,
                state_count=27,
            ),
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(
                feature_cli.main(
                    ["preflight", "--offline", "--confirm-feature-forward"],
                    api_loader=lambda: api,
                ),
                0,
            )
        self.assertIn('"feature_forward_performed":true', output.getvalue())

    def test_evaluation_skip_summary_does_not_claim_replay(self):
        api = SimpleNamespace(
            namespace="test",
            errors=(RuntimeError,),
            capture=lambda require_clean: object(),
            evaluate=lambda context: SimpleNamespace(
                action="skip",
                evidence_sha256="c" * 64,
                metric_evaluation_performed=False,
                score_replay_performed=False,
                state_count=1350,
            ),
        )
        with mock.patch.dict("os.environ", self._environment(), clear=True):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(
                    score_cli.main(
                        ["evaluate", "--offline", "--confirm-evaluation"],
                        api_loader=lambda: api,
                    ),
                    0,
                )
        self.assertIn('"metric_evaluation_performed":false', output.getvalue())
        self.assertIn('"saved_parameter_score_performed":false', output.getvalue())


if __name__ == "__main__":
    unittest.main()
