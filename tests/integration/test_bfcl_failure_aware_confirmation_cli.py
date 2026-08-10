from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_bfcl_failure_aware_confirmation.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("bfcl_confirmation_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class _Summary:
    action: str = "fixture"
    row_count: int = 479
    completed_shards: int = 9
    model_loaded: bool = False
    generation_performed: bool = False
    feature_forward_performed: bool = False
    prediction_replay_performed: bool = False
    metric_computed: bool = False
    probe_fit_or_refit_performed: bool = False
    tool_execution_performed: bool = False
    evidence_file_sha256: str | None = None
    evidence_semantic_sha256: str | None = None


class _Error(RuntimeError):
    pass


def _api() -> SimpleNamespace:
    context = SimpleNamespace(
        dataset_fingerprint="a" * 64,
        execution={"files_sha256": "b" * 64},
        rows=tuple(range(479)),
        tokenization_fingerprint="c" * 64,
    )
    return SimpleNamespace(
        contract_sha256="d" * 64,
        error_types=lambda: (_Error,),
        inspect_evaluation=lambda: "start",
        inspect_materialization=lambda: "run",
        run_evaluation=mock.Mock(
            return_value=_Summary(
                action="evaluation-run",
                prediction_replay_performed=True,
                metric_computed=True,
            )
        ),
        run_materialization=mock.Mock(
            return_value=_Summary(
                action="materialization-run",
                model_loaded=True,
                generation_performed=True,
                feature_forward_performed=True,
            )
        ),
        shard_slugs=lambda: tuple(str(index) for index in range(9)),
        strict_replay=mock.Mock(
            return_value=_Summary(
                action="evaluation-strict-replay",
                prediction_replay_performed=True,
                metric_computed=True,
            )
        ),
        verify_evaluation=mock.Mock(return_value=_Summary(action="evaluation-verified")),
        verify_evaluation_context=mock.Mock(return_value=context),
        verify_materialization=mock.Mock(
            return_value=_Summary(action="materialization-verified")
        ),
        verify_materialization_context=mock.Mock(return_value=context),
    )


class BFCLFailureAwareConfirmationCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli()
        self.environment = dict(self.cli.REQUIRED_ENVIRONMENT)

    def _run(self, argv: list[str], api: SimpleNamespace) -> dict[str, object]:
        stream = io.StringIO()
        with (
            mock.patch.dict(self.cli.os.environ, self.environment, clear=True),
            redirect_stdout(stream),
        ):
            self.assertEqual(self.cli.main(argv, api_loader=lambda: api), 0)
        return json.loads(stream.getvalue())

    def test_import_is_stdlib_only_and_lazy(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        before_loader = source.split("def _load_api", 1)[0]
        self.assertNotIn("numpy", before_loader)
        self.assertNotIn("torch", before_loader)
        self.assertNotIn("safetensors", before_loader)

    def test_offline_and_confirmations_precede_loader(self) -> None:
        loader = mock.Mock(side_effect=AssertionError("loader called"))
        with mock.patch.dict(self.cli.os.environ, self.environment, clear=True):
            with self.assertRaisesRegex(self.cli.BFCLFailureAwareConfirmationCliError, "offline"):
                self.cli.main(["verify-input"], api_loader=loader)
            with self.assertRaisesRegex(
                self.cli.BFCLFailureAwareConfirmationCliError, "confirm-materialization"
            ):
                self.cli.main(["materialize", "--offline"], api_loader=loader)
            with self.assertRaisesRegex(
                self.cli.BFCLFailureAwareConfirmationCliError, "confirm-evaluation"
            ):
                self.cli.main(["evaluate", "--offline"], api_loader=loader)
        loader.assert_not_called()

    def test_verify_input_is_model_and_metric_blind(self) -> None:
        api = _api()
        result = self._run(["verify-input", "--offline"], api)
        self.assertEqual(result["selected_rows_read"], 479)
        self.assertFalse(result["model_loaded"])
        self.assertFalse(result["metric_computed"])
        api.run_materialization.assert_not_called()
        api.run_evaluation.assert_not_called()

    def test_materialize_is_only_model_output_dispatch(self) -> None:
        api = _api()
        result = self._run(
            ["materialize", "--offline", "--confirm-materialization"], api
        )
        self.assertTrue(result["generation_performed"])
        self.assertTrue(result["feature_forward_performed"])
        api.run_materialization.assert_called_once()
        api.run_evaluation.assert_not_called()

    def test_evaluate_is_only_metric_dispatch_and_never_fits(self) -> None:
        api = _api()
        result = self._run(
            ["evaluate", "--offline", "--confirm-evaluation"], api
        )
        self.assertTrue(result["prediction_replay_performed"])
        self.assertTrue(result["metric_computed"])
        self.assertFalse(result["probe_fit_or_refit_performed"])
        api.run_evaluation.assert_called_once()

    def test_structural_verifiers_are_non_metric(self) -> None:
        api = _api()
        for command in ("verify-materialization", "verify"):
            result = self._run([command, "--offline"], api)
            self.assertFalse(result["prediction_replay_performed"])
            self.assertFalse(result["metric_computed"])

    def test_strict_replay_recomputes_metrics_but_never_fits(self) -> None:
        api = _api()
        result = self._run(["strict-replay", "--offline"], api)
        self.assertTrue(result["prediction_replay_performed"])
        self.assertTrue(result["metric_computed"])
        self.assertFalse(result["probe_fit_or_refit_performed"])


if __name__ == "__main__":
    unittest.main()
