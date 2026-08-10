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


SCRIPT = Path(__file__).resolve().parents[2] / (
    "scripts/run_toolfailbench_risk_aware_holdout_v2.py"
)


def _load_cli():
    spec = importlib.util.spec_from_file_location("risk_holdout_v2_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class _Summary:
    action: str = "fixture"
    recovered_rows: int = 48
    source_candidate_modified: bool = False
    model_loaded: bool = False
    generation_performed: bool = False
    feature_forward_performed: bool = False
    prediction_replay_performed: bool = False
    metric_computed: bool = False
    tool_execution_performed: bool = False
    evidence_file_sha256: str | None = None
    evidence_semantic_sha256: str | None = None


class _Error(RuntimeError):
    pass


def _api() -> SimpleNamespace:
    context = SimpleNamespace(
        dataset_fingerprint="a" * 64,
        execution={"files_sha256": "b" * 64},
        rows=tuple(range(959)),
        tokenization_fingerprint="c" * 64,
    )
    return SimpleNamespace(
        contract_sha256="d" * 64,
        error_types=lambda: (_Error,),
        evaluation_paths=lambda: object(),
        inspect_evaluation=lambda *_: "start",
        inspect_materialization=lambda *_: "recover-first-shard",
        inspect_recovery=lambda: "start",
        materialization_manifest=lambda: Path("fixture"),
        run_evaluation=mock.Mock(return_value=_Summary(
            action="evaluation-run", prediction_replay_performed=True,
            metric_computed=True,
        )),
        run_materialization=mock.Mock(return_value=_Summary(
            action="materialization-run", model_loaded=True,
            generation_performed=True, feature_forward_performed=True,
        )),
        run_recovery=mock.Mock(return_value=_Summary(action="first-shard-recovered")),
        shard_slugs=lambda: tuple(str(index) for index in range(20)),
        strict_replay=mock.Mock(return_value=_Summary(
            action="evaluation-strict-replay", prediction_replay_performed=True,
            metric_computed=True,
        )),
        verify_evaluation=mock.Mock(return_value=_Summary(action="evaluation-verified")),
        verify_evaluation_context=mock.Mock(return_value=context),
        verify_materialization=mock.Mock(return_value=_Summary(
            action="materialization-verified"
        )),
        verify_materialization_context=mock.Mock(return_value=context),
        verify_recovery=mock.Mock(return_value=_Summary(action="recovery-verified")),
    )


class ToolFailBenchRiskAwareHoldoutV2CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli()
        self.environment = dict(self.cli.REQUIRED_ENVIRONMENT)

    def _run(self, argv: list[str], api: SimpleNamespace) -> dict[str, object]:
        stream = io.StringIO()
        with mock.patch.dict(
            self.cli.os.environ, self.environment, clear=True
        ), redirect_stdout(stream):
            self.assertEqual(self.cli.main(argv, api_loader=lambda: api), 0)
        return json.loads(stream.getvalue())

    def test_import_is_stdlib_only_and_lazy(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        before_loader = source.split("def _load_api", 1)[0]
        for forbidden in ("numpy", "torch", "safetensors"):
            self.assertNotIn(forbidden, before_loader)

    def test_offline_and_exact_confirmations_precede_loader(self) -> None:
        loader = mock.Mock(side_effect=AssertionError("loader called"))
        with mock.patch.dict(self.cli.os.environ, self.environment, clear=True):
            for argv, phrase in (
                (["verify-input"], "offline"),
                (["recover-first-shard", "--offline"], "confirm-recovery"),
                (["materialize", "--offline"], "confirm-materialization"),
                (["evaluate", "--offline"], "confirm-evaluation"),
            ):
                with self.subTest(argv=argv), self.assertRaisesRegex(
                    self.cli.ToolFailBenchRiskAwareHoldoutV2CliError, phrase
                ):
                    self.cli.main(argv, api_loader=loader)
        loader.assert_not_called()

    def test_verify_input_reports_recovery_without_numeric_dispatch(self) -> None:
        api = _api()
        result = self._run(["verify-input", "--offline"], api)
        self.assertEqual(result["holdout_rows_read"], 959)
        self.assertEqual(result["recovery_resume_action"], "start")
        self.assertFalse(result["model_loaded"])
        self.assertFalse(result["metric_computed"])
        api.run_recovery.assert_not_called()
        api.run_materialization.assert_not_called()

    def test_recovery_is_nonnumeric_and_separate(self) -> None:
        api = _api()
        result = self._run(
            ["recover-first-shard", "--offline", "--confirm-recovery"], api
        )
        self.assertEqual(result["recovered_rows"], 48)
        self.assertFalse(result["generation_performed"])
        self.assertFalse(result["feature_forward_performed"])
        self.assertFalse(result["source_candidate_modified"])
        api.run_recovery.assert_called_once()
        api.run_materialization.assert_not_called()

    def test_materialize_and_evaluate_are_disjoint(self) -> None:
        api = _api()
        materialize = self._run(
            ["materialize", "--offline", "--confirm-materialization"], api
        )
        self.assertTrue(materialize["generation_performed"])
        self.assertFalse(materialize["metric_computed"])
        evaluate = self._run(
            ["evaluate", "--offline", "--confirm-evaluation"], api
        )
        self.assertTrue(evaluate["metric_computed"])
        self.assertTrue(evaluate["prediction_replay_performed"])

    def test_structural_verifiers_are_nonnumeric(self) -> None:
        api = _api()
        for command in ("verify-recovery", "verify-materialization", "verify"):
            result = self._run([command, "--offline"], api)
            self.assertFalse(result["generation_performed"])
            self.assertFalse(result["prediction_replay_performed"])
            self.assertFalse(result["metric_computed"])

    def test_strict_replay_never_fits(self) -> None:
        api = _api()
        result = self._run(["strict-replay", "--offline"], api)
        self.assertTrue(result["prediction_replay_performed"])
        self.assertTrue(result["metric_computed"])
        self.assertFalse(result["probe_fit_partial_fit_or_refit_performed"])


if __name__ == "__main__":
    unittest.main()
