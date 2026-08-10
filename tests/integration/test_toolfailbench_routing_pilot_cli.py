from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/run_toolfailbench_routing_pilot.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "toolfailbench_routing_pilot_cli", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load ToolFailBench routing-pilot CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


@dataclass(frozen=True)
class _Summary:
    action: str
    model_loaded: bool = False
    generation_performed: bool = False
    feature_forward_performed: bool = False
    prediction_replay_performed: bool = False
    metric_computed: bool = False
    tool_execution_performed: bool = False
    row_count: int = 40
    evidence_file_sha256: str | None = None
    evidence_semantic_sha256: str | None = None


def _fake_api(*, run_action: str = "run") -> tuple[SimpleNamespace, list[str]]:
    calls: list[str] = []

    def operation(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            del args, kwargs
            calls.append(name)
            return result

        return call

    materialization_context = SimpleNamespace(
        dataset_fingerprint="1" * 64,
        git_provenance={"files_sha256": "2" * 64},
        rows=tuple(range(40)),
        tokenization_fingerprint="3" * 64,
    )
    evaluation_context = object()
    materialization_run = _Summary(
        action=run_action,
        model_loaded=run_action == "run",
        generation_performed=run_action == "run",
        feature_forward_performed=run_action == "run",
        evidence_file_sha256="4" * 64,
        evidence_semantic_sha256="5" * 64,
    )
    evaluation_run = _Summary(
        action=run_action,
        prediction_replay_performed=run_action in {"run", "finalize_evidence"},
        metric_computed=run_action in {"run", "finalize_evidence"},
        evidence_file_sha256="6" * 64,
        evidence_semantic_sha256="7" * 64,
    )
    return (
        SimpleNamespace(
            contract_sha256="8" * 64,
            error=RuntimeError,
            evaluation_paths=operation("evaluation-paths", "evaluation-paths"),
            inspect_evaluation=operation("inspect-evaluation", "start"),
            inspect_materialization=operation("inspect-materialization", "start"),
            materialization_paths=operation(
                "materialization-paths", "materialization-paths"
            ),
            run_evaluation=operation("run-evaluation", evaluation_run),
            run_materialization=operation(
                "run-materialization", materialization_run
            ),
            strict_replay=operation(
                "strict-replay",
                _Summary(
                    action="strict-replay",
                    prediction_replay_performed=True,
                    metric_computed=True,
                ),
            ),
            verify_evaluation=operation(
                "verify-evaluation", _Summary(action="verified")
            ),
            verify_evaluation_context=operation(
                "verify-evaluation-context", evaluation_context
            ),
            verify_materialization=operation(
                "verify-materialization", _Summary(action="verified")
            ),
            verify_materialization_context=operation(
                "verify-materialization-context", materialization_context
            ),
        ),
        calls,
    )


class ToolFailBenchRoutingPilotCliTests(unittest.TestCase):
    def _run(self, argv: list[str], api: object) -> dict[str, object]:
        output = io.StringIO()
        with (
            mock.patch.dict(os.environ, CLI.REQUIRED_ENVIRONMENT, clear=False),
            redirect_stdout(output),
        ):
            self.assertEqual(CLI.main(argv, api_loader=lambda: api), 0)
        return json.loads(output.getvalue())

    def test_import_is_stdlib_only_and_lazy(self) -> None:
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('isolated_routing_pilot_cli', {str(SCRIPT_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{
  'core': 'agent_tool_reliability.agent.toolfailbench_routing_pilot' in sys.modules,
  'numpy': 'numpy' in sys.modules,
  'torch': 'torch' in sys.modules,
}}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            json.loads(completed.stdout),
            {"core": False, "numpy": False, "torch": False},
        )

    def test_offline_confirmation_and_environment_gates_precede_loader(self) -> None:
        cases = (
            ["verify-input"],
            ["materialize", "--offline"],
            ["evaluate", "--offline"],
            ["verify", "--offline", "--confirm-evaluation"],
            [
                "materialize",
                "--offline",
                "--confirm-materialization",
                "--confirm-evaluation",
            ],
        )
        for argv in cases:
            calls = 0

            def forbidden() -> object:
                nonlocal calls
                calls += 1
                raise AssertionError("loader must not run")

            with self.subTest(argv=argv), self.assertRaises(
                CLI.ToolFailBenchRoutingPilotCliError
            ):
                CLI.main(argv, api_loader=forbidden)
            self.assertEqual(calls, 0)
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                CLI.ToolFailBenchRoutingPilotCliError, "fixed environment differs"
            ):
                CLI.main(["verify-input", "--offline"], api_loader=forbidden)
        self.assertEqual(calls, 0)

    def test_verify_input_is_tokenization_only_and_metric_blind(self) -> None:
        api, calls = _fake_api()
        result = self._run(["verify-input", "--offline"], api)
        self.assertEqual(
            calls,
            [
                "verify-materialization-context",
                "materialization-paths",
                "inspect-materialization",
            ],
        )
        self.assertEqual(result["action"], "verified-input")
        self.assertTrue(result["selected_task_rows_read"])
        self.assertTrue(result["tokenization_performed"])
        self.assertFalse(result["model_loaded"])
        self.assertFalse(result["generation_performed"])
        self.assertFalse(result["metric_computed"])

    def test_materialize_is_the_only_generation_dispatch(self) -> None:
        api, calls = _fake_api()
        result = self._run(
            ["materialize", "--offline", "--confirm-materialization"], api
        )
        self.assertEqual(
            calls, ["verify-materialization-context", "run-materialization"]
        )
        self.assertTrue(result["model_loaded"])
        self.assertTrue(result["generation_performed"])
        self.assertTrue(result["feature_forward_performed"])
        self.assertFalse(result["metric_computed"])
        self.assertFalse(result["tool_execution_performed"])

    def test_evaluate_is_the_only_initial_metric_dispatch(self) -> None:
        api, calls = _fake_api()
        result = self._run(
            ["evaluate", "--offline", "--confirm-evaluation"], api
        )
        self.assertEqual(calls, ["verify-evaluation-context", "run-evaluation"])
        self.assertTrue(result["prediction_replay_performed"])
        self.assertTrue(result["metric_computed"])
        self.assertFalse(result["probe_fit_or_refit_performed"])
        self.assertFalse(result["tool_execution_performed"])

    def test_verify_commands_are_structural_and_non_numeric(self) -> None:
        api, calls = _fake_api()
        materialization = self._run(
            ["verify-materialization", "--offline"], api
        )
        evaluation = self._run(["verify", "--offline"], api)
        self.assertEqual(calls, ["verify-materialization", "verify-evaluation"])
        for result in (materialization, evaluation):
            self.assertFalse(result["model_loaded"])
            self.assertFalse(result["generation_performed"])
            self.assertFalse(result["prediction_replay_performed"])
            self.assertFalse(result["metric_computed"])

    def test_strict_replay_recomputes_prediction_and_metric_without_fit(self) -> None:
        api, calls = _fake_api()
        result = self._run(["strict-replay", "--offline"], api)
        self.assertEqual(calls, ["strict-replay"])
        self.assertTrue(result["prediction_replay_performed"])
        self.assertTrue(result["metric_computed"])
        self.assertFalse(result["model_loaded"])
        self.assertFalse(result["generation_performed"])
        self.assertFalse(result["probe_fit_or_refit_performed"])

    def test_skip_summary_does_not_claim_replay_or_metric(self) -> None:
        api, calls = _fake_api(run_action="skip")
        result = self._run(
            ["evaluate", "--offline", "--confirm-evaluation"], api
        )
        self.assertEqual(calls, ["verify-evaluation-context", "run-evaluation"])
        self.assertEqual(result["action"], "skip")
        self.assertFalse(result["prediction_replay_performed"])
        self.assertFalse(result["metric_computed"])


if __name__ == "__main__":
    unittest.main()
