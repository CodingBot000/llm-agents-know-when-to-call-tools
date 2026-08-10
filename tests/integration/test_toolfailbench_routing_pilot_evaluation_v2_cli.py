from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/evaluate_toolfailbench_routing_pilot_v2.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("toolfailbench_eval_v2_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load evaluation-v2 CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


@dataclass(frozen=True)
class _Result:
    action: str
    model_loaded: bool
    generation_performed: bool
    feature_forward_performed: bool
    prediction_replay_performed: bool
    metric_computed: bool
    tool_execution_performed: bool
    row_count: int
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


class _FakeApi:
    class Error(RuntimeError):
        pass

    calls: list[str] = []
    contract_sha256 = "a" * 64
    error = Error

    @classmethod
    def verify_context(cls, *, require_clean: bool):
        cls.calls.append(f"context:{require_clean}")
        return SimpleNamespace(
            dataset_fingerprint="b" * 64,
            git_provenance={"files_sha256": "c" * 64},
            rows=tuple(range(40)),
        )

    @classmethod
    def inspect(cls):
        cls.calls.append("inspect")
        return "start"

    @classmethod
    def _result(cls, action: str, replay: bool, metric: bool):
        cls.calls.append(action)
        return _Result(
            action, False, False, False, replay, metric, False, 40,
            "d" * 64, "e" * 64,
        )

    run = classmethod(lambda cls: cls._result("run", True, True))
    verify = classmethod(lambda cls: cls._result("verified", False, False))
    strict_replay = classmethod(lambda cls: cls._result("strict-replay", True, True))


class ToolFailBenchEvaluationV2CliTests(unittest.TestCase):
    def setUp(self) -> None:
        _FakeApi.calls = []
        self.environment = {name: os.environ.get(name) for name in CLI.REQUIRED_ENVIRONMENT}
        os.environ.update(CLI.REQUIRED_ENVIRONMENT)

    def tearDown(self) -> None:
        for name, value in self.environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def _run(self, arguments: list[str]) -> dict[str, object]:
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(CLI.main(arguments, api_loader=lambda: _FakeApi), 0)
        return json.loads(output.getvalue())

    def test_verify_input_is_nonnumeric(self) -> None:
        result = self._run(["verify-input", "--offline"])
        self.assertEqual(result["evaluation_resume_action"], "start")
        self.assertFalse(result["metric_computed"])
        self.assertFalse(result["prediction_replay_performed"])
        self.assertEqual(_FakeApi.calls, ["context:True", "inspect"])

    def test_evaluate_verify_and_strict_replay_are_disjoint(self) -> None:
        result = self._run(["evaluate", "--offline", "--confirm-evaluation"])
        self.assertTrue(result["metric_computed"])
        self.assertEqual(_FakeApi.calls, ["run"])
        _FakeApi.calls = []
        result = self._run(["verify", "--offline"])
        self.assertFalse(result["metric_computed"])
        self.assertEqual(_FakeApi.calls, ["verified"])
        _FakeApi.calls = []
        result = self._run(["strict-replay", "--offline"])
        self.assertTrue(result["metric_computed"])
        self.assertEqual(_FakeApi.calls, ["strict-replay"])

    def test_offline_confirmation_and_environment_are_fail_closed(self) -> None:
        with self.assertRaises(CLI.ToolFailBenchEvaluationV2CliError):
            CLI.main(["verify-input"], api_loader=lambda: _FakeApi)
        with self.assertRaises(CLI.ToolFailBenchEvaluationV2CliError):
            CLI.main(["evaluate", "--offline"], api_loader=lambda: _FakeApi)
        with self.assertRaises(CLI.ToolFailBenchEvaluationV2CliError):
            CLI.main(
                ["verify", "--offline", "--confirm-evaluation"],
                api_loader=lambda: _FakeApi,
            )
        os.environ["OMP_NUM_THREADS"] = "2"
        with self.assertRaises(CLI.ToolFailBenchEvaluationV2CliError):
            CLI.main(["verify-input", "--offline"], api_loader=lambda: _FakeApi)
        self.assertEqual(_FakeApi.calls, [])


if __name__ == "__main__":
    unittest.main()
