from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/recover_toolfailbench_routing_pilot_materialization_v2.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("toolfailbench_recovery_cli", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load recovery CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


@dataclass(frozen=True)
class _Result:
    action: str
    source_candidate_read: bool
    full_candidate_verified: bool
    generation_performed: bool
    feature_forward_performed: bool
    prediction_or_metric_computed: bool
    probe_fit_or_refit_performed: bool
    tool_execution_performed: bool
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


class _FakeApi:
    class ToolFailBenchRecoveryError(RuntimeError):
        pass

    calls: list[str] = []

    @classmethod
    def verify_recovery_input(cls, *, require_clean: bool):
        cls.calls.append(f"verify-input:{require_clean}")
        return SimpleNamespace(
            contract_file_sha256="a" * 64,
            execution={"files_sha256": "b" * 64},
        )

    @classmethod
    def inspect_recovery_state(cls):
        cls.calls.append("inspect")
        return "start"

    @classmethod
    def run_production_recovery(cls):
        cls.calls.append("recover")
        return _Result(
            "run", True, True, False, False, False, False, False, "c" * 64,
            "d" * 64,
        )

    @classmethod
    def verify_production_recovery(cls):
        cls.calls.append("verify")
        return _Result(
            "verified", True, False, False, False, False, False, False,
            "c" * 64, "d" * 64,
        )


class ToolFailBenchRecoveryCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original = CLI._load_api
        CLI._load_api = lambda: _FakeApi
        _FakeApi.calls = []

    def tearDown(self) -> None:
        CLI._load_api = self.original

    def _run(self, arguments: list[str]) -> dict[str, object]:
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(CLI.main(arguments), 0)
        return json.loads(output.getvalue())

    def test_verify_input_is_read_only_and_reports_start(self) -> None:
        value = self._run(["verify-input", "--offline"])
        self.assertEqual(value["resume_action"], "start")
        self.assertFalse(value["generation_performed"])
        self.assertFalse(value["prediction_or_metric_computed"])
        self.assertEqual(_FakeApi.calls, ["verify-input:True", "inspect"])

    def test_recover_and_verify_dispatch_fixed_commands(self) -> None:
        recovered = self._run(["recover", "--offline", "--confirm-recovery"])
        self.assertEqual(recovered["action"], "run")
        self.assertTrue(recovered["full_candidate_verified"])
        self.assertEqual(_FakeApi.calls, ["recover"])
        _FakeApi.calls = []
        verified = self._run(["verify", "--offline"])
        self.assertEqual(verified["action"], "verified")
        self.assertFalse(verified["full_candidate_verified"])
        self.assertEqual(_FakeApi.calls, ["verify"])


if __name__ == "__main__":
    unittest.main()
