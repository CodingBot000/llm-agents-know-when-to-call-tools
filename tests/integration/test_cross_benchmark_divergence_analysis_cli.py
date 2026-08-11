from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from scripts import build_cross_benchmark_divergence_analysis as cli


class _FakeApi:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def verify_production_inputs(self):
        self.calls.append("verify-input")
        return (
            SimpleNamespace(
                contract_file_sha256="a" * 64,
                contract_semantic_sha256="b" * 64,
                execution_commit="c" * 40,
                execution_tree="d" * 40,
                populations=(959, 479),
                resume_action="build",
                source_count=2,
            ),
            {},
            {},
            {},
        )

    def write_analysis(self):
        self.calls.append("build")
        return (
            cli.PROJECT_ROOT / "experiments/analysis/result.json",
            cli.PROJECT_ROOT / "experiments/analysis/result.md",
            {"semantic_sha256": "e" * 64},
        )

    def verify_analysis(self):
        self.calls.append("verify")
        return (
            cli.PROJECT_ROOT / "experiments/analysis/result.json",
            cli.PROJECT_ROOT / "experiments/analysis/result.md",
            {"semantic_sha256": "e" * 64},
        )


class CrossBenchmarkDivergenceAnalysisCliTests(unittest.TestCase):
    def _run(self, argv: list[str], fake: _FakeApi) -> dict[str, object]:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main(argv, api_loader=lambda: fake), 0)
        return json.loads(output.getvalue())

    def test_commands_report_exact_numeric_and_selection_boundaries(self) -> None:
        fake = _FakeApi()
        verified_input = self._run(["verify-input", "--offline"], fake)
        built = self._run(
            ["build", "--offline", "--confirm-analysis"], fake
        )
        verified = self._run(["verify", "--offline"], fake)
        self.assertEqual(fake.calls, ["verify-input", "build", "verify"])
        self.assertFalse(verified_input["aggregate_decomposition_computed"])
        self.assertTrue(built["aggregate_decomposition_computed"])
        self.assertTrue(verified["aggregate_decomposition_replayed"])
        for payload in (verified_input, built, verified):
            self.assertFalse(payload["row_level_values_read"])
            self.assertFalse(payload["fit_prediction_or_tool_operation_performed"])
            self.assertFalse(
                payload["new_policy_prompt_threshold_or_winner_selected"]
            )
            self.assertFalse(payload["pooled_cross_population_effect_computed"])
            self.assertFalse(payload["causal_or_significance_claim_computed"])

    def test_build_requires_exclusive_confirmation_and_offline(self) -> None:
        fake = _FakeApi()
        with self.assertRaises(SystemExit):
            cli.main(["build", "--offline"], api_loader=lambda: fake)
        with self.assertRaises(SystemExit):
            cli.main(["verify-input"], api_loader=lambda: fake)
        with self.assertRaises(SystemExit):
            cli.main(
                ["verify", "--offline", "--confirm-analysis"],
                api_loader=lambda: fake,
            )
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
