from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest

from scripts import verify_cross_benchmark_divergence_v2 as cli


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
                preserved_result_file_count=2,
                resume_action="start",
            ),
            object(),
        )

    @staticmethod
    def _summary(action: str, replay: bool):
        return SimpleNamespace(
            action=action,
            evidence_file_sha256="e" * 64,
            evidence_semantic_sha256="f" * 64,
            report_file_sha256="1" * 64,
            report_semantic_sha256="2" * 64,
            corrected_replay_performed=replay,
            result_claim_accepted=True,
        )

    def run_verification_transaction(self):
        self.calls.append("verify-result")
        return self._summary("verified-result", True)

    def verify_outputs_structural(self):
        self.calls.append("verify")
        return self._summary("verified", False)

    def strict_replay(self):
        self.calls.append("strict-replay")
        return self._summary("strict-replayed", True)


class CrossBenchmarkDivergenceVerifierV2CliTests(unittest.TestCase):
    def _run(self, args: list[str], fake: _FakeApi) -> dict[str, object]:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main(args, api_loader=lambda: fake), 0)
        return json.loads(output.getvalue())

    def test_four_commands_report_exact_replay_and_claim_boundaries(self) -> None:
        fake = _FakeApi()
        input_payload = self._run(["verify-input", "--offline"], fake)
        result_payload = self._run(
            ["verify-result", "--offline", "--confirm-verification"], fake
        )
        verify_payload = self._run(["verify", "--offline"], fake)
        replay_payload = self._run(["strict-replay", "--offline"], fake)
        self.assertEqual(
            fake.calls,
            ["verify-input", "verify-result", "verify", "strict-replay"],
        )
        self.assertFalse(input_payload["corrected_aggregate_replay_performed"])
        self.assertFalse(input_payload["result_claim_accepted"])
        self.assertTrue(result_payload["corrected_aggregate_replay_performed"])
        self.assertTrue(result_payload["result_claim_accepted"])
        self.assertFalse(verify_payload["corrected_aggregate_replay_performed"])
        self.assertTrue(replay_payload["corrected_aggregate_replay_performed"])
        for payload in (
            input_payload,
            result_payload,
            verify_payload,
            replay_payload,
        ):
            self.assertFalse(payload["preserved_result_files_modified"])
            self.assertFalse(payload["result_metrics_interpreted"])
            self.assertFalse(payload["row_level_values_read"])
            self.assertFalse(payload["fit_prediction_or_tool_operation_performed"])
            self.assertFalse(
                payload["new_policy_prompt_threshold_or_winner_selected"]
            )

    def test_offline_confirmation_and_fixed_command_surface_are_enforced(self) -> None:
        fake = _FakeApi()
        with self.assertRaises(SystemExit):
            cli.main(["verify-input"], api_loader=lambda: fake)
        with self.assertRaises(SystemExit):
            cli.main(
                ["verify-result", "--offline"], api_loader=lambda: fake
            )
        with self.assertRaises(SystemExit):
            cli.main(
                ["verify", "--offline", "--confirm-verification"],
                api_loader=lambda: fake,
            )
        with self.assertRaises(SystemExit):
            cli.main(
                ["verify-input", "--offline", "--path", "/tmp/result"],
                api_loader=lambda: fake,
            )
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
