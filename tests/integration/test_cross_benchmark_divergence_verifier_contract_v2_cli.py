from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

from scripts import prepare_cross_benchmark_divergence_verifier_v2 as cli


class _FakeApi:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def _summary(self) -> dict[str, object]:
        return {
            "contract_file_sha256": "a" * 64,
            "contract_semantic_sha256": "b" * 64,
            "contract_size_bytes": 1234,
            "corrected_verification_performed": False,
            "planned_runner_file_count": 2,
            "preserved_result_file_count": 2,
        }

    def author_contract(self) -> dict[str, object]:
        self.calls.append("author")
        return self._summary()

    def verify_contract_file(self) -> dict[str, object]:
        self.calls.append("verify")
        return self._summary()


class CrossBenchmarkDivergenceVerifierContractV2CliTests(unittest.TestCase):
    def _run(self, args: list[str], fake: _FakeApi) -> dict[str, object]:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main(args, api_loader=lambda: fake), 0)
        return json.loads(output.getvalue())

    def test_author_and_verify_are_result_blind_and_nonnumeric(self) -> None:
        fake = _FakeApi()
        authored = self._run(["author", "--offline"], fake)
        verified = self._run(["verify", "--offline"], fake)
        self.assertEqual(fake.calls, ["author", "verify"])
        for payload in (authored, verified):
            self.assertFalse(payload["aggregate_decomposition_replayed"])
            self.assertFalse(payload["corrected_verification_performed"])
            self.assertFalse(payload["fit_prediction_or_tool_operation_performed"])
            self.assertFalse(payload["result_files_modified"])
            self.assertFalse(payload["result_metrics_interpreted"])
            self.assertFalse(payload["row_level_values_read"])

    def test_offline_is_required_and_paths_cannot_be_overridden(self) -> None:
        fake = _FakeApi()
        with self.assertRaises(SystemExit):
            cli.main(["verify"], api_loader=lambda: fake)
        with self.assertRaises(SystemExit):
            cli.main(
                ["verify", "--offline", "--path", "/tmp/contract.json"],
                api_loader=lambda: fake,
            )
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
