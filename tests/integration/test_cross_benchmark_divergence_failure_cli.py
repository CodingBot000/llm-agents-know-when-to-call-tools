from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest

from scripts import record_cross_benchmark_divergence_failure as cli


class _FakeApi:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def _summary(self) -> SimpleNamespace:
        return SimpleNamespace(
            evidence_file_sha256="a" * 64,
            evidence_semantic_sha256="b" * 64,
            evidence_size_bytes=1234,
            result_json_file_sha256="c" * 64,
            result_markdown_file_sha256="d" * 64,
            result_semantic_sha256="e" * 64,
        )

    def author_failure_evidence(self) -> SimpleNamespace:
        self.calls.append("author")
        return self._summary()

    def verify_failure_evidence(self) -> SimpleNamespace:
        self.calls.append("verify")
        return self._summary()


class CrossBenchmarkDivergenceFailureCliTests(unittest.TestCase):
    def _run(self, args: list[str], fake: _FakeApi) -> dict[str, object]:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main(args, api_loader=lambda: fake), 0)
        return json.loads(output.getvalue())

    def test_author_and_verify_report_exact_non_analysis_boundaries(self) -> None:
        fake = _FakeApi()
        authored = self._run(["author", "--offline"], fake)
        verified = self._run(["verify", "--offline"], fake)
        self.assertEqual(fake.calls, ["author", "verify"])
        for payload in (authored, verified):
            self.assertFalse(payload["aggregate_decomposition_computed"])
            self.assertFalse(payload["aggregate_decomposition_replayed"])
            self.assertFalse(payload["analysis_result_claim_accepted"])
            self.assertFalse(payload["result_files_modified"])
            self.assertFalse(payload["result_metrics_interpreted"])
            self.assertFalse(payload["row_level_values_read"])
            self.assertFalse(payload["fit_prediction_or_tool_operation_performed"])
            self.assertTrue(payload["versioned_verifier_only_correction_required"])

    def test_offline_is_required_and_paths_cannot_be_overridden(self) -> None:
        fake = _FakeApi()
        with self.assertRaises(SystemExit):
            cli.main(["verify"], api_loader=lambda: fake)
        with self.assertRaises(SystemExit):
            cli.main(
                ["verify", "--offline", "--path", "/tmp/result.json"],
                api_loader=lambda: fake,
            )
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
