from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_cross_benchmark_divergence_analysis.py"


class CrossBenchmarkDivergenceContractCliTests(unittest.TestCase):
    def test_verify_is_offline_and_does_not_run_analysis_or_select_policy(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-contract", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload["action"], "verified")
        self.assertEqual(payload["source_count"], 2)
        self.assertTrue(payload["aggregate_source_validation_performed"])
        self.assertFalse(payload["cross_benchmark_decomposition_computed"])
        self.assertFalse(payload["fit_prediction_or_tool_operation_performed"])
        self.assertFalse(
            payload["new_policy_prompt_threshold_or_winner_selected"]
        )
        self.assertFalse(payload["row_level_values_read"])

        failed = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-contract"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(failed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
