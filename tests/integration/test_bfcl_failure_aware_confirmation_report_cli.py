from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/build_bfcl_failure_aware_confirmation_report.py"


class BFCLFailureAwareConfirmationReportCliTests(unittest.TestCase):
    def test_verify_is_offline_nonnumeric_and_selection_free(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"action":"verified"', result.stdout)
        self.assertIn('"metric_evaluation_performed":false', result.stdout)
        self.assertIn(
            '"model_prediction_or_tool_operation_performed":false',
            result.stdout,
        )
        self.assertIn(
            '"policy_or_winner_selection_performed":false', result.stdout
        )
        failed = subprocess.run(
            [sys.executable, str(SCRIPT), "verify"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(failed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
