from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/build_toolfailbench_failure_analysis.py"


class ToolFailBenchFailureAnalysisCliTests(unittest.TestCase):
    def test_verify_is_offline_readonly_and_selection_free(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"action":"verified"', result.stdout)
        self.assertIn('"descriptive_analysis_performed":false', result.stdout)
        self.assertIn(
            '"model_prediction_metric_or_tool_operation_performed":false',
            result.stdout,
        )
        self.assertIn('"policy_prompt_threshold_or_winner_selected":false', result.stdout)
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
