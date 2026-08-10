from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/evaluate.py"


class UnifiedEvalHarnessCliTests(unittest.TestCase):
    def test_list_and_verify_are_offline_and_nonnumeric(self) -> None:
        for command in ("list", "verify"):
            result = subprocess.run(
                [sys.executable, str(SCRIPT), command, "--offline"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(result.stdout)
            self.assertEqual(payload["source_count"], 9)
            self.assertFalse(payload["metric_recomputation_performed"])
            self.assertFalse(payload["model_prediction_fit_or_tool_operation_performed"])
            self.assertFalse(payload["policy_prompt_threshold_or_winner_selected"])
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
