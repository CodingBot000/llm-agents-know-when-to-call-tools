from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_oracle_final_answer_diagnostic.py"


class OracleFinalAnswerContractCliTests(unittest.TestCase):
    def test_verify_reports_zero_runtime_operations(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        value = json.loads(result.stdout)
        self.assertEqual(value["action"], "verified")
        self.assertEqual(value["task_count"], 3)
        self.assertEqual(value["source_row_values_read"], 0)
        self.assertFalse(value["model_or_tokenizer_loaded"])
        self.assertFalse(value["final_answer_generation_performed"])
        self.assertFalse(value["tool_executed"])

    def test_offline_is_required(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify"], cwd=PROJECT_ROOT, capture_output=True, check=False
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
