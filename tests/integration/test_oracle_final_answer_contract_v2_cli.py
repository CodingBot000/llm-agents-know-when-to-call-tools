from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/prepare_oracle_final_answer_diagnostic_v2.py"


class OracleFinalAnswerContractV2CliTests(unittest.TestCase):
    def test_verify_is_runtime_blind(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify", "--offline"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        value = json.loads(result.stdout)
        self.assertFalse(value["behavior_policy_changed"])
        self.assertFalse(value["production_operation_performed"])
        self.assertEqual(value["tokenizers_parallelism"], "false")


if __name__ == "__main__":
    unittest.main()
