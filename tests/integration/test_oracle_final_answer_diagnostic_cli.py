from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/run_oracle_final_answer_diagnostic.py"


class OracleFinalAnswerDiagnosticCliTests(unittest.TestCase):
    def test_cli_gates_and_read_only_input_summary(self) -> None:
        for arguments in (
            ("verify-input",),
            ("run", "--offline"),
            ("verify", "--offline", "--confirm-final-answer"),
        ):
            result = subprocess.run(
                [sys.executable, str(SCRIPT), *arguments],
                cwd=PROJECT_ROOT,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-input", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        value = json.loads(result.stdout)
        self.assertEqual(value["action"], "verified-input")
        self.assertFalse(value["final_answer_generation_performed"])
        self.assertFalse(value["raw_or_sensitive_value_emitted"])


if __name__ == "__main__":
    unittest.main()
