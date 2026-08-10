from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProjectCheckCliTests(unittest.TestCase):
    def test_list_is_offline_and_declares_clean_checkout_boundary(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/check.py", "list", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertTrue(value["full_requires_local_ignored_artifacts"])
        self.assertIn("tests.unit.test_resource_snapshot", value["portable_test_modules"])


if __name__ == "__main__":
    unittest.main()
