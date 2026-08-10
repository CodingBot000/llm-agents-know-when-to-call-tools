from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ObserveResourcesCliTests(unittest.TestCase):
    def _run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "scripts/observe_resources.py", *arguments],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

    def test_explain_and_current_snapshot_are_offline_and_explicit_unit(self) -> None:
        explained = self._run("explain", "--offline")
        self.assertEqual(explained.returncode, 0, explained.stderr)
        explanation = json.loads(explained.stdout)
        self.assertFalse(explanation["network_performed"])
        self.assertFalse(explanation["interpretation"]["historical_99gb_cause_established"])

        captured = self._run("snapshot", "--offline")
        self.assertEqual(captured.returncode, 0, captured.stderr)
        snapshot = json.loads(captured.stdout)
        self.assertEqual(snapshot["units"], "bytes")
        self.assertGreater(snapshot["rss_bytes"], 0)
        self.assertGreater(snapshot["virtual_size_bytes"], 0)
        self.assertGreater(snapshot["physical_memory_bytes"], 0)

    def test_offline_is_required(self) -> None:
        result = self._run("explain")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires --offline", result.stderr)


if __name__ == "__main__":
    unittest.main()
