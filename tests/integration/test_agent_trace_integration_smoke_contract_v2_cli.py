from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_agent_trace_integration_smoke_v2.py"


class AgentTraceIntegrationSmokeContractV2CliTests(unittest.TestCase):
    def test_verify_reports_environment_anchor_without_runtime(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(result.stdout)
        self.assertEqual(summary["action"], "verified")
        self.assertTrue(summary["workflow_environment_anchored"])
        self.assertFalse(summary["langgraph_imported_or_invoked"])
        self.assertFalse(summary["production_marker_trace_or_result_created"])

    def test_offline_is_required(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
