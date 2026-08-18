from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_agent_trace_integration_smoke.py"


class AgentTraceIntegrationSmokeContractCliTests(unittest.TestCase):
    def test_verify_is_stdlib_only_and_runtime_blind(self) -> None:
        code = f"""
import importlib.util, json, sys
p={str(SCRIPT)!r}
s=importlib.util.spec_from_file_location('isolated_integration_smoke_contract_cli', p)
m=importlib.util.module_from_spec(s)
sys.modules[s.name]=m
s.loader.exec_module(m)
m.main(['verify','--offline'])
print(json.dumps({{name: name in sys.modules for name in (
    'langgraph', 'numpy', 'torch', 'sklearn', 'safetensors'
)}}))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        summary, imports = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(summary["action"], "verified")
        self.assertEqual(summary["case_count"], 3)
        self.assertFalse(summary["adapter_invoked"])
        self.assertFalse(summary["langgraph_imported_or_invoked"])
        self.assertFalse(summary["model_or_probe_invoked"])
        self.assertFalse(summary["production_trace_written"])
        self.assertFalse(summary["tool_executed"])
        self.assertEqual(
            imports,
            {
                "langgraph": False,
                "numpy": False,
                "torch": False,
                "sklearn": False,
                "safetensors": False,
            },
        )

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
