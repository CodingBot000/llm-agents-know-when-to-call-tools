from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_agent_trace_adapter_contract.py"


class AgentTraceAdapterContractCliTests(unittest.TestCase):
    def test_verify_is_stdlib_only_and_runtime_blind(self) -> None:
        code = f"""
import importlib.util, json, sys
p={str(SCRIPT)!r}
s=importlib.util.spec_from_file_location('isolated_agent_trace_adapter_contract_cli', p)
m=importlib.util.module_from_spec(s)
sys.modules[s.name]=m
s.loader.exec_module(m)
m.main(['verify','--offline'])
print(json.dumps({{name: name in sys.modules for name in (
    'numpy', 'torch', 'safetensors', 'sklearn', 'langgraph'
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
        self.assertEqual(summary["event_field_count"], 15)
        self.assertEqual(summary["existing_local_trace_rows_read"], 0)
        self.assertFalse(summary["model_or_agent_invoked"])
        self.assertFalse(summary["workflow_invoked"])
        self.assertFalse(summary["tool_executed"])
        self.assertFalse(summary["performance_metric_computed"])
        self.assertFalse(summary["production_trace_written"])
        self.assertEqual(
            imports,
            {
                "numpy": False,
                "torch": False,
                "safetensors": False,
                "sklearn": False,
                "langgraph": False,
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
