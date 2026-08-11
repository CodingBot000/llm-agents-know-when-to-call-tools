from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_layer_probe_ablation_recovery_v2.py"


class LayerProbeAblationRecoveryContractV2CliTests(unittest.TestCase):
    def test_verify_is_stdlib_only_and_result_free(self) -> None:
        code = f"""
import importlib.util, json, sys
p={str(SCRIPT)!r}
s=importlib.util.spec_from_file_location('isolated_recovery_contract_cli', p)
m=importlib.util.module_from_spec(s)
sys.modules[s.name]=m
s.loader.exec_module(m)
m.main(['verify','--offline'])
print(json.dumps({{name: name in sys.modules for name in (
    'numpy', 'safetensors', 'sklearn', 'scipy'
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
        self.assertFalse(summary["metric_values_read"])
        self.assertFalse(summary["numeric_tensor_decoded"])
        self.assertFalse(summary["production_command_retried"])
        self.assertFalse(summary["result_claim_accepted"])
        self.assertEqual(
            imports,
            {
                "numpy": False,
                "safetensors": False,
                "sklearn": False,
                "scipy": False,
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
