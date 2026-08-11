from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/prepare_layer_probe_ablation.py"


class LayerProbeAblationContractCliTests(unittest.TestCase):
    def test_contract_import_does_not_load_numeric_stack(self) -> None:
        code = """
import json
import sys
from agent_tool_reliability.evaluation import layer_probe_ablation_contract
print(json.dumps({name: name in sys.modules for name in (
    'numpy', 'safetensors', 'sklearn', 'torch', 'transformers'
)}))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            json.loads(result.stdout),
            {
                "numpy": False,
                "safetensors": False,
                "sklearn": False,
                "torch": False,
                "transformers": False,
            },
        )

    def test_verify_is_offline_metadata_only_and_selection_free(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-contract", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload["action"], "verified")
        self.assertEqual(payload["representation_count_to_fit"], 2)
        self.assertEqual(payload["source_reference_count"], 12)
        self.assertTrue(payload["feature_tensor_hashed_without_numeric_decode"])
        self.assertFalse(payload["fit_or_validation_metric_performed"])
        self.assertFalse(payload["model_generation_or_tool_operation_performed"])
        self.assertFalse(payload["official_test_accessed"])
        self.assertFalse(payload["representation_or_policy_winner_selected"])

        failed = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-contract"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(failed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
