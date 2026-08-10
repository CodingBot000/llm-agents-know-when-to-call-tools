from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import (
    toolfailbench_routing_pilot_recovery_contract as recovery,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/prepare_toolfailbench_routing_pilot_recovery.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_routing_pilot_recovery_contract.py"
)


class ToolFailBenchRecoveryContractTests(unittest.TestCase):
    def test_fresh_contract_is_raw_free_and_freezes_only_runtime_schema_fix(self) -> None:
        value = recovery.build_contract(require_future_runner_absent=False)
        recovery.validate_contract(value)
        self.assertEqual(value["runtime_schema_correction"]["allowed_change_count"], 2)
        self.assertEqual(
            value["runtime_schema_correction"]["loading_info_counts"]["correct"][
                "error_msgs"
            ],
            0,
        )
        self.assertEqual(
            value["runtime_schema_correction"]["parameter_devices"]["correct"],
            ["mps"],
        )
        self.assertTrue(value["execution_plan"]["no_numerical_reexecution"])
        self.assertFalse(value["boundaries"]["evaluation_allowed_in_this_stage"])
        recovery._scan_raw_free(value)

    def test_policy_or_predecessor_tampering_is_rejected(self) -> None:
        value = recovery.build_contract(require_future_runner_absent=False)
        for mutation in (
            lambda x: x["inherited_scientific_policy"].__setitem__(
                "metric_policy_changed", True
            ),
            lambda x: x["runtime_schema_correction"]["parameter_devices"].__setitem__(
                "correct", ["cpu"]
            ),
            lambda x: x["predecessor"].__setitem__("commit", "0" * 40),
        ):
            forged = deepcopy(value)
            mutation(forged)
            forged["semantic_sha256"] = recovery.semantic_sha256(forged)
            with self.assertRaisesRegex(
                recovery.ToolFailBenchRecoveryContractError, "differs"
            ):
                recovery.validate_contract(forged)

    def test_raw_keys_and_nonfinite_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            recovery.ToolFailBenchRecoveryContractError, "forbidden"
        ):
            recovery._scan_raw_free({"nested": {"records": []}})
        with self.assertRaisesRegex(
            recovery.ToolFailBenchRecoveryContractError, "non-finite"
        ):
            recovery.canonical_json_bytes({"value": float("nan")})

    def test_public_writer_rejects_arbitrary_path_without_creating_it(self) -> None:
        with TemporaryDirectory() as directory:
            target = Path(directory) / "contract.json"
            with self.assertRaisesRegex(
                recovery.ToolFailBenchRecoveryContractError, "destination"
            ):
                recovery._write_no_clobber(target, b"{}\n")
            self.assertFalse(target.exists())

    def test_module_is_stdlib_only_and_cli_requires_offline(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("import numpy", "import torch", "import transformers"):
            self.assertNotIn(forbidden, source)
        completed = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires --offline", completed.stderr)


if __name__ == "__main__":
    unittest.main()
