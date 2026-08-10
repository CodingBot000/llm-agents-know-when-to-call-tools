from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_recovery_contract as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / (
    "scripts/prepare_toolfailbench_risk_aware_holdout_recovery.py"
)
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_risk_aware_holdout_recovery_contract.py"
)


class ToolFailBenchRiskAwareHoldoutRecoveryContractTests(unittest.TestCase):
    def _value(self):
        return contract.build_contract(
            require_runner_absent=False, require_outputs_absent=False
        )

    def test_only_validator_representation_changes(self) -> None:
        value = self._value()
        correction = value["correction"]
        self.assertEqual(correction["allowed_change_count"], 2)
        self.assertEqual(correction["actual_loading_info_key"], "error_msgs")
        self.assertEqual(correction["actual_parameter_device"], "mps")
        self.assertFalse(correction["model_data_or_scientific_policy_change"])
        self.assertTrue(
            value["scientific_policy"]
            ["v1_holdout_partition_and_policy_inherited_exactly"]
        )

    def test_source_preservation_and_stage_order_are_explicit(self) -> None:
        value = self._value()
        boundaries = value["boundaries"]
        self.assertFalse(
            boundaries["first_shard_generation_feature_or_prediction_reexecution_allowed"]
        )
        self.assertFalse(boundaries["source_candidate_deletion_or_mutation_allowed"])
        self.assertEqual(value["lifecycle"]["remaining_shards"], 19)
        self.assertTrue(value["lifecycle"]["evidence_commit_required_before_evaluation"])
        self.assertTrue(value["prior_observation"]["post_numeric_validator_failure_observed"])
        contract._scan_raw_free(value)

    def test_tampered_policy_or_correction_rejects_after_rehash(self) -> None:
        expected = self._value()
        for path in ("threshold", "correction", "retry"):
            forged = deepcopy(expected)
            if path == "threshold":
                forged["scientific_policy"]["risk_high_threshold_inclusive"] = 0.7
            elif path == "correction":
                forged["correction"]["actual_parameter_device"] = "cpu"
            else:
                forged["lifecycle"]["same_v1_candidate_retry_allowed"] = True
            forged["semantic_sha256"] = contract.semantic_sha256(forged)
            with self.assertRaisesRegex(
                contract.ToolFailBenchRiskAwareHoldoutRecoveryContractError,
                "differs",
            ):
                contract.validate_contract(forged, expected=expected)

    def test_writer_rejects_arbitrary_path(self) -> None:
        payload = contract.pretty_json_bytes(self._value())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaisesRegex(
                contract.ToolFailBenchRiskAwareHoldoutRecoveryContractError,
                "path differs",
            ):
                contract._write_no_clobber(path, payload)
            self.assertFalse(path.exists())

    def test_module_and_cli_are_nonnumeric_and_offline_only(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("import numpy", "import torch", "import transformers"):
            self.assertNotIn(forbidden, source)
        completed = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify"], cwd=PROJECT_ROOT,
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires --offline", completed.stderr)
        redirected = subprocess.run(
            [
                sys.executable, str(SCRIPT_PATH), "verify", "--offline",
                "--path", "/tmp/x",
            ],
            cwd=PROJECT_ROOT, check=False, capture_output=True, text=True,
        )
        self.assertEqual(redirected.returncode, 2)
        self.assertIn("unrecognized arguments", redirected.stderr)

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation freezes")
        value = json.loads(path.read_text(encoding="utf-8"))
        expected = contract.build_contract(
            require_runner_absent=False, require_outputs_absent=False
        )
        self.assertEqual(
            contract.canonical_json_bytes(value),
            contract.canonical_json_bytes(expected),
        )


if __name__ == "__main__":
    unittest.main()
