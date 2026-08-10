from __future__ import annotations

import copy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import counting_threshold_sweep_contract as v1
from agent_tool_reliability.evaluation import counting_threshold_sweep_contract_v2 as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_counting_threshold_sweep_v2.py"


class CountingThresholdSweepContractV2Tests(unittest.TestCase):
    def test_only_argument_binding_and_versioned_paths_change(self) -> None:
        old = v1.build_contract()
        new = contract.build_contract()
        for key in contract.V1_UNCHANGED_SECTIONS:
            self.assertEqual(new[key], old[key])
        correction = new["correction_policy"]
        self.assertEqual(correction["v1_policy_sha256"], correction["v2_policy_sha256"])
        self.assertIn("execution_anchors", correction["sole_behavioral_code_change"])
        self.assertTrue(new["output_policy"]["local_report"].endswith("result.v2.json"))

    def test_prior_failure_is_honest_and_v1_bytes_are_anchored(self) -> None:
        value = contract.build_contract()
        prior = value["prior_observations"]
        self.assertTrue(prior["v1_failure_informed"])
        self.assertIn("TypeError", " ".join(prior["known_at_authoring"]))
        self.assertIn("v1_attempt_marker", value["fixed_inputs"])
        self.assertIn("v1_failure_record", value["fixed_inputs"])

    def test_authoring_boundaries_remain_zero(self) -> None:
        boundary = contract.build_contract()["authoring_boundary"]
        self.assertFalse(boundary["saved_parameter_prediction_replay_performed"])
        self.assertFalse(boundary["threshold_metrics_computed"])
        self.assertFalse(boundary["v1_saved_parameter_prediction_replay_reexecuted"])
        self.assertFalse(boundary["v1_threshold_metrics_recomputed"])

    def test_raw_free_contract_and_exact_grid(self) -> None:
        value = contract.build_contract()
        encoded = contract.canonical_json_bytes(value).decode()
        for forbidden in ('"records"', '"task_ids"', '"predictions"', '"probabilities"'):
            self.assertNotIn(forbidden, encoded)
        self.assertEqual(value["threshold_grid"], [f"{index / 10:.1f}" for index in range(11)])

    def test_policy_or_predecessor_tamper_is_rejected(self) -> None:
        forged = contract.build_contract()
        forged["metric_policy"]["assigned_denominator"] = 54
        with self.assertRaisesRegex(contract.CountingThresholdSweepContractV2Error, "differs"):
            contract.validate_contract(forged)
        predecessor = dict(contract.EXPECTED_PREDECESSORS["v1_failure_evidence"])
        predecessor["file_sha256"] = "0" * 64
        with patch.dict(contract.EXPECTED_PREDECESSORS, {"v1_failure_evidence": predecessor}):
            with self.assertRaisesRegex(contract.CountingThresholdSweepContractV2Error, "differs"):
                contract.build_contract()

    def test_arbitrary_contract_path_is_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaisesRegex(contract.CountingThresholdSweepContractV2Error, "not fixed"):
                contract.write_contract_atomic(contract.build_contract(), path)
            self.assertFalse(path.exists())

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("counting_threshold_contract_v2_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.counting_threshold_sweep_contract_v2": None},
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_authoring_does_not_import_numeric_packages(self) -> None:
        before = {
            name for name in sys.modules
            if name.split(".")[0] in {"numpy", "torch", "sklearn", "safetensors"}
        }
        contract.build_contract()
        after = {
            name for name in sys.modules
            if name.split(".")[0] in {"numpy", "torch", "sklearn", "safetensors"}
        }
        self.assertEqual(after, before)

    def test_current_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
