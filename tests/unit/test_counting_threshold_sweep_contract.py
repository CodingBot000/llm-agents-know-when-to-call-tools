from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import counting_threshold_sweep_contract as contract


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_counting_threshold_sweep.py"


class CountingThresholdSweepContractTests(unittest.TestCase):
    def test_contract_is_stable_and_raw_free(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value, contract.build_contract())
        encoded = contract.canonical_json_bytes(value).decode()
        for forbidden in ('"records"', '"task_ids"', '"predictions"', '"probabilities"'):
            self.assertNotIn(forbidden, encoded)

    def test_prior_observation_boundary_is_honest(self) -> None:
        prior = contract.build_contract()["prior_observations"]
        self.assertFalse(prior["performance_blind_claim"])
        self.assertTrue(prior["design_informed_by_prior_observations"])
        self.assertIn("48/55", " ".join(prior["known_at_authoring"]))
        self.assertIn("55/55", " ".join(prior["known_at_authoring"]))

    def test_grid_is_exact_and_has_no_winner_selection(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["threshold_grid"], [f"{i / 10:.1f}" for i in range(11)])
        self.assertTrue(value["metric_policy"]["all_thresholds_reported_without_winner_selection"])

    def test_population_metric_and_proxy_boundaries_are_fixed(self) -> None:
        value = contract.build_contract()
        self.assertEqual(value["population"]["binary_valid_count"], 55)
        self.assertEqual(value["metric_policy"]["assigned_denominator"], 55)
        self.assertIsNone(value["proxy_cost_policy"]["dollar_cost_estimate"])
        self.assertIn("not-policy-wall-clock", value["proxy_cost_policy"]["latency_interpretation"])

    def test_threshold_half_must_reproduce_frozen_decision(self) -> None:
        replay = contract.build_contract()["probe_replay"]
        self.assertEqual(replay["selected_candidate_index"], 4)
        self.assertEqual(replay["selected_c"], "0.0001")
        self.assertTrue(replay["threshold_0_5_must_reproduce_frozen_probe_decisions"])

    def test_input_hash_drift_is_rejected(self) -> None:
        forged = dict(contract.EXPECTED_INPUTS["counting_pilot_report"])
        forged["file_sha256"] = "0" * 64
        with patch.dict(contract.EXPECTED_INPUTS, {"counting_pilot_report": forged}):
            with self.assertRaisesRegex(contract.CountingThresholdSweepContractError, "hash differs"):
                contract.build_contract()

    def test_arbitrary_contract_path_is_rejected_without_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaisesRegex(contract.CountingThresholdSweepContractError, "not fixed"):
                contract.write_contract_atomic(contract.build_contract(), path)
            self.assertFalse(path.exists())

    def test_cli_requires_offline_before_import(self) -> None:
        spec = importlib.util.spec_from_file_location("counting_threshold_contract_cli", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.dict(
            sys.modules,
            {"agent_tool_reliability.evaluation.counting_threshold_sweep_contract": None},
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                module.main(("verify",))

    def test_authoring_does_not_import_numeric_packages(self) -> None:
        before = {name for name in sys.modules if name.split(".")[0] in {"numpy", "torch", "sklearn", "safetensors"}}
        contract.build_contract()
        after = {name for name in sys.modules if name.split(".")[0] in {"numpy", "torch", "sklearn", "safetensors"}}
        self.assertEqual(after, before)

    def test_current_contract_matches_fresh_derivation(self) -> None:
        self.assertEqual(contract.verify(), contract.build_contract())


if __name__ == "__main__":
    unittest.main()
