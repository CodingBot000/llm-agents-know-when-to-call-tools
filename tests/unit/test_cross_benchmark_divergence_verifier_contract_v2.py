from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_verifier_contract_v2 as contract,
)


class CrossBenchmarkDivergenceVerifierContractV2Tests(unittest.TestCase):
    def _value(self) -> dict[str, object]:
        return contract.build_contract(
            require_runner_absent=False,
            require_outputs_absent=False,
        )

    def test_single_change_is_mapping_order_semantics_only(self) -> None:
        value = self._value()
        correction = value["correction"]
        self.assertEqual(correction["allowed_change_count"], 1)
        self.assertEqual(
            correction["scope"], "stored_runner_source_mapping_order_only"
        )
        self.assertFalse(correction["mapping_entry_order_is_semantic"])
        self.assertTrue(correction["exact_per_key_sha256_required"])
        self.assertTrue(
            correction["stored_commit_tree_blob_and_ancestry_checks_required"]
        )
        self.assertEqual(
            set(correction["exact_expected_key_set"]),
            set(contract.ORIGINAL_RUNNER_FILES),
        )

    def test_result_policy_and_bytes_remain_immutable(self) -> None:
        value = self._value()
        boundaries = value["boundaries"]
        preservation = value["preservation"]
        self.assertFalse(
            boundaries["result_bytes_delete_move_modify_or_overwrite_allowed"]
        )
        self.assertFalse(boundaries["result_metric_interpretation_during_correction_allowed"])
        self.assertFalse(preservation["decomposition_formula_or_reconciliation_change_allowed"])
        self.assertFalse(preservation["markdown_renderer_change_allowed"])
        self.assertFalse(preservation["source_aggregate_or_population_change_allowed"])
        self.assertEqual(
            value["prior_observation"]["preserved_result_semantic_sha256"],
            contract.RESULT_SEMANTIC_SHA256,
        )

    def test_lifecycle_separates_input_structural_and_strict_replay(self) -> None:
        value = self._value()
        lifecycle = value["lifecycle"]
        self.assertEqual(
            lifecycle["commands"],
            ["verify-input", "verify-result", "verify", "strict-replay"],
        )
        self.assertFalse(lifecycle["verify_input_replay_allowed"])
        self.assertFalse(lifecycle["verify_structural_replay_allowed"])
        self.assertFalse(lifecycle["strict_replay_writes_allowed"])
        self.assertTrue(lifecycle["contract_commit_required_before_corrected_verification"])
        self.assertTrue(lifecycle["durable_marker_before_source_aggregate_load_or_replay"])
        self.assertEqual(
            lifecycle["state_machine"]["final_present_evidence_absent"],
            "evidence-only-finalize-no-replay",
        )
        self.assertEqual(
            lifecycle["final_inventory"], [contract.VERIFICATION_REPORT_LEAF]
        )
        self.assertTrue(lifecycle["verification_evidence_published_last"])
        schema = value["future_evidence_schema"]
        self.assertEqual(schema["status"], "verified")
        self.assertFalse(schema["metric_or_decomposition_values_persisted"])
        self.assertFalse(value["predecessor_result_files_tracked"])
        self.assertFalse(
            value["future_local_report_schema"][
                "metric_or_decomposition_values_persisted"
            ]
        )

    def test_rehashed_correction_policy_or_acceptance_tamper_rejects(self) -> None:
        expected = self._value()
        for case in ("order", "renderer", "claim", "runner", "evidence"):
            forged = deepcopy(expected)
            if case == "order":
                forged["correction"]["mapping_entry_order_is_semantic"] = True
            elif case == "renderer":
                forged["preservation"]["markdown_renderer_change_allowed"] = True
            elif case == "claim":
                forged["failure_on_corrected_verification"]["result_claim_accepted"] = True
            elif case == "runner":
                forged["implementation"]["planned_runner_files"].append(
                    "scripts/alternate.py"
                )
            else:
                forged["future_evidence_schema"][
                    "metric_or_decomposition_values_persisted"
                ] = True
            forged["semantic_sha256"] = contract.semantic_sha256(forged)
            with self.assertRaisesRegex(
                contract.CrossBenchmarkDivergenceVerifierContractError,
                "differs",
            ):
                contract.validate_contract(forged, expected=expected)

    def test_raw_fields_and_non_json_values_reject(self) -> None:
        with self.assertRaisesRegex(
            contract.CrossBenchmarkDivergenceVerifierContractError,
            "forbidden",
        ):
            contract._scan_raw_free({"nested": {"probabilities": [0]}})
        with self.assertRaisesRegex(
            contract.CrossBenchmarkDivergenceVerifierContractError,
            "strict JSON",
        ):
            contract.canonical_json_bytes({"invalid": float("nan")})

    def test_writer_rejects_override_and_distinct_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "contract.json"
            override = root / "other.json"
            with self.assertRaisesRegex(
                contract.CrossBenchmarkDivergenceVerifierContractError,
                "fixed",
            ):
                contract._publish_contract(
                    override, b"fixed\n", expected_path=expected
                )
            self.assertFalse(override.exists())

    def test_module_import_is_nonnumeric_and_does_not_load_analysis_runner(self) -> None:
        module_path = Path(contract.__file__).resolve()
        code = (
            "import importlib.util,json,sys;"
            f"p={str(module_path)!r};"
            "s=importlib.util.spec_from_file_location('contract_probe',p);"
            "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;"
            "s.loader.exec_module(m);"
            "names=['numpy','torch','transformers',"
            "'agent_tool_reliability.evaluation.cross_benchmark_divergence_analysis'];"
            "print(json.dumps({k:(k in sys.modules) for k in names}))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=contract.PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(
            all(not state for state in json.loads(completed.stdout).values())
        )

    def test_tracked_contract_matches_fresh_derivation_when_present(self) -> None:
        path = contract.PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
        if not path.exists():
            self.skipTest("contract is authored after implementation freezes")
        value = json.loads(path.read_text(encoding="utf-8"))
        expected = self._value()
        self.assertEqual(
            contract.canonical_json_bytes(value),
            contract.canonical_json_bytes(expected),
        )
        self.assertEqual(path.read_bytes(), contract.pretty_json_bytes(expected))


if __name__ == "__main__":
    unittest.main()
