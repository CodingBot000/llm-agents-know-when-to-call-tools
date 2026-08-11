from __future__ import annotations

from copy import deepcopy
import unittest

from agent_tool_reliability.evaluation import (
    layer_probe_ablation_recovery_contract_v2 as recovery,
)


class LayerProbeAblationRecoveryContractV2Tests(unittest.TestCase):
    def test_only_git_object_fields_change_to_sha1(self) -> None:
        value = recovery.author_contract()
        correction = value["hash_algorithm_correction"]
        self.assertEqual(
            correction["git_object_fields"]["algorithm"], "sha1"
        )
        self.assertEqual(
            correction["git_object_fields"]["lowercase_hex_length"], 40
        )
        self.assertEqual(
            correction["content_and_semantic_fields"]["algorithm"], "sha256"
        )
        self.assertEqual(
            correction["content_and_semantic_fields"]["lowercase_hex_length"],
            64,
        )
        self.assertTrue(correction["correction_is_exhaustive"])

    def test_recovery_forbids_retry_fit_score_and_source_load(self) -> None:
        value = recovery.author_contract()
        boundaries = value["boundaries"]
        self.assertFalse(boundaries["existing_production_command_retry_allowed"])
        self.assertFalse(boundaries["fit_refit_or_rescore_allowed_during_recovery"])
        self.assertFalse(boundaries["metric_values_read_before_this_contract"])
        command = value["recovery_protocol"]["commands"]["recover-evidence"]
        self.assertFalse(command["fit_or_score_recalculation"])
        self.assertFalse(command["source_tensor_load"])
        self.assertTrue(
            command["durable_marker_before_representation_metric_value_read"]
        )

    def test_preserved_bundle_and_failure_evidence_are_exact(self) -> None:
        value = recovery.author_contract()
        self.assertEqual(
            value["failure_reference"]["file_sha256"],
            recovery.FAILURE_EVIDENCE_FILE_SHA256,
        )
        self.assertEqual(len(value["preserved_bundle"]["files"]), 3)
        self.assertTrue(value["preserved_bundle"]["original_result_evidence_absent"])

    def test_policy_or_algorithm_expansion_is_rejected(self) -> None:
        original = recovery.author_contract()
        forged = deepcopy(original)
        forged["boundaries"]["representation_c_threshold_or_metric_change_allowed"] = True
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryContractError, "content differs"
        ):
            recovery.validate_contract(forged)

        forged = deepcopy(original)
        forged["hash_algorithm_correction"]["content_and_semantic_fields"][
            "algorithm"
        ] = "sha1"
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryContractError, "content differs"
        ):
            recovery.validate_contract(forged)

    def test_committed_contract_is_canonical(self) -> None:
        value = recovery.verify_contract_file()
        self.assertEqual(value, recovery.author_contract())
        self.assertEqual(len(recovery.contract_file_sha256()), 64)


if __name__ == "__main__":
    unittest.main()
