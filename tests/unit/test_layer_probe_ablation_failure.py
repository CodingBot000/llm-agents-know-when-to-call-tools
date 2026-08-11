from __future__ import annotations

from copy import deepcopy
import unittest

from agent_tool_reliability.evaluation import layer_probe_ablation_failure as failure


class LayerProbeAblationFailureTests(unittest.TestCase):
    def test_preserved_state_is_final_only_and_metric_free(self) -> None:
        state = failure.inspect_preserved_failure_state()
        self.assertEqual(state["report_metric_entry_count"], 2)
        self.assertEqual(len(state["file_references"]), 3)
        self.assertTrue(
            state["boundaries"][
                "saved_parameter_strict_replay_completed_before_publish"
            ]
        )

    def test_evidence_records_only_hash_algorithm_mismatch(self) -> None:
        value = failure.build_failure_evidence()
        self.assertEqual(
            value["diagnosis"]["correction_scope_allowed"],
            "distinguish_40_hex_git_object_sha1_from_64_hex_content_sha256",
        )
        self.assertFalse(
            value["diagnosis"]["numeric_or_scientific_rule_change_allowed"]
        )
        self.assertFalse(value["boundaries"]["metric_values_read_or_interpreted"])
        self.assertFalse(value["boundaries"]["production_command_retried"])
        failure.validate_failure_evidence(value)

    def test_tampered_boundary_and_hash_are_rejected(self) -> None:
        original = failure.build_failure_evidence()
        forged = deepcopy(original)
        forged["boundaries"]["result_claim_accepted"] = True
        forged["semantic_sha256"] = failure._semantic(forged)
        with self.assertRaisesRegex(
            failure.LayerProbeAblationFailureError, "content differs"
        ):
            failure.validate_failure_evidence(forged)

        forged = deepcopy(original)
        forged["preserved_local_bundle"]["files"][0]["file_sha256"] = "0" * 64
        forged["semantic_sha256"] = failure._semantic(forged)
        with self.assertRaisesRegex(
            failure.LayerProbeAblationFailureError, "content differs"
        ):
            failure.validate_failure_evidence(forged)


if __name__ == "__main__":
    unittest.main()
