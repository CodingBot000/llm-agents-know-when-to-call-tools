from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from agent_tool_reliability.agent import (
    toolfailbench_routing_pilot_evaluation_v2 as evaluation,
)


class ToolFailBenchEvaluationV2Tests(unittest.TestCase):
    def test_adapter_uses_disjoint_paths_and_original_metric_function(self) -> None:
        original = evaluation._activate_adapter()
        paths = evaluation._evaluation_paths()
        self.assertTrue(paths.candidate.name.endswith("evaluation_v2.candidate"))
        self.assertTrue(paths.final.name.endswith("evaluation_v2"))
        self.assertTrue(paths.evidence.name.endswith("pilot.v2.json"))
        self.assertIs(original.compute_routing_metrics, original.compute_routing_metrics)
        self.assertEqual(original.EVALUATION_REPORT, evaluation.REPORT_NAME)
        self.assertEqual(original.EVALUATION_SCOPE, evaluation.EVALUATION_SCOPE)

    def test_marker_freezes_no_numeric_boundary_before_context(self) -> None:
        execution = {
            "execution_commit": "1" * 40,
            "execution_tree": "2" * 40,
            "files": {},
            "files_sha256": "3" * 64,
            "preregistration_commit": evaluation.PREREGISTRATION_COMMIT,
            "preregistration_tree": evaluation.PREREGISTRATION_TREE,
            "tracked_worktree_clean_before_attempt": True,
        }
        marker = evaluation._marker_value(execution)
        self.assertFalse(
            marker["boundaries"]["checkpoint_or_feature_tensor_numeric_read_started"]
        )
        self.assertFalse(marker["boundaries"]["metric_computed"])
        self.assertFalse(marker["boundaries"]["prediction_replay_performed"])
        self.assertEqual(marker["semantic_sha256"], evaluation._semantic_sha256(marker))

    def test_inherited_metric_algebra_keeps_null_in_assigned_denominator(self) -> None:
        original = evaluation._activate_adapter()
        records = []
        for index in range(40):
            target = 1 if index < 30 else 0
            records.append(
                {
                    "domain": f"d{index % 5}",
                    "target_failure_mode": f"m{index % 4}",
                    "target_route": target,
                    "default_agent": None if index == 0 else target,
                    "probe_router": target,
                    "prompt_router": 0,
                }
            )
        result = original.compute_routing_metrics(records)
        self.assertEqual(result["overall"]["default_agent"]["assigned"], 40)
        self.assertEqual(result["overall"]["default_agent"]["null"], 1)
        self.assertEqual(result["overall"]["default_agent"]["incorrect"], 1)
        self.assertEqual(result["overall"]["probe_router"]["correct"], 40)

    def test_stored_execution_schema_rejects_bool_alias_and_wrong_inventory(self) -> None:
        value = {
            "execution_commit": "1" * 40,
            "execution_tree": "2" * 40,
            "files": {},
            "files_sha256": "3" * 64,
            "preregistration_commit": evaluation.PREREGISTRATION_COMMIT,
            "preregistration_tree": evaluation.PREREGISTRATION_TREE,
            "tracked_worktree_clean_before_attempt": 1,
        }
        with self.assertRaises(evaluation.ToolFailBenchEvaluationV2Error):
            evaluation._validate_stored_execution(value)

    def test_public_errors_cover_adapter_contract_and_inherited_runner(self) -> None:
        errors = evaluation.public_error_types()
        self.assertIn(evaluation.ToolFailBenchEvaluationV2Error, errors)
        self.assertIn(
            evaluation.contract_v2.ToolFailBenchEvaluationV2ContractError, errors
        )
        self.assertIn(evaluation._original().ToolFailBenchRoutingPilotError, errors)


if __name__ == "__main__":
    unittest.main()
