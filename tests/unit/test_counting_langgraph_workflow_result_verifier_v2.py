from __future__ import annotations

from dataclasses import dataclass
import unittest

from agent_tool_reliability.evaluation import counting_langgraph_workflow_result_verifier_v2 as verifier
from agent_tool_reliability.evaluation import counting_langgraph_workflow_artifacts as legacy


@dataclass(frozen=True)
class Row:
    task_id: int = 1
    difficulty: str = "easy"
    label: int = 0
    probe_prediction: int = 0
    frozen_tool_correct: bool = True

    def to_dict(self):
        return {
            "task_id": self.task_id,
            "difficulty": self.difficulty,
            "label": self.label,
            "probe_prediction": self.probe_prediction,
            "frozen_tool_correct": self.frozen_tool_correct,
        }


class CountingLangGraphWorkflowResultVerifierV2Tests(unittest.TestCase):
    def report(self):
        rows = (Row(),)
        dataset = legacy.build_dataset_anchor(rows)
        contract_reference = {"file_sha256": "1" * 64}
        runtime = {"langgraph_version": "1.2.9"}
        execution = {
            "execution_commit": "stored-commit",
            "execution_tree": "stored-tree",
            "files": {},
            "files_sha256": "2" * 64,
            "preregistration_commit": "stored-prereg",
            "preregistration_tree": "stored-prereg-tree",
            "tracked_worktree_clean_before_attempt": True,
        }
        return rows, contract_reference, runtime, {
            "contract": contract_reference,
            "dataset": dataset,
            "execution": execution,
            "runtime": runtime,
        }

    def test_context_uses_stored_execution_not_fresh_readonly_capture(self) -> None:
        rows, contract_reference, runtime, report = self.report()
        context = verifier.build_context_from_report(report, rows, contract_reference, runtime)
        self.assertEqual(context.execution_provenance, report["execution"])
        self.assertTrue(context.execution_provenance["tracked_worktree_clean_before_attempt"])

    def test_dataset_contract_or_runtime_drift_is_rejected(self) -> None:
        rows, contract_reference, runtime, report = self.report()
        for key, replacement in (
            ("dataset", {}), ("contract", {}), ("runtime", {}),
        ):
            forged = {**report, key: replacement}
            with self.subTest(key=key), self.assertRaises(verifier.CountingLangGraphWorkflowResultVerifierV2Error):
                verifier.build_context_from_report(forged, rows, contract_reference, runtime)

    def test_missing_stored_execution_is_rejected(self) -> None:
        rows, contract_reference, runtime, report = self.report()
        report.pop("execution")
        with self.assertRaisesRegex(verifier.CountingLangGraphWorkflowResultVerifierV2Error, "execution"):
            verifier.build_context_from_report(report, rows, contract_reference, runtime)


if __name__ == "__main__":
    unittest.main()
