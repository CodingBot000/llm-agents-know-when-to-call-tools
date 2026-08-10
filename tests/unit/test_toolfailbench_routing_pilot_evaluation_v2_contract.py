from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import (
    toolfailbench_routing_pilot_evaluation_v2_contract as evaluation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/prepare_toolfailbench_routing_pilot_evaluation_v2.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_routing_pilot_evaluation_v2_contract.py"
)


class ToolFailBenchEvaluationV2ContractTests(unittest.TestCase):
    def test_contract_inherits_original_policy_and_changes_only_handoff_outputs(self) -> None:
        value = evaluation.build_contract(require_future_runner_absent=False)
        evaluation.validate_contract(value)
        inherited = value["inherited_policy"]
        self.assertFalse(inherited["policy_changed"])
        self.assertEqual(set(inherited["policy"]), set(evaluation.POLICY_KEYS))
        self.assertEqual(
            inherited["policy"]["routers"]["probe_router"]["selected_candidate_index"],
            4,
        )
        self.assertEqual(
            inherited["policy"]["routers"]["probe_router"]["classification_rule"],
            "probability_class_1>=0.5_is_tool",
        )
        self.assertTrue(
            value["execution_plan"]["marker_before_checkpoint_tensor_prediction_or_metric"]
        )

    def test_policy_handoff_and_output_tampering_are_rejected(self) -> None:
        value = evaluation.build_contract(require_future_runner_absent=False)
        for mutation in (
            lambda x: x["inherited_policy"]["policy"]["routers"]["probe_router"].__setitem__(
                "selected_candidate_index", 3
            ),
            lambda x: x["handoff"]["recovery_evidence"].__setitem__(
                "file_sha256", "0" * 64
            ),
            lambda x: x["outputs"].__setitem__(
                "tracked_evidence", "/tmp/redirected.json"
            ),
        ):
            forged = deepcopy(value)
            mutation(forged)
            forged["semantic_sha256"] = evaluation.semantic_sha256(forged)
            with self.assertRaisesRegex(
                evaluation.ToolFailBenchEvaluationV2ContractError, "differs"
            ):
                evaluation.validate_contract(forged)

    def test_raw_keys_nonfinite_and_arbitrary_writer_path_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            evaluation.ToolFailBenchEvaluationV2ContractError, "forbidden"
        ):
            evaluation._scan_raw_free({"nested": {"predictions": [1]}})
        with self.assertRaisesRegex(
            evaluation.ToolFailBenchEvaluationV2ContractError, "non-finite"
        ):
            evaluation.canonical_json_bytes({"value": float("inf")})
        with TemporaryDirectory() as directory:
            target = Path(directory) / "contract.json"
            with self.assertRaisesRegex(
                evaluation.ToolFailBenchEvaluationV2ContractError, "destination"
            ):
                evaluation._write_no_clobber(target, b"{}\n")
            self.assertFalse(target.exists())

    def test_module_is_stdlib_only_and_cli_requires_offline(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("import numpy", "import torch", "import sklearn"):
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
