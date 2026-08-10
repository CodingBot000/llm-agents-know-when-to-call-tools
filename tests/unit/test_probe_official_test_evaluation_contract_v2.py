from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import probe_official_test_evaluation_contract_v2 as contract


class OfficialTestEvaluationContractV2Tests(unittest.TestCase):
    def test_current_contract_derivation_is_valid(self) -> None:
        value = contract.verify_contract()
        self.assertEqual(value["contract_version"], 2)
        self.assertFalse(value["authoring_boundary"]["official_test_metric_or_prediction_observed"])
        code = (
            "import json,sys;"
            f"sys.path.insert(0,{str(SRC_ROOT)!r});"
            "from agent_tool_reliability.evaluation import "
            "probe_official_test_evaluation_contract_v2 as c;"
            "print(json.dumps(c.numeric_modules_loaded()))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(completed.stdout), [])

    def test_scientific_policy_is_exact_predecessor_copy(self) -> None:
        current = contract.build_contract()
        predecessor = json.loads((PROJECT_ROOT / contract.PREDECESSOR_CONTRACT_RELATIVE_PATH).read_text())
        self.assertEqual(
            current["inherited_scientific_policy"],
            {key: predecessor[key] for key in contract.SCIENTIFIC_POLICY_KEYS},
        )

    def test_handoff_is_exact_v3_readiness(self) -> None:
        value = contract.build_contract()
        refs = value["fixed_inputs"]
        self.assertEqual(refs["compact_labels_v3"]["file_sha256"], "1b9f7fd20f4d9fa943f26c76ab8d5938282eb3783f2ff8cb149ff632de188420")
        self.assertEqual(refs["compact_features_tensor_v3"]["file_sha256"], "6062e52d8d2e6d0f246a851f308319e50be405fceb7715902b8abeb40bbd5504")
        self.assertEqual(refs["materialization_v3_readiness_evidence"]["semantic_sha256"], "075c6fbd59fa77349fff0c2d66fe6634f79a4045b5122534cc12ece074bb38db")

    def test_metric_or_threshold_mutation_is_rejected(self) -> None:
        value = contract.build_contract()
        forged = deepcopy(value)
        forged["inherited_scientific_policy"]["evaluation_model"]["classification_threshold"] = 0.6
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestEvaluationContractV2Error):
            contract.validate_contract(forged)

    def test_checkpoint_or_candidate_mutation_is_rejected(self) -> None:
        value = contract.build_contract()
        forged = deepcopy(value)
        forged["inherited_scientific_policy"]["evaluation_model"]["candidate_index"] = 3
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestEvaluationContractV2Error):
            contract.validate_contract(forged)

    def test_output_path_mutation_is_rejected(self) -> None:
        value = contract.build_contract()
        forged = deepcopy(value)
        forged["output_policy"]["evidence_relative_path"] = "elsewhere.json"
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestEvaluationContractV2Error):
            contract.validate_contract(forged)

    def test_bool_int_alias_is_rejected_by_canonical_bytes(self) -> None:
        value = contract.build_contract()
        forged = deepcopy(value)
        forged["future_execution"]["official_metric_attempt_limit"] = True
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestEvaluationContractV2Error):
            contract.validate_contract(forged)

    def test_raw_key_is_rejected(self) -> None:
        value = contract.build_contract()
        forged = deepcopy(value)
        forged["output_policy"]["predictions"] = [1]
        forged["semantic_sha256"] = contract.semantic_sha256(forged)
        with self.assertRaises(contract.OfficialTestEvaluationContractV2Error):
            contract.validate_contract(forged)

    def test_fixed_writer_rejects_arbitrary_existing_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / contract.CONTRACT_RELATIVE_PATH
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"unrelated")
            before = destination.read_bytes()
            with self.assertRaises(contract.OfficialTestEvaluationContractV2Error):
                contract.write_contract(root)
            self.assertEqual(destination.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
