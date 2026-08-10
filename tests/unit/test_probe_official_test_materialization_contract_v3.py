from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    probe_official_test_materialization_contract_v3 as contract,
)


class OfficialTestMaterializationContractV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inputs = contract.capture_materialization_v3_inputs()
        cls.implementation = contract.capture_contract_implementation()
        cls.value = contract.build_materialization_v3_contract(
            input_anchors=cls.inputs,
            implementation=cls.implementation,
        )

    def test_v2_failure_and_no_retry_are_exact(self) -> None:
        failure = self.value["failure_interpretation"]
        self.assertEqual(failure["first_rejected_official_id"], 11_501)
        self.assertFalse(failure["same_v2_retry_allowed"])
        self.assertFalse(failure["model_behavior_or_performance_failure_established"])
        self.assertEqual(
            self.inputs["files"]["v2_failure_evidence"]["file_sha256"],
            "5474826881f27a021640ed448c8c9450a9bcb07de6171b795c419de0c49cb7ba",
        )

    def test_official_id_domain_and_all_adapter_units_are_fixed(self) -> None:
        domain = self.inputs["official_id_domain"]
        self.assertEqual(domain["official_task_id_count"], 2_250)
        self.assertEqual(
            (domain["official_ordinal_min"], domain["official_ordinal_max"]),
            (501, 550),
        )
        plan = self.inputs["adapter_plan"]
        self.assertEqual(plan["preflight_unit_count"], 1)
        self.assertEqual(plan["shard_unit_count"], 135)
        self.assertEqual(len(plan["unit_bindings"]), 136)
        self.assertEqual(sum(x["row_count"] for x in plan["unit_bindings"][1:]), 2_250)

    def test_adapter_is_the_only_delta_and_restores_official_identity(self) -> None:
        policy = self.value["id_domain_adapter"]
        self.assertTrue(policy["adapter_is_the_only_scientific_runtime_delta_from_v2"])
        self.assertTrue(policy["official_id_and_source_semantic_hash_restored_before_persistence"])
        self.assertTrue(policy["transient_id_never_persisted"])
        self.assertEqual(
            self.value["scientific_policy"]["sole_delta"],
            "official-test-id-domain-adapter",
        )
        self.assertTrue(
            all(
                not changed
                for key, changed in self.value["scientific_policy"].items()
                if key.endswith("_changed")
            )
        )

    def test_tracked_contract_is_raw_free(self) -> None:
        contract._scan_raw_keys(self.value)
        encoded = contract.canonical_json_bytes(self.value)
        for forbidden in (b'"instruction"', b'"answer"', b'"task_ids"'):
            self.assertNotIn(forbidden, encoded)

    def test_recursive_contract_drift_is_rejected(self) -> None:
        mutations = []
        forged = deepcopy(self.value)
        forged["id_domain_adapter"]["official_ordinal_domain"] = [1, 20]
        mutations.append(forged)
        forged = deepcopy(self.value)
        forged["scientific_policy"]["model_or_runtime_changed"] = True
        mutations.append(forged)
        forged = deepcopy(self.value)
        forged["inputs"]["official_id_domain"]["official_ordinal_min"] = True
        mutations.append(forged)
        for value in mutations:
            value["semantic_sha256"] = contract.semantic_sha256(value)
            with self.assertRaises(
                contract.OfficialTestMaterializationContractV3Error
            ):
                contract.validate_materialization_v3_contract(
                    value,
                    expected_inputs=self.inputs,
                    expected_implementation=self.implementation,
                )

    def test_preregistered_runner_and_all_materialization_outputs_exist(self) -> None:
        for relative in contract.PLANNED_RUNNER_RELATIVE_PATHS:
            path = contract.PROJECT_ROOT / relative
            self.assertTrue(path.is_file() and not path.is_symlink(), relative)

        local_root = contract.PROJECT_ROOT / contract.LOCAL_ROOT_RELATIVE_PATH
        self.assertTrue(local_root.is_dir() and not local_root.is_symlink())
        self.assertEqual(
            {path.name for path in local_root.iterdir()},
            {"consolidated", "features", "labels", "preflight"},
        )
        preflight = local_root / "preflight"
        self.assertEqual(
            {path.name for path in preflight.iterdir()},
            {"features.v3.json", "features.v3.safetensors", "labels.v3.json"},
        )

        labels = local_root / "labels"
        expected_labels = {
            f"{binding['unit_id']}.v3.json"
            for binding in self.inputs["adapter_plan"]["unit_bindings"][1:]
        }
        self.assertEqual(
            {path.name for path in labels.iterdir()},
            expected_labels,
        )
        self.assertEqual(len(expected_labels), 135)
        self.assertTrue(
            all(path.is_file() and not path.is_symlink() for path in labels.iterdir())
        )

        features = local_root / "features"
        expected_features = {
            f"{binding['unit_id']}.v3.{suffix}"
            for binding in self.inputs["adapter_plan"]["unit_bindings"][1:]
            for suffix in ("json", "safetensors")
        }
        self.assertEqual(
            {path.name for path in features.iterdir()},
            expected_features,
        )
        self.assertEqual(len(expected_features), 270)
        self.assertTrue(
            all(path.is_file() and not path.is_symlink() for path in features.iterdir())
        )

        consolidated = local_root / "consolidated"
        self.assertEqual(
            {path.name for path in consolidated.iterdir()},
            {
                "features.v3.json",
                "features.v3.safetensors",
                "labels.v3.json",
                "readiness.v3.json",
            },
        )
        self.assertTrue(
            all(
                path.is_file() and not path.is_symlink()
                for path in consolidated.iterdir()
            )
        )

        preflight_evidence = (
            contract.PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATHS["preflight"]
        )
        self.assertTrue(
            preflight_evidence.is_file() and not preflight_evidence.is_symlink()
        )
        for relative in contract.CANDIDATE_RELATIVE_PATHS.values():
            path = contract.PROJECT_ROOT / relative
            self.assertFalse(path.exists() or path.is_symlink(), relative)
        labels_evidence = (
            contract.PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATHS["labels"]
        )
        self.assertTrue(
            labels_evidence.is_file() and not labels_evidence.is_symlink()
        )
        features_evidence = (
            contract.PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATHS["features"]
        )
        self.assertTrue(
            features_evidence.is_file() and not features_evidence.is_symlink()
        )
        readiness_evidence = (
            contract.PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATHS["readiness"]
        )
        self.assertTrue(
            readiness_evidence.is_file() and not readiness_evidence.is_symlink()
        )

    def test_authoring_imports_no_numeric_or_model_runtime(self) -> None:
        source = (
            contract.PROJECT_ROOT
            / "src/agent_tool_reliability/evaluation/"
            "probe_official_test_materialization_contract_v3.py"
        ).read_text(encoding="utf-8")
        for text in ("import numpy", "import torch", "import transformers", "load_verified_tokenizer"):
            self.assertNotIn(text, source)

    def test_writer_refuses_arbitrary_path_and_distinct_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / contract.CONTRACT_RELATIVE_PATH
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"sentinel")
            before = destination.read_bytes()
            with self.assertRaises(
                contract.OfficialTestMaterializationContractV3Error
            ):
                contract._write_no_clobber(
                    destination,
                    contract.pretty_json_bytes(self.value),
                    root=root,
                )
            self.assertEqual(destination.read_bytes(), before)

    def test_cli_requires_offline_and_has_fixed_path(self) -> None:
        script = contract.PROJECT_ROOT / "scripts/prepare_probe_official_test_materialization_v3.py"
        argv = sys.argv
        try:
            sys.argv = [str(script), "verify"]
            namespace: dict[str, object] = {
                "__file__": str(script),
                "__name__": "not_main",
            }
            exec(compile(script.read_bytes(), str(script), "exec"), namespace)
            with self.assertRaises(SystemExit):
                namespace["main"]()
        finally:
            sys.argv = argv


if __name__ == "__main__":
    unittest.main()
