from __future__ import annotations

import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from agent_tool_reliability.evaluation import (
    probe_official_test_materialization_contract_v2 as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
SCRIPT_PATH = PROJECT_ROOT / "scripts/prepare_probe_official_test_materialization_v2.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/"
    "probe_official_test_materialization_contract_v2.py"
)


def _rehash(value: dict[str, object]) -> dict[str, object]:
    value["semantic_sha256"] = contract.semantic_sha256(value)
    return value


class OfficialTestMaterializationContractV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inputs = contract.capture_materialization_inputs(PROJECT_ROOT)
        cls.implementation = contract.capture_contract_implementation(PROJECT_ROOT)
        cls.expected = contract.build_materialization_contract(
            input_anchors=cls.inputs,
            implementation=cls.implementation,
        )
        cls.tracked = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    def assert_rejected(self, value: object) -> None:
        with self.assertRaises(contract.OfficialTestMaterializationContractError):
            contract.validate_materialization_contract(
                value,
                expected_inputs=self.inputs,
                expected_implementation=self.implementation,
            )

    def test_tracked_contract_is_exact_fresh_derivation(self) -> None:
        self.assertEqual(self.tracked, self.expected)
        contract.validate_materialization_contract(
            self.tracked,
            expected_inputs=self.inputs,
            expected_implementation=self.implementation,
        )
        self.assertEqual(
            contract.sha256_file(CONTRACT_PATH),
            "76472717f0908608af683bd011fae0618fb805bdb9b5a807fbc09141d4217a72",
        )

    def test_source_index_and_failed_v1_are_exactly_anchored(self) -> None:
        files = self.inputs["files"]
        self.assertEqual(
            files["source_index"]["file_sha256"],
            "47ffb173642275245e8743c4fa68e0b54566864ef668c756a4741e9e5e4e49d6",
        )
        self.assertEqual(
            files["source_index_evidence"]["file_sha256"],
            "56f778e7471b6b3a436aab17e3d616c94d6b784f5c1096b730ef9453da5de039",
        )
        self.assertEqual(
            files["source_v1_attempt_marker"]["file_sha256"],
            "4b9062de209210535de28ad5b3161028c01bc1bd316d9f613203795862f5ccfb",
        )
        self.assertEqual(
            files["source_v1_failure_evidence"]["file_sha256"],
            "3aaf9068f648daa11478a742e76e13bb8ce93b72699a0623bb000e6219438f0b",
        )
        self.assertEqual(
            self.inputs["predecessor_git"],
            {
                "commit": contract.SOURCE_INDEX_RESULT_COMMIT,
                "tree": contract.SOURCE_INDEX_RESULT_TREE,
            },
        )

    def test_raw_free_plan_has_exact_counts_and_digests(self) -> None:
        plan = self.inputs["materialization_plan"]
        self.assertEqual(plan["row_count"], 2_250)
        self.assertEqual(plan["group_count"], 45)
        self.assertEqual(plan["shard_count"], 135)
        self.assertEqual(plan["preflight_count"], 15)
        self.assertEqual(
            plan["full_row_reference_sha256"],
            "05c9531efe0d0f768f7e28c9f20d1021f36df77c547bde7a1674ed252fe3cd1d",
        )
        self.assertEqual(
            plan["shards_sha256"],
            "855a0913309f0b0b5e038febf4896f5084dbcda9f4eeac499511ec512eecf648",
        )
        self.assertEqual(
            plan["preflight_task_ids_sha256"],
            "67e425ad1140c192d639e1283c3c85445b438817675ed4e156340417d8775dfc",
        )

    def test_preflight_is_first_source_row_per_sorted_environment(self) -> None:
        preflight = self.inputs["materialization_plan"]["preflight"]
        self.assertEqual(
            [row["environment"] for row in preflight],
            sorted(contract.EXPECTED_ENVIRONMENTS),
        )
        self.assertEqual(
            [row["task_id"] for row in preflight],
            [11501, 131501, 31501, 121501, 101501, 81501, 91501, 71501,
             111501, 41501, 51501, 151501, 61501, 141501, 21501],
        )
        self.assertEqual(len({row["environment"] for row in preflight}), 15)

    def test_shards_are_fixed_group_order_and_20_20_10(self) -> None:
        shards = self.inputs["materialization_plan"]["shards"]
        keys = [(s["category"], s["environment"], s["difficulty"], s["shard_ordinal"]) for s in shards]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(sum(s["row_count"] for s in shards), 2_250)
        self.assertEqual(
            {size: sum(s["row_count"] == size for s in shards) for size in (10, 20)},
            {10: 45, 20: 90},
        )
        for shard in shards:
            self.assertRegex(shard["shard_id"], r"^[A-Za-z0-9_]+$")
            for field in (
                "rows_sha256", "source_positions_sha256",
                "source_semantic_hashes_sha256", "task_ids_sha256",
            ):
                self.assertRegex(shard[field], r"^[0-9a-f]{64}$")

    def test_scientific_policy_is_inherited_without_tuning(self) -> None:
        official = json.loads(
            (PROJECT_ROOT / "configs/probes/qwen3_1_7b_single_hop_official_test_evaluation.v1.json").read_text()
        )
        self.assertEqual(
            self.inputs["scientific_materialization_policy"],
            official["materialization_policy"],
        )
        policy = self.inputs["scientific_materialization_policy"]
        self.assertFalse(policy["behavioral_label_protocol"]["tool_execution"])
        self.assertEqual(policy["feature_protocol"]["shape_per_row"], [29, 2048])
        self.assertEqual(policy["sharding"]["rows_per_shard"], 20)
        self.assertFalse(policy["sharding"]["manual_row_exclusion_allowed"])
        self.assertTrue(policy["preflight"]["selected_rows_are_included_in_full_materialization"])

    def test_train_model_protocol_and_runtime_are_exact(self) -> None:
        train = self.inputs["train_protocol"]
        self.assertEqual(train["model"]["repository"], "Qwen/Qwen3-1.7B")
        self.assertEqual(
            train["model"]["revision"],
            "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        )
        self.assertEqual(train["model"]["attention_implementation"], "eager")
        self.assertFalse(train["model"]["silent_mps_fallback"])
        self.assertEqual(train["local_protocol"]["feature"]["shape_per_row"], [29, 2048])
        self.assertEqual(train["local_protocol"]["label"]["max_rounds"], 2)
        self.assertFalse(train["local_protocol"]["tool_execution"])

    def test_authoring_is_model_metric_and_performance_blind(self) -> None:
        boundary = self.expected["authoring_boundary"]
        self.assertTrue(boundary["contract_author_read_existing_source_index_rows_for_plan_derivation"])
        for key in (
            "contract_author_persisted_raw_instruction_answer_tools",
            "feature_materialization_executed",
            "label_materialization_executed",
            "model_or_tokenizer_loaded",
            "network_accessed",
            "official_test_metric_or_performance_observed",
            "prediction_or_metric_computed",
            "qwen_or_numeric_packages_imported",
            "source_index_rows_redecoded_from_parquet",
        ):
            self.assertIs(boundary[key], False)

    def test_stage_order_stops_before_prediction_or_metric(self) -> None:
        order = self.expected["execution_order"]
        self.assertEqual(
            order["commands"],
            ["verify-input", "preflight", "materialize-labels", "materialize-features", "readiness", "verify"],
        )
        self.assertEqual(order["stages"][-1], "stop-before-any-prediction-or-metric")
        self.assertFalse(order["training_or_official_evaluation_allowed"])

    def test_persistence_is_one_shot_raw_free_and_checkpointed(self) -> None:
        persistence = self.expected["persistence"]
        self.assertEqual(persistence["attempt_limit_per_stage"], 1)
        self.assertTrue(persistence["durable_marker_before_model_tokenizer_or_numeric_operation"])
        self.assertTrue(persistence["first_warning_is_terminal"])
        self.assertFalse(persistence["manual_candidate_cleanup_or_retry"])
        self.assertTrue(persistence["preflight_rows_recomputed_in_full_shards_not_substituted"])
        self.assertTrue(persistence["tracked_evidence_raw_free"])
        self.assertIn("instructions", persistence["tracked_evidence_forbidden_keys"])
        self.assertIn("predictions", persistence["tracked_evidence_forbidden_keys"])
        self.assertEqual(
            persistence["marker_status_by_stage"]["preflight"],
            "official_test_materialization_v2_preflight_boundary_armed",
        )
        tensors = persistence["result_schema"]["compact_feature_tensors_exact"]
        self.assertEqual(tensors["hidden_states"]["shape"], [2250, 29, 2048])
        self.assertIsNone(persistence["result_schema"]["checkpoint_metadata"])
        checkpoints = self.expected["git_checkpoint_policy"]
        self.assertTrue(
            checkpoints["preflight_evidence_must_be_committed_in_clean_descendant_before_label_marker"]
        )
        self.assertTrue(
            checkpoints["readiness_evidence_must_be_committed_before_any_prediction_or_metric"]
        )

    def test_recursive_policy_plan_and_path_mutations_are_rejected(self) -> None:
        mutations: list[dict[str, object]] = []
        changed = deepcopy(self.expected)
        changed["inputs"]["materialization_plan"]["preflight"][0]["task_id"] += 1
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["inputs"]["materialization_plan"]["shards"][0]["row_count"] = 19
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["inputs"]["scientific_materialization_policy"]["sharding"]["rows_per_shard"] = 25
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["persistence"]["evidence_paths"]["labels"] = "experiments/manifests/alternate.json"
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["execution_order"]["training_or_official_evaluation_allowed"] = True
        mutations.append(changed)
        for value in mutations:
            with self.subTest():
                self.assert_rejected(_rehash(value))

    def test_bool_integer_alias_and_nonfinite_are_rejected(self) -> None:
        changed = deepcopy(self.expected)
        changed["persistence"]["attempt_limit_per_stage"] = True
        self.assert_rejected(_rehash(changed))
        changed = deepcopy(self.expected)
        changed["runtime_policy"]["network_allowed"] = 0
        self.assert_rejected(_rehash(changed))
        changed = deepcopy(self.expected)
        changed["inputs"]["materialization_plan"]["shards"][0]["row_count"] = float("nan")
        self.assert_rejected(changed)

    def test_raw_contract_key_is_rejected_even_when_rehashed(self) -> None:
        changed = deepcopy(self.expected)
        changed["inputs"]["materialization_plan"]["instruction"] = "RAW SECRET"
        with self.assertRaisesRegex(
            contract.OfficialTestMaterializationContractError, "raw key forbidden"
        ):
            contract.validate_materialization_contract(
                _rehash(changed),
                expected_inputs=self.inputs,
                expected_implementation=self.implementation,
            )

    def test_source_index_mutations_are_rejected(self) -> None:
        index = json.loads(
            (PROJECT_ROOT / "data/processed/when2tool_single_hop_official_test_source.v2/index.v2.json").read_text()
        )
        changed = deepcopy(index)
        changed["rows"][0]["task"]["id"] = True
        changed["rows"][0]["source_semantic_sha256"] = contract.sha256_bytes(
            contract.canonical_json_bytes(changed["rows"][0]["task"])
        )
        changed["semantic_sha256"] = contract.semantic_sha256(changed)
        with self.assertRaises(contract.OfficialTestMaterializationContractError):
            contract._validate_source_index(changed)
        changed = deepcopy(index)
        changed["summary"]["task_id_order_sha256"] = "0" * 64
        changed["semantic_sha256"] = contract.semantic_sha256(changed)
        with self.assertRaises(contract.OfficialTestMaterializationContractError):
            contract._validate_source_index(changed)

    def test_no_clobber_writer_preserves_distinct_orphan_and_race(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).absolute()
            target = root / "contract.json"
            payload = b'{"fixed":true}\n'
            self.assertEqual(contract._write_json_no_clobber(target, payload, root=root), "created")
            snapshot = (target.read_bytes(), target.stat().st_mtime_ns)
            self.assertEqual(contract._write_json_no_clobber(target, payload, root=root), "unchanged")
            self.assertEqual(snapshot, (target.read_bytes(), target.stat().st_mtime_ns))
            target.write_bytes(b"unrelated\n")
            with self.assertRaisesRegex(contract.OfficialTestMaterializationContractError, "overwrite"):
                contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(target.read_bytes(), b"unrelated\n")

            target.unlink()
            orphan = root / ".contract.json.crash.candidate"
            orphan.write_bytes(b"orphan")
            with self.assertRaisesRegex(contract.OfficialTestMaterializationContractError, "stale"):
                contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(orphan.read_bytes(), b"orphan")
            orphan.unlink()

            real_link = os.link
            competing = b"competing\n"

            def race(source, destination, **kwargs):
                Path(destination).write_bytes(competing)
                return real_link(source, destination, **kwargs)

            with mock.patch("os.link", side_effect=race):
                with self.assertRaises(contract.OfficialTestMaterializationContractError):
                    contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(target.read_bytes(), competing)

    def test_symlink_destination_is_rejected_and_preserved(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).absolute()
            outside = root / "outside"
            outside.mkdir()
            victim = outside / "victim.json"
            victim.write_bytes(b"victim")
            linked = root / "linked"
            linked.symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(contract.OfficialTestMaterializationContractError, "symlink"):
                contract._write_json_no_clobber(linked / "contract.json", b"{}\n", root=root)
            self.assertEqual(victim.read_bytes(), b"victim")

    def test_cli_requires_offline_and_verify_is_read_only(self) -> None:
        before = (CONTRACT_PATH.read_bytes(), CONTRACT_PATH.stat().st_mtime_ns)
        missing = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(missing.returncode, 2)
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify", "--offline"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertFalse(summary["model_or_tokenizer_loaded"])
        self.assertFalse(summary["label_materialization_executed"])
        self.assertFalse(summary["prediction_or_metric_computed"])
        self.assertEqual(before, (CONTRACT_PATH.read_bytes(), CONTRACT_PATH.stat().st_mtime_ns))

    def test_contract_code_has_no_numerical_or_model_execution_surface(self) -> None:
        forbidden_imports = {
            "numpy", "pyarrow", "safetensors", "sklearn", "torch", "transformers"
        }
        forbidden_calls = {"fit", "fit_transform", "generate", "predict", "predict_proba"}
        for path in (MODULE_PATH, SCRIPT_PATH):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imports: set[str] = set()
            calls: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    calls.add(node.func.attr)
            self.assertFalse(imports & forbidden_imports, path)
            self.assertFalse(calls & forbidden_calls, path)

    def test_preregistered_runner_paths_are_now_regular_files(self) -> None:
        # Absence was an authoring-time fact preserved in history 041.  The
        # next committed stage is required to occupy exactly these two paths;
        # output lifecycle is enforced by the runner's state-machine tests.
        for relative in contract.PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertFalse(path.is_symlink(), relative)


if __name__ == "__main__":
    unittest.main()
