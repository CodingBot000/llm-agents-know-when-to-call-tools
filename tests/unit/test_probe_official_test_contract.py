from __future__ import annotations

import ast
from contextlib import redirect_stderr
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from agent_tool_reliability.evaluation import probe_official_test_contract as contract


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/prepare_probe_official_test.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/probe_official_test_contract.py"
)
CONTRACT_PATH = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "phase1h_official_test_contract_cli", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load official-test contract CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli()


def _rehash(value: dict[str, object]) -> dict[str, object]:
    value["semantic_sha256"] = contract._semantic_sha256(value)
    return value


class ProbeOfficialTestContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.expected = contract.build_official_test_contract()

    def test_fixed_scientific_choices_use_selected_train_only_model(self) -> None:
        model = self.expected["evaluation_model"]
        self.assertEqual(model["candidate_index"], 4)
        self.assertEqual(model["candidate_C"], 0.0001)
        self.assertEqual(model["fit_row_count"], 602)
        self.assertEqual(model["model_selection_validation_row_count"], 167)
        self.assertFalse(model["refit_on_train_plus_validation"])
        self.assertFalse(model["scaler_refit"])
        self.assertFalse(model["validation_rows_added_to_fit"])
        self.assertEqual(model["classification_threshold"], 0.5)
        self.assertIsNone(model["temperature_or_probability_calibration"])
        self.assertFalse(model["threshold_search"])

    def test_metric_null_subgroup_and_claim_boundaries_are_exact(self) -> None:
        metrics = self.expected["metric_policy"]
        self.assertEqual(metrics["primary_metric"]["name"], "overall_auroc")
        self.assertEqual(
            metrics["subgroups"]["dimensions_in_order"],
            ["category", "environment", "difficulty"],
        )
        self.assertFalse(metrics["descriptive_threshold_curve_allowed"])
        self.assertIsNone(
            metrics["undefined_metric_policy"]["one_class_auroc"]["value"]
        )
        null_policy = self.expected["materialization_policy"]["null_policy"]
        self.assertTrue(null_policy["binary_metrics_exclude_null"])
        self.assertFalse(null_policy["null_backfill_imputation_or_reassignment"])
        claims = self.expected["claims"]
        self.assertFalse(claims["paper_official_reproduction"])
        self.assertFalse(claims["test_is_novel_environment_ood"])
        self.assertFalse(claims["label_is_objective_tool_necessity_ground_truth"])

    def test_source_is_card_reported_not_locally_observed(self) -> None:
        source = self.expected["official_test_source"]
        self.assertEqual(source["card_reported_row_count"], 2250)
        self.assertEqual(source["expected_actual_row_count"], 2250)
        self.assertIsNone(source["local_row_count_at_preregistration"])
        self.assertFalse(source["local_row_bytes_verified_at_preregistration"])
        boundary = self.expected["authoring_boundary"]
        self.assertFalse(boundary["contract_author_loaded_official_test_rows"])
        self.assertFalse(boundary["official_test_performance_observed"])
        self.assertTrue(boundary["performance_blind_to_official_test"])

    def test_baseline_and_implementation_anchors_are_current(self) -> None:
        anchors = self.expected["anchors"]
        self.assertEqual(
            anchors["baseline_result_git"],
            {
                "commit": contract.BASELINE_RESULT_COMMIT,
                "tree": contract.BASELINE_RESULT_TREE,
            },
        )
        self.assertEqual(
            anchors["files"]["baseline_checkpoint"]["file_sha256"],
            contract.EXPECTED_REFERENCES["baseline_checkpoint"]["file_sha256"],
        )
        implementation = anchors["implementation"]
        self.assertEqual(
            list(implementation["files"]),
            sorted(contract.IMPLEMENTATION_RELATIVE_PATHS),
        )
        self.assertEqual(
            implementation["files_sha256"],
            contract._sha256_bytes(contract.canonical_json_bytes(implementation["files"])),
        )

    def test_future_git_and_one_shot_boundaries_are_preregistered(self) -> None:
        future = self.expected["future_execution"]
        self.assertTrue(future["contract_commit_must_precede_any_official_row_access"])
        self.assertTrue(
            future["future_runner_commit_must_be_clean_descendant_of_contract_commit"]
        )
        self.assertEqual(
            future["future_runner_paths_absent_in_preregistration_commit"],
            list(contract.FUTURE_RUNNER_RELATIVE_PATHS),
        )
        access = self.expected["access_policy"]
        self.assertEqual(access["authorized_source_campaign_count"], 1)
        self.assertEqual(access["official_metric_evaluation_attempt_limit"], 1)
        self.assertTrue(access["complete_shard_resume_is_not_a_new_campaign"])
        terminal = self.expected["terminal_evaluation"]
        self.assertFalse(terminal["fit_or_partial_fit_calls_allowed"])
        self.assertTrue(terminal["attempt_marker_before_prediction_or_metric"])

    def test_materialization_protocol_is_inherited_without_test_specific_tuning(self) -> None:
        policy = self.expected["materialization_policy"]
        label = policy["behavioral_label_protocol"]
        self.assertEqual(label["mode"], "greedy-behavioral-direct-answer")
        self.assertFalse(label["tool_execution"])
        self.assertEqual(label["generation_parameters"]["do_sample"], False)
        feature = policy["feature_protocol"]
        self.assertEqual(feature["shape_per_row"], [29, 2048])
        self.assertEqual(feature["stored_dtype"], "float32")
        sharding = policy["sharding"]
        self.assertEqual(sharding["rows_per_shard"], 20)
        self.assertFalse(sharding["manual_row_exclusion_allowed"])

    def test_recursive_mutations_are_rejected_even_when_rehashed(self) -> None:
        mutations = []
        changed = deepcopy(self.expected)
        changed["evaluation_model"]["candidate_index"] = True
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["evaluation_model"]["refit_on_train_plus_validation"] = True
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["metric_policy"]["primary_metric"]["name"] = "accuracy"
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["materialization_policy"]["null_policy"][
            "null_backfill_imputation_or_reassignment"
        ] = True
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["official_test_source"]["local_row_count_at_preregistration"] = 2250
        mutations.append(changed)
        changed = deepcopy(self.expected)
        changed["future_execution"]["planned_runner_paths"].append("/tmp/override")
        mutations.append(changed)
        for value in mutations:
            with self.subTest(value=value):
                _rehash(value)
                with self.assertRaisesRegex(
                    contract.ProbeOfficialTestContractError,
                    "differs from the fixed",
                ):
                    contract.validate_official_test_contract(value)

    def test_nonfinite_and_bad_semantic_hash_are_rejected(self) -> None:
        nonfinite = deepcopy(self.expected)
        nonfinite["evaluation_model"]["classification_threshold"] = float("nan")
        with self.assertRaisesRegex(
            contract.ProbeOfficialTestContractError, "non-finite"
        ):
            contract.validate_official_test_contract(nonfinite)
        stale = deepcopy(self.expected)
        stale["semantic_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            contract.ProbeOfficialTestContractError, "semantic hash mismatch"
        ):
            contract.validate_official_test_contract(stale)

    def test_tracked_contract_is_exact_fresh_derivation(self) -> None:
        summary = contract.verify_official_test_contract()
        value = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(value, self.expected)
        self.assertEqual(summary.semantic_sha256, self.expected["semantic_sha256"])
        self.assertEqual(summary.file_sha256, contract._sha256_bytes(CONTRACT_PATH.read_bytes()))

    def test_verify_is_read_only_after_runner_implementation(self) -> None:
        before = (CONTRACT_PATH.read_bytes(), CONTRACT_PATH.stat().st_mtime_ns)
        contract.verify_official_test_contract()
        after = (CONTRACT_PATH.read_bytes(), CONTRACT_PATH.stat().st_mtime_ns)
        self.assertEqual(before, after)
        for relative in contract.FUTURE_RUNNER_RELATIVE_PATHS:
            self.assertTrue((PROJECT_ROOT / relative).is_file(), relative)
        for relative in contract.FUTURE_OUTPUT_RELATIVE_PATHS:
            self.assertFalse((PROJECT_ROOT / relative).exists(), relative)

    def test_public_writer_is_closed_after_runner_implementation(self) -> None:
        import inspect

        self.assertEqual(
            list(inspect.signature(contract.write_official_test_contract_atomic).parameters),
            [],
        )
        before = (CONTRACT_PATH.read_bytes(), CONTRACT_PATH.stat().st_mtime_ns)
        with self.assertRaisesRegex(
            contract.ProbeOfficialTestContractError,
            "future official-test path must be absent",
        ):
            contract.write_official_test_contract_atomic()
        after = (CONTRACT_PATH.read_bytes(), CONTRACT_PATH.stat().st_mtime_ns)
        self.assertEqual(before, after)

    def test_internal_no_clobber_writer_preserves_distinct_and_orphan_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).absolute()
            target = root / "contract.json"
            payload = b'{"fixed":true}\n'
            contract._write_json_no_clobber(target, payload, root=root)
            snapshot = (target.read_bytes(), target.stat().st_mtime_ns)
            contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(snapshot, (target.read_bytes(), target.stat().st_mtime_ns))
            target.write_bytes(b"unrelated\n")
            with self.assertRaisesRegex(
                contract.ProbeOfficialTestContractError, "refusing to overwrite"
            ):
                contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(target.read_bytes(), b"unrelated\n")

            target.unlink()
            candidate = root / ".contract.json.candidate"
            candidate.write_bytes(b"preserved orphan")
            with self.assertRaisesRegex(
                contract.ProbeOfficialTestContractError, "stale contract candidate"
            ):
                contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(candidate.read_bytes(), b"preserved orphan")

    def test_internal_publish_race_preserves_competing_target_and_candidate(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).absolute()
            target = root / "contract.json"
            payload = b'{"fixed":true}\n'
            real_link = os.link

            def competing_link(source, destination, **kwargs):
                Path(destination).write_bytes(b"competing bytes\n")
                return real_link(source, destination, **kwargs)

            with mock.patch.object(contract.os, "link", side_effect=competing_link):
                with self.assertRaises(FileExistsError):
                    contract._write_json_no_clobber(target, payload, root=root)
            self.assertEqual(target.read_bytes(), b"competing bytes\n")
            self.assertEqual((root / ".contract.json.candidate").read_bytes(), payload)

    def test_symlink_component_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).absolute()
            real = root / "real"
            real.mkdir()
            linked = root / "linked"
            linked.symlink_to(real, target_is_directory=True)
            with self.assertRaisesRegex(
                contract.ProbeOfficialTestContractError, "symlink component"
            ):
                contract._assert_no_symlink_components(
                    root, linked / "contract.json", "synthetic target"
                )

    def test_module_and_cli_import_no_numeric_or_dataset_packages(self) -> None:
        imported = {
            alias.name.split(".")[0]
            for source_path in (MODULE_PATH, SCRIPT_PATH)
            for node in ast.walk(ast.parse(source_path.read_text(encoding="utf-8")))
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        self.assertTrue(
            imported.isdisjoint(
                {"datasets", "huggingface_hub", "numpy", "safetensors", "sklearn", "torch", "transformers"}
            )
        )
        code = f"""
import importlib.util, json, sys
spec=importlib.util.spec_from_file_location('official_contract_import', {str(MODULE_PATH)!r})
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
print(json.dumps({{name: name in sys.modules for name in ['datasets','numpy','safetensors','sklearn','torch','transformers']}}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            json.loads(completed.stdout),
            {
                "datasets": False,
                "numpy": False,
                "safetensors": False,
                "sklearn": False,
                "torch": False,
                "transformers": False,
            },
        )

    def test_cli_requires_offline_exposes_no_path_override_and_reports_boundary(self) -> None:
        with self.assertRaises(SystemExit) as raised, redirect_stderr(io.StringIO()):
            CLI.main(["verify"])
        self.assertEqual(raised.exception.code, 2)
        redirected = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "verify",
                "--offline",
                "--contract",
                "/tmp/forged.json",
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(redirected.returncode, 2)
        self.assertIn("unrecognized arguments", redirected.stderr)

        completed = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify", "--offline"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads(completed.stdout)
        self.assertFalse(summary["official_test_rows_accessed"])
        self.assertFalse(summary["official_test_performance_observed"])
        self.assertFalse(summary["fit_prediction_or_metric_performed"])
        self.assertFalse(summary["network_or_subprocess_used"])


if __name__ == "__main__":
    unittest.main()
