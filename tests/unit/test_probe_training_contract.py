from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import scripts.prepare_probe_training as probe_cli
from agent_tool_reliability.evaluation.probe_training_contract import (
    ARTIFACT_NAMESPACE,
    CONTRACT_SCOPE,
    EXPECTED_ID_PARTITIONS,
    EXPECTED_PROBE_PACKAGE_VERSIONS,
    EXPECTED_READINESS_EVIDENCE_FILE_SHA256,
    EXPECTED_ROOT_UV_LOCK_SHA256,
    ProbeTrainingContractError,
    assert_probe_training_contract_matches,
    capture_probe_environment,
    require_fixed_project_path,
    validate_probe_training_contract_safety,
    verify_probe_training_input,
    write_probe_training_contract_atomic,
)
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKED_CONTRACT = PROJECT_ROOT / (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v1.json"
)


class ProbeTrainingContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_strict_json(TRACKED_CONTRACT)

    def test_tracked_contract_rederives_from_current_frozen_inputs(self) -> None:
        actual = probe_cli._build_contract(
            type(
                "Arguments",
                (),
                {
                    "readiness_evidence": probe_cli.DEFAULT_READINESS_EVIDENCE,
                    "root_uv_lock": probe_cli.DEFAULT_ROOT_UV_LOCK,
                    "probe_project": probe_cli.DEFAULT_PROBE_PROJECT,
                    "probe_uv_lock": probe_cli.DEFAULT_PROBE_UV_LOCK,
                    "probe_python_version": probe_cli.DEFAULT_PROBE_PYTHON_VERSION,
                },
            )()
        )
        validate_probe_training_contract_safety(self.contract)
        self.assertEqual(
            canonical_json_bytes(self.contract), canonical_json_bytes(actual)
        )
        assert_probe_training_contract_matches(TRACKED_CONTRACT, actual)

    def test_contract_fixes_scope_counts_and_nonoverlapping_roles(self) -> None:
        self.assertEqual(self.contract["scope"], CONTRACT_SCOPE)
        self.assertEqual(
            self.contract["artifact_namespace"], ARTIFACT_NAMESPACE
        )
        roles = self.contract["data_roles"]
        self.assertEqual(roles["fit_rows"], {"count": 602, "split": "train"})
        self.assertEqual(
            roles["selection_rows"], {"count": 167, "split": "validation"}
        )
        self.assertEqual(roles["null_exclusion"]["count"], 121)
        self.assertEqual(roles["smoke_exclusion"]["count"], 12)
        self.assertEqual(roles["null_smoke_overlap_count"], 2)
        self.assertEqual(roles["excluded_row_union_count"], 131)
        self.assertIs(
            roles["label_definition"][
                "objective-tool-necessity-ground-truth-claimed"
            ],
            False,
        )
        self.assertIs(
            roles["null_exclusion"]["relabel_reassign_or_backfill"], False
        )
        self.assertIs(
            roles["smoke_exclusion"][
                "excluded_from_fit_selection_and_metrics"
            ],
            True,
        )

    def test_exact_binary_membership_and_value_hashes_are_anchored(self) -> None:
        self.assertEqual(
            self.contract["input_anchor"]["id_partitions"],
            EXPECTED_ID_PARTITIONS,
        )
        self.assertEqual(
            self.contract["input_anchor"]["id_partitions"]["train_binary"][
                "count"
            ],
            602,
        )
        self.assertEqual(
            self.contract["input_anchor"]["id_partitions"][
                "validation_binary"
            ]["count"],
            167,
        )

    def test_representation_scaler_and_classifier_are_fixed(self) -> None:
        representation = self.contract["representation"]
        self.assertEqual(representation["input_shape_per_row"], [29, 2048])
        self.assertEqual(representation["output_dimension"], 59_392)
        self.assertEqual(
            representation["flat_offset_formula"],
            "layer-index-times-2048-plus-hidden-index",
        )
        preprocessing = self.contract["preprocessing"]
        self.assertEqual(preprocessing["fit_count"], 1)
        self.assertEqual(
            preprocessing["fit_scope"], "binary-valid-train-only-602"
        )
        self.assertIs(preprocessing["mean_or_scale_fit_on_validation"], False)
        self.assertIs(preprocessing["second_scaler_or_double_transform"], False)
        self.assertEqual(preprocessing["working_dtype_before_fit"], "float64")
        self.assertEqual(preprocessing["output_dtype"], "float64")
        classifier = self.contract["classifier"]
        self.assertEqual(classifier["solver"], "lbfgs")
        self.assertEqual(classifier["l1_ratio"], 0.0)
        self.assertNotIn("penalty", classifier)
        self.assertIn("penalty", classifier["omitted_constructor_arguments"])
        self.assertIn("n_jobs", classifier["omitted_constructor_arguments"])
        self.assertEqual(classifier["tol"], 0.000001)
        self.assertEqual(classifier["max_iter"], 5000)
        self.assertIsNone(classifier["class_weight"])
        self.assertIsNone(classifier["random_state"])
        self.assertIs(classifier["random_state_effective"], False)

    def test_selection_is_validation_only_fail_closed_and_no_refit(self) -> None:
        candidates = self.contract["candidate_search"]
        self.assertEqual(
            candidates["c_candidates_in_execution_order"],
            [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001],
        )
        self.assertIn("abort-entire-run", candidates["candidate_failure_policy"])
        self.assertIs(candidates["fresh_classifier_instance_per_c"], True)
        self.assertEqual(
            candidates["convergence_warning"],
            "fatal-whole-run-no-candidate-skipping",
        )
        self.assertEqual(
            candidates["runtime_warning"],
            "fatal-whole-run-requires-failure-investigation",
        )
        self.assertIn(
            "n-iter-strictly-less-than-max-iter",
            candidates["post_fit_checks"],
        )
        selection = self.contract["selection"]
        self.assertEqual(selection["candidate_fit_split"], "train")
        self.assertEqual(selection["selection_split"], "validation")
        self.assertEqual(
            selection["metric_quantization"],
            "decimal-1e-12-round-half-even",
        )
        self.assertEqual(
            selection["ranking"],
            [
                "maximum-q12-half-even-validation-auroc",
                "minimum-q12-half-even-validation-log-loss",
                "smaller-c-stronger-l2",
            ],
        )
        self.assertEqual(selection["threshold_value"], 0.5)
        self.assertIs(selection["validation_refit_after_selection"], False)
        self.assertEqual(
            selection["selected_model_action"],
            "keep-already-fitted-train-only-candidate",
        )

    def test_metrics_keep_undefined_values_null_and_subgroups_descriptive(self) -> None:
        evaluation = self.contract["evaluation"]
        self.assertIsNone(evaluation["one_class_subgroup_auroc"])
        self.assertIsNone(evaluation["zero_denominator_metric_value"])
        self.assertEqual(
            evaluation["coverage_dimensions"],
            ["split", "category", "environment", "difficulty"],
        )
        self.assertEqual(
            evaluation["subgroup_dimensions"],
            ["category", "environment", "difficulty"],
        )
        self.assertIs(evaluation["subgroup_metrics_affect_selection"], False)
        self.assertIs(
            evaluation["validation_is_unbiased_final_or_ood_test"], False
        )

    def test_official_test_and_training_are_outside_contract_preparation(self) -> None:
        boundary = self.contract["test_boundary"]
        self.assertEqual(boundary["official_test_status"], "sealed")
        self.assertIs(boundary["official_test_access_allowed"], False)
        self.assertIs(
            boundary["official_test_download_or_row_bytes_allowed"], False
        )
        self.assertIs(boundary["final_refit_performed"], False)
        self.assertEqual(
            self.contract["persistence"]["selected_candidate_checkpoint"],
            "already-fitted-train-only-candidate-no-post-selection-refit",
        )
        self.assertEqual(
            self.contract["persistence"]["candidate_parameter_sets_persisted"],
            6,
        )
        self.assertEqual(
            self.contract["persistence"]["checkpoint_tensor_schema"][
                "candidate_coefficients"
            ],
            {"dtype": "float64", "shape": [6, 59_392]},
        )
        self.assertIs(
            self.contract["persistence"][
                "selection_replay_requires_all_candidate_parameters_and_metrics"
            ],
            True,
        )
        boundary = self.contract["preregistration_boundary"]
        self.assertIs(
            boundary["materialization_and_label_distribution_already_observed"],
            True,
        )
        self.assertIs(boundary["performance_blind_not_label_blind"], True)
        self.assertIs(boundary["probe_candidate_fit_already_observed"], False)
        self.assertIs(
            boundary["probe_train_or_validation_metrics_already_observed"],
            False,
        )
        self.assertIs(
            boundary["result_matching_or_post_hoc_paper_number_tuning_allowed"],
            False,
        )
        self.assertIs(
            boundary["policy_change_after_fit_requires_new_version"], True
        )

    def test_root_and_probe_dependency_locks_have_distinct_fixed_roles(self) -> None:
        toolchain = self.contract["toolchain"]
        root = toolchain["materialization_root_environment"]
        probe = toolchain["probe_environment"]
        self.assertEqual(root["uv_lock_sha256"], EXPECTED_ROOT_UV_LOCK_SHA256)
        self.assertEqual(
            probe["direct_package_versions"], EXPECTED_PROBE_PACKAGE_VERSIONS
        )
        self.assertEqual(probe["execution"]["python"], "3.11.15")
        self.assertEqual(probe["execution"]["uv"], "0.11.19")
        self.assertEqual(probe["execution"]["sys_platform"], "darwin")
        self.assertEqual(probe["execution"]["platform_machine"], "arm64")
        self.assertIs(probe["execution"]["no_build"], True)
        self.assertIs(toolchain["root_and_probe_locks_have_distinct_roles"], True)

    def test_actual_readiness_chain_and_probe_environment_verify_without_training(self) -> None:
        anchor = verify_probe_training_input(
            project_root=PROJECT_ROOT,
            readiness_evidence_path=probe_cli.DEFAULT_READINESS_EVIDENCE,
            root_uv_lock_path=probe_cli.DEFAULT_ROOT_UV_LOCK,
        )
        self.assertEqual(
            anchor["readiness_evidence"]["file_sha256"],
            EXPECTED_READINESS_EVIDENCE_FILE_SHA256,
        )
        environment = capture_probe_environment(
            project_path=probe_cli.DEFAULT_PROBE_PROJECT,
            uv_lock_path=probe_cli.DEFAULT_PROBE_UV_LOCK,
            python_version_path=probe_cli.DEFAULT_PROBE_PYTHON_VERSION,
        )
        self.assertEqual(
            environment["direct_package_versions"],
            EXPECTED_PROBE_PACKAGE_VERSIONS,
        )

    def test_raw_fields_large_arrays_and_test_boundary_drift_are_rejected(self) -> None:
        changed = deepcopy(self.contract)
        changed["input_anchor"]["instruction"] = "must-not-be-tracked"
        with self.assertRaisesRegex(ProbeTrainingContractError, "forbidden keys"):
            validate_probe_training_contract_safety(changed)

        changed = deepcopy(self.contract)
        changed["candidate_search"]["c_candidates_in_execution_order"] = list(
            range(100)
        )
        with self.assertRaises(ProbeTrainingContractError):
            validate_probe_training_contract_safety(changed)

        changed = deepcopy(self.contract)
        changed["test_boundary"]["official_test_access_allowed"] = True
        with self.assertRaisesRegex(ProbeTrainingContractError, "test_boundary"):
            validate_probe_training_contract_safety(changed)

    def test_scaler_membership_and_dependency_drift_are_rejected(self) -> None:
        changed = deepcopy(self.contract)
        changed["preprocessing"]["fit_scope"] = "train-plus-validation"
        with self.assertRaisesRegex(ProbeTrainingContractError, "preprocessing"):
            validate_probe_training_contract_safety(changed)

        changed = deepcopy(self.contract)
        changed["input_anchor"]["id_partitions"]["train_binary"]["count"] = 603
        with self.assertRaisesRegex(ProbeTrainingContractError, "ID partition"):
            validate_probe_training_contract_safety(changed)

        changed = deepcopy(self.contract)
        probe = changed["toolchain"]["probe_environment"]
        probe["direct_package_versions"]["scikit-learn"] = "1.8.0"
        with self.assertRaises(ProbeTrainingContractError):
            validate_probe_training_contract_safety(changed)

    def test_cli_paths_are_exact_and_cannot_escape(self) -> None:
        self.assertEqual(
            require_fixed_project_path(
                probe_cli.DEFAULT_CONTRACT,
                project_root=PROJECT_ROOT,
                expected_relative_path=(
                    "configs/probes/"
                    "qwen3_1_7b_single_hop900_linear_probe.v1.json"
                ),
                label="contract",
            ),
            probe_cli.DEFAULT_CONTRACT,
        )
        with self.assertRaisesRegex(ProbeTrainingContractError, "fixed path"):
            require_fixed_project_path(
                PROJECT_ROOT / "README.md",
                project_root=PROJECT_ROOT,
                expected_relative_path=(
                    "configs/probes/"
                    "qwen3_1_7b_single_hop900_linear_probe.v1.json"
                ),
                label="contract",
            )

    def test_atomic_writer_reuses_exact_bytes_and_refuses_valid_drift(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            write_probe_training_contract_atomic(path, self.contract)
            original = path.read_bytes()
            write_probe_training_contract_atomic(path, self.contract)
            self.assertEqual(path.read_bytes(), original)

            changed = deepcopy(self.contract)
            first = next(iter(changed["implementation"]["files"]))
            changed["implementation"]["files"][first] = "0" * 64
            changed["implementation"]["files_sha256"] = sha256_bytes(
                canonical_json_bytes(changed["implementation"]["files"])
            )
            validate_probe_training_contract_safety(changed)
            with self.assertRaisesRegex(
                ProbeTrainingContractError, "tracked probe training contract differs"
            ):
                write_probe_training_contract_atomic(path, changed)
            self.assertEqual(path.read_bytes(), original)

    def test_atomic_writer_rejects_orphan_candidate(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "contract.json"
            orphan = root / ".contract.json.stale.candidate"
            orphan.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(ProbeTrainingContractError, "orphan"):
                write_probe_training_contract_atomic(path, self.contract)
            self.assertEqual(orphan.read_text(encoding="utf-8"), "preserve")
            self.assertFalse(path.exists())

    def test_tracked_contract_has_no_per_row_array_or_placeholder(self) -> None:
        rendered = json.dumps(self.contract, sort_keys=True)
        self.assertNotIn('"records"', rendered)
        self.assertNotIn('"task_ids"', rendered)
        self.assertNotIn("placeholder", rendered.lower())
        self.assertTrue(
            all(
                not isinstance(value, list) or len(value) <= 32
                for value in self._walk_values(self.contract)
            )
        )

    @classmethod
    def _walk_values(cls, value: object) -> list[object]:
        values = [value]
        if isinstance(value, dict):
            for nested in value.values():
                values.extend(cls._walk_values(nested))
        elif isinstance(value, list):
            for nested in value:
                values.extend(cls._walk_values(nested))
        return values


if __name__ == "__main__":
    unittest.main()
