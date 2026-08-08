from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

import scripts.prepare_probe_training_v2 as probe_v2_cli
from agent_tool_reliability.evaluation import probe_training_contract_v2 as contract_api
from agent_tool_reliability.evaluation.probe_training_contract_v2 import (
    ARTIFACT_NAMESPACE,
    CONTRACT_SCOPE,
    EXPECTED_ID_PARTITIONS,
    EXPECTED_PROBE_V1_PACKAGE_VERSIONS,
    EXPECTED_PROBE_V2_PACKAGE_VERSIONS,
    EXPECTED_V1_INHERITED_POLICY_SHA256,
    EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SHA256,
    EXPECTED_WARNING_DIAGNOSTIC_REPORT_SHA256,
    EXPECTED_WARNING_MESSAGE,
    PREFLIGHT_FINAL_REPORT_RELATIVE_PATH,
    PRODUCTION_FINAL_REPORT_RELATIVE_PATH,
    V1_FINAL_BUNDLE_RELATIVE_PATH,
    V1_SUCCESS_EVIDENCE_RELATIVE_PATH,
    ProbeTrainingV2ContractError,
    assert_probe_training_v2_contract_matches,
    assert_probe_training_v2_output_state_clean,
    build_probe_training_v2_contract,
    capture_probe_training_v2_contract_implementation,
    capture_probe_v2_environment,
    require_fixed_project_path,
    validate_probe_training_v2_contract_safety,
    validate_probe_training_v2_result_json_safety,
    verify_probe_training_v2_inputs,
    write_probe_training_v2_contract_atomic,
)
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKED_CONTRACT = PROJECT_ROOT / (
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
)


class ProbeTrainingV2ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_strict_json(TRACKED_CONTRACT)

    @staticmethod
    def _arguments() -> object:
        return type(
            "Arguments",
            (),
            {
                "probe_v1_project": probe_v2_cli.DEFAULT_PROBE_V1_PROJECT,
                "probe_v1_uv_lock": probe_v2_cli.DEFAULT_PROBE_V1_UV_LOCK,
                "probe_v1_python_version": (
                    probe_v2_cli.DEFAULT_PROBE_V1_PYTHON_VERSION
                ),
                "probe_v2_project": probe_v2_cli.DEFAULT_PROBE_V2_PROJECT,
                "probe_v2_uv_lock": probe_v2_cli.DEFAULT_PROBE_V2_UV_LOCK,
                "probe_v2_python_version": (
                    probe_v2_cli.DEFAULT_PROBE_V2_PYTHON_VERSION
                ),
            },
        )()

    def test_tracked_contract_rederives_without_numeric_imports(self) -> None:
        numeric_roots = {"numpy", "scipy", "sklearn", "safetensors"}
        before = {name for name in numeric_roots if name in sys.modules}
        actual = probe_v2_cli._build_contract(self._arguments())
        validate_probe_training_v2_contract_safety(self.contract)
        self.assertEqual(
            canonical_json_bytes(self.contract), canonical_json_bytes(actual)
        )
        assert_probe_training_v2_contract_matches(TRACKED_CONTRACT, actual)
        after = {name for name in numeric_roots if name in sys.modules}
        self.assertEqual(after, before)

    def test_identity_and_failure_informed_boundary_are_fixed(self) -> None:
        self.assertEqual(self.contract["contract_version"], 2)
        self.assertEqual(self.contract["scope"], CONTRACT_SCOPE)
        self.assertEqual(self.contract["artifact_namespace"], ARTIFACT_NAMESPACE)
        boundary = self.contract["preregistration_boundary"]
        self.assertIs(boundary["failure_and_diagnostic_informed"], True)
        self.assertIs(
            boundary["validation_metric_blind_not_label_or_failure_blind"], True
        )
        self.assertIs(boundary["v1_candidate_zero_fit_call_already_observed"], True)
        self.assertIs(
            boundary["v1_train_or_validation_performance_already_observed"], False
        )
        self.assertIs(boundary["v2_identity_preflight_already_observed"], False)
        self.assertIs(boundary["v2_candidate_fit_already_observed"], False)
        self.assertIs(boundary["v2_train_or_validation_metrics_already_observed"], False)
        self.assertIs(
            boundary["result_matching_or_post_hoc_paper_number_tuning_allowed"],
            False,
        )

    def test_historical_inputs_and_diagnostic_localization_are_exact(self) -> None:
        anchors = self.contract["input_anchors"]
        self.assertEqual(
            anchors["v1_input_anchor"]["id_partitions"], EXPECTED_ID_PARTITIONS
        )
        refs = anchors["historical_chain"]["references"]
        self.assertEqual(
            refs["warning_diagnostic_report"]["file_sha256"],
            EXPECTED_WARNING_DIAGNOSTIC_REPORT_SHA256,
        )
        self.assertEqual(
            refs["warning_diagnostic_evidence"]["file_sha256"],
            EXPECTED_WARNING_DIAGNOSTIC_EVIDENCE_SHA256,
        )
        result = anchors["warning_diagnostic_result"]
        self.assertEqual(result["exact_localization"]["message_exact"], EXPECTED_WARNING_MESSAGE)
        self.assertEqual(result["exact_localization"]["operation"], "classifier_fit")
        self.assertIs(
            result["boundary"]["original_v1_warning_same_cause_established"],
            False,
        )
        self.assertIs(
            result["boundary"]["m4_accelerate_low_level_root_cause_established"],
            False,
        )
        prior = result["prior_observations"][
            "precontract_synthetic_runtime_reproduction"
        ]
        self.assertEqual(prior["runtime"]["numpy"], "2.2.6")
        self.assertEqual(
            [item["message"] for item in prior["warnings_in_emission_order"]],
            [
                "divide by zero encountered in matmul",
                "overflow encountered in matmul",
                "invalid value encountered in matmul",
            ],
        )

    def test_only_numpy_dependency_changes(self) -> None:
        toolchain = self.contract["toolchain"]
        v1 = toolchain["probe_v1_failure_runtime"]["direct_package_versions"]
        v2 = toolchain["probe_v2_planned_runtime"]["direct_package_versions"]
        self.assertEqual(v1, EXPECTED_PROBE_V1_PACKAGE_VERSIONS)
        self.assertEqual(v2, EXPECTED_PROBE_V2_PACKAGE_VERSIONS)
        self.assertEqual(v1["numpy"], "2.2.6")
        self.assertEqual(v2["numpy"], "2.3.1")
        self.assertEqual(
            {key: value for key, value in v1.items() if key != "numpy"},
            {key: value for key, value in v2.items() if key != "numpy"},
        )
        change = self.contract["change_control"]
        self.assertEqual(change["allowed_scientific_runtime_change_count"], 1)
        self.assertEqual(
            change["v1_inherited_policy_sections_sha256"],
            EXPECTED_V1_INHERITED_POLICY_SHA256,
        )
        wheel = toolchain["probe_v2_planned_runtime"][
            "installed_numpy_wheel_required"
        ]
        self.assertEqual(wheel["tag"], "cp311-cp311-macosx_14_0_arm64")
        self.assertIs(change["numpy_release_contains_other_changes"], True)
        self.assertIs(
            change[
                "causal_attribution_to_specific_upstream_code_change_established"
            ],
            False,
        )

    def test_runtime_policy_is_exact_and_required_for_both_attempts(self) -> None:
        runtime = self.contract["runtime_policy"]
        self.assertEqual(runtime["machine_model"], "Apple M4 Max")
        self.assertEqual(runtime["blas_lapack"], "Apple Accelerate")
        self.assertEqual(runtime["platform_machine"], "arm64")
        self.assertEqual(runtime["python"], "3.11.15")
        self.assertEqual(runtime["packages"]["numpy"], "2.3.1")
        self.assertEqual(runtime["packages"]["scikit-learn"], "1.9.0")
        self.assertEqual(runtime["packages"]["scipy"], "1.17.1")
        self.assertEqual(
            runtime["threadpools"],
            [
                {
                    "architecture": None,
                    "internal_api": "openmp",
                    "num_threads": 1,
                    "prefix": "libomp",
                    "user_api": "openmp",
                    "version": None,
                }
            ],
        )
        self.assertEqual(
            runtime["environment_variables"],
            {
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "17",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
        )
        self.assertIs(runtime["offline"], True)
        self.assertIs(runtime["network_access_allowed"], False)
        common = self.contract["result_contract"]["common"]
        self.assertEqual(common["runtime_identity_exact_value"], runtime)
        self.assertIs(
            common["runtime_identity_must_equal_contract_runtime_policy"], True
        )
        protocol = self.contract["attempt_protocol"]["runtime_gate"]
        self.assertTrue(all(protocol.values()))
        for phase in ("preflight", "production"):
            result = self.contract["result_contract"][phase]
            for artifact in ("attempt_marker", "local_report", "tracked_evidence"):
                fields_key = (
                    "exact_fields"
                    if artifact == "attempt_marker"
                    else "exact_top_level_fields"
                )
                self.assertIn("runtime_identity", result[artifact][fields_key])
                self.assertIs(
                    result[artifact][
                        "runtime_identity_must_equal_common_exact_value"
                    ],
                    True,
                )

    def test_v1_math_data_selection_and_test_policy_are_byte_equal(self) -> None:
        v1 = load_strict_json(
            PROJECT_ROOT
            / "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v1.json"
        )
        for key in (
            "candidate_search",
            "classifier",
            "data_roles",
            "evaluation",
            "persistence",
            "preprocessing",
            "representation",
            "reproducibility",
            "selection",
            "test_boundary",
        ):
            self.assertEqual(
                canonical_json_bytes(self.contract[key]), canonical_json_bytes(v1[key])
            )
        self.assertEqual(
            self.contract["candidate_search"]["c_candidates_in_execution_order"],
            [1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001],
        )
        self.assertEqual(self.contract["representation"]["output_dimension"], 59_392)
        self.assertEqual(self.contract["preprocessing"]["fit_scope"], "binary-valid-train-only-602")
        self.assertIs(self.contract["selection"]["validation_refit_after_selection"], False)
        self.assertIs(self.contract["test_boundary"]["official_test_access_allowed"], False)

    def test_preflight_is_durable_one_shot_and_precedes_production_marker(self) -> None:
        preflight = self.contract["preflight"]
        self.assertEqual(preflight["attempt"]["attempt_limit"], 1)
        self.assertIs(preflight["attempt"]["automatic_retry_allowed"], False)
        self.assertIs(preflight["attempt"]["manual_retry_allowed"], False)
        self.assertEqual(
            preflight["operation"]["left_operand"],
            "numpy.identity(15,dtype=numpy.float64)",
        )
        self.assertEqual(preflight["operation"]["call_count"], 1)
        self.assertEqual(preflight["checks"]["warning_count_required"], 0)
        self.assertIs(preflight["checks"]["exact_identity_required"], True)
        warning_capture = preflight["operation"]["warning_capture"]
        self.assertIs(
            warning_capture["source_is_warnings_showwarning_display_origin"], True
        )
        self.assertIs(warning_capture["record_and_continue_allowed"], False)
        self.assertIn(
            "stacklevel-display-origin-preserved",
            preflight["required_runner_synthetic_tests"],
        )
        protocol = self.contract["attempt_protocol"]
        self.assertIs(
            protocol["production_gate"]["production_marker_before_preflight_pass_allowed"],
            False,
        )
        self.assertEqual(
            protocol["preflight_state_machine"]["failed_final"],
            "terminal-failed-production-marker-forbidden",
        )
        git_gate = protocol["preregistration_commit_gate"]
        self.assertIs(
            git_gate["commit_must_predate_every_numeric_preflight_operation"], True
        )
        self.assertIs(
            git_gate["preregistration_commit_is_ancestor_of_execution_commit"], True
        )
        self.assertIs(
            git_gate["planned_numeric_runner_paths_absent_in_preregistration_tree"],
            True,
        )

    def test_output_namespaces_lifecycle_and_no_retry_are_exact(self) -> None:
        paths = self.contract["attempt_protocol"]["fixed_paths"]
        self.assertEqual(paths["preflight"]["final_report"], PREFLIGHT_FINAL_REPORT_RELATIVE_PATH)
        self.assertEqual(paths["production"]["final_report"], PRODUCTION_FINAL_REPORT_RELATIVE_PATH)
        self.assertNotEqual(paths["preflight"]["final_directory"], paths["production"]["final_directory"])
        lifecycle = self.contract["attempt_protocol"]["marker_lifecycle"]
        self.assertEqual(lifecycle["preflight_final_inventory"], ["preflight.v2.json"])
        self.assertEqual(
            lifecycle["production_final_inventory"],
            ["checkpoint.v2.safetensors", "report.v2.json"],
        )
        limit = self.contract["attempt_protocol"]["attempt_limit"]
        self.assertEqual(limit["production_attempts"], 1)
        self.assertIs(limit["automatic_retry_allowed"], False)
        self.assertIs(limit["manual_retry_allowed"], False)
        warnings_policy = self.contract["attempt_protocol"][
            "production_warning_policy"
        ]
        self.assertIs(warnings_policy["all_warning_subclasses_fatal"], True)
        self.assertIs(warnings_policy["candidate_skip_after_warning_allowed"], False)

    def test_result_schemas_are_exact_raw_free_and_timing_free(self) -> None:
        schema = self.contract["result_contract"]
        outcomes = schema["preflight"]["outcomes"]
        self.assertEqual(
            set(outcomes),
            {"preflight-passed", "preflight-failed-warning", "preflight-failed-result"},
        )
        for kind, outcome_schema in outcomes.items():
            self.assertEqual(outcome_schema["kind"], kind)
        self.assertEqual(outcomes["preflight-passed"]["checks"]["warning_count"], 0)
        failed_result = outcomes["preflight-failed-result"]
        self.assertIs(failed_result["all_listed_checks_true_is_invalid"], True)
        self.assertEqual(
            failed_result["at_least_one_false_required_among"],
            [
                "all_finite",
                "dtype_is_float64",
                "exact_identity",
                "shape_is_15_by_15",
            ],
        )
        report = schema["production"]["local_report"]
        evidence = schema["production"]["tracked_evidence"]
        self.assertEqual(report["candidate_count"], 6)
        self.assertEqual(evidence["candidate_metric_count"], 6)
        rendered = json.dumps(schema).lower()
        self.assertNotIn('"elapsed_seconds"', rendered)
        self.assertNotIn('"rss_bytes"', rendered)
        self.assertIs(schema["common"]["timing_or_rss_fields_allowed"], False)
        forbidden = schema["common"]["forbidden_field_names_recursive"]
        self.assertIn("hidden_states", forbidden)
        self.assertIn("predictions", forbidden)
        self.assertIn("labels", forbidden)
        self.assertIn("coefficients", forbidden)
        self.assertIn("scaler_mean", forbidden)
        reasons = schema["common"]["undefined_reasons_policy"]
        self.assertIs(reasons["extra_keys_allowed"], False)

        changed = deepcopy(self.contract)
        changed["result_contract"]["preflight"]["outcomes"][
            "preflight-passed"
        ]["kind"] = "anything"
        with self.assertRaisesRegex(ProbeTrainingV2ContractError, "result_contract"):
            validate_probe_training_v2_contract_safety(changed)

    def test_result_json_safety_rejects_nested_raw_or_model_state_keys(self) -> None:
        validate_probe_training_v2_result_json_safety(
            {
                "overall": {
                    "precision": None,
                    "undefined_reasons": {
                        "precision": "undefined-zero-denominator"
                    },
                }
            }
        )
        for forbidden_key in ("labels", "coefficients", "scaler_mean"):
            forged = {
                "overall": {
                    "undefined_reasons": {forbidden_key: "forged-result-value"}
                }
            }
            with self.assertRaisesRegex(
                ProbeTrainingV2ContractError, "forbidden key"
            ):
                validate_probe_training_v2_result_json_safety(forged)

    def test_authoring_boundary_forbids_every_numeric_action(self) -> None:
        boundary = self.contract["authoring_boundary"]
        self.assertTrue(boundary)
        self.assertTrue(all(value is False for value in boundary.values()))

    def test_actual_predecessors_environment_and_preregistration_scope_verify(
        self,
    ) -> None:
        anchors = verify_probe_training_v2_inputs(project_root=PROJECT_ROOT)
        self.assertEqual(
            anchors["v1_input_anchor"]["id_partitions"], EXPECTED_ID_PARTITIONS
        )
        failed_state = anchors["historical_chain"]["current_v1_failure_state"]
        self.assertEqual(failed_state["candidate_inventory"], ["attempt.v1.json"])
        self.assertIs(failed_state["final_success_bundle_absent"], True)
        self.assertIs(failed_state["tracked_success_evidence_absent"], True)
        environment = capture_probe_v2_environment(
            v1_project_path=probe_v2_cli.DEFAULT_PROBE_V1_PROJECT,
            v1_uv_lock_path=probe_v2_cli.DEFAULT_PROBE_V1_UV_LOCK,
            v1_python_version_path=probe_v2_cli.DEFAULT_PROBE_V1_PYTHON_VERSION,
            v2_project_path=probe_v2_cli.DEFAULT_PROBE_V2_PROJECT,
            v2_uv_lock_path=probe_v2_cli.DEFAULT_PROBE_V2_UV_LOCK,
            v2_python_version_path=probe_v2_cli.DEFAULT_PROBE_V2_PYTHON_VERSION,
        )
        self.assertEqual(environment["direct_package_versions"]["numpy"], "2.3.1")
        # Output absence was an H-E-A preregistration boundary, not a permanent
        # repository invariant after the one-shot H-E-C preflight.  Exercise
        # that historical boundary without denying the now-valid terminal
        # preflight artifacts in the shared project root.
        output_paths = {
            PROJECT_ROOT / getattr(contract_api, name)
            for name in (
                "PREFLIGHT_CANDIDATE_DIRECTORY_RELATIVE_PATH",
                "PREFLIGHT_FINAL_DIRECTORY_RELATIVE_PATH",
                "PREFLIGHT_EVIDENCE_RELATIVE_PATH",
                "PRODUCTION_CANDIDATE_DIRECTORY_RELATIVE_PATH",
                "PRODUCTION_FINAL_DIRECTORY_RELATIVE_PATH",
                "PRODUCTION_EVIDENCE_RELATIVE_PATH",
            )
        }
        original_exists = Path.exists
        original_is_symlink = Path.is_symlink

        def preregistration_exists(path: Path) -> bool:
            if path in output_paths:
                return False
            return original_exists(path)

        def preregistration_is_symlink(path: Path) -> bool:
            if path in output_paths:
                return False
            return original_is_symlink(path)

        with (
            patch.object(Path, "exists", new=preregistration_exists),
            patch.object(Path, "is_symlink", new=preregistration_is_symlink),
        ):
            assert_probe_training_v2_output_state_clean(project_root=PROJECT_ROOT)
        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            with self.assertRaisesRegex(ProbeTrainingV2ContractError, "project root"):
                assert_probe_training_v2_output_state_clean(
                    project_root=Path(directory)
                )

    def test_v1_failed_state_rejects_late_success_outputs(self) -> None:
        original_exists = Path.exists
        for relative in (
            V1_FINAL_BUNDLE_RELATIVE_PATH,
            V1_SUCCESS_EVIDENCE_RELATIVE_PATH,
        ):
            target = PROJECT_ROOT / relative

            def forged_exists(path: Path, *, _target: Path = target) -> bool:
                if path == _target:
                    return True
                return original_exists(path)

            with self.subTest(relative=relative):
                with patch.object(Path, "exists", new=forged_exists):
                    with self.assertRaisesRegex(
                        ProbeTrainingV2ContractError,
                        "exists despite the terminal v1 failure",
                    ):
                        verify_probe_training_v2_inputs(project_root=PROJECT_ROOT)

    def test_contract_drift_is_rejected(self) -> None:
        for key, nested, value in (
            ("classifier", "max_iter", 4999),
            ("selection", "threshold_value", 0.4),
            ("test_boundary", "official_test_access_allowed", True),
            ("preflight", "checks", {}),
            ("change_control", "allowed_scientific_runtime_change_count", 2),
            ("runtime_policy", "machine_model", "different-machine"),
        ):
            changed = deepcopy(self.contract)
            changed[key][nested] = value
            with self.assertRaises(ProbeTrainingV2ContractError):
                validate_probe_training_v2_contract_safety(changed)

    def test_public_builder_rejects_forged_inputs_environment_and_implementation(self) -> None:
        implementation = capture_probe_training_v2_contract_implementation(
            probe_v2_cli.IMPLEMENTATION_PATHS
        )
        inputs = verify_probe_training_v2_inputs(project_root=PROJECT_ROOT)
        environment = self.contract["toolchain"]["probe_v2_planned_runtime"]

        fake_implementation = deepcopy(implementation)
        first = next(iter(fake_implementation["files"]))
        fake_implementation["files"][first] = "0" * 64
        fake_implementation["files_sha256"] = sha256_bytes(
            canonical_json_bytes(fake_implementation["files"])
        )
        with self.assertRaises(ProbeTrainingV2ContractError):
            build_probe_training_v2_contract(
                input_anchors=inputs,
                implementation=fake_implementation,
                probe_v2_environment=environment,
            )

        fake_inputs = deepcopy(inputs)
        fake_inputs["v1_input_anchor"]["id_partitions"]["train_binary"]["count"] = 603
        with self.assertRaises(ProbeTrainingV2ContractError):
            build_probe_training_v2_contract(
                input_anchors=fake_inputs,
                implementation=implementation,
                probe_v2_environment=environment,
            )

        fake_environment = deepcopy(environment)
        fake_environment["direct_package_versions"]["scipy"] = "0.0.0"
        with self.assertRaises(ProbeTrainingV2ContractError):
            build_probe_training_v2_contract(
                input_anchors=inputs,
                implementation=implementation,
                probe_v2_environment=fake_environment,
            )

        misbound = dict(probe_v2_cli.IMPLEMENTATION_PATHS)
        keys = list(misbound)
        misbound[keys[0]] = misbound[keys[1]]
        with self.assertRaisesRegex(ProbeTrainingV2ContractError, "fixed path"):
            capture_probe_training_v2_contract_implementation(misbound)

    def test_semantic_lock_delta_rejects_forged_edge_and_non_numpy_stanza(self) -> None:
        v1_project = tomllib.loads(probe_v2_cli.DEFAULT_PROBE_V1_PROJECT.read_text())
        v2_project = tomllib.loads(probe_v2_cli.DEFAULT_PROBE_V2_PROJECT.read_text())
        v1_lock = tomllib.loads(probe_v2_cli.DEFAULT_PROBE_V1_UV_LOCK.read_text())
        v2_lock = tomllib.loads(probe_v2_cli.DEFAULT_PROBE_V2_UV_LOCK.read_text())
        contract_api._validate_numpy_only_environment_delta(
            v1_project=v1_project,
            v2_project=v2_project,
            v1_lock=v1_lock,
            v2_lock=v2_lock,
        )

        changed = deepcopy(v2_lock)
        root = next(item for item in changed["package"] if item["name"].startswith("agent-tool"))
        root["dependencies"][0]["marker"] = "sys_platform == 'linux'"
        with self.assertRaisesRegex(ProbeTrainingV2ContractError, "root package"):
            contract_api._validate_numpy_only_environment_delta(
                v1_project=v1_project,
                v2_project=v2_project,
                v1_lock=v1_lock,
                v2_lock=changed,
            )

        changed = deepcopy(v2_lock)
        joblib = next(item for item in changed["package"] if item["name"] == "joblib")
        joblib["source"] = {"registry": "https://invalid.example/simple"}
        with self.assertRaisesRegex(ProbeTrainingV2ContractError, "non-NumPy"):
            contract_api._validate_numpy_only_environment_delta(
                v1_project=v1_project,
                v2_project=v2_project,
                v1_lock=v1_lock,
                v2_lock=changed,
            )

    def test_cli_paths_are_fixed(self) -> None:
        self.assertEqual(
            require_fixed_project_path(
                probe_v2_cli.DEFAULT_CONTRACT,
                project_root=PROJECT_ROOT,
                expected_relative_path=(
                    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
                ),
                label="contract",
            ),
            probe_v2_cli.DEFAULT_CONTRACT,
        )
        with self.assertRaisesRegex(ProbeTrainingV2ContractError, "fixed path"):
            require_fixed_project_path(
                PROJECT_ROOT / "README.md",
                project_root=PROJECT_ROOT,
                expected_relative_path=(
                    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json"
                ),
                label="contract",
            )

    def test_atomic_writer_reuses_exact_bytes_and_refuses_distinct_existing(self) -> None:
        original_tracked = TRACKED_CONTRACT.read_bytes()
        write_probe_training_v2_contract_atomic(TRACKED_CONTRACT, self.contract)
        self.assertEqual(TRACKED_CONTRACT.read_bytes(), original_tracked)
        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            path = Path(directory) / "contract.json"
            with self.assertRaisesRegex(ProbeTrainingV2ContractError, "fixed path"):
                write_probe_training_v2_contract_atomic(path, self.contract)
            with self.assertRaisesRegex(ProbeTrainingV2ContractError, "fixed path"):
                assert_probe_training_v2_contract_matches(path, self.contract)
            self.assertFalse(path.exists())

            contract_api._write_probe_training_v2_contract_no_clobber(
                path, self.contract
            )
            original = path.read_bytes()
            contract_api._write_probe_training_v2_contract_no_clobber(
                path, self.contract
            )
            self.assertEqual(path.read_bytes(), original)
            path.write_bytes(b"competing\n")
            with self.assertRaisesRegex(ProbeTrainingV2ContractError, "differs"):
                contract_api._write_probe_training_v2_contract_no_clobber(
                    path, self.contract
                )
            self.assertEqual(path.read_bytes(), b"competing\n")

    def test_atomic_writer_rejects_symlink_parent_orphan_and_race(self) -> None:
        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            real = root / "real"
            real.mkdir()
            linked = root / "linked"
            linked.symlink_to(real, target_is_directory=True)
            with self.assertRaisesRegex(ProbeTrainingV2ContractError, "symlink"):
                contract_api._write_probe_training_v2_contract_no_clobber(
                    linked / "contract.json", self.contract
                )
            self.assertFalse((real / "contract.json").exists())

            safe = root / "safe"
            safe.mkdir()
            orphan = safe / ".contract.json.stale.candidate"
            orphan.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(ProbeTrainingV2ContractError, "orphan"):
                contract_api._write_probe_training_v2_contract_no_clobber(
                    safe / "contract.json", self.contract
                )
            self.assertEqual(orphan.read_text(encoding="utf-8"), "preserve")

            race = root / "race"
            race.mkdir()
            target = race / "contract.json"

            def competing_link(_source: object, destination: object, **_kwargs: object) -> None:
                Path(destination).write_bytes(b"competing-race\n")
                raise FileExistsError

            with patch.object(contract_api.os, "link", side_effect=competing_link):
                with self.assertRaisesRegex(ProbeTrainingV2ContractError, "competing"):
                    contract_api._write_probe_training_v2_contract_no_clobber(
                        target, self.contract
                    )
            self.assertEqual(target.read_bytes(), b"competing-race\n")

    def test_tracked_contract_contains_no_placeholder_or_per_row_payload(self) -> None:
        rendered = json.dumps(self.contract, sort_keys=True)
        self.assertNotIn("placeholder", rendered.lower())
        observed_keys = self._all_mapping_keys(self.contract)
        self.assertNotIn("records", observed_keys)
        self.assertNotIn("task_ids", observed_keys)
        self.assertNotIn("hidden_states", observed_keys)

    @classmethod
    def _all_mapping_keys(cls, value: object) -> set[str]:
        keys: set[str] = set()
        if isinstance(value, dict):
            keys.update(value)
            for child in value.values():
                keys.update(cls._all_mapping_keys(child))
        elif isinstance(value, list):
            for child in value:
                keys.update(cls._all_mapping_keys(child))
        return keys


if __name__ == "__main__":
    unittest.main()
