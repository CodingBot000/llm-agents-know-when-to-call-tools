from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import scripts.prepare_probe_warning_diagnostic as diagnostic_cli
from agent_tool_reliability.evaluation.probe_warning_diagnostic_contract import (
    ARTIFACT_NAMESPACE,
    CONTRACT_SCOPE,
    DIAGNOSTIC_EVIDENCE_RELATIVE_PATH,
    DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
    DIAGNOSTIC_MARKER_RELATIVE_PATH,
    DIAGNOSTIC_OPERATION_ORDER,
    EXPECTED_FILE_REFERENCES,
    EXPECTED_V1_FAILURE_EVIDENCE_SHA256,
    EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256,
    EXPECTED_V1_MARKER_SHA256,
    EXPECTED_V1_MARKER_SEMANTIC_SHA256,
    LOCAL_REPORT_SCOPE,
    PLANNED_NUMERIC_RUNNER_PATHS,
    ProbeWarningDiagnosticContractError,
    RESULT_BOUNDARIES,
    TRACKED_EVIDENCE_SCOPE,
    assert_probe_warning_diagnostic_contract_matches,
    build_probe_warning_diagnostic_contract,
    capture_warning_diagnostic_contract_implementation,
    require_fixed_project_path,
    validate_probe_warning_diagnostic_contract_safety,
    validate_probe_warning_diagnostic_local_report,
    validate_probe_warning_diagnostic_tracked_evidence,
    verify_warning_diagnostic_inputs,
    write_probe_warning_diagnostic_contract_atomic,
)
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    load_strict_json,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKED_CONTRACT = PROJECT_ROOT / (
    "configs/probes/qwen3_1_7b_single_hop900_warning_diagnostic.v1.json"
)
V1_MARKER = PROJECT_ROOT / (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".linear_probe_v1.candidate/attempt.v1.json"
)


class ProbeWarningDiagnosticContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_strict_json(TRACKED_CONTRACT)

    @staticmethod
    def _add_semantic_hash(value: dict[str, object]) -> dict[str, object]:
        value.pop("semantic_sha256", None)
        value["semantic_sha256"] = sha256_bytes(canonical_json_bytes(value))
        return value

    def _execution_anchors(self) -> dict[str, object]:
        files = {
            relative_path: str(index + 1) * 64
            for index, relative_path in enumerate(PLANNED_NUMERIC_RUNNER_PATHS)
        }
        return {
            "files": files,
            "files_sha256": sha256_bytes(canonical_json_bytes(files)),
        }

    @staticmethod
    def _runtime_identity() -> dict[str, object]:
        return {
            "blas_lapack": "Apple Accelerate",
            "environment_variables": {
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "17",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
            "machine_model": "Apple M4 Max",
            "packages": {
                "joblib": "1.5.3",
                "narwhals": "2.24.0",
                "numpy": "2.2.6",
                "safetensors": "0.5.3",
                "scikit-learn": "1.9.0",
                "scipy": "1.17.1",
                "threadpoolctl": "3.6.0",
            },
            "platform_machine": "arm64",
            "python": "3.11.15",
            "sys_platform": "darwin",
            "threadpools": [],
        }

    def _make_outcome(self, kind: str) -> dict[str, object]:
        if kind == "warning-not-reproduced":
            return {"kind": kind}
        message = "divide by zero encountered in matmul"
        return {
            "kind": "warning-captured",
            "warning": {
                "category": "builtins.RuntimeWarning",
                "message_exact": message,
                "message_sha256": sha256_bytes(message.encode("utf-8")),
                "operation": "classifier_fit",
                "sanitized_trace": [
                    {
                        "function": "matmul",
                        "line": 123,
                        "path_normalized": "numpy/_core/example.py",
                    }
                ],
                "source_line": 123,
                "source_path_normalized": "numpy/_core/example.py",
            },
        }

    def _common_result_fields(self, kind: str) -> dict[str, object]:
        return {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_marker": {
                "file_sha256": "a" * 64,
                "relative_path": DIAGNOSTIC_MARKER_RELATIVE_PATH,
                "semantic_sha256": "b" * 64,
                "status": "diagnostic_boundary_armed",
            },
            "boundaries": dict(RESULT_BOUNDARIES),
            "contract": {
                "file_sha256": sha256_file(TRACKED_CONTRACT),
                "relative_path": (
                    "configs/probes/"
                    "qwen3_1_7b_single_hop900_warning_diagnostic.v1.json"
                ),
            },
            "execution_anchors": self._execution_anchors(),
            "input_anchors_sha256": sha256_bytes(
                canonical_json_bytes(self.contract["input_anchors"])
            ),
            "outcome": self._make_outcome(kind),
            "runtime_identity": self._runtime_identity(),
        }

    def _local_report(self, kind: str) -> dict[str, object]:
        value = {
            **self._common_result_fields(kind),
            "attempt_number": 1,
            "diagnostic_version": 1,
            "scope": LOCAL_REPORT_SCOPE,
            "status": "complete",
        }
        return self._add_semantic_hash(value)

    def _tracked_evidence(self, kind: str) -> dict[str, object]:
        value = {
            **self._common_result_fields(kind),
            "attempt_number": 1,
            "evidence_version": 1,
            "scope": TRACKED_EVIDENCE_SCOPE,
            "status": "recorded",
            "terminal_report": {
                "file_sha256": "c" * 64,
                "relative_path": DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH,
                "semantic_sha256": "d" * 64,
                "size_bytes": 1024,
            },
        }
        return self._add_semantic_hash(value)

    def test_tracked_contract_rederives_from_frozen_predecessors(self) -> None:
        actual = diagnostic_cli._build_contract()
        validate_probe_warning_diagnostic_contract_safety(self.contract)
        self.assertEqual(
            canonical_json_bytes(self.contract), canonical_json_bytes(actual)
        )
        assert_probe_warning_diagnostic_contract_matches(TRACKED_CONTRACT, actual)

    def test_identity_and_five_phase1g_inputs_are_exact(self) -> None:
        self.assertEqual(self.contract["scope"], CONTRACT_SCOPE)
        self.assertEqual(self.contract["artifact_namespace"], ARTIFACT_NAMESPACE)
        inputs = self.contract["input_anchors"]["phase1g"]["five_input_files"]
        self.assertEqual(inputs, EXPECTED_FILE_REFERENCES)
        self.assertEqual(len(inputs), 5)
        self.assertEqual(
            self.contract["input_anchors"]["phase1g"]["id_partitions"]
            ["train_binary"]["count"],
            602,
        )
        self.assertEqual(
            self.contract["input_anchors"]["phase1g"]["id_partitions"]
            ["validation_binary"]["count"],
            167,
        )

    def test_v1_failure_marker_execution_and_output_absence_are_anchored(self) -> None:
        probe_v1 = self.contract["input_anchors"]["probe_v1"]
        failed = probe_v1["failed_attempt"]
        self.assertEqual(
            failed["failure_evidence"]["file_sha256"],
            EXPECTED_V1_FAILURE_EVIDENCE_SHA256,
        )
        self.assertEqual(
            failed["failure_evidence"]["semantic_sha256"],
            EXPECTED_V1_FAILURE_EVIDENCE_SEMANTIC_SHA256,
        )
        self.assertEqual(
            failed["marker"]["file_sha256"], EXPECTED_V1_MARKER_SHA256
        )
        self.assertEqual(
            failed["marker"]["semantic_sha256"],
            EXPECTED_V1_MARKER_SEMANTIC_SHA256,
        )
        self.assertEqual(
            failed["marker"]["candidate_directory_inventory"],
            ["attempt.v1.json"],
        )
        self.assertIs(failed["marker"]["automatic_retry_after_marker"], False)
        self.assertIs(failed["v1_retry_allowed"], False)
        self.assertTrue(
            all(value == "absent" for value in failed["output_state"].values())
        )
        self.assertEqual(len(probe_v1["execution"]["files"]), 3)

    def test_all_prior_observations_are_honestly_registered(self) -> None:
        prior = self.contract["prior_observations"]
        production = prior["production_v1_failure"]
        self.assertIs(production["performed_before_contract"], True)
        self.assertIs(production["validation_metric_observed"], False)
        self.assertIs(production["production_warning_cause_established"], False)

        conditioning = prior["unpreregistered_train_conditioning_summary"]
        self.assertIs(conditioning["preregistered"], False)
        self.assertEqual(conditioning["computation_count"], 1)
        self.assertEqual(
            conditioning["summary"]["zero_variance_feature_count"], 2048
        )
        self.assertEqual(
            conditioning["summary"]["feature_value_minimum"], -311.0
        )
        self.assertEqual(
            conditioning["summary"]["feature_value_maximum"], 1452.0
        )

        synthetic = prior["precontract_synthetic_runtime_reproduction"]
        self.assertEqual(synthetic["execution_count"], 1)
        self.assertIs(synthetic["performed_before_contract"], True)
        self.assertIs(synthetic["preregistered"], False)
        self.assertEqual(
            [item["message"] for item in synthetic["warnings_in_emission_order"]],
            [
                "divide by zero encountered in matmul",
                "overflow encountered in matmul",
                "invalid value encountered in matmul",
            ],
        )
        self.assertEqual(
            synthetic["source_location"], {"line": 8, "path": "<string>"}
        )
        self.assertEqual(synthetic["result"]["maximum_absolute_error"], 0.0)
        self.assertIs(synthetic["production_warning_cause_established"], False)

    def test_exact_candidate_zero_numerical_path_and_warning_trigger(self) -> None:
        execution = self.contract["diagnostic_execution"]
        operations = execution["operation_protocol"]
        self.assertEqual(
            operations["execution_order"], list(DIAGNOSTIC_OPERATION_ORDER)
        )
        self.assertEqual(
            operations["allowed_operation_enum"],
            list(DIAGNOSTIC_OPERATION_ORDER),
        )
        self.assertEqual(len(operations["execution_order"]), 14)
        self.assertIs(operations["each_operation_called_at_most_once"], True)
        self.assertEqual(
            operations["returned_arrays"],
            "memory-only-retain-only-until-required-use-or-immediately-"
            "following-validation-then-discard",
        )
        self.assertEqual(
            operations["output_shape_or_finiteness_inspection"],
            "required-only-in-fixed-validation-operations",
        )
        details = operations["operation_details"]
        self.assertIn("np.asarray-decision-output-float64", details["train_decision_output_validation"])
        self.assertIn(
            "exact-row-sum-via-np.array-equal-to-float64-ones",
            details["train_probability_output_validation"],
        )
        self.assertIn("np.asarray-coef-float64", details["candidate0_state_validation"])
        self.assertIs(
            operations["v1_fatal_warning_scope"]["classifier_fit"], True
        )
        self.assertIs(
            operations["v1_fatal_warning_scope"]["scaler_state_validation"],
            False,
        )
        candidate = execution["candidate_zero"]
        self.assertEqual(candidate["c"], 1.0)
        self.assertEqual(candidate["constructor"]["solver"], "lbfgs")
        self.assertEqual(candidate["constructor"]["l1_ratio"], 0.0)
        self.assertNotIn("penalty", candidate["constructor"])
        self.assertIn("penalty", candidate["omitted_constructor_arguments"])
        trigger = execution["warning_trigger"]
        self.assertIs(trigger["capture_only_first_warning"], True)
        self.assertIs(trigger["first_warning_is_terminal"], True)
        self.assertIs(
            trigger[
                "continue_current_or_later_numeric_operation_after_warning"
            ],
            False,
        )
        self.assertEqual(trigger["no_warning_outcome"], "warning-not-reproduced")
        self.assertIs(trigger["no_warning_outcome_is_terminal_no_retry"], True)
        self.assertIs(
            trigger["outside_v1_fatal_scope_warning_establishes_v1_cause"],
            False,
        )
        self.assertIs(
            trigger["raw_free_terminal_materialization_after_warning_required"],
            True,
        )

    def test_one_shot_state_machine_and_fixed_output_leafs(self) -> None:
        persistence = self.contract["persistence"]
        paths = persistence["fixed_paths"]
        self.assertEqual(paths["marker"], DIAGNOSTIC_MARKER_RELATIVE_PATH)
        self.assertEqual(paths["final_report"], DIAGNOSTIC_FINAL_REPORT_RELATIVE_PATH)
        self.assertEqual(paths["tracked_evidence"], DIAGNOSTIC_EVIDENCE_RELATIVE_PATH)
        marker = persistence["marker_contract"]
        self.assertIs(marker["durable_write_before_first_numeric_operation"], True)
        self.assertIs(marker["automatic_retry_after_marker"], False)
        lifecycle = persistence["marker_lifecycle"]
        self.assertEqual(
            lifecycle["candidate_inventory_after_marker_write"],
            ["attempt.v1.json"],
        )
        self.assertEqual(
            lifecycle["candidate_inventory_before_marker_unlink"],
            ["attempt.v1.json", "diagnostic.v1.json"],
        )
        self.assertEqual(
            lifecycle["candidate_inventory_before_rename"],
            ["diagnostic.v1.json"],
        )
        self.assertEqual(
            lifecycle["final_directory_inventory"], ["diagnostic.v1.json"]
        )
        self.assertIs(lifecycle["final_marker_file_present"], False)
        self.assertIs(
            lifecycle[
                "marker_unlink_allowed_before_complete_report_durable_and_verified"
            ],
            False,
        )
        self.assertIn(
            "historical-creation-path",
            lifecycle["marker_reference_in_report_and_evidence"],
        )
        state = persistence["state_machine"]
        self.assertIn(
            "blocked-forever-no-retry",
            state["marker_or_partial_without_complete_report"],
        )
        self.assertIn(
            "without-numeric-reexecution", state["final_report_without_evidence"]
        )
        self.assertIn(
            "without-numeric-reexecution",
            state["candidate_report_complete_marker_absent"],
        )
        self.assertEqual(
            state["terminal_outcomes"],
            ["warning-captured", "warning-not-reproduced"],
        )
        self.assertIs(persistence["storage"]["checkpoint_file_allowed"], False)

    def test_raw_free_result_schema_and_prohibitions_are_explicit(self) -> None:
        result = self.contract["result_contract"]
        warning = result["warning_metadata"]
        self.assertIn("message_exact", warning["exact_fields"])
        self.assertIn("message_sha256", warning["exact_fields"])
        self.assertIn("sanitized_trace", warning["exact_fields"])
        self.assertEqual(result["sanitized_trace"]["maximum_frames"], 16)
        self.assertIs(result["sanitized_trace"]["absolute_paths_allowed"], False)
        self.assertIs(
            result["runtime_identity"]["elapsed_or_resource_timing_allowed"],
            False,
        )
        forbidden = set(result["forbidden_field_names_recursive"])
        for key in (
            "coefficient",
            "intercept",
            "logits",
            "predictions",
            "probabilities",
            "metrics",
            "winner",
            "checkpoint",
        ):
            self.assertIn(key, forbidden)
        prohibitions = self.contract["prohibitions"]
        self.assertIs(
            prohibitions["candidate_indices_one_through_five_allowed"], False
        )
        self.assertIs(prohibitions["project_metric_evaluation_allowed"], False)
        self.assertIs(prohibitions["candidate_selection_allowed"], False)
        self.assertIs(prohibitions["timing_or_rss_persistence_allowed"], False)
        self.assertIs(
            prohibitions["output_array_persistence_or_result_use_allowed"],
            False,
        )

    def test_exact_local_report_outcome_schemas_reject_cross_fields(self) -> None:
        captured = self._local_report("warning-captured")
        no_warning = self._local_report("warning-not-reproduced")
        validate_probe_warning_diagnostic_local_report(captured)
        validate_probe_warning_diagnostic_local_report(no_warning)

        missing = deepcopy(captured)
        missing["outcome"].pop("warning")
        self._add_semantic_hash(missing)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "warning outcome"
        ):
            validate_probe_warning_diagnostic_local_report(missing)

        crossed = deepcopy(no_warning)
        crossed["outcome"]["warning"] = captured["outcome"]["warning"]
        self._add_semantic_hash(crossed)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "no-warning outcome"
        ):
            validate_probe_warning_diagnostic_local_report(crossed)

        extra = deepcopy(captured)
        extra["extra"] = False
        self._add_semantic_hash(extra)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "local report schema"
        ):
            validate_probe_warning_diagnostic_local_report(extra)

        unqualified = deepcopy(captured)
        unqualified["outcome"]["warning"]["category"] = "RuntimeWarning"
        self._add_semantic_hash(unqualified)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "category"
        ):
            validate_probe_warning_diagnostic_local_report(unqualified)

        control_message = deepcopy(captured)
        control_message["outcome"]["warning"]["message_exact"] = "bad\x7fmessage"
        control_message["outcome"]["warning"]["message_sha256"] = sha256_bytes(
            b"bad\x7fmessage"
        )
        self._add_semantic_hash(control_message)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "bounded raw-free text"
        ):
            validate_probe_warning_diagnostic_local_report(control_message)

        noncanonical_path = deepcopy(captured)
        noncanonical_path["outcome"]["warning"][
            "source_path_normalized"
        ] = "numpy//_core/./example.py"
        self._add_semantic_hash(noncanonical_path)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "normalized and relative"
        ):
            validate_probe_warning_diagnostic_local_report(noncanonical_path)

    def test_exact_tracked_evidence_schema_rejects_missing_and_extra_fields(self) -> None:
        captured = self._tracked_evidence("warning-captured")
        no_warning = self._tracked_evidence("warning-not-reproduced")
        validate_probe_warning_diagnostic_tracked_evidence(captured)
        validate_probe_warning_diagnostic_tracked_evidence(no_warning)

        missing = deepcopy(captured)
        missing.pop("terminal_report")
        self._add_semantic_hash(missing)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "tracked evidence schema"
        ):
            validate_probe_warning_diagnostic_tracked_evidence(missing)

        crossed = deepcopy(no_warning)
        crossed["outcome"]["warning"] = captured["outcome"]["warning"]
        self._add_semantic_hash(crossed)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "no-warning outcome"
        ):
            validate_probe_warning_diagnostic_tracked_evidence(crossed)

        extra = deepcopy(captured)
        extra["extra"] = False
        self._add_semantic_hash(extra)
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "tracked evidence schema"
        ):
            validate_probe_warning_diagnostic_tracked_evidence(extra)

    def test_probe_runtime_is_exact_and_official_test_is_sealed(self) -> None:
        toolchain = self.contract["input_anchors"]["toolchain"]
        probe = toolchain["probe_environment"]
        self.assertEqual(probe["execution"]["python"], "3.11.15")
        self.assertEqual(probe["execution"]["uv"], "0.11.19")
        self.assertEqual(probe["execution"]["platform_machine"], "arm64")
        self.assertEqual(
            probe["direct_package_versions"]["numpy"], "2.2.6"
        )
        self.assertEqual(
            probe["direct_package_versions"]["scikit-learn"], "1.9.0"
        )
        self.assertIs(
            self.contract["official_test_boundary"]["access_allowed"], False
        )

    def test_actual_input_verification_preserves_v1_marker_bytes_and_stat(self) -> None:
        before_stat = V1_MARKER.stat()
        before_hash = sha256_file(V1_MARKER)
        anchors = verify_warning_diagnostic_inputs(project_root=PROJECT_ROOT)
        after_stat = V1_MARKER.stat()
        self.assertEqual(before_hash, EXPECTED_V1_MARKER_SHA256)
        self.assertEqual(sha256_file(V1_MARKER), before_hash)
        self.assertEqual(before_stat.st_dev, after_stat.st_dev)
        self.assertEqual(before_stat.st_ino, after_stat.st_ino)
        self.assertEqual(before_stat.st_size, after_stat.st_size)
        self.assertEqual(before_stat.st_mtime_ns, after_stat.st_mtime_ns)
        self.assertEqual(anchors, self.contract["input_anchors"])

    def test_policy_prior_input_and_implementation_tampering_are_rejected(self) -> None:
        changed = deepcopy(self.contract)
        changed["diagnostic_execution"]["operation_protocol"]["execution_order"] = [
            "classifier_fit"
        ]
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "diagnostic_execution"
        ):
            validate_probe_warning_diagnostic_contract_safety(changed)

        changed = deepcopy(self.contract)
        changed["prior_observations"]["production_v1_failure"][
            "validation_metric_observed"
        ] = True
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "prior-observation"
        ):
            validate_probe_warning_diagnostic_contract_safety(changed)

        changed = deepcopy(self.contract)
        changed["input_anchors"]["probe_v1"]["failed_attempt"][
            "v1_retry_allowed"
        ] = True
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "input anchors"
        ):
            validate_probe_warning_diagnostic_contract_safety(changed)

        changed = deepcopy(self.contract)
        first = next(iter(changed["implementation"]["files"]))
        changed["implementation"]["files"][first] = "0" * 64
        changed["implementation"]["files_sha256"] = sha256_bytes(
            canonical_json_bytes(changed["implementation"]["files"])
        )
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "fixed current files"
        ):
            validate_probe_warning_diagnostic_contract_safety(changed)

        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "fixed path"
        ):
            module_path = diagnostic_cli.IMPLEMENTATION_PATHS[
                "src/agent_tool_reliability/evaluation/"
                "probe_warning_diagnostic_contract.py"
            ]
            capture_warning_diagnostic_contract_implementation(
                {
                    relative_path: module_path
                    for relative_path in diagnostic_cli.IMPLEMENTATION_PATHS
                }
            )

        forged = {
            "files": {
                relative_path: "0" * 64
                for relative_path in diagnostic_cli.IMPLEMENTATION_PATHS
            }
        }
        forged["files_sha256"] = sha256_bytes(
            canonical_json_bytes(forged["files"])
        )
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "fixed current files"
        ):
            build_probe_warning_diagnostic_contract(
                input_anchors=self.contract["input_anchors"],
                implementation=forged,
            )

    def test_recursive_raw_result_key_and_nonfinite_value_are_rejected(self) -> None:
        changed = deepcopy(self.contract)
        changed["prior_observations"]["production_v1_failure"]["coefficient"] = [
            1.0
        ]
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "forbidden key"
        ):
            validate_probe_warning_diagnostic_contract_safety(changed)

        changed = deepcopy(self.contract)
        changed["prior_observations"]["production_v1_failure"][
            "unexpected"
        ] = float("nan")
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "non-finite"
        ):
            validate_probe_warning_diagnostic_contract_safety(changed)

    def test_contract_path_is_fixed_and_escape_is_rejected(self) -> None:
        self.assertEqual(
            require_fixed_project_path(
                TRACKED_CONTRACT,
                project_root=PROJECT_ROOT,
                expected_relative_path=(
                    "configs/probes/"
                    "qwen3_1_7b_single_hop900_warning_diagnostic.v1.json"
                ),
                label="contract",
            ),
            TRACKED_CONTRACT,
        )
        with self.assertRaisesRegex(
            ProbeWarningDiagnosticContractError, "fixed path"
        ):
            require_fixed_project_path(
                PROJECT_ROOT / "README.md",
                project_root=PROJECT_ROOT,
                expected_relative_path=(
                    "configs/probes/"
                    "qwen3_1_7b_single_hop900_warning_diagnostic.v1.json"
                ),
                label="contract",
            )

    def test_atomic_writer_reuses_bytes_refuses_drift_and_preserves_orphan(self) -> None:
        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            path = root / "contract.json"
            write_probe_warning_diagnostic_contract_atomic(path, self.contract)
            original = path.read_bytes()
            write_probe_warning_diagnostic_contract_atomic(path, self.contract)
            self.assertEqual(path.read_bytes(), original)

            changed = deepcopy(self.contract)
            first = next(iter(changed["implementation"]["files"]))
            changed["implementation"]["files"][first] = "0" * 64
            changed["implementation"]["files_sha256"] = sha256_bytes(
                canonical_json_bytes(changed["implementation"]["files"])
            )
            with self.assertRaisesRegex(
                ProbeWarningDiagnosticContractError, "fixed current files"
            ):
                write_probe_warning_diagnostic_contract_atomic(path, changed)
            self.assertEqual(path.read_bytes(), original)

        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            path = root / "contract.json"
            orphan = root / ".contract.json.stale.candidate"
            orphan.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(
                ProbeWarningDiagnosticContractError, "orphan"
            ):
                write_probe_warning_diagnostic_contract_atomic(path, self.contract)
            self.assertEqual(orphan.read_text(encoding="utf-8"), "preserve")
            self.assertFalse(path.exists())

    def test_atomic_writer_rejects_symlink_parent_and_no_clobber_race(self) -> None:
        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            linked_parent = root / "linked"
            linked_parent.symlink_to(outside, target_is_directory=True)
            target = linked_parent / "contract.json"
            with self.assertRaisesRegex(
                ProbeWarningDiagnosticContractError, "symlink component"
            ):
                write_probe_warning_diagnostic_contract_atomic(
                    target, self.contract
                )
            self.assertFalse((outside / "contract.json").exists())

        with TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            target = Path(directory) / "contract.json"
            competing_bytes = b"distinct-preregistration\n"

            def publish_competitor(
                source: object,
                destination: object,
                *,
                follow_symlinks: bool,
            ) -> None:
                del source, follow_symlinks
                Path(destination).write_bytes(competing_bytes)
                raise FileExistsError

            with patch(
                "agent_tool_reliability.evaluation."
                "probe_warning_diagnostic_contract.os.link",
                side_effect=publish_competitor,
            ):
                with self.assertRaisesRegex(
                    ProbeWarningDiagnosticContractError, "competing"
                ):
                    write_probe_warning_diagnostic_contract_atomic(
                        target, self.contract
                    )
            self.assertEqual(target.read_bytes(), competing_bytes)
            self.assertEqual(
                list(target.parent.glob(f".{target.name}.*.candidate")), []
            )

    def test_cli_verify_reports_zero_numeric_calls(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(
                diagnostic_cli.main(["verify-contract", "--offline"]), 0
            )
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["status"], "success")
        self.assertIs(summary["feature_tensor_values_loaded"], False)
        self.assertIs(summary["model_or_scaler_api_fit_called"], False)
        self.assertIs(summary["prediction_api_called"], False)
        self.assertIs(summary["project_metric_api_called"], False)
        self.assertIs(summary["official_test_rows_accessed"], False)


if __name__ == "__main__":
    unittest.main()
