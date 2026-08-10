from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from agent_tool_reliability.agent import (
    toolfailbench_risk_aware_holdout as v1,
    toolfailbench_risk_aware_holdout_v2 as recovery,
    toolfailbench_routing_pilot as inherited,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ToolFailBenchRiskAwareHoldoutV2Tests(unittest.TestCase):
    def test_corrected_runtime_accepts_shared_schema_only(self) -> None:
        value = {
            "attention_implementation": "eager",
            "base_model_class": None,
            "checkpoint_load_seconds": 1.0,
            "device_transfer_seconds": 1.0,
            "floating_parameter_dtypes": ["float16"],
            "input_output_embeddings_tied": True,
            "loading_info_counts": {
                "error_msgs": 0,
                "mismatched_keys": 0,
                "missing_keys": 0,
                "unexpected_keys": 0,
            },
            "model_class": "Qwen3ForCausalLM",
            "model_memory_footprint_bytes": 1,
            "parameter_devices": ["mps"],
            "runtime_parameter_count": 1_720_574_976,
            "silent_device_fallback": False,
        }
        recovery._corrected_runtime_validator(value)
        for mutation in ("key", "device"):
            forged = {**value}
            if mutation == "key":
                forged["loading_info_counts"] = {
                    "error_messages": 0,
                    "mismatched_keys": 0,
                    "missing_keys": 0,
                    "unexpected_keys": 0,
                }
            else:
                forged["parameter_devices"] = ["mps:0"]
            with self.assertRaisesRegex(
                inherited.ToolFailBenchRoutingPilotError, "runtime"
            ):
                recovery._corrected_runtime_validator(forged)

    def test_configured_adapter_restores_v1_globals(self) -> None:
        before = (
            v1.RUNNER_RELATIVE_PATHS,
            v1.PREREGISTRATION_COMMIT,
            v1.PREREGISTRATION_TREE,
            v1._validate_stored_execution,
            v1.inspect_shard_state,
            inherited._validate_model_runtime,
        )
        with recovery._configured_v1():
            self.assertEqual(v1.RUNNER_RELATIVE_PATHS, recovery.RUNNER_RELATIVE_PATHS)
            self.assertEqual(v1.PREREGISTRATION_COMMIT, recovery.PREREGISTRATION_COMMIT)
            self.assertIs(v1._validate_stored_execution, recovery._mixed_validate_stored_execution)
            self.assertIs(inherited._validate_model_runtime, recovery._corrected_runtime_validator)
        self.assertEqual(
            (
                v1.RUNNER_RELATIVE_PATHS,
                v1.PREREGISTRATION_COMMIT,
                v1.PREREGISTRATION_TREE,
                v1._validate_stored_execution,
                v1.inspect_shard_state,
                inherited._validate_model_runtime,
            ),
            before,
        )

    def _fixture(self, directory: str):
        paths = recovery.RecoveryPaths.fixture(Path(directory))
        paths.source_candidate.mkdir(parents=True)
        payloads = {
            "attempt.v1.json": b"marker\n",
            "features.v1.safetensors": b"tensor\n",
            "materialization.v1.json": b"report\n",
        }
        expected = {}
        for name, payload in payloads.items():
            path = paths.source_candidate / name
            path.write_bytes(payload)
            expected[name] = {
                "file_sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        paths.candidate.parent.mkdir(parents=True)
        return paths, payloads, expected

    def test_fixture_recovery_marks_before_read_and_preserves_source(self) -> None:
        with TemporaryDirectory() as directory:
            paths, payloads, expected = self._fixture(directory)
            before = {
                name: (
                    _sha(paths.source_candidate / name),
                    (paths.source_candidate / name).stat().st_ino,
                    (paths.source_candidate / name).stat().st_mtime_ns,
                )
                for name in payloads
            }
            observations: list[str] = []

            def after_marker() -> None:
                self.assertTrue(paths.marker.is_file())
                observations.append("marker")

            def validate(report: Path, tensor: Path) -> None:
                self.assertEqual(observations, ["marker"])
                self.assertEqual(report.read_bytes(), payloads["materialization.v1.json"])
                self.assertEqual(tensor.read_bytes(), payloads["features.v1.safetensors"])
                observations.append("validated")

            recovery.run_fixture_recovery(
                paths=paths,
                expected_files=expected,
                marker={"status": "fixture"},
                validate_candidate=validate,
                evidence={"semantic_sha256": "a" * 64, "status": "complete"},
                after_marker=after_marker,
            )
            self.assertEqual(observations, ["marker", "validated"])
            self.assertFalse(paths.candidate.exists())
            self.assertEqual(
                {item.name for item in paths.final.iterdir()},
                {v1.SHARD_REPORT_NAME, v1.SHARD_TENSOR_NAME},
            )
            self.assertTrue(paths.evidence.is_file())
            after = {
                name: (
                    _sha(paths.source_candidate / name),
                    (paths.source_candidate / name).stat().st_ino,
                    (paths.source_candidate / name).stat().st_mtime_ns,
                )
                for name in payloads
            }
            self.assertEqual(before, after)

    def test_fixture_crash_after_marker_preserves_orphan_and_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths, _, expected = self._fixture(directory)

            def crash() -> None:
                raise RuntimeError("synthetic crash")

            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                recovery.run_fixture_recovery(
                    paths=paths,
                    expected_files=expected,
                    marker={"status": "fixture"},
                    validate_candidate=lambda *_: None,
                    evidence={"status": "complete"},
                    after_marker=crash,
                )
            self.assertTrue(paths.marker.is_file())
            with self.assertRaises(Exception):
                recovery.run_fixture_recovery(
                    paths=paths,
                    expected_files=expected,
                    marker={"status": "fixture"},
                    validate_candidate=lambda *_: None,
                    evidence={"status": "complete"},
                )
            self.assertTrue(paths.marker.is_file())

    def test_production_publisher_rejects_missing_private_authorization(self) -> None:
        paths = recovery.RecoveryPaths.production()
        before = (
            paths.candidate.exists(),
            paths.final.exists(),
            paths.evidence.exists(),
        )
        with self.assertRaisesRegex(
            recovery.ToolFailBenchRiskAwareHoldoutV2Error, "authorization"
        ):
            recovery._publish_recovered_source(
                paths=paths,
                context=SimpleNamespace(execution={"files_sha256": "forged"}),
                expected_files=recovery.recovery_contract.SOURCE_FILES,
                marker={"status": "forged"},
                validate_candidate=lambda *_: None,
                build_evidence=lambda: {},
                validate_final=lambda: None,
                authorization=None,
            )
        self.assertEqual(
            before,
            (paths.candidate.exists(), paths.final.exists(), paths.evidence.exists()),
        )

    def test_fixture_paths_cannot_overlap_project(self) -> None:
        with self.assertRaisesRegex(
            recovery.ToolFailBenchRiskAwareHoldoutV2Error, "overlaps project"
        ):
            recovery.RecoveryPaths.fixture(recovery.PROJECT_ROOT / "fixture")


if __name__ == "__main__":
    unittest.main()
