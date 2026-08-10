from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.agent import toolfailbench_routing_pilot_recovery_v2 as recovery


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/recover_toolfailbench_routing_pilot_materialization_v2.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot_recovery_v2.py"
)


class ToolFailBenchRecoveryV2Tests(unittest.TestCase):
    def test_fixture_marker_is_durable_before_source_operation(self) -> None:
        with TemporaryDirectory() as directory:
            paths = recovery.RecoveryPaths.fixture(Path(directory))
            observed: dict[str, object] = {}

            def operation():
                observed["marker_exists"] = paths.marker.is_file()
                observed["marker_status"] = json.loads(paths.marker.read_text())["status"]
                return {"verified": True}

            result = recovery.run_fixture_transaction(paths, operation=operation)
            self.assertEqual(result.action, "fixture-marker-armed")
            self.assertTrue(observed["marker_exists"])
            self.assertEqual(observed["marker_status"], recovery.MARKER_STATUS)

    def test_fixture_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths = recovery.RecoveryPaths.fixture(Path(directory))

            def crash():
                raise RuntimeError("injected crash")

            with self.assertRaisesRegex(RuntimeError, "injected crash"):
                recovery.run_fixture_transaction(paths, operation=crash)
            self.assertTrue(paths.marker.is_file())
            with self.assertRaisesRegex(
                recovery.ToolFailBenchRecoveryError, "retry forbidden"
            ):
                recovery.inspect_recovery_state(paths)

    def test_state_matrix_and_evidence_orphan_fail_closed(self) -> None:
        with TemporaryDirectory() as directory:
            paths = recovery.RecoveryPaths.fixture(Path(directory))
            self.assertEqual(recovery.inspect_recovery_state(paths), "start")
            paths.final.mkdir(parents=True)
            paths.final_report.write_text("{}")
            self.assertEqual(
                recovery.inspect_recovery_state(paths), "finalize_evidence"
            )
            paths.evidence.parent.mkdir(parents=True, exist_ok=True)
            paths.evidence.write_text("{}")
            self.assertEqual(recovery.inspect_recovery_state(paths), "skip")
        with TemporaryDirectory() as directory:
            paths = recovery.RecoveryPaths.fixture(Path(directory))
            paths.evidence.parent.mkdir(parents=True)
            orphan = paths.evidence.parent / f".{paths.evidence.name}.x.candidate"
            orphan.write_text("preserve")
            with self.assertRaisesRegex(
                recovery.ToolFailBenchRecoveryError, "orphan"
            ):
                recovery.inspect_recovery_state(paths)
            self.assertEqual(orphan.read_text(), "preserve")

    def test_no_clobber_writer_and_symlink_guard(self) -> None:
        with TemporaryDirectory() as directory:
            paths = recovery.RecoveryPaths.fixture(Path(directory))
            paths.evidence.parent.mkdir(parents=True)
            recovery._write_no_clobber(paths.evidence, b"fixed\n", root=paths.root)
            snapshot = (
                paths.evidence.read_bytes(),
                paths.evidence.stat().st_ino,
                paths.evidence.stat().st_mtime_ns,
            )
            recovery._write_no_clobber(paths.evidence, b"fixed\n", root=paths.root)
            self.assertEqual(
                snapshot,
                (
                    paths.evidence.read_bytes(),
                    paths.evidence.stat().st_ino,
                    paths.evidence.stat().st_mtime_ns,
                ),
            )
            paths.evidence.write_bytes(b"competing\n")
            with self.assertRaisesRegex(
                recovery.ToolFailBenchRecoveryError, "distinct"
            ):
                recovery._write_no_clobber(paths.evidence, b"fixed\n", root=paths.root)
            self.assertEqual(paths.evidence.read_bytes(), b"competing\n")

    def test_corrected_runtime_rejects_old_key_and_device(self) -> None:
        good = {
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
        recovery._corrected_runtime_validator(good)
        old_key = json.loads(json.dumps(good))
        old_key["loading_info_counts"]["error_messages"] = old_key[
            "loading_info_counts"
        ].pop("error_msgs")
        with self.assertRaisesRegex(recovery.ToolFailBenchRecoveryError, "value"):
            recovery._corrected_runtime_validator(old_key)
        old_device = json.loads(json.dumps(good))
        old_device["parameter_devices"] = ["mps:0"]
        with self.assertRaisesRegex(recovery.ToolFailBenchRecoveryError, "value"):
            recovery._corrected_runtime_validator(old_device)

    def test_raw_free_report_schema_rejects_row_scale_keys(self) -> None:
        with self.assertRaisesRegex(recovery.ToolFailBenchRecoveryError, "forbidden"):
            recovery._scan_raw_free({"nested": {"predictions": [1]}})

    def test_cli_is_stdlib_first_and_requires_offline_confirm(self) -> None:
        source = SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("import torch", source)
        self.assertNotIn("import transformers", source)
        for arguments, fragment in (
            (["verify-input"], "requires --offline"),
            (["recover", "--offline"], "requires --confirm-recovery"),
            (["verify", "--offline", "--confirm-recovery"], "allowed only"),
        ):
            completed = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), *arguments],
                cwd=PROJECT_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 2)
            self.assertIn(fragment, completed.stderr)


if __name__ == "__main__":
    unittest.main()
