from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from agent_tool_reliability.models.qwen3_hidden_states import (
    HiddenModelRuntimeSummary,
    HiddenStateArtifactError,
    HiddenStateExtractionRun,
    ensure_local_output_path,
    project_relative_path,
    verify_hidden_state_artifact,
    write_hidden_state_artifact_atomic,
    write_verified_json_atomic,
)


TASK_IDS = (101, 102)
TOKEN_COUNTS = (5, 6)
LAYER_COUNT = 3
HIDDEN_SIZE = 4
ARTIFACT_METADATA = None


def synthetic_runtime() -> HiddenModelRuntimeSummary:
    return HiddenModelRuntimeSummary(
        model_class="SyntheticQwen3ForCausalLM",
        base_model_class="SyntheticQwen3Model",
        runtime_parameter_count=1,
        input_output_embeddings_tied=True,
        model_memory_footprint_bytes=4,
        parameter_devices=("cpu",),
        floating_parameter_dtypes=("float32",),
        loading_info_counts={
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
    )


def synthetic_run() -> HiddenStateExtractionRun:
    hidden = torch.arange(
        1,
        len(TASK_IDS) * LAYER_COUNT * HIDDEN_SIZE + 1,
        dtype=torch.float32,
    ).reshape(len(TASK_IDS), LAYER_COUNT, HIDDEN_SIZE)
    return HiddenStateExtractionRun(
        hidden_states=hidden,
        task_ids=torch.tensor(TASK_IDS, dtype=torch.int64),
        input_token_counts=torch.tensor(TOKEN_COUNTS, dtype=torch.int64),
        layer_indices=torch.arange(LAYER_COUNT, dtype=torch.int64),
        observations=(),
        model_runtime=synthetic_runtime(),
    )


def tensors_from_run(run: HiddenStateExtractionRun) -> dict[str, torch.Tensor]:
    return {
        "hidden_states": run.hidden_states.detach().clone().contiguous(),
        "input_token_counts": (
            run.input_token_counts.detach().clone().contiguous()
        ),
        "layer_indices": run.layer_indices.detach().clone().contiguous(),
        "task_ids": run.task_ids.detach().clone().contiguous(),
    }


def save_synthetic_artifact(
    path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    metadata: dict[str, str] | None = ARTIFACT_METADATA,
) -> None:
    if metadata is None:
        save_file(tensors, str(path))
    else:
        save_file(tensors, str(path), metadata=metadata)


def verify_synthetic_artifact(path: Path):
    return verify_hidden_state_artifact(
        path,
        expected_task_ids=TASK_IDS,
        expected_input_token_counts=TOKEN_COUNTS,
        expected_layer_count=LAYER_COUNT,
        expected_hidden_size=HIDDEN_SIZE,
    )


class HiddenStateArtifactRoundTripTest(unittest.TestCase):
    def test_tiny_artifact_round_trip_binds_schema_values_and_hashes(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "hidden.safetensors"
            run = synthetic_run()

            written = write_hidden_state_artifact_atomic(
                path,
                run,
                expected_layer_count=LAYER_COUNT,
                expected_hidden_size=HIDDEN_SIZE,
            )
            verified = verify_synthetic_artifact(path)

            self.assertEqual(written, verified)
            self.assertEqual(verified.hidden_shape, (2, 3, 4))
            self.assertEqual(verified.task_ids, TASK_IDS)
            self.assertEqual(verified.input_token_counts, TOKEN_COUNTS)
            self.assertEqual(verified.layer_indices, (0, 1, 2))
            self.assertTrue(verified.all_finite)
            self.assertTrue(verified.all_rows_nonzero)
            self.assertEqual(len(verified.row_sha256), len(TASK_IDS))
            self.assertNotEqual(verified.row_sha256[0], verified.row_sha256[1])
            self.assertEqual(
                verified.file_sha256,
                sha256(path.read_bytes()).hexdigest(),
            )

            flat_values = run.hidden_states.reshape(-1).tolist()
            expected_payload = struct.pack(
                f"<{len(flat_values)}f", *flat_values
            )
            self.assertEqual(
                verified.hidden_payload_size_bytes,
                len(expected_payload),
            )
            self.assertEqual(
                verified.hidden_payload_sha256,
                sha256(expected_payload).hexdigest(),
            )
            self.assertGreater(verified.size_bytes, len(expected_payload))

            with safe_open(str(path), framework="pt", device="cpu") as source:
                self.assertEqual(
                    tuple(sorted(source.keys())),
                    (
                        "hidden_states",
                        "input_token_counts",
                        "layer_indices",
                        "task_ids",
                    ),
                )
                self.assertIsNone(source.metadata())

    def test_semantic_hash_includes_auxiliary_tensors(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline_path = root / "baseline.safetensors"
            changed_path = root / "changed.safetensors"
            baseline_run = synthetic_run()
            changed_run = replace(
                baseline_run,
                input_token_counts=torch.tensor((5, 7), dtype=torch.int64),
            )

            baseline = write_hidden_state_artifact_atomic(
                baseline_path,
                baseline_run,
                expected_layer_count=LAYER_COUNT,
                expected_hidden_size=HIDDEN_SIZE,
            )
            changed = write_hidden_state_artifact_atomic(
                changed_path,
                changed_run,
                expected_layer_count=LAYER_COUNT,
                expected_hidden_size=HIDDEN_SIZE,
            )

            self.assertEqual(
                baseline.hidden_payload_sha256,
                changed.hidden_payload_sha256,
            )
            self.assertEqual(baseline.row_sha256, changed.row_sha256)
            self.assertNotEqual(baseline.semantic_sha256, changed.semantic_sha256)
            self.assertNotEqual(baseline.file_sha256, changed.file_sha256)


class HiddenStateArtifactRejectionTest(unittest.TestCase):
    def assert_artifact_rejected(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        metadata: dict[str, str] | None = ARTIFACT_METADATA,
    ) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.safetensors"
            save_synthetic_artifact(path, tensors, metadata=metadata)
            with self.assertRaises(HiddenStateArtifactError):
                verify_synthetic_artifact(path)

    def test_missing_and_extra_tensor_keys_are_rejected(self) -> None:
        baseline = tensors_from_run(synthetic_run())
        missing = dict(baseline)
        missing.pop("layer_indices")
        extra = dict(baseline)
        extra["labels"] = torch.tensor((0, 1), dtype=torch.int64)

        for name, tensors in (("missing", missing), ("extra", extra)):
            with self.subTest(name=name):
                self.assert_artifact_rejected(tensors)

    def test_every_tensor_dtype_is_exact(self) -> None:
        cases = {
            "hidden-float16": ("hidden_states", torch.float16),
            "task-id-int32": ("task_ids", torch.int32),
            "count-int32": ("input_token_counts", torch.int32),
            "layer-int32": ("layer_indices", torch.int32),
        }
        for name, (key, dtype) in cases.items():
            with self.subTest(name=name):
                tensors = tensors_from_run(synthetic_run())
                tensors[key] = tensors[key].to(dtype=dtype)
                self.assert_artifact_rejected(tensors)

    def test_shapes_order_layers_and_counts_are_exact(self) -> None:
        cases: dict[str, tuple[str, torch.Tensor]] = {
            "hidden-shape": (
                "hidden_states",
                torch.ones((2, 2, 4), dtype=torch.float32),
            ),
            "task-id-shape": (
                "task_ids",
                torch.tensor(TASK_IDS, dtype=torch.int64).reshape(1, 2),
            ),
            "count-shape": (
                "input_token_counts",
                torch.tensor(TOKEN_COUNTS, dtype=torch.int64).reshape(2, 1),
            ),
            "layer-shape": (
                "layer_indices",
                torch.arange(LAYER_COUNT, dtype=torch.int64).reshape(1, 3),
            ),
            "task-order": (
                "task_ids",
                torch.tensor(tuple(reversed(TASK_IDS)), dtype=torch.int64),
            ),
            "duplicate-task": (
                "task_ids",
                torch.tensor((101, 101), dtype=torch.int64),
            ),
            "count-value": (
                "input_token_counts",
                torch.tensor((5, 7), dtype=torch.int64),
            ),
            "layer-order": (
                "layer_indices",
                torch.tensor((0, 2, 1), dtype=torch.int64),
            ),
        }
        for name, (key, value) in cases.items():
            with self.subTest(name=name):
                tensors = tensors_from_run(synthetic_run())
                tensors[key] = value
                self.assert_artifact_rejected(tensors)

    def test_nonfinite_values_and_each_all_zero_row_are_rejected(self) -> None:
        mutations = (
            "nan",
            "positive-infinity",
            "negative-infinity",
            "zero-row-0",
            "zero-row-1",
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                tensors = tensors_from_run(synthetic_run())
                hidden = tensors["hidden_states"]
                if mutation == "nan":
                    hidden[0, 0, 0] = float("nan")
                elif mutation == "positive-infinity":
                    hidden[0, 0, 0] = float("inf")
                elif mutation == "negative-infinity":
                    hidden[0, 0, 0] = float("-inf")
                elif mutation == "zero-row-0":
                    hidden[0].zero_()
                else:
                    hidden[1].zero_()
                self.assert_artifact_rejected(tensors)

    def test_safetensors_metadata_is_exact(self) -> None:
        metadata_cases = {
            "format": {"format": "phase1e-last-input-all-layers-v1"},
            "version": {"format_version": "1"},
            "raw-prompt": {"prompt_text": "must never be stored"},
            "extra": {"unexpected": "value"},
        }
        for name, metadata in metadata_cases.items():
            with self.subTest(name=name):
                self.assert_artifact_rejected(
                    tensors_from_run(synthetic_run()),
                    metadata=metadata,
                )

    def test_malformed_safetensors_header_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.safetensors"
            path.write_bytes(b"not-a-safetensors-file")

            with self.assertRaises(HiddenStateArtifactError):
                verify_synthetic_artifact(path)

    def test_expected_id_and_count_contract_types_fail_closed(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "valid.safetensors"
            write_hidden_state_artifact_atomic(
                path,
                synthetic_run(),
                expected_layer_count=LAYER_COUNT,
                expected_hidden_size=HIDDEN_SIZE,
            )
            cases = (
                ((101, 101), TOKEN_COUNTS),
                ((102, 101), TOKEN_COUNTS),
                ((True, 102), TOKEN_COUNTS),
                (TASK_IDS, (5,)),
                (TASK_IDS, (0, 6)),
                (TASK_IDS, (5.0, 6)),
            )
            for ids, counts in cases:
                with self.subTest(ids=ids, counts=counts):
                    with self.assertRaises(HiddenStateArtifactError):
                        verify_hidden_state_artifact(
                            path,
                            expected_task_ids=ids,
                            expected_input_token_counts=counts,
                            expected_layer_count=LAYER_COUNT,
                            expected_hidden_size=HIDDEN_SIZE,
                        )


class AtomicArtifactWriteTest(unittest.TestCase):
    def test_invalid_safetensors_candidate_preserves_existing_artifact(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "anchored.safetensors"
            write_hidden_state_artifact_atomic(
                path,
                synthetic_run(),
                expected_layer_count=LAYER_COUNT,
                expected_hidden_size=HIDDEN_SIZE,
            )
            anchored_bytes = path.read_bytes()

            invalid_hidden = synthetic_run().hidden_states.clone()
            invalid_hidden[1].zero_()
            invalid_run = replace(
                synthetic_run(),
                hidden_states=invalid_hidden,
            )
            with self.assertRaises(HiddenStateArtifactError):
                write_hidden_state_artifact_atomic(
                    path,
                    invalid_run,
                    expected_layer_count=LAYER_COUNT,
                    expected_hidden_size=HIDDEN_SIZE,
                )

            self.assertEqual(path.read_bytes(), anchored_bytes)
            self.assertEqual(
                list(root.glob(f".{path.name}.*.candidate.safetensors")),
                [],
            )

    def test_invalid_json_candidate_preserves_existing_anchor(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "evidence.json"
            path.write_text('{"stable":true}\n', encoding="utf-8")
            anchored_bytes = path.read_bytes()

            def reject_candidate(candidate: Path) -> None:
                decoded = json.loads(candidate.read_text(encoding="utf-8"))
                self.assertEqual(decoded, {"stable": False})
                raise HiddenStateArtifactError("synthetic candidate rejection")

            with self.assertRaisesRegex(
                HiddenStateArtifactError,
                "synthetic candidate rejection",
            ):
                write_verified_json_atomic(
                    path,
                    {"stable": False},
                    verifier=reject_candidate,
                )

            self.assertEqual(path.read_bytes(), anchored_bytes)
            self.assertEqual(
                list(root.glob(f".{path.name}.*.candidate.json")),
                [],
            )


class ArtifactPathContainmentTest(unittest.TestCase):
    def test_local_output_accepts_only_descendants_of_the_ignored_root(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            local_root = project / "experiments" / "local"
            local_root.mkdir(parents=True)
            nested = local_root / "phase1e" / "hidden.safetensors"

            self.assertEqual(
                ensure_local_output_path(nested, local_root=local_root),
                nested.resolve(),
            )
            for escaped in (
                local_root,
                local_root / ".." / "tracked.safetensors",
                project / "tracked.safetensors",
            ):
                with self.subTest(escaped=escaped):
                    with self.assertRaises(HiddenStateArtifactError):
                        ensure_local_output_path(
                            escaped,
                            local_root=local_root,
                        )

    def test_local_output_rejects_symlink_that_resolves_outside(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            local_root = project / "experiments" / "local"
            outside = project / "tracked"
            local_root.mkdir(parents=True)
            outside.mkdir()
            escape_link = local_root / "escape"
            escape_link.symlink_to(outside, target_is_directory=True)

            with self.assertRaises(HiddenStateArtifactError):
                ensure_local_output_path(
                    escape_link / "hidden.safetensors",
                    local_root=local_root,
                )

    def test_project_relative_path_is_posix_and_cannot_escape(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            project.mkdir()
            nested = project / "experiments" / "local" / "artifact.json"

            self.assertEqual(
                project_relative_path(nested, project_root=project),
                "experiments/local/artifact.json",
            )
            for escaped in (project, project / ".." / "outside.json"):
                with self.subTest(escaped=escaped):
                    with self.assertRaises(HiddenStateArtifactError):
                        project_relative_path(
                            escaped,
                            project_root=project,
                        )

    def test_project_relative_path_rejects_external_symlink_target(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            outside = root / "outside"
            project.mkdir()
            outside.mkdir()
            escape_link = project / "escape"
            escape_link.symlink_to(outside, target_is_directory=True)

            with self.assertRaises(HiddenStateArtifactError):
                project_relative_path(
                    escape_link / "artifact.json",
                    project_root=project,
                )


class HiddenStateCliSafetyTest(unittest.TestCase):
    def test_artifact_and_report_cannot_resolve_to_the_same_file(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        collision = (
            project_root
            / "experiments/local/phase1e/cli-test/collision.output"
        )
        completed = subprocess.run(
            [
                sys.executable,
                str(project_root / "scripts/extract_qwen3_hidden_states.py"),
                "extract",
                "--offline",
                "--task-id",
                "11001",
                "--artifact",
                str(collision),
                "--report",
                str(collision),
                "--confirm-extraction",
            ],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn(
            "artifact and report paths must be different files",
            completed.stderr,
        )
        self.assertFalse(collision.exists())


if __name__ == "__main__":
    unittest.main()
