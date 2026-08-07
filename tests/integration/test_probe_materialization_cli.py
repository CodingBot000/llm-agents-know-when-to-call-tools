from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from agent_tool_reliability.models.probe_materialization_artifacts import (
    ProbeMaterializationArtifactError,
    resolve_phase1g_output_paths,
)
from agent_tool_reliability.utils.runtime import (
    RuntimeDiagnostics,
    RuntimeSelection,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/materialize_probe_dataset.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location(
        "phase1g_materialize_probe_dataset_cli",
        SCRIPT_PATH,
    )
    if spec is None or spec.loader is None:
        raise AssertionError("failed to load Phase 1-G materialization CLI")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _diagnostics(selection: RuntimeSelection) -> RuntimeDiagnostics:
    return RuntimeDiagnostics(
        python_version="3.11.13",
        python_target="3.11",
        python_matches_target=True,
        platform_system="Darwin",
        platform_machine="arm64",
        package_versions={
            "numpy": "2.2.6",
            "safetensors": "0.5.3",
            "torch": "2.6.0",
            "transformers": "4.55.2",
        },
        torch_version="2.6.0",
        mps_backend_present=selection.device == "mps",
        mps_built=selection.device == "mps",
        mps_available=selection.device == "mps",
        cuda_available=False,
        deterministic_algorithms_enabled=False,
        selection=selection,
    )


class ProbeMaterializationCliIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_script_module()

    def test_every_command_requires_offline_before_loading_context(self) -> None:
        for command in (
            "preflight",
            "materialize-labels",
            "materialize-features",
            "verify",
            "readiness",
        ):
            with self.subTest(command=command):
                completed = subprocess.run(
                    [sys.executable, str(SCRIPT_PATH), command],
                    cwd=PROJECT_ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(completed.returncode, 2)
                self.assertIn("requires --offline", completed.stderr)

    def test_fixed_contract_path_cannot_be_redirected(self) -> None:
        with TemporaryDirectory() as directory:
            redirected = Path(directory) / "other.json"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "verify",
                    "--offline",
                    "--contract",
                    str(redirected),
                ],
                cwd=PROJECT_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("materialization contract must use the fixed path", completed.stderr)

    def test_production_runtime_is_mps_fp16_and_cpu_is_injection_only(self) -> None:
        cpu = _diagnostics(
            RuntimeSelection(
                device="cpu",
                dtype="float32",
                reason="mps_not_available",
            )
        )
        with self.assertRaises(self.cli.ProbeMaterializationCliError):
            self.cli.require_mps_fp16(cpu)
        self.assertEqual(
            self.cli.require_mps_fp16(
                cpu,
                allow_cpu_for_injected_tests=True,
            ),
            cpu.selection,
        )

        mps = _diagnostics(
            RuntimeSelection(
                device="mps",
                dtype="float16",
                reason="mps_available",
            )
        )
        self.assertEqual(self.cli.require_mps_fp16(mps), mps.selection)

    def test_local_output_rejects_escape_and_lexical_ancestor_symlink(self) -> None:
        with self.assertRaises(self.cli.ProbeMaterializationCliError):
            self.cli.ensure_local_output_file(
                PROJECT_ROOT / "experiments/manifests/escape.json",
                local_root=self.cli.DEFAULT_LOCAL_ROOT,
            )

        lexical_parent = PROJECT_ROOT / "experiments/local"
        lexical_parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as outside_directory, TemporaryDirectory(
            dir=lexical_parent
        ) as holder_directory:
            holder = Path(holder_directory)
            link = holder / "phase1g-link"
            link.symlink_to(Path(outside_directory), target_is_directory=True)
            with self.assertRaises(self.cli.ProbeMaterializationCliError):
                self.cli.ensure_local_output_file(
                    link / "report.json",
                    local_root=link,
                )

    def test_artifact_output_paths_reject_collision_and_symlink_escape(self) -> None:
        local = PROJECT_ROOT / "experiments/local/phase1g/cli-integration"
        collision = local / "same.json"
        with self.assertRaises(ProbeMaterializationArtifactError):
            resolve_phase1g_output_paths(
                label_report=collision,
                feature_tensors=collision,
                feature_report=collision,
                project_root=PROJECT_ROOT,
            )

        local.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as outside_directory, TemporaryDirectory(
            dir=local.parent
        ) as holder_directory:
            link = Path(holder_directory) / "escape"
            link.symlink_to(Path(outside_directory), target_is_directory=True)
            with self.assertRaises(ProbeMaterializationArtifactError):
                resolve_phase1g_output_paths(
                    label_report=link / "label.json",
                    feature_tensors=link / "feature.safetensors",
                    feature_report=link / "feature.json",
                    project_root=PROJECT_ROOT,
                )

    def test_injected_small_compaction_is_atomic_exact_and_empty_metadata(self) -> None:
        phase1g_root = PROJECT_ROOT / "experiments/local/phase1g"
        phase1g_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=phase1g_root) as directory:
            root = Path(directory)
            local_root = root / "qwen"
            source_path = root / "source.safetensors"
            destination = local_root / "consolidated/features.v1.safetensors"
            evidence = root / "feature-evidence.json"
            evidence.write_text("{}\n", encoding="utf-8")

            hidden = torch.arange(1, 25, dtype=torch.float32).reshape(2, 3, 4)
            save_file({"hidden_states": hidden}, str(source_path))
            records = tuple(
                {
                    "task_id": task_id,
                    "feature_values_sha256": self.cli.sha256_bytes(
                        hidden[index].contiguous().numpy().tobytes(order="C")
                    ),
                }
                for index, task_id in enumerate((11, 12))
            )
            context = SimpleNamespace(
                plan=SimpleNamespace(
                    assignment_sha256="a" * 64,
                    plan_sha256="b" * 64,
                    source_rows_sha256="c" * 64,
                    task_ids=(11, 12),
                    shards=(SimpleNamespace(shard_id="synthetic"),),
                ),
                inputs=SimpleNamespace(
                    feature=SimpleNamespace(
                        selected=(
                            SimpleNamespace(token_count=7),
                            SimpleNamespace(token_count=8),
                        )
                    )
                ),
            )
            source_paths = SimpleNamespace(feature_tensors=source_path)
            anchors = {
                "contract_sha256": "d" * 64,
                "files": {"synthetic.py": "e" * 64},
                "files_sha256": "f" * 64,
                "uv_lock_sha256": "1" * 64,
            }
            with patch.multiple(
                self.cli,
                COMPACT_ROW_COUNT=2,
                COMPACT_ROWS_PER_SHARD=2,
                COMPACT_LAYER_COUNT=3,
                COMPACT_HIDDEN_SIZE=4,
                DEFAULT_LOCAL_ROOT=local_root,
                DEFAULT_COMPACT_FEATURES=destination,
                DEFAULT_FEATURE_EVIDENCE=evidence,
                resolve_shard_paths=lambda shard: source_paths,
            ):
                summary = self.cli.write_compact_feature_artifact(
                    context,
                    anchors=anchors,
                    records=records,
                )
                verified = self.cli.verify_compact_feature_artifact(
                    destination,
                    context=context,
                    anchors=anchors,
                    records=records,
                )

            self.assertEqual(summary, verified)
            self.assertEqual(summary["hidden_payload_size_bytes"], 2 * 3 * 4 * 4)
            with safe_open(str(destination), framework="pt", device="cpu") as source:
                self.assertIsNone(source.metadata())
                self.assertEqual(
                    frozenset(source.keys()),
                    frozenset(
                        {
                            "hidden_states",
                            "input_token_counts",
                            "layer_indices",
                            "task_ids",
                        }
                    ),
                )
                self.assertTrue(torch.equal(source.get_tensor("hidden_states"), hidden))

    def test_all_non_preflight_commands_have_concrete_dispatch(self) -> None:
        context = object()
        anchors = {"synthetic": True}
        targets = {
            "materialize-labels": "materialize_labels",
            "materialize-features": "materialize_features",
            "verify": "verify_all_outputs",
            "readiness": "run_readiness",
        }
        for command, target in targets.items():
            with self.subTest(command=command), patch.object(
                self.cli,
                target,
                return_value={"dispatched": command},
            ):
                self.assertEqual(
                    self.cli._dispatch_artifact_command(
                        command,
                        context=context,
                        anchors=anchors,
                    ),
                    {"dispatched": command},
                )

    def test_tracked_completion_evidence_does_not_persist_900_task_ids(self) -> None:
        manifest_root = PROJECT_ROOT / "experiments/manifests"
        manifest_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=manifest_root) as directory:
            preflight = Path(directory) / "preflight.json"
            preflight.write_text("{}\n", encoding="utf-8")
            task_ids = tuple(range(1, 901))
            context = SimpleNamespace(
                plan=SimpleNamespace(
                    assignment_sha256="a" * 64,
                    plan_sha256="b" * 64,
                    source_rows_sha256="c" * 64,
                    task_ids=task_ids,
                )
            )
            records = tuple(
                {"task_id": task_id, "derived_tool_necessary": task_id % 2}
                for task_id in task_ids
            )
            shards = tuple(
                {
                    "shard_id": f"shard-{index:02d}",
                    "row_count": 20,
                    "rows_sha256": f"{index + 1:064x}",
                    "task_ids_sha256": f"{index + 101:064x}",
                }
                for index in range(45)
            )
            anchors = {
                "contract_sha256": "d" * 64,
                "files": {"synthetic.py": "e" * 64},
                "files_sha256": "f" * 64,
                "uv_lock_sha256": "1" * 64,
            }
            with patch.object(
                self.cli,
                "DEFAULT_PREFLIGHT_EVIDENCE",
                preflight,
            ):
                evidence = self.cli.build_completion_evidence(
                    kind="label",
                    context=context,
                    anchors=anchors,
                    records=records,
                    shards=shards,
                )

        self.assertNotIn("records", evidence)
        self.assertTrue(all("task_ids" not in shard for shard in evidence["shards"]))
        self.assertEqual(evidence["record_inventory"]["record_count"], 900)

    def test_tracked_writers_reject_arbitrary_or_existing_unrelated_manifest(self) -> None:
        manifest_root = PROJECT_ROOT / "experiments/manifests"
        manifest_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=manifest_root) as directory:
            root = Path(directory)
            arbitrary = root / "unrelated.json"
            arbitrary.write_text('{"owner":"user"}\n', encoding="utf-8")
            with self.assertRaises(self.cli.ProbeMaterializationCliError):
                self.cli.write_exact_json_atomic(
                    arbitrary,
                    {"replacement": True},
                    verifier=lambda path: None,
                    tracked=True,
                    tracked_kind="label",
                )
            self.assertEqual(
                arbitrary.read_text(encoding="utf-8"),
                '{"owner":"user"}\n',
            )

            fixed = root / "fixed-label-evidence.json"
            fixed.write_text('{"owner":"user"}\n', encoding="utf-8")
            with patch.object(self.cli, "DEFAULT_LABEL_EVIDENCE", fixed), patch.object(
                self.cli,
                "verify_completion_evidence",
                side_effect=self.cli.ProbeMaterializationCliError("unrelated"),
            ):
                with self.assertRaises(self.cli.ProbeMaterializationCliError):
                    self.cli.write_completion_evidence(
                        kind="label",
                        context=object(),
                        anchors={},
                        records=(),
                        shards=(),
                    )
            self.assertEqual(
                fixed.read_text(encoding="utf-8"),
                '{"owner":"user"}\n',
            )

            for kind, constant_name, filename in (
                ("label", "DEFAULT_LABEL_EVIDENCE", "label.json"),
                ("feature", "DEFAULT_FEATURE_EVIDENCE", "feature.json"),
                ("readiness", "DEFAULT_READINESS_EVIDENCE", "readiness.json"),
            ):
                with self.subTest(constant_name=constant_name):
                    destination = root / filename
                    destination.write_text(
                        '{"owner":"user"}\n', encoding="utf-8"
                    )
                    checked = []

                    def production_verifier(candidate):
                        checked.append(candidate.resolve())
                        if candidate.resolve() == destination.resolve():
                            raise self.cli.ProbeMaterializationCliError(
                                "existing schema is unrelated"
                            )
                        return {"candidate": "valid"}

                    with patch.object(
                        self.cli, constant_name, destination
                    ), self.assertRaises(self.cli.ProbeMaterializationCliError):
                        self.cli.write_exact_json_atomic(
                            destination,
                            {"candidate": "valid"},
                            verifier=production_verifier,
                            tracked=True,
                            tracked_kind=kind,
                        )
                    self.assertEqual(checked, [destination.resolve()])
                    self.assertEqual(
                        destination.read_text(encoding="utf-8"),
                        '{"owner":"user"}\n',
                    )

            orphan_destination = root / "orphan-label.json"
            orphan = root / ".orphan-label.json.crash.candidate"
            orphan.write_text("partial\n", encoding="utf-8")
            with patch.object(
                self.cli,
                "DEFAULT_LABEL_EVIDENCE",
                orphan_destination,
            ), self.assertRaises(self.cli.ProbeMaterializationCliError):
                self.cli.write_exact_json_atomic(
                    orphan_destination,
                    {"candidate": "valid"},
                    verifier=lambda candidate: None,
                    tracked=True,
                    tracked_kind="label",
                )
            self.assertFalse(orphan_destination.exists())
            self.assertEqual(orphan.read_text(encoding="utf-8"), "partial\n")

            cross_kind = root / "cross-kind-label.json"
            with patch.object(
                self.cli,
                "DEFAULT_LABEL_EVIDENCE",
                cross_kind,
            ), self.assertRaises(self.cli.ProbeMaterializationCliError):
                self.cli.write_exact_json_atomic(
                    cross_kind,
                    {"scope": "wrong-kind"},
                    verifier=lambda candidate: None,
                    tracked=True,
                    tracked_kind="feature",
                )
            self.assertFalse(cross_kind.exists())


if __name__ == "__main__":
    unittest.main()
