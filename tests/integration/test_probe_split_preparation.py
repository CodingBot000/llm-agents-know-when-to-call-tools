import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import agent_tool_reliability.datasets.preparation as preparation_module
from agent_tool_reliability.datasets.probe_split import (
    DEVELOPMENT_SMOKE_IDS,
    DIFFICULTY_ID_CODE,
    ENVIRONMENT_ID_INDEX,
    ProbeSplitManifestError,
    ProbeSplitPolicy,
    build_prepared_probe_split,
    prepare_probe_split_index,
    verify_probe_split_index_file,
    write_probe_split_manifest,
)
from agent_tool_reliability.datasets.when2tool import (
    DIFFICULTY_ORDER,
    When2ToolTask,
    task_sha256,
)


def synthetic_tasks() -> tuple[When2ToolTask, ...]:
    """Build the fixed 15 x 3 x 20 inventory without upstream row content."""

    tasks: list[When2ToolTask] = []
    for environment, environment_index in ENVIRONMENT_ID_INDEX.items():
        for difficulty in DIFFICULTY_ORDER:
            difficulty_code = DIFFICULTY_ID_CODE[difficulty]
            for ordinal in range(1, 21):
                task_id = environment_index * 10_000 + difficulty_code * 1_000 + ordinal
                tasks.append(
                    When2ToolTask(
                        id=task_id,
                        difficulty=difficulty,
                        multi_step=False,
                        instruction=f"Synthetic instruction {task_id}",
                        env_name=environment,
                        tools=(f"synthetic_{environment}_tool",),
                        parameters={},
                        answer=f"synthetic-answer-{task_id}",
                        steps=(),
                        tags=("synthetic", "single_round"),
                    )
                )
    return tuple(tasks)


class ProbeSplitPreparationIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = synthetic_tasks()
        cls.smoke_hashes = {
            task.id: task_sha256(task)
            for task in cls.tasks
            if task.id in DEVELOPMENT_SMOKE_IDS
        }
        # A non-default fold keeps this synthetic inventory separate from the
        # pinned production semantic and assignment digests.
        cls.policy = ProbeSplitPolicy(selected_validation_fold=1)
        cls.prepared = build_prepared_probe_split(
            cls.tasks,
            smoke_hashes=cls.smoke_hashes,
            predecessor_manifest_sha256="a" * 64,
            policy=cls.policy,
        )

    def test_prepare_then_verify_is_deterministic_and_raw_free(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "tracked/manifest.json"
            index_path = root / "ignored/index.json"

            write_probe_split_manifest(manifest_path, self.prepared.manifest)
            prepare_probe_split_index(
                self.prepared,
                manifest_path=manifest_path,
                index_path=index_path,
            )
            first_bytes = index_path.read_bytes()
            verify_probe_split_index_file(
                self.prepared,
                manifest_path=manifest_path,
                index_path=index_path,
            )
            prepare_probe_split_index(
                self.prepared,
                manifest_path=manifest_path,
                index_path=index_path,
            )

            self.assertEqual(first_bytes, self.prepared.index_bytes)
            self.assertEqual(index_path.read_bytes(), first_bytes)
            self.assertEqual(
                self.prepared.manifest["processed_index"]["tracking_policy"],
                "forbidden",
            )
            self.assertIs(
                self.prepared.index_value["persistence"]["tracked_by_git"],
                False,
            )
            self.assertEqual(len(self.prepared.index_value["assignments"]), 900)
            self.assertEqual(
                set(self.prepared.index_value["assignments"][0]),
                {
                    "category",
                    "difficulty",
                    "environment",
                    "environment_fold",
                    "id",
                    "source_semantic_sha256",
                    "split",
                },
            )

            rebuilt = build_prepared_probe_split(
                tuple(reversed(self.tasks)),
                smoke_hashes=self.smoke_hashes,
                predecessor_manifest_sha256="a" * 64,
                policy=self.policy,
            )
            self.assertEqual(rebuilt.index_bytes, first_bytes)
            self.assertEqual(rebuilt.manifest, self.prepared.manifest)

    def test_stale_manifest_fails_before_replacing_existing_index(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            index_path = root / "index.json"
            original_index = b"existing-index\n"

            write_probe_split_manifest(manifest_path, self.prepared.manifest)
            stale = json.loads(manifest_path.read_text(encoding="utf-8"))
            stale["readiness"]["reason"] = "synthetic stale manifest"
            manifest_path.write_text(
                json.dumps(stale, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            index_path.write_bytes(original_index)

            with self.assertRaisesRegex(
                ProbeSplitManifestError,
                "tracked probe split manifest differs",
            ):
                prepare_probe_split_index(
                    self.prepared,
                    manifest_path=manifest_path,
                    index_path=index_path,
                )

            self.assertEqual(index_path.read_bytes(), original_index)

    def test_verify_rejects_missing_index(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            index_path = root / "missing-index.json"
            write_probe_split_manifest(manifest_path, self.prepared.manifest)

            with self.assertRaisesRegex(
                ProbeSplitManifestError,
                "probe split index is missing",
            ):
                verify_probe_split_index_file(
                    self.prepared,
                    manifest_path=manifest_path,
                    index_path=index_path,
                )

            self.assertFalse(index_path.exists())

    def test_verify_rejects_corrupt_index(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            index_path = root / "index.json"
            write_probe_split_manifest(manifest_path, self.prepared.manifest)
            prepare_probe_split_index(
                self.prepared,
                manifest_path=manifest_path,
                index_path=index_path,
            )
            index_path.write_bytes(self.prepared.index_bytes + b"corrupt\n")

            with self.assertRaisesRegex(
                ProbeSplitManifestError,
                "probe split index differs",
            ):
                verify_probe_split_index_file(
                    self.prepared,
                    manifest_path=manifest_path,
                    index_path=index_path,
                )

    def test_failed_atomic_replace_preserves_existing_index(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            index_path = root / "index.json"
            original_index = b"existing-index\n"
            write_probe_split_manifest(manifest_path, self.prepared.manifest)
            index_path.write_bytes(original_index)

            with patch.object(
                preparation_module.os,
                "replace",
                side_effect=OSError("synthetic replace failure"),
            ):
                with self.assertRaisesRegex(OSError, "synthetic replace failure"):
                    prepare_probe_split_index(
                        self.prepared,
                        manifest_path=manifest_path,
                        index_path=index_path,
                    )

            self.assertEqual(index_path.read_bytes(), original_index)
            self.assertEqual(list(root.glob(".index.json.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
