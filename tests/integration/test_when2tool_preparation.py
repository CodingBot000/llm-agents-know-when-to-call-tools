import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as parquet

import agent_tool_reliability.datasets.preparation as preparation_module
from agent_tool_reliability.datasets.preparation import (
    DatasetSourceSpec,
    LicenseValidationError,
    ManifestMismatchError,
    ProjectPolicySpec,
    RemoteMetadataError,
    SourceFileSpec,
    SourceIntegrityError,
    build_prepared_dataset,
    download_verified_source,
    prepare_processed_artifact,
    sha256_file,
    verify_local_source,
    verify_prepared_artifact,
    write_manifest_atomic,
)
from agent_tool_reliability.datasets.when2tool import SchemaValidationError


def synthetic_rows() -> list[dict[str, object]]:
    rows = []
    for difficulty, base in (("easy", 1000), ("medium", 2000), ("hard", 3000)):
        for offset in range(20):
            task_id = base + offset
            rows.append(
                {
                    "id": task_id,
                    "difficulty": difficulty,
                    "multi_step": False,
                    "instruction": f"Synthetic prompt {task_id}",
                    "env_name": "CalculatorEnv",
                    "tools": json.dumps(
                        [
                            "evaluate_expression",
                            "get_last_result",
                            "clear_last_result",
                        ]
                    ),
                    "parameters": "{}",
                    "answer": str(task_id),
                    "steps": "[]",
                    "tags": json.dumps(["calculator", "single_round"]),
                }
            )
    return rows


class _FakeApi:
    def __init__(self, info) -> None:
        self.info = info
        self.calls: list[dict[str, object]] = []

    def dataset_info(self, repo_id: str, **kwargs):
        self.calls.append({"repo_id": repo_id, **kwargs})
        return self.info


class When2ToolPreparationTest(unittest.TestCase):
    def make_source(
        self,
        root: Path,
        *,
        missing_tags: bool = False,
        card_text: str = "---\nlicense: mit\n---\n# Synthetic card\n",
    ):
        card_path = root / "README.md"
        train_path = root / "single_hop/train-00000-of-00001.parquet"
        train_path.parent.mkdir(parents=True)
        card_path.write_text(card_text, encoding="utf-8")

        rows = synthetic_rows()
        if missing_tags:
            for row in rows:
                del row["tags"]
        parquet.write_table(pa.Table.from_pylist(rows), train_path)

        card_spec = SourceFileSpec(
            path="README.md",
            size_bytes=card_path.stat().st_size,
            sha256=sha256_file(card_path),
            git_blob_sha1="a" * 40,
            lfs_sha256=None,
        )
        train_digest = sha256_file(train_path)
        train_spec = SourceFileSpec(
            path="single_hop/train-00000-of-00001.parquet",
            size_bytes=train_path.stat().st_size,
            sha256=train_digest,
            git_blob_sha1="b" * 40,
            lfs_sha256=train_digest,
        )
        source = DatasetSourceSpec(
            repo_id="example/synthetic",
            repo_type="dataset",
            revision="c" * 40,
            config="single_hop",
            split="train",
            files=(card_spec, train_spec),
            expected_tree_files=2,
            expected_rows=60,
            expected_calculator_per_difficulty=20,
            selected_per_difficulty=4,
            declared_license="mit",
            standalone_license_file_present=False,
            copyright_notice_present=False,
        )
        paths = {
            "README.md": card_path,
            "single_hop/train-00000-of-00001.parquet": train_path,
        }
        return source, paths

    def make_policy(self, root: Path):
        notice_path = root / "WHEN2TOOL_DATASET.md"
        notice_path.write_text("Synthetic policy notice.\n", encoding="utf-8")
        policy = ProjectPolicySpec(
            notice_relative_path="data/notices/WHEN2TOOL_DATASET.md",
            notice_size_bytes=notice_path.stat().st_size,
            notice_sha256=sha256_file(notice_path),
            upstream_row_tracking_policy="forbidden",
        )
        return policy, notice_path

    def make_remote_info(self, source: DatasetSourceSpec):
        siblings = []
        for file_spec in source.files:
            lfs = (
                None
                if file_spec.lfs_sha256 is None
                else SimpleNamespace(sha256=file_spec.lfs_sha256)
            )
            siblings.append(
                SimpleNamespace(
                    rfilename=file_spec.path,
                    size=file_spec.size_bytes,
                    blob_id=file_spec.git_blob_sha1,
                    lfs=lfs,
                )
            )
        return SimpleNamespace(
            id=source.repo_id,
            sha=source.revision,
            siblings=siblings,
            card_data=SimpleNamespace(license="mit"),
        )

    def test_offline_pipeline_is_deterministic_and_atomic(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source")
            policy, notice_path = self.make_policy(root)
            verified = verify_local_source(paths, source=source)
            prepared = build_prepared_dataset(verified, policy=policy)
            manifest_path = root / "manifest.json"
            processed_path = root / "processed.json"

            write_manifest_atomic(manifest_path, prepared.manifest)
            first = prepare_processed_artifact(
                verified,
                manifest_path=manifest_path,
                notice_path=notice_path,
                processed_path=processed_path,
                policy=policy,
            )
            first_bytes = processed_path.read_bytes()
            second = prepare_processed_artifact(
                verified,
                manifest_path=manifest_path,
                notice_path=notice_path,
                processed_path=processed_path,
                policy=policy,
            )
            verified_again = verify_prepared_artifact(
                verified,
                manifest_path=manifest_path,
                notice_path=notice_path,
                processed_path=processed_path,
                policy=policy,
            )

            self.assertEqual(first.processed_bytes, first_bytes)
            self.assertEqual(second.processed_bytes, first_bytes)
            self.assertEqual(verified_again.processed_bytes, first_bytes)
            self.assertEqual(
                first.manifest["selection"]["selected_ids"],
                [1000, 1001, 1002, 1003, 2000, 2001, 2002, 2003, 3000, 3001, 3002, 3003],
            )

    def test_manifest_mismatch_does_not_create_processed_file(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source")
            policy, notice_path = self.make_policy(root)
            verified = verify_local_source(paths, source=source)
            manifest_path = root / "manifest.json"
            processed_path = root / "processed.json"
            manifest_path.write_text("{}\n", encoding="utf-8")

            with self.assertRaises(ManifestMismatchError):
                prepare_processed_artifact(
                    verified,
                    manifest_path=manifest_path,
                    notice_path=notice_path,
                    processed_path=processed_path,
                    policy=policy,
                )

            self.assertFalse(processed_path.exists())

    def test_notice_mismatch_does_not_create_processed_file(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source")
            policy, notice_path = self.make_policy(root)
            verified = verify_local_source(paths, source=source)
            prepared = build_prepared_dataset(verified, policy=policy)
            manifest_path = root / "manifest.json"
            processed_path = root / "processed.json"
            write_manifest_atomic(manifest_path, prepared.manifest)
            notice_path.write_text("Changed policy notice.\n", encoding="utf-8")

            with self.assertRaises(LicenseValidationError):
                prepare_processed_artifact(
                    verified,
                    manifest_path=manifest_path,
                    notice_path=notice_path,
                    processed_path=processed_path,
                    policy=policy,
                )

            self.assertFalse(processed_path.exists())

    def test_card_license_declaration_is_validated_after_byte_integrity(self) -> None:
        cards = (
            "---\n---\n# Missing license\n",
            "---\nlicense: apache-2.0\n---\n# Wrong license\n",
            "---\nlicense: mit\nlicense: mit\n---\n# Duplicate license\n",
        )
        for card_text in cards:
            with self.subTest(card_text=card_text), TemporaryDirectory() as directory:
                root = Path(directory)
                source, paths = self.make_source(
                    root / "source",
                    card_text=card_text,
                )
                with self.assertRaises(LicenseValidationError):
                    verify_local_source(paths, source=source)

    def test_failed_atomic_replace_preserves_existing_artifact(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "manifest.json"
            destination.write_bytes(b"original\n")

            with patch.object(
                preparation_module.os,
                "replace",
                side_effect=OSError("synthetic replace failure"),
            ):
                with self.assertRaises(OSError):
                    write_manifest_atomic(destination, {"manifest_version": 1})

            self.assertEqual(destination.read_bytes(), b"original\n")
            self.assertEqual(list(root.glob(".manifest.json.*.tmp")), [])

    def test_corruption_and_wrong_schema_are_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source")
            paths["README.md"].write_text("changed", encoding="utf-8")
            with self.assertRaises(SourceIntegrityError):
                verify_local_source(paths, source=source)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source", missing_tags=True)
            verified = verify_local_source(paths, source=source)
            with self.assertRaises(SchemaValidationError):
                build_prepared_dataset(verified)

    def test_download_asserts_full_remote_identity_and_exact_arguments(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source")
            api = _FakeApi(self.make_remote_info(source))
            calls: list[dict[str, object]] = []

            def downloader(**kwargs):
                calls.append(kwargs)
                return str(paths[str(kwargs["filename"])])

            verified = download_verified_source(
                root / "cache",
                source=source,
                api=api,
                file_downloader=downloader,
            )

            self.assertTrue(verified.remote_metadata_verified)
            self.assertEqual(
                api.calls,
                [
                    {
                        "repo_id": source.repo_id,
                        "revision": source.revision,
                        "files_metadata": True,
                        "token": False,
                    }
                ],
            )
            self.assertEqual(len(calls), 2)
            for call in calls:
                self.assertEqual(call["repo_id"], source.repo_id)
                self.assertEqual(call["repo_type"], "dataset")
                self.assertEqual(call["revision"], source.revision)
                self.assertIs(call["token"], False)
                self.assertIs(call["local_files_only"], False)

    def test_remote_revision_mismatch_fails_before_download(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "source")
            bad_info = self.make_remote_info(source)
            bad_info.sha = "d" * 40
            api = _FakeApi(bad_info)
            download_calls = []

            def downloader(**kwargs):
                download_calls.append(kwargs)
                return str(paths[str(kwargs["filename"])])

            with self.assertRaises(RemoteMetadataError):
                download_verified_source(
                    root / "cache",
                    source=source,
                    api=api,
                    file_downloader=downloader,
                )
            self.assertEqual(download_calls, [])


if __name__ == "__main__":
    unittest.main()
