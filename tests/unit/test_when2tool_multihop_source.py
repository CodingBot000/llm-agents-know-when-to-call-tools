from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import warnings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
import sys

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from agent_tool_reliability.evaluation import when2tool_multihop_source as source  # noqa: E402


SCHEMA = (
    ("id", "int64"),
    ("difficulty", "string"),
    ("multi_step", "bool"),
    ("instruction", "string"),
    ("env_name", "string"),
    ("tools", "string"),
    ("parameters", "string"),
    ("answer", "string"),
    ("steps", "string"),
    ("tags", "string"),
)


class MultiHopSourceRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = source.SourcePaths.synthetic(self.root)
        self.payloads = {"train": b"synthetic-train", "test": b"synthetic-test"}
        remote = {
            split: {
                "lfs_sha256": hashlib.sha256(payload).hexdigest(),
                "relative_path": f"multi_hop/{split}.parquet",
                "size_bytes": len(payload),
            }
            for split, payload in self.payloads.items()
        }
        self.policy = source.SourcePolicy(
            schema=SCHEMA,
            environments=("EnvA",),
            difficulties=("easy",),
            train_rows=1,
            test_rows=1,
            steps_count=3,
            group_size_train=1,
            group_size_test=1,
            remote_files=remote,
        )
        self.rows = {
            "train": [self._row(1)],
            "test": [self._row(2)],
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _row(task_id: int) -> dict[str, object]:
        return {
            "id": task_id,
            "difficulty": "easy",
            "multi_step": True,
            "instruction": f"synthetic instruction {task_id}",
            "env_name": "EnvA",
            "tools": json.dumps(["tool"]),
            "parameters": json.dumps({}),
            "answer": "c",
            "steps": json.dumps(["a", "b", "c"]),
            "tags": json.dumps(["synthetic"]),
        }

    def _fetcher(self, split, _remote):
        return self.payloads[split]

    def _reader(self, _paths):
        return deepcopy(self.rows), {"train": list(SCHEMA), "test": list(SCHEMA)}

    def _run(self, **kwargs):
        return source.run_synthetic_transaction(
            paths=self.paths,
            policy=self.policy,
            fetcher=kwargs.pop("fetcher", self._fetcher),
            reader=kwargs.pop("reader", self._reader),
            **kwargs,
        )

    def test_marker_precedes_network_and_success_is_resumable(self) -> None:
        observed = []

        def before_network():
            observed.append(self.paths.attempt_marker.is_file())

        first = self._run(before_network=before_network)
        self.assertEqual(observed, [True])
        self.assertEqual(first.action, "run")
        self.assertTrue(first.network_performed)
        self.assertTrue(first.row_values_read)
        self.assertFalse(self.paths.candidate_directory.exists())
        self.assertTrue(self.paths.final_report.is_file())
        self.assertTrue(self.paths.tracked_manifest.is_file())

        def forbidden_fetcher(*_args):
            raise AssertionError("completed source must not download again")

        def forbidden_reader(*_args):
            raise AssertionError("completed source must not read rows again")

        second = source.run_synthetic_transaction(
            paths=self.paths,
            policy=self.policy,
            fetcher=forbidden_fetcher,
            reader=forbidden_reader,
        )
        self.assertEqual(second.action, "skip")
        self.assertFalse(second.network_performed)
        self.assertFalse(second.row_values_read)

    def test_warning_after_marker_is_terminal_and_retry_is_rejected(self) -> None:
        def warning_fetcher(*_args):
            warnings.warn("synthetic warning", RuntimeWarning, stacklevel=1)
            return b"unreachable"

        with self.assertRaises(source.MultiHopSourceError):
            self._run(fetcher=warning_fetcher)
        self.assertTrue(self.paths.attempt_marker.is_file())
        with self.assertRaisesRegex(source.MultiHopSourceError, "candidate is terminal"):
            self._run()

    def test_crash_after_marker_preserves_candidate_and_blocks_retry(self) -> None:
        def crash(*_args):
            raise RuntimeError("synthetic crash")

        with self.assertRaises(RuntimeError):
            self._run(fetcher=crash)
        before = self.paths.attempt_marker.read_bytes()
        with self.assertRaises(source.MultiHopSourceError):
            self._run()
        self.assertEqual(self.paths.attempt_marker.read_bytes(), before)

    def test_final_without_manifest_recovers_without_network_or_rows(self) -> None:
        self._run()
        self.paths.tracked_manifest.unlink()

        def forbidden(*_args):
            raise AssertionError("recovery must be non-row and offline")

        summary = source.run_synthetic_transaction(
            paths=self.paths,
            policy=self.policy,
            fetcher=forbidden,
            reader=forbidden,
        )
        self.assertEqual(summary.action, "finalize_manifest")
        self.assertFalse(summary.network_performed)
        self.assertFalse(summary.row_values_read)

    def test_hash_mismatch_is_terminal_and_preserves_downloaded_state(self) -> None:
        def forged(split, _remote):
            return b"x" if split == "train" else self.payloads[split]

        with self.assertRaisesRegex(source.MultiHopSourceError, "source bytes differ"):
            self._run(fetcher=forged)
        self.assertTrue(self.paths.candidate_directory.is_dir())
        self.assertTrue(self.paths.raw_directory.is_dir())

    def test_schema_and_three_step_drift_are_rejected(self) -> None:
        bad_rows = deepcopy(self.rows)
        bad_rows["train"][0]["steps"] = json.dumps(["a", "b"])

        def bad_reader(_paths):
            return bad_rows, {"train": list(SCHEMA), "test": list(SCHEMA)}

        with self.assertRaisesRegex(source.MultiHopSourceError, "step list differs"):
            self._run(reader=bad_reader)
        self.assertTrue(self.paths.candidate_directory.is_dir())

    def test_manifest_is_raw_free_and_exact(self) -> None:
        self._run()
        manifest = json.loads(self.paths.tracked_manifest.read_text(encoding="utf-8"))
        source.validate_manifest(manifest, policy=self.policy)
        serialized = json.dumps(manifest, sort_keys=True)
        for forbidden in (
            '"instruction"',
            '"answer"',
            '"steps"',
            '"records"',
            '"task_ids"',
        ):
            self.assertNotIn(forbidden, serialized)

    def test_rehashed_aggregate_tamper_is_rejected(self) -> None:
        self._run()
        index = json.loads(self.paths.final_index.read_text(encoding="utf-8"))
        index["aggregates"]["train"]["row_count"] = 2
        index["semantic_sha256"] = source._semantic(index)
        self.paths.final_index.write_bytes(source._pretty(index))
        with self.assertRaisesRegex(source.MultiHopSourceError, "aggregates differ"):
            source.verify_final_artifacts(paths=self.paths, policy=self.policy)

    def test_extra_final_leaf_and_competing_manifest_are_rejected(self) -> None:
        self._run()
        extra = self.paths.final_directory / "extra.txt"
        extra.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(source.MultiHopSourceError, "inventory differs"):
            source.inspect_state(paths=self.paths, policy=self.policy)
        extra.unlink()
        self.paths.tracked_manifest.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(source.MultiHopSourceError):
            source.inspect_state(paths=self.paths, policy=self.policy)

    def test_symlink_and_project_namespace_are_rejected(self) -> None:
        with self.assertRaises(source.MultiHopSourceError):
            source.SourcePaths.synthetic(PROJECT_ROOT / "tmp")
        target = self.root / "target"
        target.mkdir()
        self.paths.final_directory.parent.mkdir(parents=True)
        self.paths.final_directory.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(source.MultiHopSourceError, "symlink"):
            source.inspect_state(paths=self.paths, policy=self.policy)


if __name__ == "__main__":
    unittest.main()
